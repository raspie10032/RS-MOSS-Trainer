"""Opt-in MXFP8 full training. Only the projection GEMMs are quantized."""
from types import MethodType, SimpleNamespace

import weakref

import torch
import triton
import triton.language as tl
from torch.nn import functional as F

@triton.jit
def store_pack(X, V, S, BAD, row, start, n, K: tl.constexpr, B: tl.constexpr, C: tl.constexpr):
    # start is aligned to 32 columns. Never let a masked row set the bad flag.
    x = tl.where(row[:, None] < n, X.to(tl.float32), 0.)
    bits = tl.abs(x).to(tl.int32, bitcast=True)
    peak = tl.max(tl.reshape(bits, (B, C//32, 32)), 2)
    if tl.max(tl.max(peak, 0), 0) >= 0x7f800000:
        tl.atomic_or(BAD, 1)
    e = (peak >> 23) - 135 + ((peak & 0x7fffff) > 0x600000).to(tl.int32)
    e = tl.where(peak == 0, 0, tl.maximum(e, -126))
    inv = ((127 - e) << 23).to(tl.float32, bitcast=True)
    q = tl.reshape(tl.reshape(x, (B, C//32, 32)) * inv[:, :, None], (B, C))
    idx = row[:, None]*K + start + tl.arange(0, C)[None, :]
    tl.store(V + idx, q.to(tl.float8e4nv), row[:, None] < tl.cdiv(n, 16)*16)
    group = start//32 + tl.arange(0, C//32)
    base = row//128 * (K//128)*512 + row%32 * 16 + row//32%4 * 4
    tl.store(S + base[:, None] + (group//4*512 + group%4)[None, :], e + 127)


@triton.jit
def _pack(X, V, S, BAD, M, N, STRIDE, K: tl.constexpr, TRANSPOSE: tl.constexpr):
    # Read contiguous segments even for W.T, dY.T and X.T. Zero-fill the
    # reduction tail of dW rather than changing the number of image tokens.
    i = tl.program_id(0) * 32 + tl.arange(0, 32)
    start = tl.program_id(1) * 32
    j = start + tl.arange(0, 32)
    if TRANSPOSE:
        x = tl.trans(tl.load(X + j[:, None]*STRIDE + i[None, :],
                             (j[:, None] < N) & (i[None, :] < M), 0.))
    else:
        x = tl.load(X + i[:, None]*STRIDE + j[None, :],
                    (i[:, None] < M) & (j[None, :] < N), 0.)
    store_pack(x, V, S, BAD, i, start, M, K, 32, 32)


@triton.jit
def _both(X, V, S, VT, ST, BAD, M, N, K: tl.constexpr, KT: tl.constexpr):
    a = tl.program_id(1) * 64
    b = tl.program_id(0) * 64
    i = a + tl.arange(0, 64)
    j = b + tl.arange(0, 64)
    x = tl.load(X + i[:, None]*N + j[None, :],
                (i[:, None] < M) & (j[None, :] < N), 0.)
    store_pack(x, V, S, BAD, i, b, M, K, 64, 64)
    store_pack(tl.trans(x), VT, ST, BAD, j, a, N, KT, 64, 64)


def _buffers(x, transpose):
    m, n = x.T.shape if transpose else x.shape
    k = triton.cdiv(n, 128)*128
    if x.dtype != torch.bfloat16 or not m or not n or (m+127)*k >= 2**31:
        raise ValueError("Expected a nonempty BF16 matrix with int32 offsets")
    v = x.new_empty((triton.cdiv(m, 16)*16, k), dtype=torch.float8_e4m3fn)
    s = x.new_empty((triton.cdiv(m, 128), k//128, 32, 4, 4), dtype=torch.uint8)
    return v, s


def pack_both(x, bad):
    """One read, independent 32-element maxima along each axis."""
    x = x.contiguous()
    v, s = _buffers(x, False)
    vt, st = _buffers(x, True)
    _both[(v.size(1)//64, vt.size(1)//64)](
        x, v, s, vt, st, bad, *x.shape, v.size(1), vt.size(1))
    return (v, s.view(torch.float8_e8m0fnu)), (vt, st.view(torch.float8_e8m0fnu))


def pack(x, bad, transpose=False):
    x = x.contiguous()
    v, s = _buffers(x, transpose)
    m, n = x.T.shape if transpose else x.shape
    k = v.size(1)
    _pack[(s.shape[0]*4, k//32)](x, v, s, bad, m, n, x.shape[1], k, transpose)
    return v, s.view(torch.float8_e8m0fnu)


def product(a, b):
    scale = F.ScalingType.BlockWise1x32
    layout = F.SwizzleType.SWIZZLE_32_4_4
    return F.scaled_mm(a[0], b[0].T, a[1], scale, b[1], scale, layout, layout,
                       output_dtype=torch.bfloat16, use_fast_accum=False)


class Dense(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, stats, packed=None):
        ctx.save_for_backward(x, w)
        ctx.stats = stats
        rows = x.flatten(0, -2)
        y = product(packed if packed is not None else pack(rows, stats.bad), pack(w, stats.bad))
        stats.forward += 1
        return y[:len(rows)].view(*x.shape[:-1], w.size(0))

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        g = dy.reshape(-1, dy.size(-1)).contiguous()
        bad = ctx.stats.bad
        left, right = pack_both(g, bad)
        dx = product(left, pack(w, bad, True))[:len(g)].view_as(x)
        # The post-accumulate hook may update W immediately after this return.
        del left
        dw = product(right, pack(x.flatten(0, -2), bad, True))
        ctx.stats.backward += 1
        return (dx, dw, None, None)[:len(ctx.needs_input_grad)]


def install(model, dev):
    if torch.cuda.get_device_capability(dev) != (12, 0) or not hasattr(F, 'scaled_mm'):
        raise RuntimeError("Dense MXFP8 requires SM120 and torch.nn.functional.scaled_mm")
    stats = SimpleNamespace(bad=torch.zeros((), device=dev, dtype=torch.int32), forward=0, backward=0)

    def project(layer, x):
        return Dense.apply(x, layer.weight, stats)

    # Only share within one consecutive Q/K/V triple on the training stream.
    # Checkpoint replay creates a fresh y. Never use data_ptr as an identity.
    def projections():
        cached = None

        def qkv(layer, x, name):
            nonlocal cached
            if name == 'q':
                packed = pack(x.flatten(0, -2), stats.bad)
                cached = weakref.ref(x), x._version, packed
            elif cached and cached[0]() is x and cached[1] == x._version:
                packed = cached[2]
                stats.shared += 1
            else:
                packed = None
            if name == 'v':
                cached = None
            return Dense.apply(x, layer.weight, stats, packed)
        return qkv

    stats.shared = 0
    for block in model.layers:
        qkv = projections()
        for name in ('q', 'k', 'v', 'o', 'ffn_up_gate', 'ffn_down'):
            layer = getattr(block.proj, name)
            if (layer.bias is not None or not layer.weight.requires_grad
                    or any(d % 128 for d in layer.weight.shape)):
                raise ValueError(f"Unexpected trainable projection {name}")
            if name in ('q', 'k', 'v'):
                def shared(layer, x, fn=qkv, key=name):
                    return fn(layer, x, key)
                layer.forward = MethodType(shared, layer)
            else:
                layer.forward = MethodType(project, layer)
    model.mx_stats = stats
