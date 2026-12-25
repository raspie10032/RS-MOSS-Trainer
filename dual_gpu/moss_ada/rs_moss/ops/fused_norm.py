"""Experimental MOSS BF16 frozen RMSNorm, eager first derivatives on CUDA.

Run this file with the training venv on the target GPU before benchmarking
training. Only the two contiguous MOSS widths and the local ATen reduction
implementation are targeted. No model or training files are needed.
"""

import torch
import triton
import triton.language as tl

from ..compat import supports_boost


@triton.jit
def _parts(v):
    # ATen CUDA Reduce.cuh input_vectorized_thread_reduce_impl, vec_size=4.
    # SPLIT alternates elements. The four accumulators are ordered 0,1,2,3.
    even, odd = tl.split(tl.reshape(v, (32, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    return a, b, c, d


@triton.jit
def _round(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _rotate(v, R, row, col, BACK: tl.constexpr):
    # Each warp covers a full 128-wide head. Split the two 64-wide halves.
    a, b = tl.split(tl.trans(tl.reshape(v, (2, 64))))
    pos = (row // 24) * 128 + tl.arange(0, 64)
    sn = tl.load(R + pos).to(tl.float32)
    cs = tl.load(R + pos + 64).to(tl.float32)
    if BACK:
        l = _round(_round(a*cs) + _round(b*sn))
        r = _round(_round(b*cs) - _round(a*sn))
    else:
        l = _round(a*cs) + _round((-b)*sn)
        r = _round(b*cs) + _round(a*sn)
    return tl.reshape(tl.trans(tl.join(l, r)), (128,))


@triton.jit
def _grad(G, W, S, R, row, offset, col):
    g = tl.load(G + offset).to(tl.float32)
    w = tl.load(W + col).to(tl.float32)
    if S is not None:
        g = _round(g * _round(1.0 + tl.load(S+col).to(tl.float32)))
    if R is not None:
        g = _rotate(g, R, row, col, True)
    return _round(g * w)


@triton.jit
def _norm(X, W, INV, G, OUT, S, B, R, WIDTH: tl.constexpr, EPS: tl.constexpr, BACK: tl.constexpr,
          SKIP=None):
    row = tl.program_id(0)
    lane4 = tl.arange(0, 128)
    # Torch cuda float32 sum and mean both instantiate vt0=input_vec_size=4.
    # For >=16 rows, both widths have a single 32-thread reduction per row.
    acc = tl.full((128,), 0.0, tl.float32)
    for t in tl.range(0, WIDTH // 128, loop_unroll_factor=4):
        col = 128 * t + lane4
        offset = row * WIDTH + col
        x = tl.load(X + offset).to(tl.float32)
        if BACK:
            acc = acc + _grad(G, W, S, R, row, offset, col) * x
        else:
            acc = acc + x * x

    a, b, c, d = _parts(acc)
    # A reduction over *32* scalars, with one warp. Reducing the original
    # 128 elements directly gives a different tree (BF16 load vector width).
    total = tl.sum(((a + b) + c) + d, 0)
    if BACK:
        inv = tl.load(INV + row)
        scale = (total * -0.5) * ((inv * inv) * inv) * (1.0 / WIDTH)
    else:
        inv = tl.rsqrt(total * (1.0 / WIDTH) + EPS)

    for t in tl.range(0, WIDTH // 128, loop_unroll_factor=4):
        col = 128 * t + lane4
        offset = row * WIDTH + col
        x = tl.load(X + offset).to(tl.float32)
        if BACK:
            grad = _grad(G, W, S, R, row, offset, col)
            y = grad * inv + (2.0 * x) * scale
            if SKIP is not None:
                # Match the cast on the original norm output before autograd's add.
                y = tl.load(SKIP + offset).to(tl.float32) + _round(y)
        else:
            w = tl.load(W + col).to(tl.float32)
            y = (x * inv).to(tl.bfloat16).to(tl.float32) * w
            if S is not None:
                mult = _round(1.0 + tl.load(S+col).to(tl.float32))
                y = _round(_round(y) * mult) + tl.load(B+col).to(tl.float32)
            if R is not None:
                y = _rotate(_round(y), R, row, col, False)
        tl.store(OUT + offset, y)
    if not BACK:
        tl.store(INV + row, inv)


def supported(x, w):
    return (
        supports_boost(torch, triton)
        and x.is_cuda and x.device == w.device
        and x.dtype == w.dtype == torch.bfloat16
        and x.layout == w.layout == torch.strided
        and x.ndim in (3, 4) and x.size(-1) in (128, 3072)
        and 16 * x.size(-1) <= x.numel() < 2**29
        and not x.is_neg() and not w.is_neg()
        and x.is_contiguous() and w.is_contiguous()
        and not w.requires_grad and w.shape == (x.size(-1),)
        and torch.cuda.get_device_capability(x.device)[0] >= 8
    )


def _launch(x, w, inv, g, eps, s=None, b=None, r=None, *, skip=None):
    if skip is not None and not (g is not None and skip.shape == x.shape and
            skip.device == x.device and skip.dtype == x.dtype and skip.is_contiguous()
            and not skip.is_neg()):
        raise ValueError("invalid residual gradient")
    out = torch.empty_like(x)
    with torch.cuda.device(x.device):
        _norm[(inv.numel(),)](x, w, inv, g, out, s, b, r, x.size(-1), eps, g is not None, skip,
                              num_warps=1, enable_fp_fusion=False)
    return out


class RMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        if not supported(x, w) or type(eps) is not float or eps != 1e-6:
            raise ValueError("Unsupported MOSS frozen RMSNorm input")
        inv = x.new_empty((x.numel() // x.size(-1),), dtype=torch.float32)
        y = _launch(x, w, inv, None, eps)
        ctx.save_for_backward(x, w, inv)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g):
        x, w, inv = ctx.saved_tensors
        g = g.resolve_neg().contiguous()
        return _launch(x, w, inv, g, 1e-6), None, None


def rms(layer, x):
    return RMS.apply(x, layer.weight, layer.eps)



class Fused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, s, b, r):
        inv = x.new_empty((x.numel() // x.size(-1),), dtype=torch.float32)
        y = _launch(x, w, inv, None, 1e-6, s, b, r)
        ctx.save_for_backward(x, w, inv, s, r)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g):
        x, w, inv, s, r = ctx.saved_tensors
        dx = _launch(x, w, inv, g.resolve_neg().contiguous(), 1e-6, s, None, r)
        return dx, None, None, None, None


def eligible(layer, x):
    return (layer.training and torch.is_grad_enabled() and type(layer.eps) is float
            and layer.eps == 1e-6 and supported(x, layer.weight)
            and not layer._forward_hooks and not layer._forward_pre_hooks and not layer._backward_hooks)


def modulate(layer, x, s, b, hits):
    if (x.ndim == 3 and x.size(0) == 1 and x.size(-1) == 3072 and eligible(layer, x)
            and all(t.shape == (1, 3072) and not t.requires_grad and t.is_contiguous()
                    and t.device == x.device and t.dtype == x.dtype and not t.is_neg() for t in (s,b))):
        hits['modulation'] += 1
        return Fused.apply(x, layer.weight, s, b, None)
    hits['modulation_skip'] += 1
    return layer(x) * (1 + s[:,None]) + b[:,None]


def rotary(layer, x, rope, hits):
    from library import moss_training_ops as ops, moss_image_models as mm
    if (x.ndim == 4 and x.shape[-2:] == (24,128) and eligible(layer, x)
            and ops.can_fuse_rope(x, rope)):
        hits['rotary'] += 1
        return Fused.apply(x, layer.weight, None, None, rope)
    hits['rotary_skip'] += 1
    return mm.apply_rope(layer(x), rope, True)
