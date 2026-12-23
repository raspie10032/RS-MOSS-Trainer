"""Producer epilogues for linear8-pack. Keep the BF16 rounding boundary."""
import torch
import triton
import triton.language as tl
from .gb206_accel import _Packed


def buffers(x, k, bad):
    if (not x.is_cuda or x.dtype != torch.bfloat16 or not len(x)
            or k <= 0 or k % 128 or len(x)*k >= 2**31
            or bad.device != x.device or bad.dtype != torch.int32 or bad.numel() != 1):
        raise ValueError("invalid MXFP8 buffers")
    n = len(x)
    values = x.new_empty((triton.cdiv(n, 16)*16, k), dtype=torch.float8_e4m3fn)
    scales = x.new_empty((triton.cdiv(n, 128), k//128, 32, 4, 4), dtype=torch.uint8)
    return _Packed(values, scales.view(torch.float8_e8m0fnu))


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
def _gradient(G, GATE, Z, V, S, BAD, n, K: tl.constexpr, SCALE: tl.constexpr,
              B: tl.constexpr, C: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // (K//C) * B + tl.arange(0, B)
    start = pid % (K//C) * C
    col = start + tl.arange(0, C)
    idx = row[:, None]*K + col[None, :]
    x = tl.load(G + idx, row[:, None] < n, 0.)
    if GATE is not None:
        x = (x.to(tl.float32) * tl.load(GATE + col)[None, :].to(tl.float32)).to(tl.bfloat16)
    if Z is not None:
        tl.store(Z + idx, x.to(tl.float32) * SCALE, row[:, None] < n)
    store_pack(x, V, S, BAD, row, start, n, K, B, C)


def gradient(g, scale, bad, gate=None):
    """One pass writes LoRA's scaled BF16 and the base's unscaled MXFP8."""
    n, k = g.shape
    if (not g.is_contiguous() or g.is_neg()
            or (gate is not None and (gate.shape != (1, k) or gate.device != g.device
                or not gate.is_contiguous() or gate.dtype != g.dtype or gate.is_neg()))):
        raise ValueError('invalid gradient pack input')
    p = buffers(g, k, bad)
    z = None if scale == 1 and gate is None else torch.empty_like(g)
    _gradient[(triton.cdiv(n, 16)*(k//128),)](
        g, gate, z, p.values, p.scales.view(torch.uint8), bad, n, k, float(scale),
        16, 128, num_warps=4, enable_fp_fusion=False)
    return g if z is None else z, p
