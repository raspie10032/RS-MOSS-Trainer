"""Fused variable-rank SiTU Jacobian with native deterministic adapter reductions."""
import torch
import triton
import triton.language as tl
from .rank32 import adapter_dot
from .producer8 import store_pack
from .ffn import _bf, _unpack


@triton.jit
def _jac(P, BASE, DH, D, LUT, GATE, DP, OUT, V, S, BAD, PEAKS, SCALE: tl.constexpr, n, B: tl.constexpr, C: tl.constexpr, R: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // (8192 // C) * B + tl.arange(0, B)
    col = pid % (8192 // C) * C + tl.arange(0, C)
    i = row[:, None] * 16384 + col[None, :]
    j = row[:, None] * 8192 + col[None, :]
    mask = row[:, None] < n
    delta = adapter_dot(DH, D, row, col, n, 8192, False, R)
    h = tl.load(P + i, mask, 0.).to(tl.uint16, bitcast=True).to(tl.int32)
    g = tl.load(P + i + 8192, mask, 0.).to(tl.uint16, bitcast=True).to(tl.int32)
    base = tl.load(BASE + j, mask, 0.)
    u = tl.load(LUT + h)
    v = tl.load(GATE + g)
    b = _unpack(u, 0)
    c = _unpack(v, 0)
    dy = _bf(base.to(tl.float32) + delta)
    tl.store(OUT + j, b * c, mask)
    db = _bf(dy * c)
    dc = _bf(dy * b)
    s = _unpack(v, 48)
    ds = _bf(_bf(_bf(dc * _unpack(v, 32)) * _bf(1.0 - s)) * s)
    dt = _bf(_bf(_bf(_bf(dc * s) * 4.0) * _unpack(v, 16)) * 0.25)
    left = _bf(_bf(db * 25.) * _unpack(u, 16)) * 0.04
    right = ds + dt
    if PEAKS is not None:
        # Match the BF16 store before taking the peak. Drop padded rows.
        lbits = _bf(left).to(tl.int32, bitcast=True) & 0x7fffffff
        rbits = _bf(right).to(tl.int32, bitcast=True) & 0x7fffffff
        tl.store(PEAKS + pid, tl.max(tl.where(mask, tl.maximum(lbits, rbits), 0)))
    if V is not None:
        start = pid % (8192 // C) * C
        left = _bf(left)
        right = _bf(right)
        store_pack(left, V, S, BAD, row, start, n, 16384, B, C)
        store_pack(right, V, S, BAD, row, start + 8192, n, 16384, B, C)
        left *= SCALE
        right *= SCALE
    tl.store(DP + i, left, mask)
    tl.store(DP + i + 8192, right, mask)


def apply(pair, base, dh, d, lut, gate, *, bad=None, scale=1., peaks=None):
    n = pair.size(0)
    if not (0 < n <= 2**31 // 16384 and pair.shape == (n,16384)
            and base.shape == (n,8192) and dh.ndim == 2 and dh.size(0) == n
            and dh.size(1) > 0 and d.shape == (dh.size(1),8192)
            and pair.is_cuda and all(t.dtype == torch.bfloat16 for t in (pair,base,dh,d))
            and lut.dtype == torch.int32 and gate.dtype == torch.int64
            and lut.shape == gate.shape == (65536,1)
            and all(t.device == pair.device and t.is_contiguous() and not t.is_neg()
                    for t in (pair,base,dh,d,lut,gate))):
        raise ValueError("unexpected MOSS SiTU tensors")
    if peaks is not None and (peaks.shape != (triton.cdiv(n, 32)*128,)
            or peaks.dtype != torch.int32 or peaks.device != pair.device or not peaks.is_contiguous()):
        raise ValueError("invalid SiTU peak buffer")
    dp = torch.empty_like(pair)
    y = torch.empty_like(base)
    p = None
    if bad is not None:
        from .producer8 import buffers
        p = buffers(pair, 16384, bad)
    _jac[(triton.cdiv(n,32)*128,)](pair, base, dh, d, lut, gate, dp, y,
                                   p.values if p else None, p.scales.view(torch.uint8) if p else None,
                                   bad, peaks, float(scale), n, 32, 64, dh.size(1),
                                   num_warps=4, enable_fp_fusion=False)
    return (dp, y, p) if p else (dp, y)
