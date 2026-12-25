"""Experimental SiTU and two LoRA reductions in one pass for the Ada path."""

import torch
import triton
import triton.language as tl

from .ffn import _bf, _unpack


@triton.jit
def _reduce(PAIR, BASE, DH, D, H, DP, DD, DU, LUT, GATE, m, B: tl.constexpr, C: tl.constexpr):
    col = tl.program_id(0) * C + tl.arange(0, C)
    r = tl.arange(0, 32)
    w = tl.load(D + r[:, None] * 8192 + col[None, :])
    dd = tl.full((32, C), 0.0, tl.float32)
    du = tl.full((32, C), 0.0, tl.float32)
    dv = tl.full((32, C), 0.0, tl.float32)
    for p in range(0, tl.cdiv(m, B)):
        # Visit a partial tile first, if present. With no remainder the
        # first tile is row zero and the last full tile is still required.
        start = tl.where(p == 0, (m // B) * B, (p - 1) * B)
        row = tl.where(m % B == 0, p * B, start) + tl.arange(0, B)
        i = row[:, None] * 16384 + col[None, :]
        j = row[:, None] * 8192 + col[None, :]
        mask = row[:, None] < m
        base = tl.load(BASE + j, mask, 0.0)
        a = tl.load(DH + row[:, None] * 32 + r[None, :], mask, 0.0)
        h = tl.load(PAIR + i, mask, 0.0).to(tl.uint16, bitcast=True).to(tl.int32)
        g = tl.load(PAIR + i + 8192, mask, 0.0).to(tl.uint16, bitcast=True).to(tl.int32)
        pair = tl.load(LUT + h)
        gate = tl.load(GATE + g)
        b = _unpack(pair, 0)
        ph = _unpack(pair, 16)
        c = _unpack(gate, 0)
        pg = _unpack(gate, 16)
        scale = _unpack(gate, 32)
        s = _unpack(gate, 48)
        inv = _bf(1.0 - s)
        dd = tl.dot(tl.trans(a), (b * c).to(tl.bfloat16), dd)
        dy = _bf(base.to(tl.float32) + _bf(tl.dot(a, w)))
        db = _bf(dy * c)
        dc = _bf(dy * b)
        ds = _bf(_bf(_bf(dc * scale) * inv) * s)
        dt = _bf(_bf(_bf(_bf(dc * s) * 4.0) * pg) * 0.25)
        z = (_bf(_bf(db * 25.0) * ph) * 0.04).to(tl.bfloat16)
        t = (ds + dt).to(tl.bfloat16)
        tl.store(DP + i, z, mask)
        tl.store(DP + i + 8192, t, mask)
        if DU is not None:
            q = tl.load(H + row[:, None] * 32 + r[None, :], mask, 0.0)
            du = tl.dot(tl.trans(q), z, du)
            dv = tl.dot(tl.trans(q), t, dv)
    tl.store(DD + r[:, None] * 8192 + col[None, :], dd)
    if DU is not None:
        tl.store(DU + col[:, None] * 32 + r[None, :], tl.trans(du))
        tl.store(DU + (col[:, None] + 8192) * 32 + r[None, :], tl.trans(dv))


def fused(pair, base, dh, d, h, lut, gate, cfg):
    m = pair.size(0)
    b, c, warps, stages, both = cfg
    if not (
        0 < m <= 2**31 // 16384
        and b in (16, 32, 64)
        and c in (16, 32, 64, 128)
        and pair.shape == (m, 16384)
        and base.shape == (m, 8192)
        and dh.shape == h.shape == (m, 32)
        and d.shape == (32, 8192)
        and lut.shape == (65536, 1)
        and gate.shape == (65536, 1)
        and lut.dtype == torch.int32
        and gate.dtype == torch.int64
        and pair.is_cuda
        and all(x.dtype == torch.bfloat16 for x in (pair, base, dh, d, h))
        and all(
            x.is_contiguous() and not x.is_neg() and x.device == pair.device
            for x in (pair, base, dh, d, h, lut, gate)
        )
    ):
        raise ValueError("invalid Ada FFN reduction inputs")
    dp = torch.empty_like(pair)
    dd = torch.empty_like(d)
    du = pair.new_empty((16384, 32)) if both else None
    _reduce[(8192 // c,)](
        pair,
        base,
        dh,
        d,
        h,
        dp,
        dd,
        du,
        lut,
        gate,
        m,
        b,
        c,
        num_warps=warps,
        num_stages=stages,
        enable_fp_fusion=False,
    )
    return dp, dd, du if both else dp.T @ h
