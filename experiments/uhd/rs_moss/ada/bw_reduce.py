"""SM120 SiTU backward + rank-32 down adapter gradient, with a runtime parity check.

Match the observed five serial split-K sums in this cuBLAS plan. Compute them
concurrently, and round to BF16 *after* adding each new FP32 partial. The up
adapter uses a distinct cuBLAS ordering, so it stays on its native path.
"""
import torch
import triton
import triton.language as tl
from .ffn import _bf, _unpack


@triton.jit
def _partials(P, BASE, DH, D, LUT, GATE, DP, PART, n, B:tl.constexpr, C:tl.constexpr):
    split = tl.program_id(1)
    col = tl.program_id(0) * C + tl.arange(0, C)
    r = tl.arange(0, 32)
    segment = tl.cdiv(n, 40) * 8
    start = split * segment
    length = tl.minimum(n - start, segment)
    residual = (length - 1) % B + 1
    weight = tl.load(D + r[:, None] * 8192 + col[None, :])
    total = tl.full((32, C), 0., tl.float32)
    for p in range(0, tl.cdiv(length, B)):
        offset = tl.arange(0, B)
        # Consume the initial partial tile, padding it on the right.
        row = start + tl.where(p == 0, 0, (p - 1) * B + residual) + offset
        mask = ((p > 0) | (offset < residual))[:, None]
        i = row[:, None] * 16384 + col[None, :]
        j = row[:, None] * 8192 + col[None, :]
        a = tl.load(DH + row[:, None] * 32 + r[None, :], mask, 0.)
        h = tl.load(P + i, mask, 0.).to(tl.uint16, bitcast=True).to(tl.int32)
        g = tl.load(P + i + 8192, mask, 0.).to(tl.uint16, bitcast=True).to(tl.int32)
        base = tl.load(BASE + j, mask, 0.)
        u = tl.load(LUT + h)
        v = tl.load(GATE + g)
        b = _unpack(u, 0)
        c = _unpack(v, 0)
        total = tl.dot(tl.trans(a), (b * c).to(tl.bfloat16), total)
        dy = _bf(base.to(tl.float32) + _bf(tl.dot(a, weight)))
        db = _bf(dy * c)
        dc = _bf(dy * b)
        s = _unpack(v, 48)
        ds = _bf(_bf(_bf(dc * _unpack(v, 32)) * _bf(1.0 - s)) * s)
        dt = _bf(_bf(_bf(_bf(dc * s) * 4.0) * _unpack(v, 16)) * 0.25)
        tl.store(DP + i, _bf(_bf(db * 25.) * _unpack(u, 16)) * 0.04, mask)
        tl.store(DP + i + 8192, ds + dt, mask)
    tl.store(PART + (split * 32 + r[:, None]) * 8192 + col[None, :], total)


@triton.jit
def _combine(PART, DD):
    idx = tl.program_id(0) * 512 + tl.arange(0, 512)
    t = tl.load(PART + idx)
    for s in tl.static_range(1, 5):
        t = _bf(t) + tl.load(PART + s * 262144 + idx)
    tl.store(DD + idx, t)


def fused(p, g, h, d, u, lut, gate, b=32, c=64, w=2, st=2):
    n = p.shape[0]
    if not (160 <= n <= (2**31 // 16384) - 128 and p.shape == (n,16384)
            and g.shape == (n,8192) and h.shape == u.shape == (n,32) and d.shape == (32,8192)
            and p.is_cuda and all(t.dtype == torch.bfloat16 for t in (p,g,h,d,u))
            and lut.dtype == torch.int32 and gate.dtype == torch.int64
            and lut.shape == gate.shape == (65536,1)
            and all(t.device == p.device and t.is_contiguous() and not t.is_neg()
                    for t in (p,g,h,d,u,lut,gate))):
        raise ValueError('unsupported split-K inputs')
    dp = torch.empty_like(p)
    acc = d.new_empty((5,32,8192),dtype=torch.float32)
    dd = torch.empty_like(d)
    _partials[(8192//c,5)](p,g,h,d,lut,gate,dp,acc,n,b,c,num_warps=w,num_stages=st,enable_fp_fusion=False)
    _combine[(512,)](acc,dd,enable_fp_fusion=False)
    return dp,dd,dp.T@u
