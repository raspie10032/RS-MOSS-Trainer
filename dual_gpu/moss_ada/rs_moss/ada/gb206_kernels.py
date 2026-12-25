"""MOSS contiguous BF16 operands, MXFP8 block scales and paired SiTU."""
import torch
import triton
import triton.language as tl
from .gb206_accel import _Packed
from .rank32 import adapter_dot
from .producer8 import buffers, store_pack


@triton.jit
def _encode(X, V, S, BAD, GAINS, M, PAD, K: tl.constexpr, B: tl.constexpr):
    # One 128-column panel per row. Write the native 32x4x4 scale layout.
    row = tl.program_id(0) * B + tl.arange(0, B)
    panel = tl.program_id(1)
    idx = row[:, None] * K + panel * 128 + tl.arange(0, 128)[None, :]
    x = tl.load(X + idx, row[:, None] < M, 0.).to(tl.float32)
    if GAINS is not None:
        gain = tl.load(GAINS + row, row < M, 1.)
        x = x * tl.div_rn(tl.full((B,), 1., tl.float32), gain)[:, None]
    bits = tl.abs(x).to(tl.int32, bitcast=True)
    peak = tl.max(tl.reshape(bits, (B, 4, 32)), 2)
    if tl.max(tl.max(peak, 0), 0) >= 0x7f800000:
        tl.atomic_or(BAD, 1)
    # ceil(log2(max/448)), with 448 = 1.75 * 2**8.
    e = (peak >> 23) - 135 + ((peak & 0x7fffff) > 0x600000).to(tl.int32)
    e = tl.where(peak == 0, 0, tl.maximum(e, -126))
    inv = ((127 - e) << 23).to(tl.float32, bitcast=True)
    q = tl.reshape(tl.reshape(x, (B, 4, 32)) * inv[:, :, None], (B, 128))
    tl.store(V + idx, q.to(tl.float8e4nv), row[:, None] < PAD)
    base = (row // 128 * (K // 128) + panel) * 512 + row % 32 * 16 + row // 32 % 4 * 4
    tl.store(S + base[:, None] + tl.arange(0, 4)[None, :], e + 127)


def encode(x, bad, *, gains=None):
    m, k = x.shape
    if not x.is_contiguous() or k % 128 or not m or not k or bad.device != x.device or bad.dtype != torch.int32 or bad.numel() != 1:
        raise ValueError("GB206 requires contiguous panels and a shared device flag")
    if gains is not None and (gains.shape != (m,) or gains.device != x.device
                              or gains.dtype != torch.float32 or not gains.is_contiguous()):
        raise ValueError('invalid weight gains')
    pad = triton.cdiv(m, 16) * 16
    tiles = triton.cdiv(m, 128)
    v = torch.empty((pad, k), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((tiles, k//128, 32, 4, 4), device=x.device, dtype=torch.uint8)
    _encode[(tiles*8, k//128)](x, v, s, bad, gains, m, pad, k, 16, num_warps=4)
    return _Packed(v, s.view(torch.float8_e8m0fnu))


@triton.jit
def _finish(BASE, H, U, T, P, Y, GAINS, V, S, BAD, PEAKS, M, R: tl.constexpr, SCALE: tl.constexpr):
    i = tl.program_id(0)*32 + tl.arange(0, 32)
    j = tl.program_id(1)*64 + tl.arange(0, 64)
    off = i[:, None]*16384 + j[None, :]
    a = tl.load(BASE + off, i[:, None] < M, 0.)
    b = tl.load(BASE + off + 8192, i[:, None] < M, 0.)
    if GAINS is not None:
        a = (a.to(tl.float32) * tl.load(GAINS + j)[None, :]).to(tl.bfloat16)
        b = (b.to(tl.float32) * tl.load(GAINS + j + 8192)[None, :]).to(tl.bfloat16)
    v = adapter_dot(H, U, i, j, M, 16384, True, R)
    g = adapter_dot(H, U, i, j+8192, M, 16384, True, R)
    v = (a.to(tl.float32) + (v*SCALE).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    g = (b.to(tl.float32) + (g*SCALE).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    tl.store(P + off, v, i[:, None] < M)
    tl.store(P + off + 8192, g, i[:, None] < M)
    h = tl.load(T + v.to(tl.uint16, bitcast=True).to(tl.int32))
    s = tl.load(T + 65536 + g.to(tl.uint16, bitcast=True).to(tl.int32))
    val = (h.to(tl.float32)*s.to(tl.float32)).to(tl.bfloat16)
    tl.store(Y + i[:, None]*8192 + j[None, :], val, i[:, None] < M)
    if PEAKS is not None:
        bits = val.to(tl.float32).to(tl.int32, bitcast=True) & 0x7fffffff
        tl.store(PEAKS + tl.program_id(0)*128 + tl.program_id(1),
                 tl.max(tl.where(i[:, None] < M, bits, 0)))
    if V is not None:
        store_pack(val, V, S, BAD, i, tl.program_id(1)*64, M, 8192, 32, 64)


def finish(base, h, u, table, scale, *, reuse=False, gains=None, bad=None, peaks=None):
    n, rank = h.shape
    if (base.shape != (n, 16384) or u.shape != (16384, rank) or table.numel() != 131072
            or any(t.dtype != torch.bfloat16 or t.device != base.device or not t.is_contiguous()
                   for t in (base, h, u, table))):
        raise ValueError("Expected contiguous MOSS BF16 tensors")
    if peaks is not None and (peaks.shape != (triton.cdiv(n, 32)*128,)
            or peaks.dtype != torch.int32 or peaks.device != base.device or not peaks.is_contiguous()):
        raise ValueError("invalid SiTU peak buffer")
    # Every tile reads and overwrites only its own pair of columns.
    p = base if reuse else torch.empty_like(base)
    y = h.new_empty((n, 8192))
    if gains is not None and (gains.shape != (16384,) or gains.device != base.device
                              or gains.dtype != torch.float32 or not gains.is_contiguous()):
        raise ValueError("invalid FFN channel gains")
    packed = buffers(h, 8192, bad) if bad is not None else None
    _finish[(triton.cdiv(n,32),128)](
        base, h, u, table, p, y, gains, packed.values if packed else None,
        packed.scales.view(torch.uint8) if packed else None, bad, peaks, n, rank, scale,
        enable_fp_fusion=False)
    return (p, y, packed) if packed else (p, y)
