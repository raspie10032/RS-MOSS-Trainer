"""Frozen AdaLN backward, matching ATen CUDA's 128 threads and 4-wide vectors."""

import torch
import triton
import triton.language as tl


@triton.jit
def _parts(v):
    even, odd = tl.split(tl.reshape(v, (128, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    return a, b, c, d


@triton.jit
def _vjp(X, G, S, MU, INV, DX):
    row = tl.program_id(0)
    mean = tl.load(MU + row)
    inv = tl.load(INV + row)
    # Keep the four groups of four in registers through both reductions.
    a = tl.full((128,), 0.0, tl.float32)
    b = tl.full((128,), 0.0, tl.float32)
    centered = ()
    grads = ()
    for i in tl.static_range(4):
        j = i * 512 + tl.arange(0, 512)
        x = tl.load(X + row * 2048 + j).to(tl.float32) - mean
        g = tl.load(G + row * 2048 + j)
        scale = (tl.load(S + j).to(tl.float32) + 1.0).to(tl.bfloat16).to(tl.float32)
        dy = g * scale
        centered += (x,)
        grads += (dy,)
        yy = _parts(dy)
        xy = _parts(x * dy)
        for k in tl.static_range(4):
            a += yy[k]
            # The reference contracts this multiply-add only, and rounds
            # each operation of the final correction separately.
            b = tl.fma(xy[k], inv, b)
    acc1 = tl.sum(a, 0)
    acc2 = tl.sum(b, 0)
    for i in tl.static_range(4):
        j = i * 512 + tl.arange(0, 512)
        z = centered[i] * inv
        v = grads[i] * 2048.0 - z * acc2
        tl.store(DX + row * 2048 + j, (v - acc1) * (inv * (1.0 / 2048.0)))


def run(x, g, s, mu, inv, *, fp32=False):
    out = torch.empty_like(x, dtype=torch.float32 if fp32 else torch.bfloat16)
    _vjp[(x.numel() // 2048,)](x, g, s, mu, inv, out, num_warps=4, enable_fp_fusion=False)
    return out
