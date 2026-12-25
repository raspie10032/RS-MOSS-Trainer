"""Frozen, 2048-channel Welford statistics and AdaLN in one launch."""

import torch
import triton
import triton.language as tl

from .ln_grad import _parts


@triton.jit
def _merge(a, b, n, c, d, m):
    # Equal-sized partials. All group sizes are powers of two.
    diff = a - c
    return a * 0.5 + c * 0.5, b + d + ((diff * diff) * n) * 0.5, n + m


@triton.jit
def _forward(X, S, T, OUT, MU, INV, eps):
    row = tl.program_id(0)
    a = tl.full((128,), 0.0, tl.float32)
    b = tl.full((128,), 0.0, tl.float32)
    values = ()
    for i in tl.static_range(4):
        j = i * 512 + tl.arange(0, 512)
        x = tl.load(X + row * 2048 + j).to(tl.float32)
        values += (x,)
        v = _parts(x)
        for k in tl.static_range(4):
            delta = v[k] - a
            a = tl.fma(delta, 1.0 / (i * 4 + k + 1), a)
            b = tl.fma(delta, v[k] - a, b)
    mean, m2, _ = tl.reduce((a, b, tl.full((128,), 16.0, tl.float32)), 0, _merge)
    inv = tl.rsqrt(m2 * (1.0 / 2048.0) + eps)
    tl.store(MU + row, mean)
    tl.store(INV + row, inv)
    for i in tl.static_range(4):
        j = i * 512 + tl.arange(0, 512)
        s = (tl.load(S + j).to(tl.float32) + 1.0).to(tl.bfloat16).to(tl.float32)
        t = tl.load(T + j).to(tl.float32)
        tl.store(OUT + row * 2048 + j, ((values[i] - mean) * inv) * s + t)


def forward(x, scale, shift, eps, *, compact=False):
    out = torch.empty_like(x, dtype=torch.bfloat16 if compact else torch.float32)
    mu = out.new_empty((x.numel() // 2048,), dtype=torch.float32)
    inv = torch.empty_like(mu)
    _forward[(mu.numel(),)](x, scale, shift, out, mu, inv, eps, num_warps=4, enable_fp_fusion=False)
    return out, mu, inv
