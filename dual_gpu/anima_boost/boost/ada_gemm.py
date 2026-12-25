"""Ada BF16 base projection and variable-rank adapter. Keep the two BF16 roundings."""

import torch
import triton
import triton.language as tl
from .projection import adapter_dot


@triton.jit
def _project(
    X,
    W,
    H,
    U,
    Y,
    Z,
    LUT,
    GRAD,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    TRANS: tl.constexpr,
    SCALE: tl.constexpr,
    R: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GM: tl.constexpr,
):
    pid = tl.program_id(0)
    group = pid // (N // BN * GM)
    start = group * GM
    count = tl.minimum(tl.cdiv(M, BM) - start, GM)
    sub = pid % (N // BN * GM)
    mi = start + sub % count
    nj = sub // count
    i = mi * BM + tl.arange(0, BM)
    j = nj * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for p in range(K // BK):
        k = p * BK + tl.arange(0, BK)
        a = tl.load(X + i[:, None] * K + k[None, :], i[:, None] < M, 0.0)
        if TRANS:
            b = tl.trans(tl.load(W + j[:, None] * K + k[None, :]))
        else:
            b = tl.load(W + k[:, None] * N + j[None, :])
        acc = tl.dot(a, b, acc)
    low = adapter_dot(H, U, i, j, M, N, TRANS, R)
    if SCALE != 1.0:
        low = (low * SCALE).to(tl.bfloat16).to(tl.float32)
    val = acc.to(tl.bfloat16).to(tl.float32) + low
    ix = i[:, None] * N + j[None, :]
    if LUT is not None:
        if TRANS:
            z = val.to(tl.bfloat16)
            tl.store(Z + ix, z, i[:, None] < M)
            idx = z.to(tl.uint16, bitcast=True).to(tl.int32)
            val = tl.load(LUT + idx)
        else:
            z = tl.load(Z + ix, i[:, None] < M, 0.0)
            idx = z.to(tl.uint16, bitcast=True).to(tl.int32)
            val = val.to(tl.bfloat16).to(tl.float32) * tl.load(GRAD + idx)
    tl.store(Y + ix, val, i[:, None] < M)


def project(x, w, h, u, trans, scale, cfg, *, fp32=False, z=None, lut=None, grad=None):
    m, k = x.shape
    n = w.shape[0 if trans else 1]
    bm, bn, bk, nw, ns, gm = cfg
    r = h.size(1)
    if r < 1 or h.shape != (m, r) or u.shape != ((n, r) if trans else (r, n)):
        raise ValueError("incompatible MLP adapter shape")
    y = x.new_empty((m, n), dtype=torch.float32 if fp32 else torch.bfloat16)
    _project[(triton.cdiv(m, bm) * (n // bn),)](
        x,
        w,
        h,
        u,
        y,
        z,
        lut,
        grad,
        m,
        k,
        n,
        trans,
        scale,
        h.size(1),
        bm,
        bn,
        bk,
        gm,
        num_warps=nw,
        num_stages=ns,
        enable_fp_fusion=False,
    )
    return y


@triton.jit
def _down_grad(DH, Z, LUT, OUT, M, R: tl.constexpr, B: tl.constexpr, C: tl.constexpr):
    col = tl.program_id(0) * C + tl.arange(0, C)
    k = tl.program_id(1) * 32 + tl.arange(0, 32)
    dd = tl.full((32, C), 0.0, tl.float32)
    # Match the tail-first K traversal of the qualified 32 x 8192 GEMM.
    for p in range(tl.cdiv(M, B)):
        start = tl.where(M % B == 0, p * B, tl.where(p == 0, M // B * B, (p - 1) * B))
        row = start + tl.arange(0, B)
        a = tl.load(DH + row[:, None] * R + k[None, :], (row[:, None] < M) & (k[None, :] < R), 0.0)
        z = tl.load(Z + row[:, None] * 8192 + col[None, :], row[:, None] < M, 0.0)
        y = tl.load(LUT + z.to(tl.uint16, bitcast=True).to(tl.int32))
        dd = tl.dot(tl.trans(a), y, dd)
    tl.store(OUT + k[:, None] * 8192 + col[None, :], dd, k[:, None] < R)


def down_grad(dh, z, lut):
    rank = dh.size(1)
    out = dh.new_empty((rank, 8192))
    _down_grad[(256, triton.cdiv(rank, 32))](dh, z, lut, out, dh.size(0), rank, 64, 32, num_warps=2, num_stages=3, enable_fp_fusion=False)
    return out
