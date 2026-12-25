"""Fused BF16 projection, variable-rank adapter and optional gated skip.
Qualified per input length before the first training block.
"""

import torch
import triton
import triton.language as tl
from .rank32 import adapter_dot


@triton.jit
def _proj(
    X,
    W,
    H,
    U,
    Y,
    S,
    G,
    M,
    K: tl.constexpr,
    TRANS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GM: tl.constexpr,
    R: tl.constexpr,
    SCALE: tl.constexpr,
):
    pid = tl.program_id(0)
    t = pid // (3072 // BN * GM)
    mi = t * GM + pid % GM
    nj = pid // GM % (3072 // BN)
    if mi * BM >= M:
        return
    i = mi * BM + tl.arange(0, BM)
    j = nj * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for p in range(K // BK):
        k = p * BK + tl.arange(0, BK)
        a = tl.load(X + i[:, None] * K + k[None, :], i[:, None] < M, 0.0)
        if TRANS:
            b = tl.trans(tl.load(W + j[:, None] * K + k[None, :]))
        else:
            b = tl.load(W + k[:, None] * 3072 + j[None, :])
        acc = tl.dot(a, b, acc)
    low = adapter_dot(H, U, i, j, M, 3072, TRANS, R)
    if TRANS and SCALE != 1.0:
        low = (low * SCALE).to(tl.bfloat16).to(tl.float32)
    xy = i[:, None] * 3072 + j[None, :]
    base = acc.to(tl.bfloat16).to(tl.float32)
    if S is not None and G is None:
        # In backward the previous V or V+K result is live in Y.
        # Round the LoRA contribution first, before adding this base.
        prev = tl.load(S + xy, i[:, None] < M, 0.0).to(tl.float32)
        low = (prev + low).to(tl.bfloat16).to(tl.float32)
    val = (base + low).to(tl.bfloat16)
    if G is not None:
        skip = tl.load(S + xy, i[:, None] < M, 0.0)
        g = tl.load(G + j)
        dv = (val.to(tl.float32) * g[None, :].to(tl.float32)).to(tl.bfloat16)
        val = (skip.to(tl.float32) + dv.to(tl.float32)).to(tl.bfloat16)
    tl.store(Y + xy, val, i[:, None] < M)


def project(a, w, h, u, trans, skip, gate, cfg, *, scale=1.0):
    m, k = a.shape
    rank = h.size(1)
    chain = not trans and skip is not None and gate is None
    if not (
        w.shape == (k, 3072)
        and rank > 0 and h.shape == (m, rank)
        and (u.shape == (3072, rank) if trans else u.shape == (rank, 3072))
        and k in (3072, 8192, 16384)
        and (
            (skip is gate is None)
            or (chain and skip.shape == (m, 3072))
            or (
                skip is not None
                and gate is not None
                and not gate.requires_grad
                and skip.shape == (1, m, 3072)
                and gate.shape == (1, 3072)
            )
        )
        and all(
            x.dtype == torch.bfloat16
            and x.is_cuda
            and x.device == a.device
            and not x.is_neg()
            and x.is_contiguous()
            for x in (a, w.T if trans else w, h, u, skip, gate)
            if x is not None
        )
    ):
        raise ValueError("unsupported projection")
    bm, bn, bk, nw, ns, gm = cfg
    y = skip if chain else a.new_empty((m, 3072))
    _proj[(triton.cdiv(m, bm * gm) * gm * (3072 // bn),)](
        a,
        w,
        h,
        u,
        y,
        skip,
        gate,
        m,
        k,
        trans,
        bm,
        bn,
        bk,
        gm, rank, float(scale),
        num_warps=nw,
        num_stages=ns,
        enable_fp_fusion=False,
    )
    return y


def square_config(a, trans, *, chain=False, rank=32):
    if torch.cuda.get_device_capability(a.device) == (12, 0):
        return (128, 64, 64, 4, 3, 1)
    if chain:
        # Two simultaneous BF16 additions need room for the prior V/K sum.
        # The 128x256 tile spills heavily with multiple rank fragments.
        if rank > 32:
            return (64, 128, 64, 4, 3, 8)
        return (128, 256, 32, 8, 3, 1)
    if trans:
        if 32 < rank <= 64:
            return (64, 128, 64, 4, 3, 8)
        return (128, 128, 64, 4, 2, 32) if a.size(0) <= 4096 else (128, 128, 32, 4, 4, 32)
    return (128, 256, 32, 8, 3, 4)


def square(a, w, h, u, trans, skip=None, gate=None, *, scale=1.0):
    if a.size(1) != 3072 or not 0 < a.size(0) <= 2**31 // 3072:
        raise ValueError("invalid MOSS square projection")
    return project(a, w, h, u, trans, skip, gate, square_config(a, trans, rank=h.size(1)), scale=scale)
