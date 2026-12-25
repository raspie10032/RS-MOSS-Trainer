"""Accumulate the short key sequence's interleaved dQ partials in registers."""

import ctypes as ct
import torch
import triton
import triton.language as tl

from .det import Waves, check, scale
from .stream_q import _add


@triton.jit
def _query(
    Q,
    K,
    V,
    DY,
    L,
    Dot,
    Out,
    n,
    nk,
    nr,
    qh,
    qt,
    kh,
    kt,
    vh,
    vt,
    gh,
    gt,
    T: tl.constexpr,
    B: tl.constexpr,
    S: tl.constexpr,
):
    h = tl.program_id(1)
    m = tl.program_id(0) * B + tl.arange(0, B)
    d = tl.arange(0, 128)
    q = tl.load(Q + h * qh + m[:, None] * qt + d[None, :], m[:, None] < n, 0.0)
    dy = tl.load(DY + h * gh + m[:, None] * gt + d[None, :], m[:, None] < n, 0.0)
    l = tl.load(L + h * n + m, m < n, 0.0) * 1.4426950408889634
    z = tl.load(Dot + h * nr + m, m < n, 0.0)
    total = tl.full((B, 128), 0.0, tl.float32)
    for s in tl.static_range(S):
        acc = tl.full((B, 128), 0.0, tl.float32)
        for j in tl.static_range(s, T, S):
            r = j * 64 + tl.arange(0, 64)
            k = tl.load(K + h * kh + r[:, None] * kt + d[None, :], r[:, None] < nk, 0.0)
            v = tl.load(V + h * vh + r[:, None] * vt + d[None, :], r[:, None] < nk, 0.0)
            x = tl.dot(q, tl.trans(k)) * 0.127517431974411 - l[:, None]
            p = tl.exp2(tl.where(r[None, :] < nk, x, -float("inf")))
            dp = tl.dot(dy, tl.trans(v))
            ds = (p * (dp - z[:, None])).to(tl.bfloat16)
            acc = _add(acc, tl.dot(ds, k))
        total = _add(total, acc)
    tl.store(Out + m[:, None] * 2048 + h * 128 + d[None, :], total * 0.0883883461356163, m[:, None] < n)


class Short(Waves):
    def __init__(self, kernel):
        self.__dict__.update(vars(kernel))
        self.cfg = (32, 4)

    def __call__(self, q, k, v, dy, o, lse):
        n, nk = q.size(2), k.size(2)
        if self.heads != 16 or nk > 1024 or not self.compatible(q, k, v, dy, o, lse):
            raise ValueError("unexpected short attention shape")
        nr = (n + 127) // 128 * 128
        out = tuple(
            torch.empty((1, length, self.heads, 128), device=q.device, dtype=q.dtype).transpose(1, 2)
            for length in (n, nk, nk)
        )
        dot = torch.empty((self.heads, nr), device=q.device, dtype=torch.float32)
        # Mode 3 computes dK/dV and dot only, never reads or writes dQ scratch.
        values = (q, k, v, dy, o, lse, *out, None, dot)
        ptrs = (ct.c_void_p * len(values))(*(t.data_ptr() if t is not None else None for t in values))
        strides = (ct.c_longlong * 18)(*(s for t in values[:9] for s in t.stride()[1:3]))
        check(
            self.mod.bwd(
                ptrs, strides, n, nk, self.heads, scale, 3, torch.cuda.current_stream().cuda_stream
            )
        )
        b, w = self.cfg
        _query[(triton.cdiv(n, b), self.heads)](
            q,
            k,
            v,
            dy,
            lse,
            dot,
            out[0],
            n,
            nk,
            nr,
            *strides[:8],
            triton.cdiv(nk, 64),
            b,
            self.splits,
            enable_fp_fusion=False,
            num_warps=w,
            num_stages=1,
        )
        return out
