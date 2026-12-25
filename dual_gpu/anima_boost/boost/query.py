"""Query-major dQ. Match the number of interleaved partials in the device reference."""

import triton
import triton.language as tl


@triton.jit
def _q(
    Q,
    K,
    V,
    DY,
    L,
    Dot,
    Acc,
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
    H: tl.constexpr,
    B: tl.constexpr,
    SPLITS: tl.constexpr,
    SCALE: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    s = tl.program_id(2)
    m = t * B + tl.arange(0, B)
    d = tl.arange(0, 128)
    q = tl.load(Q + h * qh + m[:, None] * qt + d[None, :], m[:, None] < n, other=0.0)
    dy = tl.load(DY + h * gh + m[:, None] * gt + d[None, :], m[:, None] < n, other=0.0)
    l = tl.load(L + h * n + m, m < n, other=0.0) * 1.4426950408889634
    z = tl.load(Dot + h * nr + m, m < n, other=0.0)
    acc = tl.full((B, 128), 0.0, tl.float32)
    for j in range(s * 64, nk, 64 * SPLITS):
        r = j + tl.arange(0, 64)
        k = tl.load(K + h * kh + r[:, None] * kt + d[None, :], r[:, None] < nk, other=0.0)
        v = tl.load(V + h * vh + r[:, None] * vt + d[None, :], r[:, None] < nk, other=0.0)
        x = tl.dot(q, tl.trans(k)) * SCALE - l[:, None]
        p = tl.exp2(tl.where(r[None, :] < nk, x, -float("inf")))
        dp = tl.dot(dy, tl.trans(v))
        ds = (p * (dp - z[:, None])).to(tl.bfloat16)
        # Keep each 64-key contribution separate before accumulating.
        tmp = tl.dot(ds, k)
        acc = tl.inline_asm_elementwise(
            "add.rn.ftz.f32 $0, $1, $2;",
            constraints="=f,f,f",
            args=[acc, tmp],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
    offs = (s * H + h) * nr * 128 + m[:, None] * 128 + d[None, :]
    tl.store(Acc + offs, acc, m[:, None] < n)


@triton.jit
def _sum(Acc, Out, n, nr, H: tl.constexpr, B: tl.constexpr, SPLITS: tl.constexpr):
    m = tl.program_id(0) * B + tl.arange(0, B)
    h = tl.program_id(1)
    d = tl.arange(0, 128)
    ix = h * nr * 128 + m[:, None] * 128 + d[None, :]
    a = tl.full((B, 128), 0.0, tl.float32)
    for s in tl.static_range(SPLITS):
        x = tl.load(Acc + ix + s * H * nr * 128, m[:, None] < n, other=0.0)
        a = tl.inline_asm_elementwise(
            "add.rn.ftz.f32 $0, $1, $2;",
            constraints="=f,f,f",
            args=[a, x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
    tl.store(Out + m[:, None] * (128 * H) + h * 128 + d[None, :], a * 0.0883883461356163, m[:, None] < n)


def dq(q, k, v, dy, l, dot, acc, out, n, nr, B=64, warps=4, stages=2):
    splits = acc.size(0)
    h = q.size(1)
    strides = [s for t in (q, k, v, dy) for s in t.stride()[1:3]]
    _q[(triton.cdiv(n, B), h, splits)](
        q,
        k,
        v,
        dy,
        l,
        dot,
        acc,
        n,
        k.size(2),
        nr,
        *strides,
        h,
        B,
        splits,
        0.127517431974411,
        enable_fp_fusion=False,
        num_warps=warps,
        num_stages=stages,
    )
    _sum[(triton.cdiv(n, 16), h)](acc, out, n, nr, h, 16, splits, num_warps=2, enable_fp_fusion=False)
