"""Visit dS tiles in FA2 partition order without restarting the load pipeline."""

import triton
import triton.language as tl


@triton.jit
def _add(a, b):
    return tl.inline_asm_elementwise(
        "add.rn.ftz.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _dq(
    DS,
    K,
    Y,
    n,
    h,
    nr: tl.constexpr,
    kh,
    kt: tl.constexpr,
    T: tl.constexpr,
    S: tl.constexpr,
    W: tl.constexpr,
    UNIFIED: tl.constexpr,
):
    lane = tl.program_id(1)
    DS = DS + lane * nr * nr
    h = h + lane
    row = tl.program_id(0) * 64 + tl.arange(0, 64)
    d = tl.arange(0, 128)
    total = tl.full((64, 128), 0.0, tl.float32)
    acc = tl.full((64, 128), 0.0, tl.float32)
    if UNIFIED:
        # T blocks are distributed round robin. The first T%S partitions get an extra block.
        large: tl.constexpr = T // S + 1
        short: tl.constexpr = T // S
        limit: tl.constexpr = (T % S) * large
        for i in tl.range(0, T, num_stages=W):
            group = tl.where(i < limit, i // large, (i - limit) // short + T % S)
            pos = tl.where(i < limit, i % large, (i - limit) % short)
            cols = (pos * S + group) * 64 + tl.arange(0, 64)
            k = tl.load(K + h * kh + cols[:, None] * kt + d[None, :], cols[:, None] < n, 0.0)
            ds = tl.load(DS + row[:, None] * nr + cols[None, :])
            tmp = tl.dot(ds, k)
            total = tl.where(pos == 0, _add(total, acc), total)
            acc = _add(tl.where(pos == 0, 0.0, acc), tmp)
        total = _add(total, acc)
    else:
        for s in tl.static_range(S):
            acc = tl.full((64, 128), 0.0, tl.float32)
            for i in tl.range(s, T, S, num_stages=W):
                cols = i * 64 + tl.arange(0, 64)
                if s == (T - 1) % S:
                    k = tl.load(K + h * kh + cols[:, None] * kt + d[None, :], cols[:, None] < n, 0.0)
                else:
                    k = tl.load(K + h * kh + cols[:, None] * kt + d[None, :])
                ds = tl.load(DS + row[:, None] * nr + cols[None, :])
                tmp = tl.dot(ds, k)
                acc = _add(acc, tmp)
            total = _add(total, acc)
    tl.store(Y + row[:, None] * 2048 + h * 128 + d[None, :], total * 0.0883883461356163, row[:, None] < n)


def run(ds, k, y, n, nr, h, splits, cfg):
    u, w, s = cfg
    t = triton.cdiv(n, 64)
    heads = ds.size(0)
    if not (
        0 <= h < h + heads <= 16
        and ds.shape == (heads, nr, nr)
        and ds.numel() < 2**31
        and t >= splits > 0
    ):
        raise ValueError("invalid head group, scratch size or partition count")
    _dq[(t, heads)](
        ds,
        k,
        y,
        n,
        h,
        nr,
        *k.stride()[1:3],
        t,
        splits,
        s,
        u,
        num_warps=w,
        num_stages=s,
        enable_fp_fusion=False,
    )
