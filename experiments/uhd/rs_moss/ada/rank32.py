"""MOSS single-pass experiment. BF16 rounding *before* each addition is intentional."""

import torch
import triton
import triton.language as tl

from .matmul import mm


@triton.jit
def adapter_dot(A, W, rows, cols, m, N: tl.constexpr, TRANS: tl.constexpr, R: tl.constexpr):
    # The physical stride is R. Pad only the last fragment in registers.
    # Keep the full FP32 accumulator until the low-rank product is complete.
    acc = tl.full((rows.shape[0], cols.shape[0]), 0.0, tl.float32)
    for p in range(tl.cdiv(R, 32)):
        k = p * 32 + tl.arange(0, 32)
        a = tl.load(A + rows[:, None] * R + k[None, :],
                    (rows[:, None] < m) & (k[None, :] < R), 0.)
        if TRANS:
            w = tl.trans(tl.load(W + cols[:, None] * R + k[None, :], k[None, :] < R, 0.))
        else:
            w = tl.load(W + k[:, None] * N + cols[None, :], k[:, None] < R, 0.)
        acc = tl.dot(a, w, acc)
    return acc.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _expand_add(
    A,
    W,
    BASE,
    OUT,
    SKIP,
    GATE,
    m,
    N: tl.constexpr,
    TRANS: tl.constexpr,
    R: tl.constexpr,
    SCALE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.program_id(1) * BN + tl.arange(0, BN)
    ix = i[:, None] * N + j[None, :]
    acc = tl.load(BASE + ix, i[:, None] < m, other=0.0)
    delta = adapter_dot(A, W, i, j, m, N, TRANS, R)
    if TRANS and SCALE != 1.0:
        delta = (delta * SCALE).to(tl.bfloat16).to(tl.float32)
    v = (acc.to(tl.float32) + delta).to(tl.bfloat16)
    if GATE is not None:
        skip = tl.load(SKIP + ix, i[:, None] < m, other=0.0)
        g = tl.load(GATE + j)
        h = (v.to(tl.float32) * g[None, :].to(tl.float32)).to(tl.bfloat16)
        v = (skip.to(tl.float32) + h.to(tl.float32)).to(tl.bfloat16)
    tl.store(OUT + ix, v, i[:, None] < m)


def expand(base, a, w, trans, skip=None, gate=None, tile=(64, 128, 4), *, fused=True, scale=1.0):
    m, n = base.shape
    r = a.size(1)
    bm, bn, nw = tile
    if not (
        n % bn == 0
        and r > 0 and a.shape == (m, r)
        and w.shape == ((n, r) if trans else (r, n))
        and all(
            z.is_contiguous()
            and z.dtype == torch.bfloat16
            and z.device == base.device
            and not z.is_neg()
            for z in (base, a, w, skip, gate)
            if z is not None
        )
    ):
        raise ValueError("unsupported adapter projection")
    if gate is not None and (gate.shape != (1, n) or skip.shape != (1, m, n) or gate.requires_grad):
        raise ValueError("expected frozen gate")
    if not fused:
        delta = a @ (w.T if trans else w)
        y = base + (delta * scale if trans and scale != 1 else delta)
        return y if gate is None else skip[0] + y * gate
    _expand_add[(triton.cdiv(m, bm), n // bn)](
        a, w, base, base, skip, gate, m, n, trans, r, float(scale), bm, bn, num_warps=nw, enable_fp_fusion=False
    )
    return base


class Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, wt, d, u, skip, gate, second, plan):
        ctx.scale = plan["scale"]
        ctx.shared = second is not None
        a = x.flatten(0, 1)
        eligible = gate is not None and wt.shape == (3072, 3072) and not ctx.shared
        ctx.fused = eligible and plan["reverse"]
        ctx.expand_dx = plan["expand_dx"]
        if eligible and plan["square"]:
            from .skin_epilogue import square

            h = a @ d.T
            y = square(a, wt, h, u, True, skip, gate, scale=ctx.scale)
        else:
            y = mm(a, wt)
            h = a @ d.T
            y = expand(y, h, u, True, skip, gate, fused=plan["expand"], scale=ctx.scale)
        ctx.save_for_backward(x, wt, d, u, h, gate)
        return y.unsqueeze(0)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, wt, d, u, h, gate = ctx.saved_tensors
        g = dy.flatten(0, 1).contiguous()
        if gate is not None:
            g = g * gate
        a = x.flatten(0, 1)
        z = g if ctx.scale == 1 else g * ctx.scale
        du = z.T @ h
        dh = z @ u
        dd = dh.T @ a
        if ctx.shared:
            # V -> K -> Q. Deposit the two contributions separately into autograd's
            # accumulator for K and Q (LoRA first, then the frozen base).
            return (dh @ d).unsqueeze(0), None, dd, du, None, None, (mm(g, wt.T)).unsqueeze(0), None
        if ctx.fused:
            from .skin_epilogue import square

            dx = square(g, wt.T, dh, d, False)
        else:
            dx = expand(mm(g, wt.T), dh, d, False, fused=ctx.expand_dx)
        return dx.unsqueeze(0), None, dd, du, dy if gate is not None else None, None, None, None


def install(layer, original, x, residual_pair=None, *, hits, plan, shared=False):
    owner = original.args[1].__self__
    if not (
        x.ndim == 3
        and x.shape[0] == 1
        and x.is_contiguous()
        and x.is_cuda
        and x.requires_grad
        and x.dtype == layer.weight.dtype == torch.bfloat16
        and not layer.weight.requires_grad
        and owner.scale == plan["scale"] and owner.multiplier == 1
        and owner.training
        and layer.training
        and layer.bias is owner.dropout is owner.module_dropout is owner.rank_dropout is None
        and owner.lora_down.bias is owner.lora_up.bias is None
        and owner.lora_down.out_features == owner.lora_up.in_features == plan["rank"]
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
    ):
        raise ValueError(("unsupported MOSS LoRA", x.shape, x.stride(), x.dtype, x.requires_grad))
    hits["rank32" if plan["rank"] == 32 else "variable_rank"] += 1
    skip, gate = (None, None) if residual_pair is None else residual_pair
    if gate is not None and layer.weight.shape == (3072, 3072) and not shared:
        hits["square_out"] += int(plan["square"])
        hits["square_out_dx"] += int(plan["reverse"])
    return Linear.apply(
        x,
        layer.weight.T,
        owner.lora_down.weight.bfloat16(),
        owner.lora_up.weight.bfloat16(),
        skip,
        gate,
        x if shared else None,
        plan,
    )
