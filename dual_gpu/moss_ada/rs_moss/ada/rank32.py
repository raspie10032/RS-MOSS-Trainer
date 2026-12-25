"""MOSS single-pass experiment. BF16 rounding *before* each addition is intentional."""

import torch
from .direct_mm import wide_mm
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
    GAINS,
    PREVIOUS,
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
    if GAINS is not None:
        acc = acc.to(tl.float32) * tl.load(GAINS + j)[None, :]
    if PREVIOUS is not None:
        prev = tl.load(PREVIOUS + ix, i[:, None] < m, 0.)
        delta = (prev.to(tl.float32) + delta).to(tl.bfloat16).to(tl.float32)
    v = (acc.to(tl.float32) + delta).to(tl.bfloat16)
    if GATE is not None:
        skip = tl.load(SKIP + ix, i[:, None] < m, other=0.0)
        g = tl.load(GATE + j)
        h = (v.to(tl.float32) * g[None, :].to(tl.float32)).to(tl.bfloat16)
        v = (skip.to(tl.float32) + h.to(tl.float32)).to(tl.bfloat16)
    tl.store(OUT + ix, v, i[:, None] < m)


def expand(base, a, w, trans, skip=None, gate=None, tile=(64, 128, 4), *, fused=True, scale=1.0, gains=None, previous=None):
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
    if gains is not None and (gains.shape != (n,) or gains.device != base.device
                              or gains.dtype != torch.float32 or not gains.is_contiguous()):
        raise ValueError('invalid projection gains')
    if previous is not None and (previous.shape != base.shape or previous.device != base.device
                                 or previous.dtype != base.dtype or not previous.is_contiguous()):
        raise ValueError('invalid previous gradient')
    if not fused:
        if gains is not None:
            base = base.float() * gains
        delta = a @ (w.T if trans else w)
        if previous is not None:
            delta = previous + delta
        y = (base + (delta * scale if trans and scale != 1 else delta)).bfloat16()
        return y if gate is None else skip[0] + y * gate
    _expand_add[(triton.cdiv(m, bm), n // bn)](
        a, w, base, gains, previous, base, skip, gate, m, n, trans, r, float(scale), bm, bn, num_warps=nw, enable_fp_fusion=False
    )
    return base


class Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, wt, d, u, skip, gate, second, plan):
        ctx.scale = plan["scale"]
        ctx.wide = plan.get('wide')
        ctx.bank = plan.get('bank')
        ctx.layer = plan.get('layer')
        ctx.shared = second is not None
        a = x.flatten(0, 1)
        eligible = gate is not None and wt.shape == (3072, 3072) and not ctx.shared
        ctx.fused = eligible and plan["reverse"]
        ctx.expand_dx = plan["expand_dx"]
        route = plan.get('route')
        routed = route.direct(a, wt, route.stats, 'out') if route and eligible else None
        if routed is not None:
            h = a @ d.T
            y = expand(routed, h, u, True, skip, gate, fused=plan["expand"], scale=ctx.scale)
        elif eligible and plan["square"]:
            from .skin_epilogue import square

            h = a @ d.T
            y = square(a, wt, h, u, True, skip, gate, scale=ctx.scale)
        else:
            if ctx.wide:
                y = wide_mm(ctx.wide, a, wt, 'out' if eligible else 'linear')
            else:
                y = ctx.bank.mm(ctx.layer, a) if ctx.bank else mm(a, wt)
            h = a @ d.T
            y = expand(y, h, u, True, skip, gate, fused=plan["expand"], scale=ctx.scale,
                       gains=ctx.bank.gain(ctx.layer) if ctx.bank else None)
        ctx.save_for_backward(x, wt, d, u, h, gate)
        return y.unsqueeze(0)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, wt, d, u, h, gate = ctx.saved_tensors
        g = dy.flatten(0, 1).contiguous()
        a = x.flatten(0, 1)
        packed = None
        if ctx.bank and (ctx.bank.fuse_pack or ctx.bank.ada_fp8):
            z, packed = ctx.bank.gradient(g, ctx.scale, gate)
        else:
            if gate is not None:
                g = g * gate
            z = g if ctx.scale == 1 else g * ctx.scale
        du = z.T @ h
        dh = z @ u
        dd = dh.T @ a
        if ctx.shared:
            # V -> K -> Q. Deposit the two contributions separately into autograd's
            # accumulator for K and Q (LoRA first, then the frozen base).
            base = wide_mm(ctx.wide, g, wt.T, 'linear_dx') if ctx.wide else mm(g, wt.T)
            return (dh @ d).unsqueeze(0), None, dd, du, None, None, base.unsqueeze(0), None
        if ctx.fused:
            from .skin_epilogue import square

            dx = square(g, wt.T, dh, d, False)
        else:
            if ctx.wide:
                base = wide_mm(ctx.wide, g, wt.T, 'out_dx' if gate is not None else 'linear_dx')
            else:
                base = ctx.bank.mm(ctx.layer, g, True, packed=packed) if ctx.bank else mm(g, wt.T)
            dx = expand(base, dh, d, False, fused=ctx.expand_dx)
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
    if plan.get('bank'):
        plan = dict(plan, layer=layer)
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

@triton.jit
def _qkv_dx(V, HV, DV, K, HK, DK, Q, HQ, DQ, m, BM: tl.constexpr, BN: tl.constexpr):
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.program_id(1) * BN + tl.arange(0, BN)
    ix = i[:, None] * 3072 + j[None, :]
    mask = i[:, None] < m
    v = tl.load(V + ix, mask, 0.).to(tl.float32)
    k = tl.load(K + ix, mask, 0.).to(tl.float32)
    q = tl.load(Q + ix, mask, 0.).to(tl.float32)
    dv = adapter_dot(HV, DV, i, j, m, 3072, False, 32)
    dk = adapter_dot(HK, DK, i, j, m, 3072, False, 32)
    dq = adapter_dot(HQ, DQ, i, j, m, 3072, False, 32)
    # Mirror three expand calls, rounding after every individual addition.
    acc = (v + dv).to(tl.bfloat16).to(tl.float32)
    acc = (acc + dk).to(tl.bfloat16).to(tl.float32)
    acc = (k + acc).to(tl.bfloat16).to(tl.float32)
    acc = (acc + dq).to(tl.bfloat16).to(tl.float32)
    tl.store(Q + ix, (q + acc).to(tl.bfloat16), mask)


def qkv_dx(parts, tile=(32, 128, 4)):
    """Consume three distinct base scratch buffers in V,K,Q order."""
    if len(parts) != 3 or any(len(part) != 3 for part in parts):
        raise ValueError("expected three QKV gradient triples")
    out = parts[2][0]
    m = out.size(0)
    if any(t.shape != shape or not t.is_contiguous() or t.dtype != torch.bfloat16
           or t.device != out.device or t.is_neg()
           for part in parts for t, shape in zip(part, ((m, 3072), (m, 32), (32, 3072)))):
        raise ValueError("unsupported QKV gradient layout")
    bm, bn, nw = tile
    if not out.is_cuda or not 0 < m < 2**31 // 3072 or bn <= 0 or 3072 % bn:
        raise ValueError("unsupported QKV gradient dimensions")
    _qkv_dx[(triton.cdiv(m, bm), 3072 // bn)](
        *parts[0], *parts[1], *parts[2], m, bm, bn, num_warps=nw, enable_fp_fusion=False)
    return out
