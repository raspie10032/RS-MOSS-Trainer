"""Frozen BF16 base with a variable-rank adapter. Keep the original rounding points."""

import torch
from .packed import cast as adapter_cast, gradient, mm
import triton
import triton.language as tl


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
def _expand(
    A, W, BASE, OUT, Z, LUT, GRAD, PEAKS, m, scale, N: tl.constexpr, TRANS: tl.constexpr, R: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr
):
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.program_id(1) * BN + tl.arange(0, BN)
    ix = i[:, None] * N + j[None, :]
    base = tl.load(BASE + ix, i[:, None] < m, other=0.0)
    dx = adapter_dot(A, W, i, j, m, N, TRANS, R)
    if TRANS:
        dx = (dx * scale).to(tl.bfloat16).to(tl.float32)
    value = base.to(tl.float32) + dx
    if LUT is not None:
        rounded = value.to(tl.bfloat16)
        if GRAD is None:
            tl.store(Z + ix, rounded, i[:, None] < m)
            value = tl.load(LUT + rounded.to(tl.uint16, bitcast=True).to(tl.int32))
        else:
            z = tl.load(Z + ix, i[:, None] < m, 0.)
            value = rounded.to(tl.float32) * tl.load(GRAD + z.to(tl.uint16, bitcast=True).to(tl.int32))
    if PEAKS is not None:
        # Compute the range of the BF16 output, excluding the final partial tile.
        bits = tl.where(i[:, None] < m, value.to(tl.bfloat16).to(tl.float32).to(tl.int32, bitcast=True) & 0x7fffffff, 0)
        tl.store(PEAKS + tl.program_id(0) * (N // BN) + tl.program_id(1), tl.max(bits))
    tl.store(OUT + ix, value, i[:, None] < m)


def expand(base, a, w, trans, scale=1.0, *, fp32=False, z=None, lut=None, grad=None, peaks=None):
    m, n = base.shape
    r = a.size(1)
    if r < 1 or a.shape != (m, r) or w.shape != ((n, r) if trans else (r, n)):
        raise ValueError("incompatible adapter shape")
    out = torch.empty_like(base, dtype=torch.float32) if fp32 else base
    _expand[(triton.cdiv(m, 64), n // 128)](
        a, w, base, out, z, lut, grad, peaks, m, float(scale), n, trans, r, 64, 128, num_warps=4, enable_fp_fusion=False
    )
    return out


class Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, d, u, scale, cast, extra):
        a = (x.bfloat16() if cast is None else cast).view(-1, w.shape[1])
        ctx.panel = getattr(w, "_rs_panel", None)
        y = mm(a, ctx.panel) if ctx.panel else a @ w.T
        h = a @ d.T
        ctx.scale = scale
        ctx.fp32 = x.dtype == torch.float32
        ctx.shared = cast is not None
        ctx.save_for_backward(a, w, d, u, h)
        return expand(y, h, u, True, scale).view(*x.shape[:-1], -1)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        a, w, d, u, h = ctx.saved_tensors
        g = dy.reshape(-1, dy.size(-1)).contiguous()
        z, packed = gradient(g, ctx.scale, ctx.panel, ctx.needs_input_grad[0])
        du = z.T @ h
        dh = z @ u
        dd = dh.T @ a
        dx = extra = None
        if ctx.needs_input_grad[0]:
            shape = (*dy.shape[:-1], w.shape[1])
            base = mm(g, ctx.panel, True, shared=packed) if ctx.panel else g @ w
            if ctx.shared:
                # Give autograd both leaves so it adds V, K and Q in the original order.
                dx = (dh @ d).float().view(shape)
                extra = base.float().view(shape)
            else:
                dx = expand(base, dh, d, False, fp32=ctx.fp32).view(shape)
        return dx, None, dd, du, None, None, extra


def linear(l, x, cast):
    w = l.org_forward.__self__.weight
    return Linear.apply(
        x,
        w,
        adapter_cast(l.lora_down.weight),
        adapter_cast(l.lora_up.weight),
        l.scale,
        cast,
        x if cast is not None else None,
    )
