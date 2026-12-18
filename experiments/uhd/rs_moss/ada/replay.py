"""Reuse the exact fp32 reciprocal RMS saved by the original fused norm.
The 42 blocks retain only the existing inverse, not a second normalized copy.
"""

import torch
import triton
import triton.language as tl

from rs_moss.ops import fused_norm as norm


@triton.jit
def _bf(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _mod(X, W, INV, S, B, Y, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    pos = row * 3072 + c
    x = tl.load(X + pos).to(tl.float32)
    w = tl.load(W + c).to(tl.float32)
    s = _bf(1.0 + tl.load(S + c).to(tl.float32))
    b = tl.load(B + c).to(tl.float32)
    r = tl.load(INV + row)
    tl.store(Y + pos, _bf(_bf(_bf(x * r) * w) * s) + b)


@triton.jit
def _rot(X, W, INV, R, Y, H: tl.constexpr, N=None):
    row = tl.program_id(0) * H + tl.arange(0, H)
    c = tl.arange(0, 64)
    pos = row[:, None] * 128 + c[None, :]
    ro = (row[:, None] // 24) * 128 + c[None, :]
    a = tl.load(X + pos).to(tl.float32)
    b = tl.load(X + pos + 64).to(tl.float32)
    r = tl.load(INV + row)
    l = _bf(_bf(a * r[:, None]) * tl.load(W + c)[None, :].to(tl.float32))
    h = _bf(_bf(b * r[:, None]) * tl.load(W + c + 64)[None, :].to(tl.float32))
    sn = tl.load(R + ro).to(tl.float32)
    cs = tl.load(R + ro + 64).to(tl.float32)
    if N is not None:
        pos = ((row % 24) * N + row // 24)[:, None] * 128 + c[None, :]
    tl.store(Y + pos, _bf(l * cs) + _bf((-h) * sn))
    tl.store(Y + pos + 64, _bf(h * cs) + _bf(l * sn))


class Capture(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, s, b, r):
        inv = x.new_empty((x.numel() // x.size(-1),), dtype=torch.float32)
        y = norm._launch(x, w, inv, None, 1e-6, s, b, r)
        ctx.save_for_backward(x, w, inv, s, r)
        ctx.mark_non_differentiable(inv)
        ctx.set_materialize_grads(False)
        return y, inv

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g, _):
        x, w, inv, s, r = ctx.saved_tensors
        return (
            norm._launch(x, w, inv, g.resolve_neg().contiguous(), 1e-6, s, None, r),
            None,
            None,
            None,
            None,
        )


def materialize(x, w, inv, s, b, r, *, heads=False):
    if heads:
        # Only K restored for attention backward. Write its final [B,H,T,D]
        # directly while the rotary results are still in registers.
        n = x.size(1)
        y = x.new_empty((1, 24, n, 128))
        _rot[(inv.numel() // 8,)](x, w, inv, r, y, 8, n, num_warps=4, enable_fp_fusion=False)
        return y
    y = torch.empty_like(x)
    if r is None:
        _mod[(x.size(1), 3)](x, w, inv, s, b, y, 1024, num_warps=4, enable_fp_fusion=False)
    else:
        _rot[(inv.numel() // 8,)](x, w, inv, r, y, 8, num_warps=4, enable_fp_fusion=False)
    return y


class Branch(torch.autograd.Function):
    """Route both edges of a residual block through the same gradient kernel."""

    @staticmethod
    def forward(ctx, x, w, s, b):
        inv = x.new_empty((x.size(1),), dtype=torch.float32)
        y = norm._launch(x, w, inv, None, 1e-6, s, b)
        ctx.save_for_backward(x, w, inv, s)
        ctx.mark_non_differentiable(inv)
        ctx.set_materialize_grads(False)
        return y, inv, x.view_as(x)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g, _, skip):
        if g is None:
            return skip, None, None, None
        x, w, inv, s = ctx.saved_tensors
        if skip is not None:
            skip = skip.resolve_neg().contiguous()
        dx = norm._launch(x, w, inv, g.resolve_neg().contiguous(), 1e-6, s, skip=skip)
        return dx, None, None, None


def reuse(graph, layer, x, s, b, r, *, branch=False, heads=False):
    w = layer.weight
    if not norm.eligible(layer, x):
        raise ValueError("unsupported normalization")

    def valid(t, shape):
        return (
            t is not None
            and t.shape == shape
            and not t.requires_grad
            and t.dtype == torch.bfloat16
            and t.device == x.device
            and t.is_contiguous()
            and not t.is_neg()
        )

    if r is None:
        if not (x.shape == (1, x.size(1), 3072) and valid(s, (1, 3072)) and valid(b, (1, 3072))):
            raise ValueError("unexpected modulation")
    elif not (x.shape == (1, x.size(1), 24, 128) and valid(r, (1, x.size(1), 128)) and s is b is None):
        raise ValueError("unexpected rope")
    if branch:
        if r is not None:
            raise ValueError("expected modulation")
        out, inv, skip = Branch.apply(x, w, s, b)
        graph.hits["residual_norm"] += 1
    else:
        out, inv = Capture.apply(x, w, s, b, r)

    def rebuild(a):
        graph.hits["replay_inv"] += 1
        if heads:
            graph.hits["head_k"] += 1
        return materialize(a, w, inv, s, b, r, heads=heads)

    graph.hits["rotary" if r is not None else "modulation"] += 1
    out = graph.derive(x, out, rebuild, heads=heads)
    return (out, skip) if branch else out
