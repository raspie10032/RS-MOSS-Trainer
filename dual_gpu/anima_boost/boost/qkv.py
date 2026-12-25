"""Share the input cast, then fold the six input gradients once in FP32."""

import torch
from .packed import cast as adapter_cast, gradient, mm
import triton
import triton.language as tl
from .projection import expand, adapter_dot


@triton.jit
def _combine(VH, VD, VW, KH, KD, KW, QH, QD, QW, OUT, m, R: tl.constexpr, B: tl.constexpr, C: tl.constexpr):
    # Autograd unwinds V, K, Q, adapter first. Round each narrow product
    # before the six-term FP32 sum, without writing 3 wide adapter buffers.
    rows = tl.program_id(0) * B + tl.arange(0, B)
    cols = tl.program_id(1) * C + tl.arange(0, C)
    i = rows[:, None] * 2048 + cols[None, :]
    valid = rows[:, None] < m
    a = adapter_dot(VH, VD, rows, cols, m, 2048, False, R)
    a = a + tl.load(VW + i, valid, 0.0).to(tl.float32)
    a = a + adapter_dot(KH, KD, rows, cols, m, 2048, False, R)
    a = a + tl.load(KW + i, valid, 0.0).to(tl.float32)
    a = a + adapter_dot(QH, QD, rows, cols, m, 2048, False, R)
    a = a + tl.load(QW + i, valid, 0.0).to(tl.float32)
    tl.store(OUT + i, a, valid)


class Joint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, *params):
        a = x.bfloat16().view(-1, x.size(-1))
        out, saved = [], []
        ctx.panels = [getattr(w, "_rs_panel", None) for w in params[::3]]
        shared = None
        if ctx.panels[0]:
            bank = ctx.panels[0][0]
            shared = bank.encode(a.contiguous(), bank.bad)
        # Only combine the three adapter products on the lossy route.
        ctx.grouped = shared is not None
        if ctx.grouped:
            hidden = (a @ torch.cat(params[1::3]).T).chunk(3, dim=1)
        for i in range(0, 9, 3):
            w, d, u = params[i : i + 3]
            y = mm(a, ctx.panels[i//3], shared=shared) if shared else a @ w.T
            h = hidden[i//3].contiguous() if ctx.grouped else a @ d.T
            out.append(expand(y, h, u, True, scale).view_as(x))
            saved.extend((w, d, u, h))
        ctx.scale = scale
        ctx.save_for_backward(a, *saved)
        return tuple(out)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, *grads):
        a, *params = ctx.saved_tensors
        weights, partials, narrow = [], [], []
        for i in (2, 1, 0):
            w, d, u, h = params[4 * i : 4 * i + 4]
            g = grads[i].reshape_as(a).contiguous()
            z, packed = gradient(g, ctx.scale, ctx.panels[i], ctx.needs_input_grad[0])
            du = z.T @ h
            dh = z @ u
            if ctx.grouped:
                narrow.append(dh.T)
                dd = None
            else:
                dd = dh.T @ a
            if ctx.needs_input_grad[0]:
                partials.extend((dh, d, mm(g, ctx.panels[i], True, shared=packed) if ctx.panels[i] else g @ w))
            weights[:0] = [None, dd, du]
        if ctx.grouped:
            weights[1::3] = (torch.cat(narrow[::-1]) @ a).chunk(3)
        dx = None
        if partials:
            dx = torch.empty(a.shape, dtype=torch.float32, device=a.device)
            _combine[(triton.cdiv(a.size(0), 64), 16)](
                *partials, dx, a.size(0), partials[0].size(1), 64, 128, num_warps=4, enable_fp_fusion=False
            )
            dx = dx.view_as(grads[0])
        return dx, None, *weights


def joint(x, layers):
    params = []
    for l in layers:
        params.extend(
            (l.org_forward.__self__.weight, adapter_cast(l.lora_down.weight), adapter_cast(l.lora_up.weight))
        )
    return Joint.apply(x, layers[0].scale, *params)


def probe(rng, scale, rank=32):
    """Qualify input accumulation order and both adapter gradients, including a partial tile."""
    from .policy import Unsupported
    from .projection import Linear

    def rand(*shape, grad=False, dtype=torch.bfloat16):
        return torch.randn(shape, device="cuda", dtype=dtype, generator=rng, requires_grad=grad)

    def check(width, shared):
        x = rand(257, 2048, dtype=torch.float32, grad=True)
        params, upstream, ref = [], [], []
        for _ in range(3 if shared else 1):
            w = rand(width, 2048)
            d = rand(rank, 2048, grad=True)
            u = rand(width, rank, grad=True)
            params.extend((w, d, u))
            upstream.append(rand(257, width))
            ref.append(x.bfloat16() @ w.T + ((x.bfloat16() @ d.T) @ u.T) * scale)
        inputs = [x, *(p for p in params if p.requires_grad)]
        actual = (
            Joint.apply(x, scale, *params) if shared else (Linear.apply(x, *params, scale, None, None),)
        )

        def outputs(ys):
            return (*ys, *torch.autograd.grad(ys, inputs, upstream))

        for idx, (a, b) in enumerate(zip(outputs(ref), outputs(actual), strict=True)):
            if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                raise Unsupported(f"rank-{rank} projection mismatch at width={width}, output={idx}")

    with torch.enable_grad(), torch.autocast("cuda", enabled=False):
        check(2048, True)
        check(8192, False)
