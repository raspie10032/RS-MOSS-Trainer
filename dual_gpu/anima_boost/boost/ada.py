"""Ada MLP: keep the native rounding points without storing the wide base products."""

import torch
from .packed import cast as adapter_cast, gradient, mm

from . import ln_forward, ln_grad
from .ada_gemm import down_grad, project
from .policy import Unsupported
from .projection import expand

UP = (128, 128, 64, 4, 2, 32)
BACK = (128, 256, 32, 8, 3, 4)


def tile(h, default):
    if h.size(1) == 128 and default == BACK:
        return (128, 128, 32, 4, 3, 8)
    # Two adapter tiles can be fully unrolled, exhausting registers on
    # SM 8.9. Keep the smaller tile for this case in probe and training.
    return (64, 128, 64, 4, 3, 8) if 32 < h.size(1) <= 64 else default


def tables(device):
    # Index by the 16 bits of z, including the sign of zero. Obtain the
    # opmath derivative before rounding the product with the BF16 gradient.
    z = torch.arange(65536, dtype=torch.int32, device=device).short().view(torch.bfloat16)
    f = torch.nn.functional.gelu(z)
    g = torch.ops.aten.gelu_backward.default(torch.ones_like(z, dtype=torch.float32), z.float())
    return f, g


def up(a, w, h, u, scale, lut):
    z = a.new_empty((a.size(0), 8192))
    y = project(a, w, h, u, True, scale, tile(h, UP), z=z, lut=lut)
    return z, y


def back(g, w, dh, d, z, lut, grad):
    return project(g, w, dh, d, False, 1.0, tile(dh, BACK), z=z, lut=lut, grad=grad)


class FeedForward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, s, t, eps, w1, d1, u1, w2, d2, u2, scale, lut, grad, reduce):
        # The only consumers of the modulation are autocast BF16 products.
        # Keep the FP32 gradient path to layer norm even though the temporary
        # FP32 input to those products has been eliminated.
        a, mu, inv = ln_forward.forward(x, s, t, eps, compact=True)
        a = a.view(-1, 2048)
        h1 = a @ d1.T
        ctx.panels = getattr(w1, "_rs_panel", None), getattr(w2, "_rs_panel", None)
        p1, p2 = ctx.panels
        peaks = None
        if p1:
            z = a.new_empty((a.size(0), 8192))
            peaks = a.new_empty((((a.size(0)+63)//64)*64,), dtype=torch.int32) if p1[0].ada else None
            y = expand(mm(a, p1), h1, u1, True, scale, z=z, lut=lut, peaks=peaks)
        else:
            z, y = up(a, w1, h1, u1, scale, lut)
        h2 = y @ d2.T
        out = expand(mm(y, p2, peaks=peaks) if p2 else y @ w2.T, h2, u2, True, scale)
        ctx.save_for_backward(x, s, mu, inv, a, z, h1, h2, w1, d1, u1, w2, d2, u2, lut, grad)
        ctx.scale = scale
        ctx.reduce = reduce
        return out.view_as(x)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, s, mu, inv, a, z, h1, h2, w1, d1, u1, w2, d2, u2, lut, grad = ctx.saved_tensors
        g = dy.reshape(-1, 2048).contiguous()
        p1, p2 = ctx.panels
        g2, packed2 = gradient(g, ctx.scale, p2, True)
        du2 = g2.T @ h2
        dh2 = g2 @ u2
        if ctx.reduce and dh2.is_contiguous():
            dd2 = down_grad(dh2, z, lut)
        else:
            dd2 = dh2.T @ torch.nn.functional.gelu(z)
        peaks = None
        if p2:
            peaks = g.new_empty((((g.size(0)+63)//64)*64,), dtype=torch.int32)
            dz = expand(mm(g, p2, True, shared=packed2), dh2, d2, False, z=z, lut=lut, grad=grad, peaks=peaks)
        else:
            dz = back(g, w2, dh2, d2, z, lut, grad)
        g1, packed1 = gradient(dz, ctx.scale, p1, ctx.needs_input_grad[0], peaks)
        du1 = g1.T @ h1
        dh1 = g1 @ u1
        dd1 = dh1.T @ a
        dx = None
        if ctx.needs_input_grad[0]:
            da = expand(mm(dz, p1, True, shared=packed1, peaks=peaks) if p1 else dz @ w1, dh1, d1, False, fp32=True)
            dx = ln_grad.run(x, da, s, mu, inv)
        return dx, None, None, None, None, dd1, du1, None, dd2, du2, None, None, None, None


@torch.no_grad()
def probe(n, device, scale, lut, grad, rank=32):
    rng = torch.Generator(device=device).manual_seed(14757 + n)

    def rand(*shape):
        return torch.randn(shape, device=device, generator=rng, dtype=torch.bfloat16)

    def check(name, a, b):
        if not torch.equal(a.view(torch.int16), b.view(torch.int16)):
            raise Unsupported(f"Ada {name} mismatch at {n}")

    x, s, t = rand(n, 2048), rand(2048), rand(2048)
    check(
        "modulation",
        ln_forward.forward(x, s, t, 1e-6, compact=True)[0],
        ln_forward.forward(x, s, t, 1e-6)[0].bfloat16(),
    )
    w, h, u = rand(8192, 2048) / 32, rand(n, rank), rand(8192, rank) / 4
    z, y = up(x, w, h, u, scale, lut)
    check("forward", z, (x @ w.T) + ((h @ u.T) * scale))
    check("GELU", y, torch.nn.functional.gelu(z))

    # Different cuBLAS work partitioning may change the K reduction order.
    # Disable just this optimization if its bits differ for this bucket.
    def same_reduction(h, z, y):
        return torch.equal(down_grad(h, z, lut).view(torch.int16), (h.T @ y).view(torch.int16))

    reduce = same_reduction(h, z, y) and same_reduction(rand(n, rank), z, y)
    del y, w, u
    w, d = rand(2048, 8192), rand(rank, 8192)
    dx = back(x, w, h, d, z, lut, grad)
    ref = torch.ops.aten.gelu_backward.default((x @ w) + (h @ d), z)
    check("backward", dx, ref)
    return reduce


def mlp(module, x, s, t, eps, plan):
    """Return None when a block no longer matches the qualified LoRA layout."""
    from .ops import can_project, simple_lora

    layers = (module.layer1, module.layer2)
    if any(getattr(p.forward, "func", None) is not simple_lora for p in layers):
        return None
    first, second = (p.forward.args[0] for p in layers)
    n, rank, scale, lut, grad, reduce = plan
    if (
        x.numel() != n * 2048
        or x.device != lut.device
        or x.is_neg()
        or any(
            v.dtype != torch.bfloat16
            or v.is_neg()
            or v.device != x.device
            or not v.is_contiguous()
            or v.numel() != 2048
            or v.requires_grad
            for v in (s, t)
        )
        or first.lora_dim != rank or second.lora_dim != rank
        or first.scale != scale
        or second.scale != scale
        or not can_project(first, x)
        or not can_project(second, x, input_width=8192)
        or any(p.weight.dtype != torch.bfloat16 and not hasattr(p.weight, "_rs_panel") for p in layers)
        or any(p is not adapter.org_forward.__self__ for p, adapter in zip(layers, (first, second)))
        or module.layer1.weight.shape != (8192, 2048)
        or module.layer2.weight.shape != (2048, 8192)
        or any(
            p._forward_hooks or p._forward_pre_hooks or p._backward_hooks for p in (module, module.activation)
        )
    ):
        return None
    params = []
    for p, adapter in zip(layers, (first, second)):
        params.extend((p.weight, adapter_cast(adapter.lora_down.weight), adapter_cast(adapter.lora_up.weight)))
    return FeedForward.apply(x, s, t, eps, *params, scale, lut, grad, reduce)
