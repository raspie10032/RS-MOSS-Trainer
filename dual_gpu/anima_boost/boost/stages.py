"""Keep normal autograd tapes, rematerializing only inexpensive conversions and GELU."""

from functools import partial
import torch
from torch.utils.checkpoint import checkpoint
from .training import patch


class Share(torch.autograd.Function):
    # Keep 3 separate FP32 casts on the backward side. Sharing a *graph* would
    # round the sum of three incoming gradients to BF16 before converting.
    @staticmethod
    def forward(ctx, x, y):
        return y

    @staticmethod
    def backward(ctx, g):
        return g.float(), None


class LN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, eps):
        y, mu, inv = torch.ops.aten.native_layer_norm.default(x.float(), [x.size(-1)], None, None, eps)
        ctx.save_for_backward(x, mu, inv)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g):
        x, mu, inv = ctx.saved_tensors
        dx = torch.ops.aten.native_layer_norm_backward.default(
            g, x.float(), [x.size(-1)], mu, inv, None, None, [True, False, False]
        )[0]
        return dx.to(x.dtype), None


def layernorm(layer, old, hits, x):
    if (
        x.dtype == torch.bfloat16
        and torch.is_autocast_enabled("cuda")
        and x.is_contiguous()
        and layer.normalized_shape == (x.size(-1),)
        and layer.weight is None
        and layer.bias is None
    ):
        hits["ln"] += 1
        return LN.apply(x, layer.eps)
    return old(x)


def mlp(block, hits, x):
    # GELU is cheap. Do not retain its wide output just for LoRA down.
    z = block.layer1(x)

    def down(z):
        hits["gelu"] += 1
        return block.layer2(block.activation(z))

    return checkpoint(down, z, use_reentrant=False, preserve_rng_state=False)


def lean_mlp(block, hits, x):
    z = block.layer1(x)
    if z.dtype != torch.bfloat16 or not torch.is_grad_enabled():
        return block.layer2(block.activation(z))
    y = block.activation(z)
    # Recreate only the activation needed by LoRA's weight derivative.
    # In particular, never replay the large frozen down projection.
    ptr = y.data_ptr()

    def pack(t):
        if (
            t.data_ptr() == ptr
            and t.dtype == z.dtype
            and t.numel() == z.numel()
            and t.is_contiguous()
            and not t.is_neg()
        ):
            hits["remat_gelu"] += 1
            return (z.detach(), t.shape)
        return t.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        return block.layer2(y)


def unpack(saved):
    if isinstance(saved, tuple):
        z, shape = saved
        return torch.nn.functional.gelu(z).reshape(shape)
    return saved


def install(stack, model, hits, count, flags, ada_plan=None):
    # Backward consumes the suffix first, freeing these tapes before replay.
    from .modulation import direct

    for block in model.blocks[len(model.blocks) - count :]:
        patch(stack, block, "forward", direct(block, hits, ada_plan))
        patch(stack, block.self_attn, "_rs_direct_rope", True)
        if "remat" in flags:
            for a in (block.self_attn, block.cross_attn):
                patch(stack, a, "_rs_remat", True)
        for norm in (block.layer_norm_self_attn, block.layer_norm_cross_attn, block.layer_norm_mlp):
            patch(stack, norm, "forward", partial(layernorm, norm, norm.forward, hits))
        patch(stack, block.mlp, "forward", partial(lean_mlp if "lean" in flags else mlp, block.mlp, hits))
