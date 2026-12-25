"""Audit-only control: stock sd-scripts math, with the same activation transport.

Split the pinned v0.12.2 MossImageBlock._forward at the residual boundary.
Use native LoRA, norms, SiTU, RoPE, SDPA, and their ordinary autograd paths.
"""
import os
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import partial
import torch
from torch.utils.checkpoint import checkpoint, CheckpointPolicy, create_selective_checkpoint_contexts
from library import moss_image_models as mm
from .pages import Pages
from .transfer import Weights


def norm(layer, x):
    # Retain the BF16 input only and recompute the native FP32 RMSNorm
    # with native autograd when its input derivative is requested.
    if os.getenv("MOSS_NORM_CONTROL") == "1":
        return checkpoint(layer, x, use_reentrant=False, preserve_rng_state=False)
    return layer(x)


def attention(b, x, rope, modulation, attn_params):
    shift, scale, gate = modulation.unbind(1)[:3]
    y = norm(b.norm1, x) * (1 + scale[:, None]) + shift[:, None]
    y = y.to(b.norm1.weight.dtype)
    q = norm(b.q_norm, b.proj.q(y).unflatten(-1, (b.heads, -1)))
    k = norm(b.k_norm, b.proj.k(y).unflatten(-1, (b.heads, -1)))
    v = b.proj.v(y).unflatten(-1, (b.heads, -1))
    del y
    return x + b.proj.o(mm.moss_attention(q, k, v, rope, attn_params)) * gate[:, None]


class SlicedSiTU(torch.autograd.Function):
    """Memory-only control. Replay the stock expression and PyTorch derivatives in slices."""
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        out = x.new_empty(*x.shape[:-1], x.shape[-1] // 2)
        for src, dst in zip(x.split(2048, 1), out.split(2048, 1)):
            dst.copy_(mm.situ_glu(*src.chunk(2, -1)))
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, = ctx.saved_tensors
        dx = torch.empty_like(x)
        for src, grad, dst in zip(x.split(2048, 1), dy.split(2048, 1), dx.split(2048, 1)):
            with torch.enable_grad():
                part = src.detach().requires_grad_(True)
                y = mm.situ_glu(*part.chunk(2, -1))
                gx, = torch.autograd.grad(y, part, grad)
            dst.copy_(gx)
        return dx


def ffn(b, x, modulation):
    shift, scale, gate_f = modulation.unbind(1)[3:]
    y = norm(b.norm2, x) * (1 + scale[:, None]) + shift[:, None]
    y = y.to(b.norm1.weight.dtype)
    if os.getenv("MOSS_INPLACE_CONTROL") == "1":
        # Scalar multiplies need no saved input. Reuse a private LoRA temporary
        # to execute both operations without two full-sized allocations.
        owner = b.proj.ffn_up_gate.forward.__self__
        if not (owner.dropout is owner.module_dropout is owner.rank_dropout is None
                and owner.scale == owner.multiplier == 1):
            raise ValueError("Control requires unit scale and no dropout")
        base = owner.org_forward(y)
        delta = owner.lora_up(owner.lora_down(y))
        pair = base + delta.mul_(owner.multiplier).mul_(owner.scale)
        del base, delta
    else:
        pair = b.proj.ffn_up_gate(y)
    del y
    if os.getenv("MOSS_SLICED_CONTROL") == "1":
        activated = SlicedSiTU.apply(pair)
    else:
        activated = mm.situ_glu(*pair.chunk(2, -1))
    del pair
    return x + b.proj.ffn_down(activated) * gate_f[:, None]


def block(store, i, b, x, rope, modulation, attn_params):
    def policy(ctx, op, *args, **kwargs):
        if not ctx.is_recompute and op is torch.ops.aten._scaled_dot_product_flash_attention.default:
            if store.keep_flash(i, ctx.op_output):
                store.hits["flash_save"] += 1
                return CheckpointPolicy.MUST_SAVE
            store.hits["flash_recompute"] += 1
        return CheckpointPolicy.PREFER_RECOMPUTE

    with store.hooks(i, x):
        if not store.divide:
            raise MemoryError("Control needs all 42 split checkpoints")
        mid = checkpoint(partial(attention, b), x, rope, modulation, attn_params,
                         context_fn=partial(create_selective_checkpoint_contexts, policy),
                         use_reentrant=False, early_stop=True, respect_saved_tensors_hooks=True)
        store.mid_ptr = mid.data_ptr()
        y = checkpoint(partial(ffn, b), mid, modulation, use_reentrant=False,
                       early_stop=True, respect_saved_tensors_hooks=True)
    store.finish(i, y)
    return y


@contextmanager
def stock_stream(model):
    if len(model.layers) != 42 or hasattr(model, "moss_boost") or not model.training:
        raise ValueError("Expected the stock MOSS trainer")
    hits = Counter()
    with ExitStack() as stack:
        store = Pages(model.device, hits, "host")
        stack.callback(store.close)
        if not store.split_replay or store.format != "tile128":
            raise ValueError("control requires split replay and tile128")
        weights = Weights(model, "a")
        stack.callback(setattr, weights.engine, "submit", weights.old)
        stack.callback(weights.engine.sync)
        weights.engine.submit = weights.submit
        def reset():
            weights.start(store, "a").update(returned=0, unpacked=0)
        reset()
        for i, b in enumerate(model.layers):
            if "forward" in vars(b) or not b.gradient_checkpointing:
                raise ValueError("Expected unpatched checkpointed MOSS blocks")
            stack.callback(delattr, b, "forward")
            b.forward = partial(block, store, i, b)
        det = torch.utils.deterministic
        stack.callback(setattr, det, "fill_uninitialized_memory", det.fill_uninitialized_memory)
        det.fill_uninitialized_memory = False
        def check():
            store.check_cycle()
            check.stats = store.row.copy()
            reset()
        check.counters = hits
        print("Stock equations with split replay, activation compression and matched attention retention", flush=True)
        yield check
