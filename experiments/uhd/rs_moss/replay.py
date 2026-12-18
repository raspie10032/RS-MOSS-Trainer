"""Experimental MOSS block schedule for a single backward per forward.
Use the unmodified v4 kernels and projections. All overrides are instance-local.
"""
from contextlib import contextmanager, ExitStack, nullcontext
from functools import partial

import torch
from torch.utils.checkpoint import checkpoint, CheckpointPolicy, create_selective_checkpoint_contexts
from .ops import adapter, epilogue, packed
from networks.lora_generic import LoRAModule


def split_tail(layer, original, x, residual_pair=None):
    # The gate is frozen. Apply it immediately outside checkpoint(), but inside
    # block.forward, so the offloader's backward boundary remains unchanged.
    if residual_pair is None:
        return original(x)
    owner = original.args[1].__self__
    if not (owner.training and layer.training and torch.is_grad_enabled()
            and x.dtype == layer.weight.dtype == torch.bfloat16
            and not layer.weight.requires_grad and not residual_pair[1].requires_grad):
        raise ValueError("expected frozen BF16 MOSS FFN and gate")
    delta = owner.lora_up(owner.lora_down(x))
    if delta.dtype != torch.bfloat16:
        raise ValueError("BF16 LoRA required")
    if owner.multiplier != 1:
        delta = delta * owner.multiplier
    if owner.scale != 1:
        delta = delta * owner.scale
    # The only remaining backward input of the base linear is its fixed weight.
    # With early stop, replay ends before the actual matrix multiplication.
    base = owner.org_forward(x)
    return residual_pair[0], base, delta


def contexts(i,hits,store,block):
    # Resolve the *current* ring slot at forward entry. Never save a parameter
    # or retain the module across steps. Rank projections have distinct weights.
    eligible = {}
    if (store.proj != "off" and store.credit) or store.qkv_mode != "off":
        for key in ("q","k","v","ffn_up_gate"):
            w = getattr(block.proj,key).weight
            if not w.requires_grad and w.dtype==torch.bfloat16 and w.is_contiguous():
                eligible[w.data_ptr()] = key

    def policy(ctx, op, *args, **kwargs):
        if eligible and op is torch.ops.aten.mm.default and not ctx.is_recompute:
            key = eligible.get(args[1].data_ptr())
            if store.qkv_mode == "probe" and key in ("q","k","v"):
                from .qkv_probe import measure
                measure(store,i,key,args,ctx.op_output)
            if key and store.keep_projection(i,key,ctx.op_output):
                return CheckpointPolicy.MUST_SAVE
        if op is torch.ops.aten._scaled_dot_product_flash_attention.default:
            if ctx.is_recompute:
                return CheckpointPolicy.PREFER_RECOMPUTE
            if store.keep_flash(i,ctx.op_output):
                hits['flash_save']+=1
                return CheckpointPolicy.MUST_SAVE
            hits['flash_recompute']+=1
        return CheckpointPolicy.PREFER_RECOMPUTE
    return create_selective_checkpoint_contexts(policy)


def cached(i, hits, store, block, original, x, rope, modulation, attn_params):
    if not (block.training and torch.is_grad_enabled() and block.gradient_checkpointing):
        raise RuntimeError("tested with checkpointed training only")
    with store.hooks(i, x) if store is not None else nullcontext():
        split = store is not None and store.divide
        first = checkpoint(
            partial(block._forward, attention_only=True) if split else block._forward,
            x, rope, modulation, attn_params, use_reentrant=False,
            context_fn=partial(contexts, i, hits, store, block), early_stop=True,
            respect_saved_tensors_hooks=store is not None)
        if split:
            # Separate replay graphs avoid retaining QKV throughout FFN backward.
            # The same offloader hook still brackets the complete block.
            store.mid_ptr = first.data_ptr()
            skip, base, delta = checkpoint(
                partial(packed.ffn_forward, block, hits=hits), first, modulation,
                use_reentrant=False, early_stop=True, respect_saved_tensors_hooks=True)
        else:
            skip, base, delta = first
    y = epilogue.residual(skip, base, modulation[:, 5], hits, delta)
    if store is not None:
        store.finish(i, y)
    return y


@contextmanager
def run(model, factory):
    with adapter.run(model) as hits, ExitStack() as stack:
        store = factory(model.device, hits, 'host')
        stack.callback(store.close)
        for i, block in enumerate(model.layers):
            if store.fuse_qk:
                from .qk_replay import project
                block._forward.keywords["qk"] = partial(project, store, i)
                if store.inline_qkv:
                    block._forward.keywords["value"] = block._forward.keywords["qk"]
            layer = block.proj.ffn_down
            if not (getattr(layer.forward, 'rs_epilogue', False)
                    and not layer._forward_hooks and not layer._backward_hooks
                    and not layer._forward_pre_hooks and layer.bias is None):
                raise ValueError("unsupported FFN output projection")
            owner = layer.forward.args[1].__self__
            if not (type(owner) is LoRAModule and owner.multiplier == 1 and 0 < owner.scale < float("inf")
                    and owner.dropout is owner.module_dropout is owner.rank_dropout is None
                    and owner.lora_down.out_features == owner.lora_up.in_features > 0):
                raise ValueError("requires positive rank and scale, multiplier=1, no dropout")
            adapter._override(stack, layer, split_tail)
            layer.forward.rs_epilogue = True
            adapter._override(stack, block, partial(cached, i, hits, store))
        yield hits
