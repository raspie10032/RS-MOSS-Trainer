"""Scope optimized operations to a single checkpoint and its later replay."""

from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from types import SimpleNamespace

import torch
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

from .training import _bind, install_attention, patch


def install(stack, model, hits, sdpa, flags, plan, ada_plan=None):
    from library import anima_models as am
    from . import ops

    def contexts(block, cache):
        if cache:
            # In am.Block the first flash op is self-attention when both
            # lengths agree. Never retain a second (cross-attention) result.
            saved = False

            def policy(ctx, op, *args, **kwargs):
                nonlocal saved
                if (
                    not saved
                    and op is torch.ops.aten._scaled_dot_product_flash_attention.default
                    and args[0].shape[2] == args[1].shape[2]
                ):
                    saved = True
                    hits["save_self"] += 1
                    return CheckpointPolicy.MUST_SAVE
                return CheckpointPolicy.PREFER_RECOMPUTE

            first, second = create_selective_checkpoint_contexts(policy)
        else:
            first, second = nullcontext(), nullcontext()

        @contextmanager
        def recompute():
            # Trainer.forward has exited before autograd re-enters this block.
            with ExitStack() as local:
                one = SimpleNamespace(blocks=[block])
                install_attention(local, one, hits, sdpa)
                ops.install(local, one, hits, tuple(k for k in ("lora", "norm") if k in flags))
                hits["replay"] += 1
                with second:
                    yield

        return first, recompute()

    from .modulation import direct

    def fused_checkpoint(block_fn, ctx, original, *args, **kwargs):
        # Pass the same callable to both checkpoint invocations. Do not look
        # up block.forward after the scope of the original DiT pass ends.
        return checkpoint(block_fn, *args, context_fn=ctx, **kwargs)

    for i, block in enumerate(model.blocks[: plan.cached + plan.replay]):
        ctx = partial(contexts, block, i < plan.cached)
        fn = _bind(am.Block.forward, torch_checkpoint=partial(fused_checkpoint, direct(block, hits, ada_plan), ctx))
        patch(stack, block, "forward", partial(fn, block))
