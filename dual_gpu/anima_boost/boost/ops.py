"""Local wrappers for the BF16 Anima DiT. Do not patch global torch operations."""

from functools import partial
import torch
from .training import patch
from . import norm


def compute(attn, x, context=None, rope_emb=None, *, hits, old, rope_cache=None):
    if (
        not torch.is_grad_enabled()
        or not attn.training
        or not attn.qkv_format == "bshd"
        or attn.head_dim != 128
        or attn.n_heads != 16
        or x.ndim != 3
        or x.shape[0] != 1
    ):
        return old(x, context, rope_emb)
    ctx = x if context is None else context
    shared = {}
    projs = (attn.q_proj, attn.k_proj, attn.v_proj)
    if (
        attn.is_selfattn
        and ctx is x
        and x.dtype == torch.float32
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
        and all(getattr(layer.forward, "func", None) is simple_lora for layer in projs)
    ):
        layers = [p.forward.args[0] for p in projs]
        if x.size(-1) == 2048 and all(
            can_project(l, x)
            and l.scale == layers[0].scale
            and l.lora_dim == layers[0].lora_dim
            and l.org_forward.__self__.out_features == 2048
            for l in layers
        ):
            from .qkv import joint

            values = joint(x, layers)
            hits["joint_qkv"] += 1
        else:
            shared["cast_input"] = x.detach().to(torch.bfloat16)
            values = None
        hits["share"] += 1
    else:
        values = None
    if values is None:
        values = (attn.q_proj(x, **shared), attn.k_proj(ctx, **shared), attn.v_proj(ctx, **shared))
    q, k, v = (t.unflatten(-1, (attn.n_heads, 128)) for t in values)
    r = None
    rotate = attn.is_selfattn and rope_emb is not None
    if (
        not norm.eligible(attn.q_norm, q)
        or not norm.eligible(attn.k_norm, k)
        or (
            rotate
            and (
                tuple(rope_emb.shape) != (x.size(1), 1, 1, 128)
                or rope_emb.requires_grad
                or rope_emb.device != x.device
                or k.size(1) != q.size(1)
            )
        )
    ):
        from library.anima_models import apply_rotary_pos_emb

        q, k = attn.q_norm(q), attn.k_norm(k)
        if rotate:
            q, k = (apply_rotary_pos_emb(t, rope_emb, tensor_format="bshd") for t in (q, k))
        hits["native_norm"] += 1
    else:
        if rotate:
            # Both halves are generated from the same 64 frequencies in Anima.
            if (getattr(attn, "_rs_direct_rope", False) and rope_cache and rope_cache[0] is rope_emb and rope_cache[1] == rope_emb._version
                    and rope_cache[2].dtype == q.dtype):
                r = rope_cache[2]
                hits["rope_reuse"] += 1
            else:
                f = rope_emb[..., :64]
                r = torch.cat((torch.sin(f), torch.cos(f)), dim=-1).to(q.dtype).contiguous()
                if getattr(attn, "_rs_direct_rope", False) and rope_cache is not None and not rope_emb.is_inference():
                    rope_cache[:] = [rope_emb, rope_emb._version, r]
        raw_q, raw_k = q, k
        q = norm.Fused.apply(q, attn.q_norm.weight, None, None, r)
        k = norm.Fused.apply(k, attn.k_norm.weight, None, None, r)
        if getattr(attn, "_rs_remat", False):
            # Hand the pre-norm operands to this attention call only.
            q._rs_norm_inputs = (raw_q, attn.q_norm.weight, r)
            k._rs_norm_inputs = (raw_k, attn.k_norm.weight, r)
        hits["rotary" if rotate else "rms"] += 1
    return q, k, attn.v_norm(v)


def can_project(l, x, *, input_width=None):
    # For a fused MLP the second input will be contiguous BF16 on x.device.
    # Validate its known width before allocating the activation.
    width = x.size(-1) if input_width is None else input_width
    base = l.org_forward.__self__
    return (
        l.lora_dim > 0
        and l.multiplier == 1
        and 0 < l.scale < float("inf")
        and l.training
        and x.is_contiguous()
        and x.is_cuda
        and not x.is_neg()
        and x.dtype in (torch.float32, torch.bfloat16)
        and torch.is_grad_enabled()
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
        and base.bias is None
        and base.weight.is_contiguous()
        and not base.weight.requires_grad
        and width == base.in_features
        and base.out_features % 128 == 0
        and base.in_features % 128 == 0
        and 0 < x.numel() // x.size(-1) < (2**31 // max(base.in_features, base.out_features, l.lora_dim)) - 64
        and l.lora_up.weight.shape == (base.out_features, l.lora_dim)
        and l.lora_down.weight.shape == (l.lora_dim, base.in_features)
        and l.lora_up.bias is None
        and l.lora_down.bias is None
        and all(
            w.device == x.device and not w.is_neg()
            for w in (l.lora_up.weight, l.lora_down.weight, base.weight)
        )
        and l.lora_up.weight.is_contiguous()
        and l.lora_down.weight.is_contiguous()
        and not any(
            m._forward_hooks or m._forward_pre_hooks or m._backward_hooks
            for m in (base, l.lora_up, l.lora_down)
        )
    )


def simple_lora(l, x, *, hits, cast_input=None):
    if can_project(l, x):
        from .projection import linear

        hits["fast_linear"] += 1
        return linear(l, x, cast_input)
    if hasattr(l.org_forward.__self__.weight, "_rs_panel"):
        raise RuntimeError("Packed projection cannot fall back to native linear")
    if cast_input is None:
        base = l.org_forward(x)
        delta = l.lora_up(l.lora_down(x))
    else:
        from .stages import Share

        base = l.org_forward(Share.apply(x, cast_input))
        delta = l.lora_up(l.lora_down(Share.apply(x, cast_input)))
    if l.multiplier != 1.0:
        delta = delta * l.multiplier
    if l.scale != 1.0:
        delta = delta * l.scale
    hits["lora"] += 1
    return base + delta


def install(stack, model, hits, flags):
    rope_cache = []  # Shared only by blocks in this forward.
    from networks.lora_anima import LoRAModule

    for b in model.blocks:
        if "norm" in flags:
            for attn in (b.self_attn, b.cross_attn):
                patch(stack, attn, "compute_qkv", partial(compute, attn, hits=hits, old=attn.compute_qkv, rope_cache=rope_cache))
        if "lora" in flags:
            for layer in b.modules():
                l = getattr(layer.forward, "__self__", None)
                if (
                    type(l) is LoRAModule
                    and type(layer) is torch.nn.Linear
                    and all(x is None for x in (l.module_dropout, l.dropout, l.rank_dropout))
                ):
                    patch(stack, layer, "forward", partial(simple_lora, l, hits=hits))
    if "frozen" in flags:
        # Caller must be training only the DiT LoRA, with cached encoder features.
        if model.use_llm_adapter and not any(p.requires_grad for p in model.llm_adapter.parameters()):
            old = model.llm_adapter.forward

            def frozen(*args, **kwargs):
                source = args[0] if args else kwargs.get("source_hidden_states")
                if source is None or not source.is_leaf or source.grad_fn is not None:
                    return old(*args, **kwargs)
                hits["frozen_adapter"] += 1
                with torch.no_grad():
                    return old(*args, **kwargs)

            patch(stack, model.llm_adapter, "forward", frozen)
