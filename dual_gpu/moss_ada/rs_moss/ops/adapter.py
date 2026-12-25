"""Per-instance hooks for one backward pass per graph, with no activation offload."""
import os
from collections import Counter
import math
from contextlib import contextmanager, ExitStack
from functools import partial

import torch
from library import moss_image_models as mm, moss_training_ops as ops
from networks import lora_generic
from . import fast_norm, fused_norm, packed, epilogue

def preflight(device):
    """Check signed byte parity before training, without consuming a random number."""
    from types import SimpleNamespace

    def check_pair(label, ref, new, x, grad):
        x.requires_grad_()
        a, b = ref(x), new(x)
        da, = torch.autograd.grad(a, x, grad)
        db, = torch.autograd.grad(b, x, grad)
        for left, right in [(a, b), (da, db)]:
            if not torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)):
                raise RuntimeError('MOSS v4 parity check failed at '+label)

    with torch.cuda.device(device), torch.enable_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        rng = torch.Generator(device=device).manual_seed(745)
        def sample(*dims):
            return torch.randn(*dims, generator=rng, device=device, dtype=torch.bfloat16)

        for dims in [(1, 167, 24, 128), (1, 167, 3072)]:
            layer = SimpleNamespace(weight=sample(dims[-1]), eps=1e-6)
            check_pair('RMSNorm', lambda x: fast_norm.rms(layer, x), lambda x: fused_norm.rms(layer, x),
                       sample(*dims), sample(*dims))
        checks = Counter()
        layer = SimpleNamespace(weight=sample(3072), eps=1e-6, training=True, _forward_hooks={}, _forward_pre_hooks={}, _backward_hooks={})
        s,b,g = sample(3,1,3072).unbind()
        check_pair('Modulation', lambda x: fused_norm.rms(layer,x)*(1+s[:,None])+b[:,None],
                   lambda x: fused_norm.modulate(layer,x,s,b,checks), sample(1,167,3072),sample(1,167,3072))
        layer.weight=sample(128)
        rope=sample(1,167,128)
        check_pair('RoPE', lambda x: ops.rotate(fused_norm.rms(layer,x),rope),
                   lambda x: fused_norm.rotary(layer,x,rope,checks),sample(1,167,24,128),sample(1,167,24,128))
        x,p,d,dy = sample(4,1,167,3072).unbind()
        args = tuple(t.detach().requires_grad_() for t in (x,p,d))
        old = args[0] + (args[1]+args[2])*g[:,None]
        new = epilogue.residual(args[0],args[1],g,checks,args[2])
        for a,b in zip((old,*torch.autograd.grad(old,args,dy)),(new,*torch.autograd.grad(new,args,dy))):
            if not torch.equal(a.view(torch.int16),b.view(torch.int16)):
                raise RuntimeError('MOSS v4 residual parity check failed')
        if checks != Counter(modulation=1,rotary=1,gate_lora=1):
            raise RuntimeError(str(checks))
        check_pair('SiTU' , lambda x: ops.situ(*x.chunk(2, -1)), lambda x: packed.Packed.apply(x),
                   sample(1, 167, 16384), sample(1, 167, 8192))


def validate_model(model):
    if not (torch.are_deterministic_algorithms_enabled() and model.moss_boost
            and model.training and model.attn_mode == 'torch' and not model.split_attn
            and model.device.type == 'cuda' and model.dtype == torch.bfloat16
            and len(model.layers) == 42 and 2 <= model.blocks_to_swap <= len(model.layers)-2
            and model.offloader.use_pinned_memory and model.offloader.supports_backward
            and all(type(b) is mm.MossImageBlock and b.gradient_checkpointing
                    and not b.unsloth_offload_checkpointing and not b.cpu_offload_checkpointing
                    and '_forward' not in vars(b) and b.heads == 24
                    and b.proj.ffn_down.weight.shape == (3072, 8192)
                    and not b.proj.ffn_down.weight.requires_grad for b in model.layers)):
        raise RuntimeError('Unsupported MOSS configuration. Check the BF16 model, LoRA and block swap settings.')


def _override(stack, mod, fn):
    if 'forward' in vars(mod):
        stack.callback(setattr, mod, 'forward', mod.forward)
    else:
        stack.callback(delattr, mod, 'forward')
    mod.forward = partial(fn, mod, mod.forward)


@contextmanager
def run(model):
    """Enter before the first update. Revert every override on exit, including errors."""
    validate_model(model)
    preflight(model.device)
    hits = Counter()

    def norm(layer, original, x):
        if not layer.training or not torch.is_grad_enabled() or not fast_norm.supported(x, layer.weight):
            hits['norm_skip'] += 1
            return original(x)
        hits[f'norm_{x.size(-1)}'] += 1
        if type(layer.eps) is float and layer.eps == 1e-6 and fused_norm.supported(x, layer.weight):
            hits['fused_norm'] += 1
            return fused_norm.rms(layer, x)
        return fast_norm.rms(layer, x)

    situ = os.getenv("MOSS_SITU", "base")
    if situ not in {"base", "reuse", "packet"}:
        raise ValueError("MOSS_SITU must be base, reuse, or packet")
    if situ != "base" and os.getenv("MOSS_SPLIT_REPLAY") != "1":
        raise ValueError("SiTU experiment requires split replay")
    up_gates = {b.proj.ffn_up_gate for b in model.layers} if situ != "base" else set()

    def lora(layer, original, x, residual_pair=None):
        def finish(out, delta=None):
            if residual_pair is None:
                return out if delta is None else out + delta
            return epilogue.residual(residual_pair[0], out, residual_pair[1], hits, delta)

        owner = original.__self__
        if not (layer.training and owner.training and torch.is_grad_enabled()
                and owner.dropout is owner.module_dropout is owner.rank_dropout is None
                and type(owner.multiplier) in (int, float) and owner.multiplier == 1
                and type(owner.scale) in (int, float) and 0 < owner.scale < math.inf
                and x.dtype == layer.weight.dtype == torch.bfloat16):
            hits['unit_skip'] += 1
            return finish(original(x))
        hits['unit_calls'] += 1
        base = owner.org_forward(x)
        delta = owner.lora_up(owner.lora_down(x))
        if delta.dtype != torch.bfloat16:
            return finish(base + delta * owner.multiplier * owner.scale)
        if layer in up_gates:
            if (residual_pair is not None or owner.scale != 1 or type(layer) is not torch.nn.Linear
                    or layer.bias is not None or layer.weight.requires_grad
                    or layer._forward_hooks or layer._backward_hooks):
                raise ValueError("SiTU reuse needs private frozen linear output at unit scale")
            # Linear backward only needs the weight. This private output has no other reader.
            hits['situ_reuse'] += 1
            return base.add_(delta)
        return finish(base, delta if owner.scale == 1 else delta * owner.scale)

    with ExitStack() as stack:
        for module in model.modules():
            if type(module) is mm.MossImageRMSNorm:
                _override(stack, module, norm)
        for block in model.layers:
            for mod in block.proj.children():
                if (type(getattr(mod.forward, '__self__', None)) is lora_generic.LoRAModule
                        and getattr(mod.forward, '__func__', None) is lora_generic.LoRAModule.forward):
                    _override(stack, mod, lora)
                    mod.forward.rs_epilogue = True
                    if mod in up_gates:
                        mod.forward.packet_situ = situ == "packet"
            block._forward = partial(packed.block_forward, block, hits=hits)
            stack.callback(delattr, block, '_forward')
        yield hits
