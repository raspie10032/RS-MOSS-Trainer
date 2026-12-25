"""Single-use compressed Q/K/V projections for the local MOSS checkpoint experiment."""
import os
import torch
from torch.utils._python_dispatch import _disable_current_modes
from .ops import fused_norm as norm
from .ops.qk_decode import decode_rotary
from .ops.qk_encode import Rotary
from .qkv import LocalPacket
from .pages import Ticket
from .packets import restore

# A forward-only marker. The incoming base already includes the LoRA delta.
_ADDED = object()


class Value(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, frozen, delta, base, layout):
        ctx.save_for_backward(frozen)
        if layout is _ADDED:
            out = base
        elif layout is None:
            out = base.view_as(delta) + delta
        else:
            out = torch.empty_like(delta)
            restore(base, layout, out, delta=delta)
        return out.view(1, -1, 24, 128)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        frozen, = ctx.saved_tensors
        dx = grad.resolve_neg().contiguous().view(-1, 3072)
        return torch.mm(dx, frozen).unsqueeze(0), None, dx.unsqueeze(0), None, None


class Project(torch.autograd.Function):
    """Replay changes only the source of the frozen projection, never its VJP."""
    @staticmethod
    def forward(ctx, y, frozen, delta, weight, rope, base, layout):
        if delta.dtype != torch.bfloat16 or delta.shape != y.shape:
            raise ValueError('expected BF16 unit LoRA')
        if isinstance(layout, Rotary):
            x, inv, out = layout.result
        elif layout is not None and layout is not _ADDED:
            x, inv, out = decode_rotary(base, layout, delta, weight, rope)
        else:
            x = (base if layout is _ADDED else base.view_as(delta) + delta).view(1, -1, 24, 128)
            inv = x.new_empty(x.numel() // 128, dtype=torch.float32)
            out = norm._launch(x, weight, inv, None, 1.e-6, r=rope)
        ctx.save_for_backward(frozen, x, weight, inv, rope)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        frozen, x, weight, inv, rope = ctx.saved_tensors
        dx = norm._launch(x, weight, inv, grad.resolve_neg().contiguous(), 1.e-6, r=rope)
        dx = dx.view(-1, 3072)
        return torch.mm(dx, frozen).unsqueeze(0), None, dx.unsqueeze(0), None, None, None, None


def _eligible(layer, norm_layer, y, rope):
    from library.moss_training_ops import can_fuse_rope
    if not (getattr(layer.forward, 'rs_epilogue', False) and layer.training
            and layer.bias is None and not layer.weight.requires_grad
            and layer.weight.dtype == torch.bfloat16 and layer.weight.is_contiguous()
            and layer.weight.shape == (3072,3072) and not layer._forward_hooks
            and not layer._forward_pre_hooks and not layer._backward_hooks
            and y.is_contiguous() and y.requires_grad and y.shape[0] == 1):
        return False
    owner = layer.forward.args[1].__self__
    heads = y.view(1,-1,24,128)
    return (owner.training and owner.multiplier == owner.scale == 1
            and owner.dropout is owner.rank_dropout is owner.module_dropout is None
            and (norm_layer is None or (norm.eligible(norm_layer,heads) and can_fuse_rope(heads,rope))))


def _consume(store, i, key):
    ticket = store.direct.pop((i,key))
    if ticket.seq != i or store.next != i or torch.cuda.current_stream(store.device) != store.main:
        raise RuntimeError("invalid Q/K replay order")
    if isinstance(ticket,LocalPacket):
        if ticket.key != key:
            raise RuntimeError('wrong local Q/K packet')
        if len(ticket.pieces) == 1 and ticket.pieces[0].layout is not None:
            piece, = ticket.pieces
            if piece.offset or piece.size != store.size:
                raise RuntimeError("incomplete Q/K packet")
            ticket.pieces = ()
            store.row['proj_hits'] += 1
            store.row['direct_gpu'] += 1
            return piece.segments[0], piece.layout
        base = store.unpack(ticket)
    else:
        if ticket.projection != key or not ticket.direct:
            raise RuntimeError('wrong host Q/K packet')
        base = store.unpack(ticket)
        if base.dtype == torch.uint8:
            store.row['direct_host'] += 1
            return base,ticket.chunks[0].layout
    store.row['direct_fallback'] += 1
    return base,None


def project(store, i, key, layer, norm_layer, y, rope):
    # The backward prefetch hook removes the group before checkpoint replay.
    forward = i in store.groups
    direct = ((i,key) in store.direct if not forward else
              store.reuse and store.qkv.destination(store,i,key) is not None
              and _eligible(layer,norm_layer,y,rope))
    if not direct:
        heads = layer(y).view(1,-1,24,128)
        return heads if key == 'v' else norm.rotary(norm_layer,heads,rope,store.hits)

    # This branch owns its packet. Bypass selective-op caching in BOTH passes
    # but leave non-reentrant checkpoint's saved-tensor hooks intact.
    with _disable_current_modes():
        owner = layer.forward.args[1].__self__
        # Create the frozen branch first to preserve BF16 gradient addition order.
        frozen_y = y.view_as(y)
        if forward:
            with torch.no_grad():
                pipeline = None
                if (store.projection_rows and store.size <= store.enc.data.numel()
                        and y.shape[1] > store.projection_rows):
                    from .ops.row_encode import prepare
                    pipeline = prepare(store, y, layer.weight, owner.org_forward)
                if pipeline is None:
                    base = owner.org_forward(y).view(-1,3072)
                else:
                    base = pipeline.base
            delta = owner.lora_up(owner.lora_down(y))
            inline = store.inline_qkv and base.nbytes <= store.enc.data.numel()
            with torch.no_grad():
                if not store.keep_projection(i,key,base):
                    raise RuntimeError('Q/K reservation changed')
                rotary = inline and key in ("q", "k") and store.rotary_pack
                if rotary:
                    add = Rotary(delta, norm_layer.weight, rope)
                else:
                    add = (delta,torch.empty_like(delta)) if inline else None
                if pipeline is not None:
                    # The producer fills base and leaves it intact for a possible
                    # raw fallback. Do not save its input or stream on autograd.
                    pipeline.add = add
                    store.row['row_calls'] += 1
                ticket = store.pack(i,0,base,add if pipeline is None else pipeline)
                if rotary:
                    base = None
                    store.row['rotary_calls'] += 1
                    store.row['packed_add'] += 1
                elif inline:
                    base = add[1]
                    store.row['packed_add'] += 1
                if isinstance(ticket,Ticket):
                    ticket.direct = True
                store.direct[i,key] = ticket
            layout = add if rotary else (_ADDED if inline else None)
        else:
            base,layout = _consume(store,i,key)
            if layout is not None:
                store.row['direct_bytes'] += store.size
                if key == 'v':
                    store.row['v_replay'] += 1
            delta = owner.lora_up(owner.lora_down(y))
        if key == 'v':
            return Value.apply(frozen_y, layer.weight, delta, base, layout)
        if not forward and layout is not None and os.getenv("MOSS_AUDIT_QK")=="1":
            from .qk_probe import probe
            probe(store, i, key, base, layout, delta, norm_layer.weight, rope)
        return Project.apply(frozen_y, layer.weight, delta, norm_layer.weight, rope, base, layout)
