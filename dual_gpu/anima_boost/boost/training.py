"""Anima split backward. Reuse the original SDPA forward and cache."""

from types import FunctionType, SimpleNamespace
from functools import partial
import torch
from .det import scale
from .preflight import select, probe, Unsupported


def _bind(fn, **overrides):
    bound = FunctionType(
        fn.__code__, dict(fn.__globals__, **overrides), fn.__name__, fn.__defaults__, fn.__closure__
    )
    bound.__kwdefaults__ = fn.__kwdefaults__
    return bound


def _proxy(module, **overrides):
    return SimpleNamespace(**dict(vars(module), **overrides))


def _aligned_native(t):
    """This ATen flash build can fault on a BF16 view offset by one element.
    A contiguous view can still have a nonzero storage offset, so force a copy.
    """
    if (
        t.is_cuda
        and t.dtype == torch.bfloat16
        and t.layout == torch.strided
        and t.ndim == 4
        and t.stride(-1) == 1
        and (t.data_ptr() % 16 or any(s % 8 for s in t.stride()[:-1]))
    ):
        return t.clone(memory_format=torch.contiguous_format)
    return t


def _norm_inputs(t):
    base = t._base
    if (
        hasattr(base, "_rs_norm_inputs")
        and t.shape == base.transpose(1, 2).shape
        and t.stride() == base.transpose(1, 2).stride()
        and t.data_ptr() == base.data_ptr()
    ):
        return base._rs_norm_inputs

def _restore_norm(x, w, r):
    from .norm import _launch

    inv = x.new_empty((x.numel() // 128,), dtype=torch.float32)
    return _launch(x, w, inv, None, 1e-6, r=r).transpose(1, 2)

def make_sdpa(hits, heads, *, require_kernel=False):
    kernel = select(hits, heads)
    if kernel is None:
        if require_kernel:
            raise Unsupported(hits["disabled"])
        return torch.nn.functional.scaled_dot_product_attention
    from .stream import Stream, group_size

    try:
        stream = Stream(kernel)
    except (OSError, ImportError, Unsupported) as exc:
        hits["stream_disabled"] = str(exc)
        stream = None
    from triton.errors import TritonError
    from .cross import Short

    short = Short(kernel)
    small = set()
    approved = {}
    streamed = set()

    def qualify(n, nk):
        if not kernel.indexable(n, nk):
            return False
        if (n, nk) not in approved:
            key = f"probe_{n}_{nk}"
            try:
                with (
                    torch.autocast("cuda", enabled=False),
                    torch.utils._python_dispatch._disable_current_modes(),
                ):
                    candidates = {}
                    if heads == 16 and n != nk and nk <= 1024:
                        candidates["short"] = short
                    if stream is not None and n == nk and group_size(n, stream.splits, heads, stream.sms):
                        candidates["stream"] = stream
                    r = probe(kernel, n, nk, alternatives=candidates)
                    threshold = min(r["native_ms"], r["portable_ms"]) * 0.98
                    if r.get("short_ms", float("inf")) < threshold:
                        small.add((n, nk))
                    if r.get("stream_ms", float("inf")) < threshold:
                        streamed.add(n)
                hits[key] = r
                approved[n, nk] = (
                    (n, nk) in small
                    or (n == nk and n in streamed)
                    or r["portable_ms"] < r["native_ms"] * 0.98
                )
            except (Unsupported, TritonError) as exc:
                hits[key] = str(exc)
                approved[n, nk] = False
        return approved[n, nk]

    aten = torch.ops.aten

    class Split(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v):
            out, lse, cq, ck, mq, mk, seed, offset, _ = aten._scaled_dot_product_flash_attention.default(
                q, k, v, scale=scale
            )
            # Fixed-length, no-dropout FA2 metadata for the native fallback.
            ctx.flash_meta = (cq, ck, mq, mk, seed, offset)
            qi, ki = _norm_inputs(q), _norm_inputs(k)
            ctx.restore_qk = qi is not None and ki is not None
            if ctx.restore_qk:
                hits["remat_qk"] += 1
                ctx.save_for_backward(*qi, *ki, v, out, lse)
            else:
                ctx.save_for_backward(q, k, v, out, lse)
            return out

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, dy):
            if ctx.restore_qk:
                a, b, c, d, e, f, v, out, lse = ctx.saved_tensors
                q, k = _restore_norm(a, b, c), _restore_norm(d, e, f)
            else:
                q, k, v, out, lse = ctx.saved_tensors
            if not kernel.compatible(q, k, v, dy, out, lse):
                hits["fallback_bwd"] += 1
                cq, ck, mq, mk, seed, offset = ctx.flash_meta
                return aten._scaled_dot_product_flash_attention_backward.default(
                    _aligned_native(dy.resolve_neg().contiguous()),
                    q,
                    k,
                    v,
                    out,
                    lse,
                    cq,
                    ck,
                    mq,
                    mk,
                    0.0,
                    False,
                    seed,
                    offset,
                    scale=scale,
                )
            if q.size(2) == k.size(2) and q.size(2) in streamed:
                res = stream(q, k, v, dy, out, lse)
                hits["stream_bwd"] += 1
            elif (q.size(2), k.size(2)) in small:
                res = short(q, k, v, dy, out, lse)
                hits["short_bwd"] += 1
            else:
                res = kernel(q, k, v, dy, out, lse)
            hits["split_bwd"] += 1
            hits["n_" + str(q.size(2)) + "_" + str(k.size(2))] += 1
            return res

    def sdpa(q, k, v, attn_mask=None, dropout_p=0.0):
        if (
            not torch.is_grad_enabled()
            or not any(t.requires_grad for t in (q, k, v))
            or attn_mask is not None
            or dropout_p != 0.0
            or not torch.are_deterministic_algorithms_enabled()
            or q.ndim != 4
            or not q.is_cuda
            or kernel.device != q.device
            or q.shape[:2] != (1, heads)
            or q.size(-1) != 128
            or k.ndim != 4
            or not kernel.indexable(q.size(2), k.size(2))
            or not kernel.valid_operand(q, q.size(2), q.device)
            or not all(kernel.valid_operand(t, k.size(2), q.device) for t in (k, v))
            or torch._fused_sdp_choice(q, k, v) != torch.nn.attention.SDPBackend.FLASH_ATTENTION.value
            or not approved.get((q.size(2), k.size(2)), False)
        ):
            hits["fallback"] += 1
            q, k, v = (_aligned_native(x) for x in (q, k, v))
            return torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=dropout_p
            )
        return Split.apply(q, k, v)

    sdpa.qualify = qualify
    return sdpa


def patch(stack, obj, key, func):
    if key in vars(obj):
        stack.callback(setattr, obj, key, getattr(obj, key))
    else:
        stack.callback(delattr, obj, key)
    setattr(obj, key, func)


def install_attention(stack, model, hits, sdpa=None):
    from library import anima_models as am

    if sdpa is None:
        sdpa = make_sdpa(hits, model.blocks[0].self_attn.n_heads)
    functional = _proxy(torch.nn.functional, scaled_dot_product_attention=sdpa)
    local = _proxy(torch, nn=_proxy(torch.nn, functional=functional))
    attention = _bind(am.attention.attention, torch=local)
    forward = _bind(am.Attention.forward, attention=_proxy(am.attention, attention=attention))
    for block in model.blocks:
        for attn in (block.self_attn, block.cross_attn):
            patch(stack, attn, "forward", partial(forward, attn))


class _LossyFlash(torch.autograd.Function):
    """Use atomic dQ only in the opt-in Anima worker's Flash backward."""
    @staticmethod
    def forward(ctx, q, k, v):
        out, lse, *meta = torch.ops.aten._scaled_dot_product_flash_attention.default(q, k, v)
        qi, ki = _norm_inputs(q), _norm_inputs(k)
        ctx.restore_qk = qi is not None and ki is not None
        if ctx.restore_qk:
            ctx.save_for_backward(*qi, *ki, v, out, lse)
        else:
            ctx.save_for_backward(q, k, v, out, lse)
        ctx.meta = meta[:-1]
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        tensors = ctx.saved_tensors
        if ctx.restore_qk:
            a, b, c, d, e, f, v, out, lse = tensors
            tensors = (_restore_norm(a, b, c), _restore_norm(d, e, f), v, out, lse)
        cq, ck, mq, mk, seed, offset = ctx.meta
        dy = dy.resolve_neg()
        # Flash accepts sequence-major gradients with contiguous head channels.
        dy = _aligned_native(dy if dy.stride(-1) == 1 else dy.contiguous())
        warn = torch.is_deterministic_algorithms_warn_only_enabled()
        det = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(False)
            return torch.ops.aten._scaled_dot_product_flash_attention_backward.default(
                dy, *tensors, cq, ck, mq, mk, 0.0, False, seed, offset)
        finally:
            torch.use_deterministic_algorithms(det, warn_only=warn)


def lossy_flash(q, k, v, attn_mask=None, dropout_p=0.0):
    q, k, v = (_aligned_native(x.resolve_neg()) for x in (q, k, v))
    if (attn_mask is not None or dropout_p or not q.is_cuda or
            torch._fused_sdp_choice(q,k,v) != torch.nn.attention.SDPBackend.FLASH_ATTENTION.value):
        return torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=attn_mask,dropout_p=dropout_p)
    return _LossyFlash.apply(q, k, v)


# Reserve both tensors unless the runtime can restore them from pre-norm inputs.
lossy_flash.qualify = lambda n, nk: False
