"""AdaLN with frozen conditioning. Match native FP32 LayerNorm statistics and the 2048-wide VJP."""

from functools import lru_cache, partial
import hashlib
import inspect
import textwrap

import torch
import triton
import triton.language as tl


class AdaLN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, shift, eps):
        from .ln_forward import forward

        y, mu, inv = forward(x, scale, shift, eps)
        ctx.save_for_backward(x, mu, inv, scale)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g):
        x, mu, inv, scale = ctx.saved_tensors
        from .ln_grad import run

        return run(x, g.contiguous(), scale, mu, inv), None, None, None


@triton.jit
def _residual(X, Gate, R, Y, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + i, i < n, 0.0).to(tl.float32)
    g = tl.load(Gate + i % 2048).to(tl.float32)
    r = tl.load(R + i, i < n, 0.0).to(tl.float32)
    tl.store(Y + i, x + (g * r).to(tl.bfloat16).to(tl.float32), i < n)


class Residual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, r):
        ctx.save_for_backward(gate)
        y = torch.empty_like(x)
        _residual[(triton.cdiv(x.numel(), 1024),)](x, gate, r, y, x.numel(), 1024, enable_fp_fusion=False)
        return y

    @staticmethod
    def backward(ctx, g):
        return g, None, g * ctx.saved_tensors[0]


@lru_cache(maxsize=4)
def known(fn):
    # Only substitute the two audited implementations (upstream and local).
    try:
        source = textwrap.dedent(inspect.getsource(fn)).strip()
    except (OSError, TypeError):
        return False
    return hashlib.sha256(source.encode()).hexdigest() in {
        "dd177bc86cd1defd58325b5f2789ab9ab43a325825863ac96ccef1b1dad81c84",
        "dcceadf428ce08f674c89ab500d5cbd2b4eb13e9834609b0d2870daf02abdf1e",
    }


def compact(
    block,
    hits,
    x_B_T_H_W_D,
    emb_B_T_D,
    crossattn_emb,
    attn_params,
    use_fp32=False,
    rope_emb_L_1_1_D=None,
    adaln_lora_B_T_3D=None,
    extra_per_block_pos_emb=None,
    *,
    ada_plan=None,
):
    x, emb, ada = x_B_T_H_W_D, emb_B_T_D, adaln_lora_B_T_3D
    if (
        use_fp32
        or extra_per_block_pos_emb is not None
        or x.ndim != 5
        or x.shape[:2] != (1, 1)
        or x.size(-1) != 2048
        or not x.is_contiguous()
        or x.dtype != torch.bfloat16
        or not 0 < x.numel() < 2**31
        or not torch.is_autocast_enabled("cuda")
        or torch.get_autocast_dtype("cuda") != torch.bfloat16
        or emb.shape != (1, 1, 2048)
        or emb.requires_grad
        or ada is None
        or ada.requires_grad
        or ada.shape != (1, 1, 6144)
        or ada.dtype != torch.bfloat16
    ):
        return block._forward(
            x, emb, crossattn_emb, attn_params, use_fp32, rope_emb_L_1_1_D, ada, extra_per_block_pos_emb
        )

    def params(module):
        return (module(emb) + ada).reshape(1, 1, 1, 1, 6144).chunk(3, -1)

    with torch.autocast("cuda", enabled=False):
        sa = params(block.adaln_modulation_self_attn)
        ca = params(block.adaln_modulation_cross_attn)
        ff = params(block.adaln_modulation_mlp)

    def step(x, norm, params, fn):
        shift, scale, gate = params
        r = None
        if (
            shift.dtype != torch.bfloat16
            or shift.requires_grad
            or not shift.is_contiguous()
            or not x.is_contiguous()
            or x.dtype != torch.bfloat16
        ):
            z = norm(x) * (1 + scale) + shift
        else:
            if ada_plan is not None and fn is block.mlp:
                from .ada import mlp

                r = mlp(fn, x, scale, shift, norm.eps, ada_plan)
                if r is not None:
                    hits["ada_mlp"] += 1
            if r is None:
                z = AdaLN.apply(x, scale, shift, norm.eps)
        if r is None:
            r = fn(z).reshape_as(x)
        if (
            r.dtype == x.dtype == gate.dtype == torch.bfloat16
            and r.is_contiguous()
            and not gate.requires_grad
            and x.is_contiguous()
        ):
            return Residual.apply(x, gate, r)
        return x + gate * r

    def attend(a, context):
        return lambda z: a(z.view(1, -1, 2048), attn_params, context, rope_emb=rope_emb_L_1_1_D)

    hits["adaln_block"] += 1
    x = step(x, block.layer_norm_self_attn, sa, attend(block.self_attn, None))
    x = step(x, block.layer_norm_cross_attn, ca, attend(block.cross_attn, crossattn_emb))
    return step(x, block.layer_norm_mlp, ff, block.mlp)


def direct(block, hits, ada_plan=None):
    norms = (block.layer_norm_self_attn, block.layer_norm_cross_attn, block.layer_norm_mlp)
    if (
        block.use_adaln_lora
        and "_forward" not in vars(block)
        and known(type(block)._forward)
        and all(
            type(n) is torch.nn.LayerNorm
            and n.normalized_shape == (2048,)
            and n.weight is None
            and n.bias is None
            and not n._forward_hooks
            and not n._forward_pre_hooks
            and not n._backward_hooks
            for n in norms
        )
    ):
        return partial(compact, block, hits, ada_plan=ada_plan)
    return block._forward


def probe(rng):
    from .ln_grad import run
    from .policy import Unsupported

    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        x = torch.randn((257, 2048), device="cuda", dtype=torch.bfloat16, generator=rng)
        s, t = torch.randn((2, 2048), device="cuda", dtype=x.dtype, generator=rng)
        g = torch.randn(x.shape, device="cuda", dtype=torch.float32, generator=rng)
        norm, mu, inv = torch.ops.aten.native_layer_norm.default(x.float(), [2048], None, None, 1e-6)
        ref = norm * (1 + s) + t
        from .ln_forward import forward

        got, m, r = forward(x, s, t, 1e-6)
        expected = torch.ops.aten.native_layer_norm_backward.default(
            g * (1 + s), x.float(), [2048], mu, inv, None, None, [True, False, False]
        )[0]
        actual = run(x, g, s, mu, inv, fp32=True)
        for a, b in (
            (mu.flatten(), m),
            (inv.flatten(), r),
            (ref, got),
            (expected, actual),
            (x + s * x, Residual.apply(x, s, x)),
        ):
            if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                raise Unsupported("AdaLN preflight mismatch")
