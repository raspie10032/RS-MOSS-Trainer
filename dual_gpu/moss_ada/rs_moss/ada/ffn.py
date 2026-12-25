"""Variable-length FFN: produce the LoRA residual and SiTU together.
On backward, materialize SiTU output for the adapter gradient while differentiating it.
"""

import torch
from .direct_mm import wide_mm
import triton
import triton.language as tl

from .ffn_epilogue import paired
from .matmul import mm
from .rank32 import expand
from .timing import mark


@triton.jit
def _bf(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _unpack(x, shift: tl.constexpr):
    return (x >> shift).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)


def pack_lut(table):
    if table.dtype != torch.bfloat16 or table.shape != (65536, 8) or not table.is_cuda:
        raise ValueError("expected MOSS BF16 SiTU table")
    # Reuse the original ATen BF16 values. For each gate, 1-s is recovered
    # with the same BF16 rounding as in the original table.
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        return (
            table[:, [0, 2]].contiguous().view(torch.int32),
            table[:, [1, 3, 4, 5]].contiguous().view(torch.int64),
        )


def _ada_peaks(bank, x, *, backward=False):
    # One partial maximum per SiTU tile, bounded for the single CTA reduction.
    if bank and (bank.ada_fp8 or (backward and bank.nv4)) and x.size(0) <= 8192:
        return x.new_empty((((x.size(0)+31)//32)*128,), dtype=torch.int32)


class FFN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w1, d1, u1, w2, d2, u2, skip, gate, forward_lut, packed, input_grad, plan):
        ctx.plan = plan
        ctx.input_grad = input_grad
        mark("fwd_other")
        a = x[0]
        h1 = a @ d1.T
        projection = plan.get("projection")
        mark("rank_down")
        bank = plan.get('bank')
        fused_pair = None
        if projection is not None and projection.mode == 'fused-up8':
            base_up = None
            if plan["pair"]:
                fused_pair = projection.fused_up(plan["layer"], a, w1, h1, u1, forward_lut, plan["scale"])
        elif bank and projection.request in ('linear8', 'linear8-cal', 'linear8-pack', 'linear8-dense'):
            base_up = None
            fused_pair = bank.mm(plan['layer'], a, epilogue=(h1, u1, forward_lut, plan['scale']))
        elif bank:
            base_up = bank.mm(plan['layer'], a)
        else:
            base_up = projection.product(plan["layer"], a, w1) if projection is not None else None
        mark("projection_tail")
        candidate = None
        direct_up = base_up is not None and not bank and projection.mode in ('direct-mm', 'direct-wide', 'direct-route')
        peaks = _ada_peaks(bank, a)
        if (bank and fused_pair is None) or direct_up:
            from .gb206_kernels import finish
            pair, y = finish(base_up, h1, u1, forward_lut, plan["scale"], reuse=True, peaks=peaks)
            del base_up
        elif base_up is not None and projection.mode == "fp8" and plan["pair"]:
            from .gb206_kernels import finish
            candidate = finish(base_up, h1, u1, forward_lut, plan["scale"])
            del base_up
        elif base_up is not None:
            from library.moss_training_ops import situ
            p = base_up + (h1 @ u1.T) * plan["scale"]
            candidate = (p, situ(*p.chunk(2, -1)))
            del base_up, p
        down_pack = bank.pack(y, peaks=peaks) if peaks is not None else None
        if fused_pair is not None:
            if bank and bank.fuse_pack:
                pair, y, down_pack = fused_pair
            else:
                pair, y = fused_pair
            del fused_pair
        elif direct_up and not projection.direct.routed:
            projection.stats['accepted'] += 1
        elif candidate is not None and projection.mode == "fp8":
            pair, y = projection.accept(candidate, None)
        elif not bank and not direct_up and plan["pair"]:
            pair, y = paired(a, w1, h1, u1, forward_lut, plan["pair_cfg"], scale=plan["scale"])
        elif not bank and not direct_up:
            from library.moss_training_ops import situ
            pair = (a @ w1) + (h1 @ u1.T) * plan["scale"]
            y = situ(*pair.chunk(2, -1))
        if candidate is not None and projection.mode == "exact":
            pair, y = projection.accept(candidate, (pair, y))
        mark("up_situ")
        if plan.get('wide'):
            base = wide_mm(projection, y, w2, 'down')
        else:
            base = bank.mm(plan['down_layer'], y, packed=down_pack) if bank else mm(y, w2)
        del down_pack
        h2 = y @ d2.T
        htab, gtab = packed
        ctx.rebuild = None
        if bank and projection.request == "linear8-dense" and bank.graph.rebuild_pair(bank.graph.i):
            from . import gb206_accel as accel
            pw, index, _ = bank.source[plan["layer"], False]
            if index in bank.host:
                pw = accel._Packed(pw.values.clone(), pw.scales.clone())
            ctx.rebuild = (pw, forward_lut)
            pair = None
        ctx.save_for_backward(x, w1, d1, u1, w2, d2, u2, gate, htab, h1, h2, pair, gtab)
        mark("down")
        return expand(base, h2, u2, True, skip, gate, fused=plan["expand"], scale=plan["scale"],
                      gains=bank.gain(plan['down_layer']) if bank else None).unsqueeze(0)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        mark("bwd_other")
        x, w1, d1, u1, w2, d2, u2, gate, lut, h1, h2, pair, gtab = ctx.saved_tensors
        scale = ctx.plan["scale"]
        bank = ctx.plan.get('bank')
        if pair is None:
            from . import gb206_accel as accel
            from .gb206_kernels import finish
            pw, table = ctx.rebuild
            with torch.autocast("cuda", enabled=False):
                raw = accel._product(bank.pack(x[0]), pw, output_dtype=torch.bfloat16)[:x.size(1)]
                pair = finish(raw, h1, u1, table, scale, reuse=True, gains=bank.gain(ctx.plan["layer"]))[0]
                del raw
            bank.stats["pair_rebuilt"] = bank.stats.get("pair_rebuilt", 0) + 1
        down_pack = up_pack = None
        if bank and (bank.fuse_pack or bank.ada_fp8):
            g = grad[0].contiguous()
            z, down_pack = bank.gradient(g, scale, gate)
        else:
            g = grad[0] * gate
            z = g if scale == 1 else g * scale
        du2 = z.T @ h2
        dh2 = z @ u2
        from .tail_first import fused

        projection = ctx.plan.get('projection')
        direct = getattr(projection, 'direct', None)
        base = direct(g, w2.T, projection.stats, 'down_dx') if direct else None
        if base is None:
            base = bank.mm(ctx.plan['down_layer'], g, True, packed=down_pack) if bank else mm(g, w2.T)
        else:
            projection.stats['accepted'] += 1
        del down_pack
        peaks = None
        if ctx.plan.get('bw_reduce'):
            from .bw_reduce import fused as reduce_situ
            dg, dd2, du1 = reduce_situ(pair, base, dh2, d2, h1, lut, gtab)
        elif ctx.plan.get('bw_situ'):
            from .bw_situ import apply
            if bank and bank.fuse_pack and not bank.nv4:
                # The raw Jacobian goes straight to MXFP8. Only LoRA reads BF16.
                dg, y, up_pack = apply(pair, base, dh2, d2, lut, gtab, bad=bank.bad, scale=scale)
            else:
                peaks = _ada_peaks(bank, pair, backward=True)
                dg, y = apply(pair, base, dh2, d2, lut, gtab, peaks=peaks)
            dd2 = dh2.T @ y
            del y
            du1 = None
        elif ctx.plan["dd"] and ctx.plan["dp"]:
            cfg = (ctx.plan["tile"], 64, 4, 2, ctx.plan["du"])
            dg, dd2, du1 = fused(pair, base, dh2, d2, h1, lut, gtab, cfg)
        else:
            from library.moss_training_ops import situ

            # Delegate the backward to the same native SiTU path as the probe.
            with torch.enable_grad():
                p = pair.detach().requires_grad_()
                y = situ(*p.chunk(2, -1))
            dd2 = dh2.T @ y.detach()
            dy = expand(base, dh2, d2, False, fused=ctx.plan["expand_dy"])
            dg, = torch.autograd.grad(y, p, dy)
            del p, y, dy
            du1 = None
        del base, z
        # The base branch always consumes the unscaled gradient.
        if peaks is not None:
            z, up_pack = bank.gradient(dg, scale, peaks=peaks)
            bank.stats['situ_peak_pairs'] = bank.stats.get('situ_peak_pairs', 0) + 1
        elif bank and (bank.nv4 or (bank.ada_fp8 and scale != 1)):
            z, up_pack = bank.gradient(dg, scale)
        else:
            z = dg if up_pack is not None or scale == 1 else dg * scale
        if du1 is None:
            du1 = z.T @ h1
        dh1 = z @ u1
        del z
        dd1 = dh1.T @ x[0]
        if ctx.plan["dx"]:
            dx = ctx.input_grad(dg, w1.T, dh1, d1)
        else:
            if ctx.plan.get('wide'):
                base = wide_mm(projection, dg, w1.T, 'up_dx')
            else:
                base = bank.mm(ctx.plan['layer'], dg, True, packed=up_pack) if bank else mm(dg, w1.T)
            dx = expand(base, dh1, d1, False, fused=ctx.plan["expand_dx"])
        mark("ffn_bwd")
        return dx.unsqueeze(0), None, dd1, du1, None, dd2, du2, grad, None, None, None, None, None


def bind(modulate):
    from library.moss_training_ops import _table

    from .ffn_input import CheckedInput

    tables = {}
    input_grad = CheckedInput()

    def call(b, x, modulation, *, hits, plan):
        shift, scale, gate = modulation.unbind(1)[3:]
        y, x = modulate(b.norm2, x, scale, shift, hits)
        if not (
            y.is_cuda
            and y.requires_grad
            and y.is_contiguous()
            and x.is_contiguous()
            and x.dtype == y.dtype == gate.dtype == torch.bfloat16
            and x.shape == y.shape == (1, y.size(1), 3072)
            and gate.shape == (1, 3072)
            and not gate.requires_grad
            and gate.is_contiguous()
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        ):
            raise ValueError("unsupported FFN input")
        params = []
        for layer, n, k in ((b.proj.ffn_up_gate, 16384, 3072), (b.proj.ffn_down, 3072, 8192)):
            owner = layer.forward.args[1].args[1].__self__
            if not (
                owner.training
                and layer.training
                and not layer.weight.requires_grad
                and layer.weight.dtype == y.dtype
                and layer.weight.shape == (n, k)
                and owner.scale == plan["scale"] and owner.multiplier == 1
                and layer.bias is owner.dropout is owner.rank_dropout is owner.module_dropout is None
                and owner.lora_up.bias is owner.lora_down.bias is None
                and owner.lora_up.weight.shape == (n, plan["rank"])
                and owner.lora_down.weight.shape == (plan["rank"], k)
                and all(
                    (z.device == y.device or (plan.get('bank') and z is layer.weight)) and z.is_contiguous() and not z.is_neg()
                    for z in (layer.weight, owner.lora_down.weight, owner.lora_up.weight)
                )
            ):
                raise ValueError("unsupported FFN projection")
            params.extend(
                [layer.weight.T, owner.lora_down.weight.bfloat16(), owner.lora_up.weight.bfloat16()]
            )
        hits["fused_ffn"] += 1
        if plan.get("bw_reduce"):
            hits["bw_reduce"] += 1
        elif plan.get("bw_situ"):
            hits["bw_situ"] += 1
        elif plan["dd"] and plan["dp"]:
            hits["tail_first_enabled"] += 1
            hits["ffn_tile_" + str(plan["tile"])] += 1
        if "projection" in plan:
            plan = dict(plan, layer=b.proj.ffn_up_gate, down_layer=b.proj.ffn_down)
            before = plan["projection"].stats.get("up", plan["projection"].stats["accepted"])
        hits["ffn_paired"] += int(plan["pair"])
        hits["ffn_compact"] += 1
        hits["packed_lut"] += 1
        if x.device not in tables:
            # Retain only the two columns used by forward. Backward uses the same
            # BF16 coefficients packed by bit pattern, never quantized values.
            lut = _table(x.device)
            tables[x.device] = (lut[:, :2].T.contiguous(), pack_lut(lut))
        input_grad.hits = hits
        result = FFN.apply(y, *params, x, gate, *tables[x.device], input_grad, plan)
        if "projection" in plan and plan["pair"] and plan["projection"].mode in ("fp8", "direct-mm", "direct-wide", "direct-route"):
            hits["ffn_paired"] -= plan["projection"].stats.get("up", plan["projection"].stats["accepted"]) - before
        return result

    return call
