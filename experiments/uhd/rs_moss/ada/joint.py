"""Group Q/K/V input gradients without reassociating BF16 sums."""

import torch

from .rank32 import expand
from .skin_epilogue import project, square, square_config


class QKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, plan, *params):
        ctx.scale = plan["scale"]
        ctx.reverse = plan["chain"]
        a = x[0]
        ys = []
        saved = [x]
        # Compute all three LoRA inputs at once. Keep weight gradients separate:
        # widening their reduction changes cuBLAS rounding on this card.
        hidden = ((a @ torch.cat(params[1::3], 0).T).split(plan["rank"], 1)
                  if plan["merge"] else [a @ d.T for d in params[1::3]])
        for i in range(3):
            wt, d, u = params[i * 3 : i * 3 + 3]
            h = hidden[i].contiguous()
            if plan["square"]:
                y = square(a, wt, h, u, True, scale=ctx.scale)
            elif plan["expand"]:
                y = expand(a @ wt, h, u, True, scale=ctx.scale)
            else:
                y = (a @ wt) + (h @ u.T) * ctx.scale
            ys.append(y.view(1, -1, 24, 128))
            saved.extend([wt, d, u, h])
        ctx.save_for_backward(*saved)
        return tuple(ys)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, *dys):
        x, *values = ctx.saved_tensors
        a = x[0]
        grads = []
        acc = None
        for i in (2, 1, 0):
            wt, d, u, h = values[i * 4 : i * 4 + 4]
            g = dys[i].reshape(-1, 3072).contiguous()
            z = g if ctx.scale == 1 else g * ctx.scale
            du = z.T @ h
            dh = z @ u
            # Keep the original V, K, Q addition order and the two BF16 rounding points.
            grads[0:0] = [None, dh.T @ a, du]
            if ctx.reverse:
                acc = project(g, wt.T, dh, d, False, acc, None, square_config(g, False, chain=True, rank=dh.size(1)))
            else:
                low = dh @ d
                acc = (low if acc is None else acc + low) + (g @ wt.T)
        return acc.unsqueeze(0), None, *grads


def group(b, x, hits, plan):
    params = []
    for layer in [b.proj.q, b.proj.k, b.proj.v]:
        owner = layer.forward.args[1].args[1].__self__
        if not (
            x.shape == (1, x.size(1), 3072)
            and x.is_contiguous()
            and x.is_cuda
            and x.requires_grad
            and x.dtype == layer.weight.dtype == torch.bfloat16
            and not layer.weight.requires_grad
            and layer.weight.shape == (3072, 3072)
            and owner.scale == plan["scale"] and owner.multiplier == 1
            and owner.training
            and layer.training
            and layer.bias is owner.dropout is owner.module_dropout is owner.rank_dropout is None
            and owner.lora_down.bias is owner.lora_up.bias is None
            and owner.lora_down.out_features == owner.lora_up.in_features == plan["rank"]
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        ):
            raise ValueError("unsupported QKV projection")
        params.extend(
            [layer.weight.T, owner.lora_down.weight.bfloat16(), owner.lora_up.weight.bfloat16()]
        )
    hits["qkv_merge"] += int(plan["merge"])
    hits["chain_dx"] += int(plan["chain"])
    hits["square_qkv"] += 3 * int(plan["square"])
    hits["expanded_qkv"] += 3 * int(not plan["square"] and plan["expand"])
    return QKV.apply(x, plan, *params)
