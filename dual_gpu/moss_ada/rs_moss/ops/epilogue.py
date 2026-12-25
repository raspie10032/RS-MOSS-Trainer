"""Projection, frozen gate and residual, BF16 round-to-nearest at every boundary."""
import torch
import triton
import triton.language as tl


@triton.jit
def _gate(X, P, D, G, OUT, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X+i).to(tl.float32)
    p = tl.load(P+i).to(tl.float32)
    if D is not None:
        d = tl.load(D+i).to(tl.float32)
        p = (p+d).to(tl.bfloat16).to(tl.float32)
    g = tl.load(G + i % 3072).to(tl.float32)
    tl.store(OUT+i, x + (p*g).to(tl.bfloat16).to(tl.float32))


class Residual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, p, d, g):
        ctx.save_for_backward(g)
        ctx.delta = d is not None
        out = torch.empty_like(x)
        with torch.cuda.device(x.device):
            _gate[(x.numel()//512,)](x, p, d, g, out, 512, enable_fp_fusion=False)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        g, = ctx.saved_tensors
        dp = grad * g[:, None]
        return grad, dp, dp if ctx.delta else None, None


def residual(x, p, g, hits, d=None):
    if (x.ndim == 3 and x.shape[0] == 1 and x.size(-1) == 3072 and 0 < x.numel() < 2**29
            and p.shape == x.shape and (d is None or d.shape == x.shape)
            and g.shape == (1, 3072) and not g.requires_grad and x.is_cuda
            and all(t.device == x.device and t.dtype == torch.bfloat16 and t.is_contiguous()
                    and not t.is_neg() for t in (x, p, g, d) if t is not None)):
        hits['gate_lora' if d is not None else 'gate'] += 1
        return Residual.apply(x, p, d, g)
    hits['gate_skip'] += 1
    return x + (p if d is None else p+d) * g[:, None]
