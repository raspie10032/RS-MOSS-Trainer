"""Experimental RMSNorm for contiguous MOSS BF16, frozen weight, one backward only."""
import torch
import triton
import triton.language as tl

@triton.jit
def _point(X, W, I, G, D, OUT, N, WIDTH:tl.constexpr, PASS:tl.constexpr, BLOCK:tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    x = tl.load(X + i, m, 0.).to(tl.float32)
    if PASS == 0:
        out = x * x
    else:
        w = tl.load(W + i % WIDTH, m, 0.).to(tl.float32)
        if PASS == 1:
            inv = tl.load(I + i // WIDTH, m, 0.)
            out = (x * inv).to(tl.bfloat16).to(tl.float32) * w
        else:
            g = tl.load(G + i, m, 0.).to(tl.float32)
            grad = (g * w).to(tl.bfloat16).to(tl.float32)
            if PASS == 2:
                out = grad * x
            else:
                inv = tl.load(I + i // WIDTH, m, 0.)
                d = tl.load(D + i // WIDTH, m, 0.)
                out = grad * inv + (2.0 * x) * d
    tl.store(OUT+i,out,m)

def point(x,w,p,inv=None,grad=None,d=None):
    y = torch.empty_like(x, dtype=torch.float32 if p in (0,2) else x.dtype)
    with torch.cuda.device(x.device):
        _point[(triton.cdiv(x.numel(),512),)](x,w,inv,grad,d,y,x.numel(),x.shape[-1],p,512,enable_fp_fusion=False)
    return y

class RMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,eps):
        assert x.dtype==w.dtype==torch.bfloat16 and x.is_contiguous() and not w.requires_grad
        inv=torch.rsqrt(point(x,w,0).mean(-1,keepdim=True)+eps)
        ctx.save_for_backward(x,w,inv)
        return point(x,w,1,inv)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx,g):
        x,w,inv=ctx.saved_tensors
        g=g.resolve_neg().contiguous()
        a=point(x,w,2,None,g).sum(-1,keepdim=True)
        d=(a * -0.5 * inv.pow(3)) / x.shape[-1]
        return point(x,w,3,inv,g,d),None,None

def supported(x,w):
    return (x.is_cuda and x.device == w.device and x.dtype == w.dtype == torch.bfloat16
            and x.layout == w.layout == torch.strided and x.ndim in (3,4)
            and not x.is_neg() and not w.is_neg() and x.is_contiguous() and w.is_contiguous()
            and not w.requires_grad and 0 < x.numel() < 2**30
            and x.size(-1) in (128,3072) and w.shape == (x.size(-1),))

def rms(self,x):
    if not supported(x,self.weight):
        raise ValueError("Unsupported MOSS frozen RMSNorm")
    return RMS.apply(x,self.weight,self.eps)
