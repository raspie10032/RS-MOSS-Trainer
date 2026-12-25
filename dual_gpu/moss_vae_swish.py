"""FLUX.2 encoder GroupNorm temporaries, single-pass FP32 Swish."""
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _swish(X, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + i, i < n, other=0.)
    # Preserve the rounding of x * sigmoid(x), including the reciprocal.
    y = x * tl.div_rn(1., 1. + libdevice.exp(-x))
    tl.store(X + i, y, i < n)


def swish(x):
    _swish[(triton.cdiv(x.numel(), 1024),)](x, x.numel(), 1024, enable_fp_fusion=False)
    return x
