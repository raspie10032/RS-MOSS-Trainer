"""Optional training-only CUDA kernels for MOSS-Image BF16 LoRA."""
from functools import lru_cache
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _bf(x):
    # Stop fusion across every PyTorch BF16 tensor boundary.
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _situ(H, G, LUT, Y, DY, DH, DG, N, STRIPE: tl.constexpr, BACKWARD: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    j = i + (i // STRIPE) * STRIPE if STRIPE > 0 else i
    h = tl.load(H + j, m, 0.).to(tl.uint16, bitcast=True).to(tl.int32) * 8
    g = tl.load(G + j, m, 0.).to(tl.uint16, bitcast=True).to(tl.int32) * 8
    b = tl.load(LUT + h).to(tl.float32)
    c = tl.load(LUT + g + 1).to(tl.float32)
    if BACKWARD:
        dy = tl.load(DY + i, m, 0.).to(tl.float32)
        h_prime = tl.load(LUT + h + 2).to(tl.float32)
        g_prime = tl.load(LUT + g + 3).to(tl.float32)
        a = tl.load(LUT + g + 4).to(tl.float32)
        s = tl.load(LUT + g + 5).to(tl.float32)
        s_inv = tl.load(LUT + g + 6).to(tl.float32)
        db = _bf(dy * c)
        dc = _bf(dy * b)
        # ATen sigmoid_backward uses (dy * (1 - sigmoid)) * sigmoid.
        ds = _bf(_bf(_bf(dc * a) * s_inv) * s)
        dt = _bf(_bf(_bf(_bf(dc * s) * 4.) * g_prime) * 0.25)
        tl.store(DH + i, _bf(_bf(db * 25.) * h_prime) * 0.04, m)
        tl.store(DG + i, ds + dt, m)
    else:
        tl.store(Y + i, b * c, m)


@lru_cache(maxsize=4)
def _table(device):
    # BF16 has 65536 bit patterns. Compute tanh/sigmoid with the same ATen
    # operators on this GPU. No approximation or substitution of derivatives.
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        x = torch.arange(65536, device=device, dtype=torch.int32).short().view(torch.bfloat16)
        h = torch.tanh(x / 25.)
        g = torch.tanh(x / 4.)
        s = torch.sigmoid(x)
        a = 4. * g
        one = torch.ones_like(x)
        return torch.stack((25. * h, a * s, one - h * h, one - g * g, a, s, one - s, one), -1)


class _SiTU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, g):
        ctx.save_for_backward(h, g)
        ctx.stripe = 0 if h.is_contiguous() else h.size(-1)
        y = torch.empty_like(h, memory_format=torch.contiguous_format)
        n = h.numel()
        _situ[(triton.cdiv(n, 512),)](h, g, _table(h.device), y, None, None, None, n, ctx.stripe, False, 512, enable_fp_fusion=False)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        h, g = ctx.saved_tensors
        n = h.numel()
        dh = torch.empty_like(h, memory_format=torch.contiguous_format)
        dg = torch.empty_like(g, memory_format=torch.contiguous_format)
        with torch.cuda.device(h.device):
            _situ[(triton.cdiv(n, 512),)](
                h, g, _table(h.device), None, dy.resolve_neg().contiguous(), dh, dg, n, ctx.stripe, True, 512,
                enable_fp_fusion=False,
            )
        return dh, dg


def situ(h, g):
    with torch.cuda.device(h.device):
        return _SiTU.apply(h, g)


@triton.jit
def _rotate(X, R, Y, N, HEADS: tl.constexpr, D: tl.constexpr, BACKWARD: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    col = i % (D // 2)
    x = i // (D // 2) * D + col
    r = i // (D // 2 * HEADS) * D + col
    a = tl.load(X + x, m, 0.).to(tl.float32)
    b = tl.load(X + x + D // 2, m, 0.).to(tl.float32)
    s = tl.load(R + r, m, 0.).to(tl.float32)
    c = tl.load(R + r + D // 2, m, 0.).to(tl.float32)
    if BACKWARD:
        left = _bf(a * c) + _bf(b * s)
        right = _bf(b * c) - _bf(a * s)
    else:
        left = _bf(a * c) + _bf((-b) * s)
        right = _bf(b * c) + _bf(a * s)
    tl.store(Y + x, left, m)
    tl.store(Y + x + D // 2, right, m)


def _rot(x, rope, reverse):
    y = torch.empty_like(x)
    n = x.numel() // 2
    with torch.cuda.device(x.device):
        _rotate[(triton.cdiv(n, 512),)](x, rope, y, n, x.size(-2), x.size(-1), reverse, 512, enable_fp_fusion=False)
    return y


class _RoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, rope):
        ctx.save_for_backward(rope)
        return _rot(x, rope, False)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        return _rot(grad.resolve_neg().contiguous(), ctx.saved_tensors[0], True), None


rotate = _RoPE.apply


def _bf16(x, y):
    return (x.is_cuda and x.device == y.device and x.dtype == y.dtype == torch.bfloat16
            and not x.is_neg() and not y.is_neg() and x.layout == y.layout == torch.strided and 0 < x.numel() < 2**30)


def can_fuse_situ(h, g):
    if not _bf16(h, g) or h.shape != g.shape or h.stride() != g.stride():
        return False
    if h.is_contiguous():
        return True
    if h.ndim != 3:
        return False
    # ffn_up_gate(...).chunk(2, -1): views into the same projection, with a row gap.
    _, length, width = h.shape
    return h.stride() == (length * width * 2, width * 2, 1)


def can_fuse_rope(x, rope):
    return (_bf16(x, rope) and not rope.requires_grad and x.ndim == 4 and x.size(-1) == 128
            and rope.shape == (x.size(0), x.size(1), 128) and x.is_contiguous() and rope.is_contiguous())


def check_kernels(device, eager_situ, eager_rope):
    """Before starting training, compare both directions on the selected device.
    No optimizer state, input data or global RNG is touched.
    """
    def check(label, ref, fast, inputs, dy):
        a, b = ref(*inputs), fast(*inputs)
        grads = [t for t in inputs if t.requires_grad]
        for x, y in zip((a, *torch.autograd.grad(a, grads, dy)), (b, *torch.autograd.grad(b, grads, dy))):
            if not torch.equal(x.view(torch.int16), y.view(torch.int16)):
                raise RuntimeError(f"MOSS {label} BF16 kernel preflight failed; disable --moss_boost")

    with torch.cuda.device(device), torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        def data(*shape):
            values = torch.arange(math.prod(shape), dtype=torch.int32, device=device)
            return (((values * 97) % 2047 - 1023).float() / 119).bfloat16().reshape(shape)

        pair = data(2, 13, 16384).requires_grad_()
        check("SiTU", eager_situ, situ, pair.chunk(2, -1), data(2, 13, 8192))
        x = data(2, 13, 24, 128).requires_grad_()
        check("RoPE", eager_rope, rotate, (x, data(2, 13, 128)), data(*x.shape))
