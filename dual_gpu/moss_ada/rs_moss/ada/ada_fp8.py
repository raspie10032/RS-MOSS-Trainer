"""SM89 E4M3 base projections. Adapter and activation cache stay BF16."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .gb206_accel import _Packed
from .matrix206 import MatrixBank


@triton.jit
def _input(X, Gate, i, N, K: tl.constexpr):
    x = tl.load(X + i, i < N, other=0.).to(tl.float32)
    if Gate is not None:
        # Re-read the small gate instead of materializing the gated tensor.
        g = tl.load(Gate + i % K).to(tl.float32)
        x = tl.where(i < N, (x * g).to(tl.bfloat16).to(tl.float32), 0.)
    return x


@triton.jit
def _maximum(X, Gate, Peaks, N, K: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = _input(X, Gate, i, N, K)
    # Magnitude bits sort all NaNs above infinity, including negative NaNs.
    bits = x.to(tl.int32, bitcast=True) & 0x7fffffff
    tl.store(Peaks + tl.program_id(0), tl.max(bits, 0))


@triton.jit
def _scale(Peaks, Scale, Bad, N, B: tl.constexpr):
    i = tl.arange(0, B)
    bits = tl.max(tl.load(Peaks + i, i < N, other=0), 0)
    if bits >= 0x7f800000:
        tl.atomic_or(Bad, 1)
    peak = bits.to(tl.float32, bitcast=True)
    tl.store(Scale, tl.exp2(tl.ceil(tl.log2(tl.maximum(peak, 1.e-30) / 448.))))


@triton.jit
def _convert(X, Gate, Out, Scale, Z, Factor: tl.constexpr, N, M, K: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = _input(X, Gate, i, N, K)
    if Z is not None:
        tl.store(Z + i, x * Factor, i < N)
    tl.store(Out + i, tl.clamp(x * (1.0 / tl.load(Scale)), -448., 448.), i < M)


def encode(x, bad, *, gate=None, z=None, factor=1., peaks=None):
    x = x.contiguous()
    n, k = x.shape
    if gate is not None and (gate.shape != (1, k) or gate.device != x.device
                             or gate.dtype != x.dtype or not gate.is_contiguous() or gate.is_neg()):
        raise ValueError('invalid Ada gate')
    if z is not None and (z.shape != x.shape or z.device != x.device
                          or z.dtype != x.dtype or not z.is_contiguous() or z.is_neg()):
        raise ValueError('invalid Ada gradient buffer')
    out = torch.empty((triton.cdiv(n, 16)*16, k), device=x.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty(1, device=x.device, dtype=torch.float32)
    width = k if gate is not None else 1
    if peaks is None:
        count = triton.cdiv(x.numel(), 4096)
        peaks = torch.empty(count, device=x.device, dtype=torch.int32)
        _maximum[(count,)](x, gate, peaks, x.numel(), width, 4096)
    else:
        count = peaks.numel()
        if (gate is not None or peaks.device != x.device or peaks.dtype != torch.int32
                or (peaks.shape != (triton.cdiv(n, 32)*128,) and not (k == 8192 and peaks.shape == (triton.cdiv(n,64)*64,))) or not peaks.is_contiguous()):
            raise ValueError("invalid Ada SiTU peaks")
    _scale[(1,)](peaks, scale, bad, count, triton.next_power_of_2(count))
    _convert[(triton.cdiv(out.numel(), 2048),)](
        x, gate, out, scale, z, float(factor), x.numel(), out.numel(), width, 2048)
    return _Packed(out, scale)


def product(a, w):
    per = F.ScalingType.TensorWise
    return F.scaled_mm(a.values, w.values.T, a.scales, per, w.scales, per,
                       output_dtype=torch.bfloat16, use_fast_accum=False)


class AdaProjection:
    request = mode = 'ada-fp8'
    transport8 = False
    direct = None
    bad = None

    def __init__(self):
        self.stats = {}
        self.weights = {}

    def reserve(self, n, budget, host, layout, *, prefer_activations):
        self.stats = dict(mode=self.request, calls=0, products=0, accepted=0, hits=0)
        return budget - (256 << 20)

    def check_inputs(self):
        pass


class AdaBank(MatrixBank):
    ada_fp8 = True

    def gradient(self, g, scale, gate=None, *, peaks=None):
        z = None if scale == 1 and gate is None else torch.empty_like(g, memory_format=torch.contiguous_format)
        packed = encode(g, self.bad, gate=gate, z=z, factor=scale, peaks=peaks)
        self.stats['ada_grad_pack'] = self.stats.get('ada_grad_pack', 0) + 1
        return g if z is None else z, packed

    def pack(self, a, *, peaks=None):
        return encode(a, self.bad, peaks=peaks)

    def product(self, a, w):
        return product(a, w)
