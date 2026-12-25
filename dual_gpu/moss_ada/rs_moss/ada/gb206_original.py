"""Opt-in FP32-output matrix multiplication for RTX 5060 Ti.

Uses only existing PyTorch operations. The default accelerates losslessly
encoded operands. Explicit precision="fp8" also quantizes ordinary finite
FP16/BF16 inputs for approximate inference with FP32 accumulation.
As with other floating-point GEMMs, accumulation order can change rounding.
"""

from dataclasses import dataclass
from functools import lru_cache
import torch
from torch.nn import functional as F


# Measured break-even sizes on the RTX 5060 Ti. A cached weight needs
# only one operand conversion, so it is useful on smaller matrices.
MIN_DIMENSION = 2048
DIRECT_MIN_OUTPUT_DIMENSION = 4096


@dataclass(frozen=True)
class _Packed:
    values: torch.Tensor
    scales: torch.Tensor


def _supported(x):
    return (
        x.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16)
        and x.ndim == 2
        and hasattr(F, "scaled_mm")
        and hasattr(F, "ScalingType")
        and hasattr(F, "SwizzleType")
        and "5060 Ti" in torch.cuda.get_device_name(x.device)
        and torch.cuda.get_device_capability(x.device) == (12, 0)
        and not torch.is_autocast_enabled("cuda")
        and not (torch.is_grad_enabled() and x.requires_grad)
    )


def _native(a, b):
    if a.is_cuda and a.dtype in (torch.float16, torch.bfloat16):
        return torch.mm(a, b, out_dtype=torch.float32)
    return torch.mm(a, b)


def _eligible(a, b, prepared=False):
    if not (_supported(a) and _supported(b)):
        return False
    if a.device != b.device or a.dtype != b.dtype or a.shape[1] != b.shape[0]:
        return False
    m, k = a.shape
    n = b.shape[1]
    minimum = MIN_DIMENSION if prepared else DIRECT_MIN_OUTPUT_DIMENSION
    return (
        min(m, n) >= minimum and k >= MIN_DIMENSION
        and m % 16 == n % 16 == k % 128 == 0
    )


def _scale_shape(rows, k):
    return ((rows + 127) // 128 * 128, (k // 32 + 3) // 4 * 4)


def _swizzle(exponents, rows, k):
    pr, pc = _scale_shape(rows, k)
    pad = torch.full((pr, pc), 127, device=exponents.device, dtype=torch.uint8)
    pad[:rows, :k // 32] = (exponents + 127).to(torch.uint8)
    return pad.reshape(pr // 128, 4, 32, pc // 4, 4).permute(
        0, 3, 2, 1, 4
    ).contiguous().view(torch.float8_e8m0fnu)


def _pack_unit(x):
    # Reject common full-precision inputs with a small round-trip first.
    sample = x[:8, :32]
    if not torch.equal(sample.to(torch.float8_e4m3fn).to(x.dtype), sample):
        return None
    rows, k = x.shape
    q = x.contiguous().to(torch.float8_e4m3fn)
    if torch.equal(q.to(x.dtype), x):
        pr, pc = _scale_shape(rows, k)
        s = torch.full((pr * pc,), 127, dtype=torch.uint8, device=x.device)
        return _Packed(q, s.view(torch.float8_e8m0fnu))
    return None


def _pack_weight(x):
    packed = _pack_unit(x)
    if packed is not None:
        return packed

    # Block scaling is slower per call, but a frozen weight can amortize its
    # preparation cost. First reject values needing more E4M3 mantissa bits.
    sample = x[:8, :32].float()
    mantissa, _ = torch.frexp(sample)
    significand = mantissa * 16
    if not bool(torch.all(torch.isfinite(sample) & (significand == significand.round()))):
        return None

    # Power-of-two block scales cover exact values outside the unscaled FP8 range.
    rows, k = x.shape
    original = x.float().reshape(rows, k // 32, 32)
    maximum = original.abs().amax(dim=-1)
    exponent = torch.where(
        maximum == 0, 0, torch.ceil(torch.log2(maximum / 448.0))
    ).clamp(-126, 126).to(torch.int32)
    scale = torch.exp2(exponent.float())
    q = (original / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    restored = q.float() * scale.unsqueeze(-1)
    if not torch.equal(restored, original):
        return None
    return _Packed(q.reshape(rows, k), _swizzle(exponent, rows, k))


def _quantize_fp8(x):
    rows, k = x.shape
    values = x.float().reshape(rows, k // 32, 32)
    maximum = values.abs().amax(dim=-1)
    exponent = torch.where(maximum == 0, 0., torch.ceil(torch.log2(maximum / 448.)))
    exponent = exponent.clamp(-126, 126).to(torch.int32)
    scaled = values * torch.exp2(-exponent.float()).unsqueeze(-1)
    q = scaled.clamp(-448., 448.).to(torch.float8_e4m3fn).reshape(rows, k)
    return q, _swizzle(exponent, rows, k), torch.isfinite(values).all()


@lru_cache(maxsize=1)
def _compiled_fp8_packer():
    # Fuse conversion, scaling and validation using the installed PyTorch
    # compiler. Compilation is lazy and amortized across repeated calls.
    return torch.compile(_quantize_fp8, fullgraph=True)


def _pack_fp8(x):
    values, scales, finite = _compiled_fp8_packer()(x)
    if not bool(finite):
        return None
    return _Packed(values, scales)


def _validate_precision(precision):
    if precision not in ("exact", "fp8"):
        raise ValueError('precision must be "exact" or "fp8"')


def _product(a, b):
    return F.scaled_mm(
        a.values,
        b.values.T,
        a.scales,
        F.ScalingType.BlockWise1x32,
        b.scales,
        F.ScalingType.BlockWise1x32,
        F.SwizzleType.SWIZZLE_32_4_4,
        F.SwizzleType.SWIZZLE_32_4_4,
        output_dtype=torch.float32,
        use_fast_accum=False,
    )


def _try_mm(a, b, precision):
    if not _eligible(a, b):
        return None
    pack = _pack_fp8 if precision == "fp8" else _pack_unit
    pa = pack(a)
    pb = pack(b.T) if pa is not None else None
    if pb is None:
        return None
    return _product(pa, pb)


def mm(a, b, *, precision="exact"):
    """Multiply two matrices, requesting FP32 output for CUDA FP16/BF16.

    precision="exact" preserves the original input values. precision="fp8"
    accepts arbitrary finite FP16/BF16 values with quantization error and
    is intended for inference workloads validated at that precision.
    """
    _validate_precision(precision)
    result = _try_mm(a, b, precision)
    return _native(a, b) if result is None else result


def linear(input, weight, bias=None, *, precision="exact"):
    """Inference drop-in for F.linear, retaining its usual output dtype.

    The bias-free fast path uses FP32 accumulation and then rounds once.
    The explicit approximate FP8 mode also supports a matching bias.
    It also accepts batched inputs (all leading dimensions are flattened).
    """
    _validate_precision(precision)
    if (
        (bias is not None and (precision == "exact" or bias.ndim != 1
                              or weight.ndim != 2 or bias.shape[0] != weight.shape[0]
                              or bias.dtype != input.dtype or bias.device != input.device
                              or (torch.is_grad_enabled() and bias.requires_grad)))
        or not input.is_contiguous()
        or input.ndim == 0 or weight.ndim != 2 or input.shape[-1] != weight.shape[1]
        or input.shape[-1] == 0
    ):
        return F.linear(input, weight, bias)
    flat = input.reshape(-1, input.shape[-1])
    output = _try_mm(flat, weight.T, precision)
    if output is None:
        return F.linear(input, weight, bias)
    if bias is not None:
        output = output + bias.float()
    return output.to(input.dtype).reshape(*input.shape[:-1], weight.shape[0])


class PreparedWeight:
    """Reusable snapshot of a frozen 2D right operand for inference.

    Call prepare_weight again after changing the original weights. The
    snapshot owns its tensor, so successive calls never use stale encodings.
    """

    def __init__(self, weight, *, precision="exact"):
        _validate_precision(precision)
        if weight.ndim != 2 or weight.requires_grad:
            raise ValueError("prepare_weight requires a frozen 2D tensor")
        self._weight = weight.detach().T.clone(memory_format=torch.contiguous_format).T
        self._precision = precision
        n, k = weight.shape[1], weight.shape[0]
        pack = _pack_fp8 if precision == "fp8" else _pack_weight
        self._packed = (
            pack(self._weight.T)
            if _supported(self._weight) and min(n, k) >= MIN_DIMENSION
            and n % 16 == k % 128 == 0
            else None
        )

    @property
    def accelerated(self):
        """Whether the weight was encoded for the selected precision."""
        return self._packed is not None

    def __call__(self, a):
        if self._packed is None or not _eligible(a, self._weight, prepared=True):
            return _native(a, self._weight)
        pack = _pack_fp8 if self._precision == "fp8" else _pack_unit
        pa = pack(a)
        if pa is None:
            return _native(a, self._weight)
        return _product(pa, self._packed)


def prepare_weight(weight, *, precision="exact"):
    """Prepare a fixed right operand (shape K × N) for repeated calls."""
    return PreparedWeight(weight, precision=precision)
