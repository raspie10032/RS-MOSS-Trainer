"""Single-pass producer for a frozen BF16 projection and MOSS rotary output.

The checkpoint packet contains the frozen base, never the LoRA correction.
The ordinary derivative receives the original post-add tensor and inverse RMS.
"""
import torch
import triton
import triton.language as tl

from rs_packets.tile128 import _emit
from .fused_norm import _parts, _round, _rotate


@triton.jit
def _encode(Src, Off, Meta, Planes, SF, Tail, Counter, Capacity,
            Delta, Weight, Rope, X, Inv, Y, Offset):
    row = tl.program_id(0) + Offset
    col = tl.arange(0, 128)
    idx = row * 128 + col
    bits = tl.load(Src + idx).to(tl.uint16)
    x = _round(bits.to(tl.bfloat16, bitcast=True).to(tl.float32)
               + tl.load(Delta + idx).to(tl.float32))
    a, b, c, d = _parts(x * x)
    inv = tl.rsqrt(tl.sum(((a+b)+c)+d, 0) * (1.0 / 128) + 1.0e-6)
    w = tl.load(Weight + col).to(tl.float32)
    out = _rotate(_round(_round(x * inv) * w), Rope, row, col, False)
    tl.store(X + idx, x)
    tl.store(Inv + row, inv)
    tl.store(Y + idx, out)
    tile = row + tl.arange(0, 1)
    _emit(bits[None, :].to(tl.int32), tile, Off, Meta, Planes, SF, Tail, Counter, Capacity, 1)


class Rotary:
    """Launch only for a single complete Q/K packet on the current stream."""
    def __init__(self, delta, weight, rope):
        if (delta.ndim != 3 or delta.shape[0] != 1 or delta.shape[2] != 3072
                or not 0 < delta.numel() < 2**29 or weight.shape != (128,)
                or rope.shape != (1, delta.shape[1], 128)
                or not delta.is_cuda or weight.requires_grad or rope.requires_grad
                or not all(t.dtype == torch.bfloat16 and t.device == delta.device
                           and t.is_contiguous() and not t.is_neg() for t in (delta, weight, rope))):
            raise ValueError('invalid rotary producer inputs')
        self.args = (delta, weight, rope)
        self.result = None

    def __call__(self, src, *packet):
        delta, _, _ = self.args
        if self.result is not None or src.device != delta.device or src.numel() != delta.numel():
            raise ValueError('rotary producer expects exactly one full projection')
        x = torch.empty_like(delta).view(1, -1, 24, 128)
        inv = delta.new_empty(x.numel() // 128, dtype=torch.float32)
        out = torch.empty_like(x)
        _encode[(inv.numel(),)](src, *packet, *self.args, x, inv, out, 0,
                                 num_warps=1, enable_fp_fusion=False)
        self.result = (x, inv, out)
