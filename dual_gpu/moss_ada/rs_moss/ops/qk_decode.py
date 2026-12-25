"""Consume a planes-flat or tile128 BF16 projection directly in the MOSS rotary kernel."""
import torch
import triton
import triton.language as tl

from rs_packets.codec import _layout
from rs_packets.tile128 import TileLayout, read_bits
from .fused_norm import _parts, _rotate, _round


@triton.jit
def _project(Offsets, Prefixes, Planes, SF, Escapes, Delta, W, R, X, Inv, Y, Count, Words: tl.constexpr):
    # One warp reduces one head,
    # following the exact FP32 reduction and BF16 boundaries in fused_norm.
    row = tl.program_id(0)
    col = tl.arange(0, 128)
    idx = row * 128 + col
    bits = read_bits(Offsets, Prefixes, Planes, SF, Escapes, Count, idx, Words)
    frozen = bits.to(tl.bfloat16, bitcast=True).to(tl.float32)
    x = _round(frozen + tl.load(Delta + idx).to(tl.float32))
    a0, a1, a2, a3 = _parts(x * x)
    total = tl.sum(((a0 + a1) + a2) + a3, 0)
    inv = tl.rsqrt(total * (1.0 / 128) + 1.0e-6)
    w = tl.load(W + col).to(tl.float32)
    out = _rotate(_round(_round(x * inv) * w), R, row, col, False)
    # x and inv are consumed by the unchanged first derivative. There is
    # no uncompressed base projection and no reread of x for this forward.
    tl.store(X + idx, x)
    tl.store(Inv + row, inv)
    tl.store(Y + idx, out)


def decode_rotary(data, layout, delta, weight, rope):
    """One whole private packet, no padding heads. Returns (post-add, inv, rotary)."""
    n = delta.numel()
    if not (delta.ndim == 3 and delta.shape[0] == 1 and delta.shape[2] == 3072
            and 0 < n < 2**29 and weight.shape == (128,) and rope.shape == (1, delta.shape[1], 128)
            and delta.is_cuda and all(t.device == delta.device and t.is_contiguous()
            and not t.is_neg() and t.dtype == torch.bfloat16 for t in (weight, delta, rope))
            and data.dtype == torch.uint8 and data.device == delta.device
            and data.ndim == 1 and data.is_contiguous() and data.data_ptr() % 4 == 0
            ):
        raise ValueError('invalid MOSS compressed Q/K input')
    if isinstance(layout, TileLayout):
        if layout.fp16:
            raise ValueError("MOSS rotary replay requires a BF16 packet")
        parts = layout.parts(data, n)
        words = 128
    else:
        if not (layout and len(layout) == 5 and layout[-1][1] == data.numel()
                and layout == _layout('planes-flat', n, layout[-1][1]-layout[-1][0])):
            raise ValueError('invalid MOSS planes-flat input')
        offsets, prefixes, planes, sf, escapes = (data[a:b] for a,b,_ in layout)
        parts = (offsets.view(torch.int32), prefixes, planes.view(torch.int32), sf, escapes)
        words = 256
    x = torch.empty_like(delta).view(1, -1, 24, 128)
    inv = delta.new_empty(n // 128, dtype=torch.float32)
    out = torch.empty_like(x)
    with torch.cuda.device(delta.device):
        _project[(n//128,)](*parts, delta, weight, rope, x, inv, out, parts[-1].numel(), words,
                            num_warps=1, enable_fp_fusion=False)
    return x, inv, out
