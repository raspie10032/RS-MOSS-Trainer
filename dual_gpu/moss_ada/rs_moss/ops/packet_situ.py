"""BF16 SiTU with a bounded, CUDA-resident lossless saved activation.

The matrix product and its gradient are dense. Only the saved [hidden, gate]
pair is compressed. Both directions decode the exact bits into LUT indices
inside the SiTU kernel. A failed encoding always uses the existing dense op.
"""
import torch
import triton
import triton.language as tl

from library import moss_training_ops as ops
from rs_packets.tile128 import _pack, _parts, TileLayout, read_bits
from .packed import _evaluate, Packed


@triton.jit
def _direct(Off, Meta, Planes, SF, Tail, Count, LUT, Y, DY, DH, DG,
            BACKWARD: tl.constexpr, BLOCK: tl.constexpr):
    # One program stays inside a complete 8192-word stripe.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    j = i + (i // 8192) * 8192
    h = read_bits(Off, Meta, Planes, SF, Tail, Count, j).to(tl.int32) * 8
    g = read_bits(Off, Meta, Planes, SF, Tail, Count, j + 8192).to(tl.int32) * 8
    _evaluate(h, g, LUT, Y, DY, DH, DG, i, j, i >= 0, BACKWARD)


def _encode(x):
    # 184 bytes of fixed fields and up to 24 exception bytes per 256 bytes
    # of BF16 input, pooled across the whole allocation. No raw-sized scratch.
    tiles = x.numel() // 128
    buf = torch.empty(tiles * 208, dtype=torch.uint8, device=x.device)
    count = torch.zeros(1, dtype=torch.int32, device=x.device)
    parts = _parts(buf, tiles, False)
    _pack[(tiles // 8,)](x.detach().view(torch.int16), *parts, count,
                         parts[-1].numel(), None, None, 8, False, num_warps=4,
                         enable_fp_fusion=False)
    exceptions = count.item()
    if exceptions > parts[-1].numel():
        return None
    layout = TileLayout(x.numel(), exceptions)
    return buf[:layout.size], layout


def _run(data, layout, dy=None):
    n = layout.words
    if layout.fp16 or n % 16384:
        raise ValueError("expected BF16 gate pairs")
    parts = layout.parts(data, n)
    back = dy is not None
    out = torch.empty((1, n // 16384, 16384 if back else 8192),
                      device=data.device, dtype=torch.bfloat16)
    if back:
        if dy.shape != out.shape[:-1] + (8192,) or dy.dtype != out.dtype or dy.device != out.device:
            raise ValueError("bad SiTU gradient")
        dy = dy.resolve_neg().contiguous()
    dh, dg = out.chunk(2, -1) if back else (None, None)
    _direct[(n // 1024,)](*parts, layout.exceptions, ops._table(data.device),
                           None if back else out, dy, dh, dg, back, 512,
                           enable_fp_fusion=False)
    return out


class _Activation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, data, layout, hits):
        ctx.save_for_backward(data)
        ctx.layout, ctx.hits = layout, hits
        return _run(data, layout)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        data, = ctx.saved_tensors
        ctx.hits["situ_direct_backward"] += 1
        with torch.cuda.device(data.device):
            return _run(data, ctx.layout, dy), None, None, None


def activate(x, hits):
    if not (x.ndim == 3 and x.shape[0] == 1 and x.shape[-1] == 16384
            and x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()
            and not x.is_neg() and 0 < x.numel() < 2**30):
        raise ValueError("expected a contiguous MOSS BF16 FFN projection")
    with torch.cuda.device(x.device):
        packet = _encode(x)
        if packet is None:
            hits["situ_dense_fallback"] += 1
            return Packed.apply(x)
        data, layout = packet
        hits["situ_direct_forward"] += 1
        hits["situ_input_bytes"] += x.nbytes
        hits["situ_packet_bytes"] += data.nbytes
        hits["situ_storage_bytes"] += data.untyped_storage().nbytes()
        return _Activation.apply(x, data, layout, hits)
