"""Transient CUDA packet for BF16/FP16 bits. Each 128-word tile decodes independently.

One load per input word. A CTA reserves the exact escape count for its tiles
with one integer atomic. Offsets may vary with scheduling, restored bits and
packet lengths do not. Never serialize this process-local scratch format.
"""
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from .planes import raw


@dataclass(frozen=True)
class TileLayout:
    words: int
    exceptions: int
    fp16: bool = False

    @property
    def size(self):
        return self.words // 128 * (232 if self.fp16 else 184) + self.exceptions

    def parts(self, data, words):
        if (self.words != words or not 0 < words < 2**30 or words % 128 or
                not 0 <= self.exceptions <= words or self.size >= 2 * words or
                data.dtype != torch.uint8 or data.ndim != 1 or not data.is_cuda or
                not data.is_contiguous() or data.data_ptr() % 4 or data.numel() != self.size):
            raise ValueError("invalid tile128 packet")
        n = words // 128
        return _parts(data, n, self.fp16)


def _parts(data, n, fp16):
    split = (104 if fp16 else 56) * n
    end = split + 128 * n
    return (data[:4*n].view(torch.int32), data[4*n:8*n],
            data[8*n:split].view(torch.int32), data[split:end], data[end:])


@triton.jit
def _emit(W, Tile, Off, Meta, Planes, SF, Tail, Counter, Capacity, G: tl.constexpr,
          FP16: tl.constexpr = False, Valid=None):
    # The distribution of each attention head determines its exponent window.
    # The sign and mantissa always travel verbatim, even for signed NaNs.
    exp = (W >> 10) & 31 if FP16 else (W >> 7) & 255
    base = tl.maximum(tl.max(exp, 1) - 6, 0)
    code = tl.where(exp < base[:, None], 7, exp - base[:, None])
    part = tl.arange(0, 4)
    sub = Tile[:, None] * 4 + part[None, :]
    lanes = tl.arange(0, 32)
    c = tl.reshape(code, (G, 4, 32))
    # Binary16 needs three extra fraction bits. Only the three exponent
    # planes determine escapes, even for infinities and NaN payloads.
    planes: tl.constexpr = 6 if FP16 else 3
    fields = c
    if FP16:
        fields = c | (tl.reshape((W >> 7) & 7, (G, 4, 32)) << 3)
    # A GEMM boundary block may have invalid rows. Its caller zeros these
    # words so they contribute no escapes or writes into the variable tail.
    mask = None
    tile_mask = None
    if Valid is not None:
        mask = Valid[:, None]
        tile_mask = Valid
    for k in tl.static_range(planes):
        bits = ((fields >> k) & 1).to(tl.uint32) << lanes[None, None, :]
        tl.store(Planes + sub * planes + k, tl.sum(bits, 2, dtype=tl.uint32), mask)
    idx = Tile[:, None] * 128 + tl.arange(0, 128)[None, :]
    tl.store(SF + idx, (W & 127) | ((W >> 8) & 128), mask)
    counts = tl.sum((c == 7).to(tl.int32), 2)
    prefix = tl.cumsum(counts, 1) - counts
    tl.store(Meta + sub, tl.where(part[None, :] == 0, base[:, None], prefix), mask)
    totals = tl.sum(counts, 1)
    begin = tl.atomic_add(Counter, tl.sum(totals, 0), sem="relaxed")
    offsets = begin + tl.cumsum(totals, 0) - totals
    tl.store(Off + Tile, offsets, tile_mask)
    rank = tl.cumsum((c == 7).to(tl.int32), 2) - 1
    dst = (offsets[:, None] + prefix)[:, :, None] + rank
    # On overflow the whole packet falls back to the original buffer.
    tl.store(Tail + dst, tl.reshape(exp, (G, 4, 32)), (c == 7) & (dst < Capacity))


@triton.jit
def _pack(Src, Off, Meta, Planes, SF, Tail, Counter, Capacity, Delta, Added, G: tl.constexpr,
          FP16: tl.constexpr):
    tile = tl.program_id(0) * G + tl.arange(0, G)
    idx = tile[:, None] * 128 + tl.arange(0, 128)[None, :]
    w = tl.load(Src + idx).to(tl.uint16)
    if Delta is not None:
        x = w.to(tl.bfloat16, bitcast=True).to(tl.float32)
        tl.store(Added + idx, x + tl.load(Delta + idx).to(tl.float32))
    _emit(w.to(tl.int32), tile, Off, Meta, Planes, SF, Tail, Counter, Capacity, G, FP16)


@triton.jit
def read_bits(Off, Meta, Planes, SF, Tail, Count, idx, Words: tl.constexpr = 128,
              FP16: tl.constexpr = False):
    """Lane-local decoder, usable inside pointwise, head and tile consumers."""
    tile = idx // Words
    part = idx // 32
    lane = idx % 32
    start = (6 if FP16 else 3) * part
    a = tl.load(Planes + start).to(tl.uint32)
    b = tl.load(Planes + start + 1).to(tl.uint32)
    c = tl.load(Planes + start + 2).to(tl.uint32)
    code = ((a >> lane) & 1) | (((b >> lane) & 1) << 1) | (((c >> lane) & 1) << 2)
    mask = (a & b & c) & ((1 << lane) - 1).to(tl.uint32)
    rank = tl.inline_asm_elementwise("popc.b32 $0, $1;", constraints="=r,r",
                                     args=[mask], dtype=tl.int32, is_pure=True, pack=1)
    base = tl.load(Meta + tile * (Words // 32)).to(tl.int32)
    prefix = tl.load(Meta + part, part % (Words // 32) != 0, 0).to(tl.int32)
    pos = tl.load(Off + tile) + prefix + rank
    esc = tl.load(Tail + pos, (code == 7) & (pos >= 0) & (pos < Count), 0).to(tl.int32)
    exp = tl.where(code == 7, esc, base + code.to(tl.int32))
    sf = tl.load(SF + idx).to(tl.int32)
    word = ((sf & 128) << 8) | (sf & 127)
    if FP16:
        for k in tl.static_range(3):
            p = tl.load(Planes + start + 3 + k).to(tl.uint32)
            word = word | ((((p >> lane) & 1) << (7 + k)).to(tl.int32))
        return (word | (exp << 10)).to(tl.uint16)
    else:
        return (word | (exp << 7)).to(tl.uint16)


@triton.jit
def _restore(Off, Meta, Planes, SF, Tail, Count, Delta, Out, B: tl.constexpr, FP16: tl.constexpr):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    w = read_bits(Off, Meta, Planes, SF, Tail, Count, idx, 128, FP16)
    if Delta is None:
        tl.store(Out + idx, w.to(tl.int16, bitcast=True))
    else:
        x = w.to(tl.bfloat16, bitcast=True).to(tl.float32)
        tl.store(Out + idx, x + tl.load(Delta + idx).to(tl.float32))


def _check_add(x, y, device, size):
    if not all(t is not None and t.device == device and t.is_contiguous() and
               t.dtype == torch.bfloat16 and t.nbytes == size and not t.is_neg()
               for t in (x,y)):
        raise ValueError("expected contiguous BF16 delta and output")


def restore(data, layout, dst, delta=None):
    if layout.fp16 and (delta is not None or dst.dtype != torch.uint8):
        raise ValueError("FP16 packets require raw byte output")
    target = raw(dst)
    if data.device != target.device or target.data_ptr() % 2 or target.numel() % 256:
        raise ValueError("invalid tile128 output")
    words = target.numel() // 2
    parts = layout.parts(data, words)
    if delta is not None:
        _check_add(delta, dst, data.device, target.numel())
    out = target.view(torch.int16) if delta is None else dst
    block = 1024 if words % 1024 == 0 else 128
    with torch.cuda.device(data.device):
        _restore[(words//block,)](*parts, layout.exceptions, delta, out, block, layout.fp16,
                                  num_warps=4 if block == 1024 else 1, enable_fp_fusion=False)
    torch.autograd.graph.increment_version(target)


class Encoder:
    """Only one outstanding start per instance. Returned views borrow scratch."""
    def __init__(self, limit, device):
        if not 0 < limit < 2**31:
            raise ValueError("invalid tile128 workspace")
        self.data = torch.empty(limit, device=device, dtype=torch.uint8)
        self.count = torch.empty(1, device=device, dtype=torch.int32)
        self.length = torch.empty(1, dtype=torch.int32, pin_memory=True)
        self.pending = None

    def start(self, x, add=None, *, fp16=False):
        if self.pending is not None:
            raise RuntimeError("tile128 encoder still busy")
        if fp16 and (add is not None or x.dtype != torch.uint8):
            raise ValueError("FP16 compressor takes raw bytes without BF16 arithmetic")
        src = raw(x)
        if (src.device != self.data.device or not 0 < src.numel() <= self.data.numel()
                or src.numel() % 256 or src.data_ptr() % 2):
            raise ValueError("expected whole aligned BF16 tiles in workspace")
        n = src.numel() // 256
        data = self.data[:src.numel()]
        producer = add if callable(add) else None
        delta, added = (None, None) if add is None or producer else add
        if delta is not None:
            _check_add(delta, added, data.device, src.numel())
        off, meta, planes, sf, tail = _parts(data, n, fp16)
        g = 8 if n % 8 == 0 else 1
        with torch.cuda.device(src.device):
            self.count.zero_()
            args = (src.view(torch.int16), off, meta, planes, sf, tail, self.count, tail.numel())
            if producer is not None:
                producer(*args)
            else:
                _pack[(n//g,)](*args, delta, added, g, fp16, num_warps=4 if g == 8 else 1,
                                enable_fp_fusion=False)
            self.length.copy_(self.count, non_blocking=True)
            ready = torch.cuda.current_stream(src.device).record_event()
        self.pending = (src.data_ptr(), src.numel(), ready, fp16)
        return ready

    def finish(self, x, ready):
        if self.pending is None or self.pending[:3] != (x.data_ptr(), x.nbytes, ready):
            raise RuntimeError("stale or mismatched tile128 packet")
        ready.synchronize()
        layout = TileLayout(x.nbytes // 2, self.length.item(), self.pending[3])
        self.pending = None
        if layout.size >= x.nbytes:
            return raw(x), None
        return self.data[:layout.size], layout
