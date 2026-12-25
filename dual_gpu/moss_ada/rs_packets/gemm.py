"""Experimental frozen BF16 forward. A linear checkpoint and a live LoRA sum.

No autograd registration, implicit dispatch or changes to torch.mm. Each plan
borrows the encoder scratch until its next call. Use on one CUDA stream only.
"""
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from .tile128 import Encoder, TileLayout, _emit, _parts, read_bits


@dataclass(frozen=True)
class Weight:
    """A contiguous [out, in] BF16 slice inside one tile128 packet."""
    data: torch.Tensor
    layout: TileLayout
    n: int
    k: int
    offset: int = 0  # words

    def parts(self):
        if (not isinstance(self.layout, TileLayout) or self.layout.fp16 or
                min(self.n, self.k) <= 0 or self.n % 128 or self.k % 128 or
                self.offset < 0 or self.offset % 128 or
                self.offset + self.n * self.k > self.layout.words):
            raise ValueError("expected an aligned frozen BF16 weight in a tile128 packet")
        return self.layout.parts(self.data, self.layout.words)

    @classmethod
    @torch.no_grad()
    def pack(cls, w):
        if (not w.is_cuda or w.ndim != 2 or w.dtype != torch.bfloat16 or
                w.requires_grad or not w.is_contiguous() or w.is_neg() or
                w.size(0) % 128 or w.size(1) % 128):
            raise ValueError("expected contiguous frozen BF16 weight, both dimensions multiples of 128")
        enc = Encoder(w.nbytes, w.device)
        p, layout = enc.finish(w, enc.start(w))
        if layout is None:
            raise ValueError("incompressible weights must stay on the ordinary dense route")
        return cls(torch.nn.functional.pad(p, (0,p.numel() % 2))[:p.numel()], layout, *w.shape)


@triton.jit
def _byte(Ptr, idx, valid=None):
    src = Ptr.to(tl.pointer_type(tl.uint16)) + idx // 2
    if valid is not None:
        pair = tl.load(src, valid, 0).to(tl.int32)
    else:
        pair = tl.load(src).to(tl.int32)
    return (pair >> ((idx % 2) * 8)) & 255


@triton.jit
def _wide_bits(Off, Meta, Planes, SF, Tail, Count, idx):
    """Use 16-bit loads to preserve the dense BF16 MMA operand layout."""
    tile = idx // 128
    part = idx // 32
    lane = idx % 32
    start = 3 * part
    a = tl.load(Planes + start).to(tl.uint32)
    b = tl.load(Planes + start + 1).to(tl.uint32)
    c = tl.load(Planes + start + 2).to(tl.uint32)
    code = ((a >> lane) & 1) | (((b >> lane) & 1) << 1) | (((c >> lane) & 1) << 2)
    mask = (a & b & c) & ((1 << lane) - 1).to(tl.uint32)
    rank = tl.inline_asm_elementwise("popc.b32 $0, $1;", constraints="=r,r",
                                     args=[mask], dtype=tl.int32, is_pure=True, pack=1)
    base = _byte(Meta, tile * 4)
    prefix = tl.where(part % 4 != 0, _byte(Meta, part), 0)
    pos = tl.load(Off + tile) + prefix + rank
    esc = _byte(Tail, pos, (code == 7) & (pos >= 0) & (pos < Count))
    exp = tl.where(code == 7, esc, base + code.to(tl.int32))
    sf = _byte(SF, idx)
    word = ((sf & 128) << 8) | (sf & 127)
    return (word | (exp << 7)).to(tl.uint16)


@triton.jit
def _direct(X, WOff, WMeta, WPlanes, WSF, WTail, Count, Start,
            Delta, Y, Off, Meta, Planes, SF, Tail, Counter, Capacity,
            M, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
            Dense=None):
    # The CTAs along M see the same N x K weight panel. Decode each K
    # fragment in the GEMM, with no dense weight or projection workspace.
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    c = tl.program_id(1) * 128 + tl.arange(0, 128)
    acc = tl.full((BM, 128), 0., tl.float32)
    for j in range(0, K // BK):
        k = j * BK + tl.arange(0, BK)
        a = tl.load(X + r[:, None] * K + k[None, :], r[:, None] < M, 0.)
        idx = k[:, None] + c[None, :] * K
        if Dense is None:
            bits = _wide_bits(WOff, WMeta, WPlanes, WSF, WTail, Count, Start + idx)
            b = bits.to(tl.bfloat16, bitcast=True)
        else:
            # Matched control: same dot and epilogue, decode once before launch.
            b = tl.load(Dense + idx)
        acc = tl.dot(a, b, acc)
    valid = r < M
    base = tl.where(valid[:, None], acc, 0.).to(tl.bfloat16)
    idx = r[:, None] * N + c[None, :]
    delta = tl.load(Delta + idx, valid[:, None], 0.).to(tl.float32)
    tl.store(Y + idx, base.to(tl.float32) + delta, valid[:, None])
    tile = r * (N // 128) + tl.program_id(1)
    _emit(base.to(tl.uint16, bitcast=True).to(tl.int32), tile, Off, Meta, Planes,
          SF, Tail, Counter, Capacity, BM, False, valid)


@triton.jit
def _panel(Off, Meta, Planes, SF, Tail, Count, Start, W, B: tl.constexpr):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    bits = read_bits(Off, Meta, Planes, SF, Tail, Count, Start + idx)
    tl.store(W + idx, bits.to(tl.bfloat16, bitcast=True))


@triton.jit
def _encode_panel(Base, Delta, Y, Off, Meta, Planes, SF, Tail, Counter, Capacity,
                  Start, N: tl.constexpr, Width: tl.constexpr, G: tl.constexpr):
    # Local column panels are scattered to one global packet, so the usual
    # decode + rotary/LoRA consumers need no special striped representation.
    local = tl.program_id(0) * G + tl.arange(0, G)
    tile = (local // (Width // 128)) * (N // 128) + Start + local % (Width // 128)
    col = tl.arange(0, 128)
    idx = tile[:, None] * 128 + col[None, :]
    base = tl.load(Base + local[:, None] * 128 + col[None, :])
    tl.store(Y + idx, base.to(tl.float32) + tl.load(Delta + idx).to(tl.float32))
    _emit(base.to(tl.uint16, bitcast=True).to(tl.int32), tile, Off, Meta, Planes,
          SF, Tail, Counter, Capacity, G)


class Projection:
    """Reusable benchmark plan. 'rows' reuses the live output as GEMM scratch."""
    def __init__(self, m, w, *, mode='direct', spec=(32, 32, 4, 1), width=0, overlap=False):
        self.stream = torch.cuda.current_stream(w.data.device)
        self.parts = w.parts()
        # Pair loads require one accessible byte after an odd-length tail.
        # External packets may have been copied to exact-sized allocations.
        self.tail_copy = None
        if mode == "direct" and w.layout.exceptions % 2:
            end = w.data.storage_offset() + w.data.numel()
            if end == w.data.untyped_storage().nbytes():
                self.tail_copy = torch.nn.functional.pad(self.parts[-1], (0, 1))
                self.parts = (*self.parts[:-1], self.tail_copy)
        self.mode, self.spec = mode, spec
        self.m, self.w = m, w
        self.width = width or (m if mode == 'rows' else w.n)
        if (not 0 < m * w.n < 2**30 or m * w.k >= 2**30 or
                self.width <= 0 or (mode != 'rows' and (self.width % 128 or w.n % self.width)) or
                mode not in ('direct', 'once', 'panel', 'rows') or
                (mode in ('direct', 'once') and (width or overlap))):
            raise ValueError("invalid BF16 GEMM plan")
        bm, bk, warps, stages = spec
        if (bm not in (16,32,64,128) or bk not in (16,32,64,128) or
                warps not in (2,4,8) or not 1 <= stages <= 5):
            raise ValueError("invalid direct kernel configuration")
        self.enc = Encoder(m * w.n * 2, w.data.device)
        self.out = torch.empty((m,w.n), device=w.data.device, dtype=torch.bfloat16)
        self.side = torch.cuda.Stream(device=w.data.device) if overlap else None
        self.base = self.weight = None
        if mode in ('rows', 'once'):
            self.weight = self.out.new_empty(w.n,w.k)
        elif mode == 'panel':
            self.weight = self.out.new_empty(self.width, w.k)
            self.base = self.out.new_empty(2 if overlap else 1, m, self.width)

    @property
    def workspace(self):
        return sum(t.nbytes for t in (self.weight,self.base,self.tail_copy) if t is not None)

    def _panels(self, x, delta, args):
        w, width = self.w, self.width
        segment = width * w.k
        nt = self.m * width // 128
        group = 8 if nt % 8 == 0 else (4 if nt % 4 == 0 else 1)
        side = self.side or self.stream
        pending = [None] * len(self.base)
        try:
            for j, start in enumerate(range(0, w.n, width)):
                slot = j % len(self.base)
                _panel[(segment//1024,)](*self.parts, w.layout.exceptions,
                                        w.offset + start*w.k, self.weight, 1024)
                if pending[slot] is not None:
                    self.stream.wait_event(pending[slot])
                buf = self.base[slot]
                torch.mm(x, self.weight.t(), out=buf)
                if self.side:
                    side.wait_stream(self.stream)
                with torch.cuda.stream(side):
                    _encode_panel[(nt//group,)](buf, delta, self.out, *args, start//128,
                                                w.n, width, group, num_warps=4 if group>=4 else 1,
                                                enable_fp_fusion=False)
                    if self.side:
                        pending[slot] = side.record_event()
        finally:
            if self.side:
                self.stream.wait_stream(side)

    def _rows(self, x, delta, args):
        # In-place addition is safe because every CTA owns disjoint indices.
        # A whole output row is a multiple of 128 BF16s. No row shares a tile.
        w = self.w
        _panel[(w.n*w.k//1024,)](*self.parts, w.layout.exceptions, w.offset, self.weight, 1024)
        side = self.side or self.stream
        try:
            for start in range(0, self.m, self.width):
                end = min(self.m, start+self.width)
                buf = self.out[start:end]
                torch.mm(x[start:end], self.weight.t(), out=buf)
                if self.side:
                    side.wait_stream(self.stream)
                nt = (end-start) * (w.n//128)
                group = 8 if nt % 8 == 0 else (4 if nt % 4 == 0 else 1)
                with torch.cuda.stream(side):
                    _encode_panel[(nt//group,)](buf, delta, self.out, *args,
                                                start*(w.n//128), w.n, w.n, group,
                                                num_warps=4 if group>=4 else 1,
                                                enable_fp_fusion=False)
        finally:
            if self.side:
                self.stream.wait_stream(side)

    @torch.no_grad()
    def run(self, x, delta):
        """Returns borrowed (packet bytes, layout, post-add output)."""
        w, enc = self.w, self.enc
        if (x.shape != (self.m,w.k) or delta.shape != self.out.shape or
                torch.cuda.current_stream(w.data.device) != self.stream or
                not all(t.is_contiguous() and t.dtype == torch.bfloat16 and
                        t.device == w.data.device and not t.is_neg() for t in (x,delta))):
            raise ValueError("expected BF16 matrices on the plan's stream")
        tiles = self.m * w.n // 128
        enc.count.zero_()
        args = (*_parts(enc.data, tiles, False), enc.count, tiles * 72)
        with torch.cuda.device(w.data.device):
            if self.mode in ('direct', 'once'):
                bm, bk, warps, stages = self.spec
                if self.mode == 'once':
                    _panel[(w.n*w.k//1024,)](*self.parts, w.layout.exceptions, w.offset, self.weight, 1024)
                _direct[(triton.cdiv(self.m,bm), w.n//128)](
                    x, *self.parts, w.layout.exceptions, w.offset, delta, self.out, *args,
                    self.m, w.n, w.k, bm, bk, self.weight, num_warps=warps, num_stages=stages,
                    enable_fp_fusion=False)
            elif self.mode == 'rows':
                self._rows(x, delta, args)
            else:
                self._panels(x, delta, args)
            enc.length.copy_(enc.count, non_blocking=True)
            self.stream.synchronize()
            layout = TileLayout(self.m*w.n, enc.length.item())
            if layout.size >= enc.data.numel():
                # No original dense base exists. Recompute on the ordinary
                # path instead of returning an incomplete exception tail.
                full = self.out.new_empty(w.n, w.k)
                _panel[(w.n*w.k//1024,)](*self.parts, w.layout.exceptions, w.offset, full, 1024)
                base = enc.data.view(torch.bfloat16).view_as(self.out)
                torch.mm(x, full.t(), out=base)
                torch.add(base, delta, out=self.out)
                return enc.data, None, self.out
            return enc.data[:layout.size], layout, self.out
