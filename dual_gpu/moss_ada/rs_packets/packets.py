"""Ephemeral BF16 packet boundary for frozen weights and training checkpoints.

The producer owns the scratch view up to the next start on its stream. The
layout travels with the payload, so consumers never consult the current
policy to interpret bytes. A missing layout always denotes the original bits.
"""
from dataclasses import dataclass
import torch

from . import planes, tile128
from .planes import raw


def encoder(size, device, name):
    if name == "tile128":
        return tile128.Encoder(size, device)
    if name == "planes":
        return planes.Encoder(size, device)
    raise ValueError("unsupported BF16 packet encoder")


def restore(data, layout, dst, *, delta=None):
    if isinstance(layout, tile128.TileLayout):
        tile128.restore(data, layout, dst, delta)
    elif delta is None:
        planes.restore(data, layout, dst)
    else:
        raise ValueError("inline BF16 addition requires tile128")


def account(row, kind, size, stored, compressed):
    """Count each stored object once, independently of the bus counters."""
    if not 0 < stored <= size:
        raise RuntimeError("invalid checkpoint size")
    bucket = row.setdefault('payloads', {}).setdefault(
        kind, dict(items=0, raw=0, stored=0, compressed=0))
    bucket['items'] += 1
    bucket['raw'] += size
    bucket['stored'] += stored
    bucket['compressed'] += int(compressed)


@dataclass(frozen=True)
class Chunk:
    """A byte range and its physical segments on one device, raw or encoded."""
    offset: int
    size: int
    segments: tuple
    layout: object

    def __post_init__(self):
        if (self.offset < 0 or self.size <= 0 or not self.segments or
                any(part.dtype != torch.uint8 or part.ndim != 1 or not part.is_contiguous()
                    or not part.numel() or part.device != self.segments[0].device
                    for part in self.segments)):
            raise ValueError("invalid storage segments")
        if self.layout is None:
            expected = self.size
        elif isinstance(self.layout, tile128.TileLayout):
            expected = self.layout.size
            if self.layout.words * 2 != self.size:
                raise ValueError("invalid decoded length")
        else:
            expected = self.layout[-1][1]
        if self.stored != expected or (self.layout is not None and expected >= self.size):
            raise ValueError("packet size mismatch")

    @property
    def stored(self):
        return sum(part.numel() for part in self.segments)

    @classmethod
    def capture(cls, offset, size, data, layout, *, allocate=None):
        """Own scratch bytes locally or scatter them into a caller's page pool.

        Copies run on the caller's stream. For pinned host pages, record an
        event after the copy before reading the pages or recycling the source.
        """
        if data.dtype != torch.uint8 or data.ndim != 1 or not data.is_contiguous():
            raise ValueError("expected contiguous packet bytes")
        if allocate is None:
            return cls(offset, size, (data.clone(),), layout)
        chunk = cls(offset, size, tuple(allocate(data.numel())), layout)
        if chunk.stored != data.numel():
            raise ValueError("packet allocation mismatch")
        pos = 0
        for part in chunk.segments:
            part.copy_(data[pos:pos + part.numel()], non_blocking=True)
            pos += part.numel()
        return chunk

    def copy_to(self, dst):
        if (dst.dtype != torch.uint8 or dst.ndim != 1 or not dst.is_contiguous()
                or dst.numel() != self.stored):
            raise ValueError("invalid packet copy")
        pos = 0
        for part in self.segments:
            dst[pos:pos + part.numel()].copy_(part, non_blocking=True)
            pos += part.numel()

    def restore_into(self, dst, scratch=None):
        """Gather directly into raw outputs. Borrow scratch only for staged decode."""
        if (dst.ndim != 1 or dst.dtype != torch.uint8 or not dst.is_contiguous()
                or dst.numel() != self.size):
            raise ValueError("invalid decoded byte range")
        if self.layout is None:
            self.copy_to(dst)
            return
        if len(self.segments) == 1 and self.segments[0].device == dst.device:
            data = self.segments[0]
        else:
            if scratch is None or scratch.device != dst.device or scratch.numel() < self.stored:
                raise ValueError("insufficient decode workspace")
            data = scratch[:self.stored]
            self.copy_to(data)
        restore(data, self.layout, dst)
