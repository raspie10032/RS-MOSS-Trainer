"""Model-independent, transient CUDA tensor snapshots. No global hooks.

Use a separate store per stream. The low-level Chunk API lets a training
adapter pipeline transfers and use an existing bounded pinned page pool.
This convenience interface instead owns its payloads and runs on one stream.
"""
from dataclasses import dataclass
from math import prod

import torch

from .packets import Chunk
from .tile128 import Encoder


@dataclass(frozen=True)
class TensorPacket:
    shape: tuple
    dtype: torch.dtype
    chunks: tuple
    device: torch.device
    ready: object

    @property
    def stored(self):
        return sum(p.stored for p in self.chunks)

    @property
    def nbytes(self):
        return prod(self.shape) * self.dtype.itemsize

    def __post_init__(self):
        end = 0
        for p in self.chunks:
            if p.offset != end:
                raise ValueError("overlap or gap in snapshot")
            if p.layout is not None and self.dtype != (
                torch.float16 if p.layout.fp16 else torch.bfloat16
            ):
                raise ValueError("incompatible snapshot type")
            end += p.size
        if end != self.nbytes:
            raise ValueError("incomplete snapshot")


def _host(n):
    return (torch.empty(n, dtype=torch.uint8, pin_memory=True),)


class TensorStore:
    """Snapshot dense tensor values, independent of their autograd history.

    Each packet owns at most its logical input bytes (allocator padding and
    metadata excluded). One reusable buffer serves both encode and decode.
    The caller controls total retention and the lifetime of returned packets.
    """

    def __init__(self, workspace=16 << 20, device="cuda"):
        if workspace < 256 or workspace % 256 or workspace >= 2**31:
            raise ValueError("workspace must be a multiple of 256 bytes below 2 GiB")
        self.stream = torch.cuda.current_stream(device)
        self.device = self.stream.device
        self.enc = Encoder(workspace, self.device)

    def _check(self, device):
        if device != self.device or torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("use a store on the current stream and device")

    @torch.no_grad()
    def pack(self, x, *, host=False):
        self._check(x.device)
        if x.layout != torch.strided or x.is_quantized or x.is_nested:
            raise ValueError("expected a dense CUDA tensor")
        # Snapshot logical values, never padding, strides or autograd links.
        src = x.detach().resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8)
        width = self.enc.data.numel()
        limit = (src.numel() // 256 * 256
                 if x.dtype in (torch.bfloat16, torch.float16) else 0)
        chunks = []
        allocate = _host if host else None
        for offset in range(0, limit, width):
            part = src[offset:min(limit, offset + width)]
            event = self.enc.start(part, fp16=x.dtype == torch.float16)
            data, layout = self.enc.finish(part, event)
            chunks.append(Chunk.capture(offset, part.numel(), data, layout, allocate=allocate))
        if limit < src.numel():
            chunks.append(Chunk.capture(limit, src.numel()-limit, src[limit:], None, allocate=allocate))
        return TensorPacket(tuple(x.shape), x.dtype, tuple(chunks), self.device, self.stream.record_event())

    @torch.no_grad()
    def unpack(self, packet):
        self._check(packet.device)
        self.stream.wait_event(packet.ready)
        out = torch.empty(packet.shape, dtype=packet.dtype, device=self.device)
        dst = out.reshape(-1).view(torch.uint8)
        for p in packet.chunks:
            for data in p.segments:
                if data.is_cuda:
                    data.record_stream(self.stream)
            p.restore_into(dst[p.offset:p.offset+p.size], self.enc.data)
        return out
