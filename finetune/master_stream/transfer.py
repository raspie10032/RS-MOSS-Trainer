"""Bounded lookahead for offloaded masters. Predictions affect transfer order only."""
from collections import deque
import torch
from .codec import packed_bytes


class MasterTransfers:
    def __init__(self, params, depth=1, *, raw=False):
        if not 1 <= depth <= 6:
            raise ValueError("Expected 1 to 6 prefetched tensors")
        self.depth = depth
        # Use a single allocation so the host allocator doesn't round up hundreds of buffers.
        self.device = next(iter(params.values())).device
        sizes = {name: p.numel() if raw else packed_bytes(p.numel()) for name, p in params.items()}
        slab = torch.empty(sum(sizes.values()), dtype=torch.float32 if raw else torch.uint8, device="cpu", pin_memory=True)
        self.host = dict(zip(sizes, slab.split(list(sizes.values())), strict=True))
        if raw:
            self.host = {k: t.view(params[k].shape) for k, t in self.host.items()}
        self.outgoing = torch.cuda.Stream(device=self.device)
        self.incoming = torch.cuda.Stream(device=self.device)
        self.order = []
        self.successor = {}
        self.pending = deque()
        self.prefetched = {}

    def _upload(self, name, device):
        return self.host[name].to(device, non_blocking=True)

    def _download(self, name, value):
        self.host[name].copy_(value, non_blocking=True)

    def store(self, name, value):
        if name in self.order:
            raise RuntimeError("Duplicate write before transfer barrier")
        # A replacement can arrive without a read (for example when seeding).
        if name in self.prefetched:
            _, ready = self.prefetched.pop(name)
            self.outgoing.wait_event(ready)
        dst = self.host[name]
        if dst.shape != value.shape or dst.dtype != value.dtype:
            raise ValueError("Unexpected master buffer")
        if len(self.pending) >= self.depth + 1:
            self.pending.popleft().synchronize()
        self.outgoing.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.outgoing):
            self._download(name, value)
            value.record_stream(self.outgoing)
            self.pending.append(self.outgoing.record_event())
        self.order.append(name)
        return dst

    def load(self, name, device):
        return self.acquire(self.request(name, device, async_miss=False))

    def request(self, name, device, *, async_miss=True):
        # Host masters have all been committed at the previous step boundary.
        if name in self.prefetched:
            ticket = self.prefetched.pop(name)
        elif async_miss:
            with torch.cuda.stream(self.incoming):
                ticket = self._upload(name, device), self.incoming.record_event()
        else:
            ticket = self._upload(name, device), None
        # Allocate on the incoming stream so DMA need not wait for compute.
        # acquire() records the consumer before it can drop the buffer.
        next_name = self.successor.get(name)
        while next_name is not None and len(self.prefetched) < self.depth:
            if next_name not in self.prefetched and next_name not in self.order:
                with torch.cuda.stream(self.incoming):
                    buf = self._upload(next_name, device)
                    self.prefetched[next_name] = (buf, self.incoming.record_event())
            next_name = self.successor.get(next_name)
        return ticket

    def acquire(self, ticket):
        result, ready = ticket
        if ready is not None:
            current = torch.cuda.current_stream(self.device)
            current.wait_event(ready)
            result.record_stream(current)
        return result

    def finish(self, learn=True):
        self.outgoing.synchronize()
        self.incoming.synchronize()
        self.prefetched.clear()
        self.pending.clear()
        self.successor = dict(zip(self.order, self.order[1:])) if learn else {}
        self.order.clear()
