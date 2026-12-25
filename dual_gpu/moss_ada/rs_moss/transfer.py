"""Stream immutable projection weights and activation packets."""
from time import perf_counter
import torch
from . import staging
from .packets import Chunk, account, codec_name, encoder


class Weights:
    def __init__(self, model, routes):
        self.off = off = model.offloader
        self.format = codec_name()
        if (not off.use_pinned_memory or off.B != 2 or off.debug or off.forward_only or
                not off.supports_backward or not off.cpu_flat or type(off.copier).__name__ != '_DirectCopier'):
            raise RuntimeError("requires the frozen, pinned two-slot training offloader")
        self.engine = off.copier
        self.old = self.engine.submit
        self.cache = {}
        self.summary = {}
        self.enabled = False
        self.residency = None
        if routes in ('w', 'b'):
            self.prepare()

    @torch.no_grad()
    def prepare(self):
        off = self.off
        t = perf_counter()
        self.engine.sync()
        size = off.ring_flat[0].numel()
        if staging.available() < (12 << 30) + off.S * (1 << (size-1).bit_length()):
            raise MemoryError("insufficient host margin for comparison cache")
        enc = encoder(size, off.device, self.format)
        temp = torch.empty_like(off.ring_flat[0])
        check = torch.empty_like(temp)
        for key, src in off.cpu_flat.items():
            if not (src.is_pinned() and src.numel()==size and src.dtype==torch.uint8
                    and all(p.dtype==torch.bfloat16 and not p.requires_grad for p in off.cpu_master[key])):
                raise ValueError('expected frozen BF16 masters')
            temp.copy_(src, non_blocking=True)
            data, layout = enc.finish(temp, enc.start(temp))
            if layout is None:
                continue
            chunk = Chunk.capture(0, size, data, layout, allocate=lambda n:
                                  (torch.empty(n, dtype=torch.uint8, pin_memory=True),))
            chunk.restore_into(check, enc.data)
            if not torch.equal(check,temp):
                raise RuntimeError(('weight byte mismatch', key))
            self.cache[key] = (chunk, src, src._version)
        self.tmp = enc.data
        self.summary.update(weight_cache_bytes=sum(z[0].stored for z in self.cache.values()),
                            raw_weight_bytes=size*off.S, prepared=len(self.cache),
                            init_seconds=perf_counter()-t)
        print('PREFLIGHT', self.summary, flush=True)

    def submit(self, key, dst_flat, src_flat, gate_event=None):
        if self.residency is not None:
            return self.residency.submit(key, dst_flat, src_flat, gate_event)
        return self.transfer(key, dst_flat, src_flat, gate_event)

    def transfer(self, key, dst_flat, src_flat, gate_event=None):
        self.row['w_calls'] += 1
        self.row['w_raw'] += src_flat.numel()
        if not self.enabled or key not in self.cache:
            self.row['w_sent'] += src_flat.numel()
            account(self.row, 'weights', src_flat.numel(), src_flat.numel(), False)
            return self.old(key, dst_flat, src_flat, gate_event)
        chunk, src, version = self.cache[key]
        if src is not src_flat or version != src._version:
            raise RuntimeError('frozen master changed')
        engine = self.engine
        self.row['w_sent'] += chunk.stored
        account(self.row, 'weights', chunk.size, chunk.stored, True)
        with torch.cuda.stream(engine.copy_stream):
            if gate_event is not None:
                engine.copy_stream.wait_event(gate_event)
            chunk.restore_into(dst_flat, self.tmp)
            engine._events[key] = engine.copy_stream.record_event()

    def start(self, store, route):
        self.row = dict(route=route, packet_format=self.format, w_raw=0, w_sent=0, w_calls=0, a_raw=0, a_sent=0, a_calls=0, a_fallback=0)
        self.enabled = route in ('w', 'b')
        store.row = self.row
        return self.row
