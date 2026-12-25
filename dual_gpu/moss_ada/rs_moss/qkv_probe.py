"""Diagnostic only. Measure real frozen Q/K/V outputs before LoRA addition."""
import torch
from torch.utils._python_dispatch import _disable_current_modes
from .planes import Encoder, raw, restore


@torch.no_grad()
def measure(store, i, key, args, t):
    with _disable_current_modes(), torch.autocast('cuda', enabled=False):
        # A separate workspace avoids modifying the activation encoder's pending packet.
        size = t.nbytes
        if not hasattr(store, '_probe_enc') or store._probe_enc.data.numel() < size:
            store._probe_enc = Encoder(size, t.device)
        enc = store._probe_enc
        dst = torch.empty_like(t)
        # Benchmark with no outstanding offload traffic. No RNG, no extra forward.
        torch.cuda.synchronize()
        data, layout = enc.finish(t, enc.start(t))
        restore(data, layout, dst)
        if not torch.equal(raw(t), raw(dst)):
            raise RuntimeError('QKV probe round trip changed bits')
        row = dict(layer=i, key=key, raw=size, packed=data.numel(), checked=True)
        if i in (0, 20, 41):
            row['ms'] = []
            for _ in range(3):
                events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                events[0].record()
                event = enc.start(t)
                events[1].record()
                # Layout is known for this immutable input. Avoid a host wait
                # between kernels in these device-only measurements.
                restore(data, layout, dst)
                events[2].record()
                torch.mm(args[0], args[1], out=dst)
                events[3].record()
                events[3].synchronize()
                row['ms'].append([a.elapsed_time(b) for a,b in zip(events,events[1:])])
        store.row.setdefault('qkv_probe', []).append(row)
