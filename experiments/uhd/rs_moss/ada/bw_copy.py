"""Bound individual async DMA requests, retaining the caller's stream/event order."""
import torch


def copy(dst, src, limit):
    if not limit or src.nbytes <= limit:
        dst.copy_(src, non_blocking=True)
        return
    if dst.shape != src.shape or dst.dtype != src.dtype or src.ndim != 1:
        raise ValueError("expected matching flat buffers")
    count = limit // src.element_size()
    for a, b in zip(dst.split(count), src.split(count), strict=True):
        a.copy_(b, non_blocking=True)


def limit_weights(weights, limit):
    if not limit:
        return
    engine = weights.engine
    def submit(key, dst_flat, src_flat, gate_event=None):
        with torch.cuda.stream(engine.copy_stream):
            if gate_event is not None:
                engine.copy_stream.wait_event(gate_event)
            copy(dst_flat, src_flat, limit)
            engine._events[key] = engine.copy_stream.record_event()
    weights.old = submit
