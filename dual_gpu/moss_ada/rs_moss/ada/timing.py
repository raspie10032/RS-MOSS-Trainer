"""Opt-in CUDA stream intervals, aggregated once at the end of each step."""
import os
import time
import torch

enabled = os.getenv("RS_PROFILE") == "1"
events = []

def mark(name):
    if enabled:
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        events.append((name, e))

def start():
    global begin
    if enabled:
        torch.cuda.synchronize()
        events.clear()
        mark('start')
        begin = time.perf_counter()

def finish():
    mark('end')
    torch.cuda.synchronize()
    out = {'wall': round(1000*(time.perf_counter()-begin), 3)}
    for (_, a), (name, b) in zip(events, events[1:]):
        out[name] = out.get(name, 0.) + a.elapsed_time(b)
    return {k: round(v, 3) for k,v in out.items()}
