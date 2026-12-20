"""One storage decision per worker. Never probe on live training state."""
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from .codec import packed_bytes

MIB = 1 << 20
ROUTES = ("auto", "resident", "raw", "split")


def _host_available():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _cuda_available(device):
    # Respect both other processes and this process's allocator limit.
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info(device)
    fraction = torch.cuda.get_per_process_memory_fraction(device)
    return max(0, min(free, int(total * fraction) - torch.cuda.memory_reserved(device)))


def decide(raw, split, available, reserve, host_budget, probe, *,
           small=0, raw_stage=0, split_stage=0):
    """All sizes in bytes. Return mode, reason and optional probe medians."""
    if host_budget is not None and host_budget < 0:
        raise MemoryError("Insufficient host memory for requested reserve")
    if available >= raw + reserve:
        return "resident", "FP32 fits with reserve", {}
    # Small resident masters are already included in both totals.
    raw -= small
    split -= small
    if available < small + split_stage:
        raise MemoryError("Insufficient VRAM for estimated transfer buffers, reduce prefetch depth")
    if host_budget is not None:
        if host_budget < split:
            raise MemoryError("Insufficient host memory even for split masters with reserve")
        if host_budget < raw:
            return "split", "only split fits host budget", {}
    if split >= raw:
        return "raw", "no packable tensors", {}
    if available < small + raw_stage:
        return "split", "raw staging exceeds estimated VRAM budget", {}
    try:
        ms = probe()
    except torch.cuda.OutOfMemoryError:
        # Only the scratch probe may be abandoned. Never retry a live update.
        return "split", "probe OOM, prefer smaller offload", {}
    if ms["split"] < ms["raw"] * 0.95:
        return "split", "split wins transfer probe by over 5%", ms
    return "raw", "raw wins or within 5%", ms


@torch.no_grad()
def _probe(device, size, overlap, depth, fused_lr, pipeline=False):
    """Interleave two scratch stores. Include round trips, codec and stream drains."""
    with ExitStack() as stack:
        return _measure(stack, device, size, overlap, depth, fused_lr, pipeline)


def _measure(stack, device, size, overlap, depth, fused_lr, pipeline):
    from .storage import MasterStore
    count = max(4, depth + 2) if overlap else 2
    # Bound scratch space even for multi-billion parameter models.
    width = min(size, 2**22)
    shape = (width // 1024, 1024) if width % 1024 == 0 else (1, width)
    stores, factors, states = {}, {}, {}
    for mode in ("raw", "split"):
        params = [(str(i), torch.nn.Parameter(torch.full(shape, 0.75, device=device,
                  dtype=torch.bfloat16))) for i in range(count)]
        store = stores[mode] = MasterStore(params, route=mode, min_elements=1,
                                         overlap=overlap, depth=depth)
        stack.callback(store.abort)
        for name, p in params:
            store.write(name, p.float() + 0.0001)
        store.finish()
        if fused_lr is not None:
            from .fused_factor import MatrixFactor, RawFactor
            factors[mode] = (MatrixFactor if mode == "split" else RawFactor)(fused_lr)
            states[mode] = {name: {} for name, _ in params}
    grad = torch.full(shape, 0.125, device=device, dtype=torch.bfloat16 if pipeline else torch.float32)
    timings = {mode: [] for mode in stores}
    for i in range(6):
        for mode in (("raw", "split") if i % 2 == 0 else ("split", "raw")):
            store = stores[mode]
            torch.cuda.synchronize(device)
            start = perf_counter()
            for name, p in store.params.items():
                if pipeline:
                    factors[mode].pipeline_update(store, name, grad, states[mode][name])
                    continue
                w = store.read(name)
                if fused_lr is None:
                    w.add_(0.00001)
                    store.write(name, w)
                else:
                    out, ok = factors[mode].update(p, w, grad, states[mode][name])
                    torch.autograd.graph.increment_version(p)
                    store._commit(name, out, ok)
            store.finish()
            torch.cuda.synchronize(device)
            if i >= 2:
                timings[mode].append((perf_counter() - start) * 1000)
    for name in stores["raw"].params:
        a, b = (s.read(name) for s in stores.values())
        if not torch.equal(a.view(torch.int32), b.view(torch.int32)):
            raise RuntimeError("Auto routing probe failed FP32 bit check")
        if not torch.equal(stores["raw"].params[name].view(torch.int16),
                           stores["split"].params[name].view(torch.int16)):
            raise RuntimeError("Auto routing probe failed BF16 bit check")
    return {k: median(v) for k, v in timings.items()}


def select(params, threshold, overlap, depth, reserve_mib, host_reserve_mib, fused_lr, resident_small=False,
           *, pipeline=False):
    if reserve_mib < 0 or host_reserve_mib < 0:
        raise ValueError("Reserves must be nonnegative")
    device = next(iter(params.values())).device
    sizes = [p.numel() for p in params.values()]
    raw = 4 * sum(sizes)
    split = sum(packed_bytes(n) if n >= threshold else 4*n for n in sizes)
    report = dict(raw_bytes=raw, split_bytes=split)
    if device.type == "cpu":
        return dict(report, mode="resident", reason="CPU parameters")
    available = _cuda_available(device)
    host = _host_available()
    budget = None if host is None else host - host_reserve_mib * MIB
    large = sorted((n for n in sizes if n >= threshold), reverse=True)
    small = raw - 4 * sum(large) if resident_small else 0
    # Estimate live work (master, gradient, direction and output) and
    # simultaneous incoming and outgoing DMA buffers separately.
    working = 16 * max(sizes)
    def staging(width):
        if not overlap:
            return working
        return working + sum(width(n) for n in large[:depth]) + sum(
            width(n) for n in large[:depth+1])
    raw_stage, split_stage = staging(lambda n: 4*n), staging(packed_bytes)
    mode, reason, ms = decide(raw, split, available, max(reserve_mib * MIB, working), budget,
                              lambda: _probe(device, max(sizes), overlap, depth, fused_lr, pipeline),
                              small=small, raw_stage=raw_stage, split_stage=split_stage)
    return dict(report, mode=mode, reason=reason, available_bytes=available,
                reserve_mib=reserve_mib, host_budget_bytes=budget, probe_ms=ms,
                small_resident_bytes=small, raw_stage_bytes=raw_stage,
                split_stage_bytes=split_stage)
