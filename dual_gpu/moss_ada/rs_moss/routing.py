"""Local, measured MOSS backward selection. No GPU-name dispatch."""
from copy import copy
from statistics import median
from time import perf_counter

import torch

from .policy import Unsupported, fastest, shared_width
from .preflight import check_gradients, probe


def variant(kernel, n, name):
    runner = copy(kernel)
    runner.stripe = 0
    runner.config = None
    if name == "wide":
        runner.config = (128, 8, 2)
    elif name == "shared":
        runner.stripe = shared_width(n, runner.splits)
        if not runner.stripe:
            raise Unsupported("no space for a complete query stripe")
        runner.config = (1, 32, 32, 4, 2, 64, 4, 3, True)
    elif name != "base":
        raise ValueError(name)
    return runner


def _trial(runner, inputs, ref, events):
    begin, end = events
    begin.record()
    actual = runner(*inputs)
    end.record()
    end.synchronize()
    check_gradients(actual, ref, inputs[0].size(2))
    return begin.elapsed_time(end)


def tune(kernel, n, hits, inputs, ref):
    from triton.errors import TritonError
    events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
    candidates = {}
    samples = {}
    names = ("base", "wide", "shared")
    memory_limited = False
    # One untimed JIT pass and two timed passes in opposite order.
    for turn, order in enumerate((names, names, names[::-1])):
        for name in order:
            if turn and name not in candidates:
                continue
            try:
                if not turn:
                    candidates[name] = variant(kernel, n, name)
                    samples[name] = []
                ms = _trial(candidates[name], inputs, ref, events)
                if turn:
                    samples[name].append(ms)
            except (Unsupported, TritonError, torch.cuda.OutOfMemoryError) as exc:
                memory_limited |= isinstance(exc, torch.cuda.OutOfMemoryError)
                hits[f"skipped_{name}_{n}"] = str(exc)[:180]
                candidates.pop(name, None)
                samples.pop(name, None)
    if not samples and memory_limited:
        raise torch.cuda.OutOfMemoryError("not enough memory to verify attention backward")
    for name, times in samples.items():
        hits[f"median_ms_{name}_{n}"] = median(times)
    name = fastest(samples)
    return name, candidates[name]


def qualify(kernel, n, requested, choices, hits):
    """Reuse only the preference at adjacent lengths, never a correctness check."""
    from triton.errors import TritonError
    group = (n + 127) // 128
    if requested == "auto" and group not in choices:
        start = perf_counter()
        name, runner = probe(kernel, n, False, compare_variants=lambda inputs, ref:
                             tune(kernel, n, hits, inputs, ref))
        hits[f"tune_seconds_{n}"] = perf_counter() - start
        choices[group] = name
        hits[f"checks_{n}"] = 3
    else:
        name = choices[group] if requested == "auto" else requested
        runner = None
        try:
            runner = variant(kernel, n, name)
            probe(runner, n, False)
        except (Unsupported, TritonError, torch.cuda.OutOfMemoryError) as exc:
            if name == "base":
                raise
            hits[f"skipped_{name}_{n}"] = str(exc)[:180]
            runner = None
        if runner is None:
            name = "base"
            runner = variant(kernel, n, name)
            probe(runner, n, False)
        hits[f"checks_{n}"] = 2
    hits[f"selected_{n}"] = name
    return runner
