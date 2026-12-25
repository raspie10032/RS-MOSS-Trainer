"""Kernel warmup is not part of training. Preserve the caller's random streams."""
from contextlib import contextmanager
import random
import numpy as np
import torch

@contextmanager
def isolate_probes():
    py, np_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if torch.cuda.is_available() else []):
            yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)


@contextmanager
def guard_kernel_check(model_cls):
    original = model_cls.set_moss_boost
    def checked(*a, **kw):
        with isolate_probes():
            return original(*a, **kw)
    model_cls.set_moss_boost = checked
    try:
        yield
    finally:
        model_cls.set_moss_boost = original
