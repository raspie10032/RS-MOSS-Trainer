"""Check fused FFN input gradients against the reference on the first use of each shape."""

import torch

from .matmul import mm
from .skin_epilogue import project


def run(g, wt, dh, d, cfg):
    return project(g, wt, dh, d, False, None, None, cfg)


def config(device):
    if torch.cuda.get_device_capability(device) == (12, 0):
        return (64, 128, 64, 4, 3, 8)
    return (128, 256, 32, 8, 3, 16)


class CheckedInput:
    """Allow input fusion only for an exact local reference match."""

    def __init__(self):
        self.allowed = {}
        self.hits = None

    def __call__(self, x, w, h, d):
        def ref():
            return mm(x, w) + (h @ d)

        m = x.size(0)
        if (
            x.size(1) != 16384
            or not x.is_cuda
            or torch.cuda.get_device_capability(x.device) not in ((8, 9), (12, 0))
        ):
            self.hits["input_dx_stock"] += 1
            return ref()
        key = (x.device, m, h.size(1))
        if self.allowed.get(key, True):
            cfg = config(x.device)
            y = run(x, w, h, d, cfg)
            if key not in self.allowed:
                old = ref()
                self.allowed[key] = torch.equal(y.view(torch.int16), old.view(torch.int16))
                self.hits["input_dx_checks"] += 1
                if not self.allowed[key]:
                    self.hits["input_dx_rejected"] += 1
                    return old
            self.hits["input_dx_fused"] += 1
            return y
        self.hits["input_dx_stock"] += 1
        return ref()
