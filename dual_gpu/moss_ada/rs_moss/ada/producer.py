"""One FlashAttention dKV producer per head group, followed by dQ."""

import ctypes as ct
from pathlib import Path

import torch

from rs_moss.det import Waves, check, scale

from .dq_tiles import run
from .layout import head_group, streamable


class Producer(Waves):
    def __init__(self, kernel, n):
        self.__dict__.update(kernel.__dict__)
        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        self.n = n
        self.heads = head_group(n, self.splits, sms)
        self.tiles = (1, 8, 4)
        if torch.cuda.get_device_capability(self.device) == (12, 0):
            # Keep the reduction order and use three dQ pipeline stages.
            self.tiles = (0, 4, 3)
            # Keep independent heads in flight on SM120 without changing
            # either reduction order. Bound scratch for long sequences.
            nr = (n + 127) // 128 * 128
            for width in (8, 6, 4, 2):
                if nr * nr * width * 2 <= 272 * 2**20:
                    self.heads = width
                    break
        self.config = (1, 64, 64, 8, 1, 64, 4, 4, True)
        self.prod = ct.CDLL(str(Path(__file__).resolve().parents[1] / "build" / "ada_dstream.so"))
        info = (ct.c_int * 4)()
        self.prod.setup.argtypes = self.mod.setup.argtypes
        check(self.prod.setup(info))
        if tuple(info[:2]) != (98304, 256) or info[2] < 1:
            raise RuntimeError("incompatible Ada dS resource requirements")
        self.prod.bwd.argtypes = [*self.mod.bwd.argtypes[:-1], ct.c_int, ct.c_void_p]
        self.prod.bwd.restype = ct.c_int

    def __call__(self, q, k, v, dy, o, lse, mode=3):
        if mode != 3:
            raise ValueError(mode)
        n = q.shape[2]
        if n != self.n or not self.compatible(q, k, v, dy, o, lse) or not streamable(n, self.splits):
            raise ValueError("unexpected streamed attention shape")
        nr = (n + 127) // 128 * 128
        out = tuple(
            torch.empty((1, n, 24, 128), device=q.device, dtype=q.dtype).transpose(1, 2)
            for _ in range(3)
        )
        dot = torch.empty((24, nr), device=q.device, dtype=torch.float32)
        heads = self.heads
        ds = torch.empty((heads, nr, nr), device=q.device, dtype=q.dtype)
        values = (q, k, v, dy, o, lse, *out, ds, dot)
        ptrs = (ct.c_void_p * len(values))(*(t.data_ptr() for t in values))
        strides = (ct.c_longlong * 18)(*(s for t in values[:9] for s in t.stride()[1:3]))
        stream = torch.cuda.current_stream().cuda_stream
        check(self.mod.bwd(ptrs, strides, n, scale, 4, stream))
        for start in range(0, 24, heads):
            check(self.prod.bwd(ptrs, strides, n, scale, start, heads, stream))
            # Consume this group's scratch on the same stream before reuse.
            run(ds, k, out[0], n, nr, start, self.splits, self.tiles)
        return out
