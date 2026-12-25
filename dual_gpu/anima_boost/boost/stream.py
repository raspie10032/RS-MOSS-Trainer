"""Use the softmax gradient already computed for dK/dV to form dQ."""

import ctypes as ct

import torch
from .det import Waves, check, scale, here
from .policy import Unsupported


def group_size(n, splits, heads, sms):
    # No additional workspace relative to the linear split dQ scratch.
    nr = (n + 127) // 128 * 128
    if n <= 0 or (n + 63) // 64 < splits or heads != 16:
        return 0
    limit = min(512 << 20, nr * heads * splits * 128 * 4)
    # Fill the final wave only if it is worthwhile. Smaller groups improve L2 locality.
    tiles = (n + 63) // 64
    best, cost = 0, float("inf")
    for count in (1, 2, 4):
        if count * nr * nr * 2 <= limit:
            t = ((tiles * count + sms - 1) // sms) / count
            if t < cost * 0.9:
                best, cost = count, t
    return best


class Stream(Waves):
    def __init__(self, kernel):
        self.__dict__.update(vars(kernel))
        if self.heads != 16 or self.shared < 98304:
            raise Unsupported("dS needs 16 heads and 96 KiB shared memory")
        from .stream_q import run

        self.sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        self.run = run
        self.gb206 = self.sms == 36 and torch.cuda.get_device_capability(self.device) == (12, 0)
        self.prod = ct.CDLL(str(here / "build" / "stream.so"))
        info = (ct.c_int * 4)()
        self.prod.setup.argtypes = self.mod.setup.argtypes
        self.prod.setup.restype = ct.c_int
        if self.prod.setup(info) or tuple(info[:2]) != (98304, 256) or info[2] < 1:
            raise Unsupported("unsupported dS producer")
        self.prod.bwd.argtypes = [*self.mod.bwd.argtypes[:-1], ct.c_int, ct.c_void_p]
        self.prod.bwd.restype = ct.c_int

    def __call__(self, q, k, v, dy, o, lse):
        n = q.shape[2]
        group = group_size(n, self.splits, self.heads, self.sms)
        if not group or k.shape[2] != n or not self.compatible(q, k, v, dy, o, lse):
            raise ValueError("unexpected streamed attention shape")
        nr = (n + 127) // 128 * 128
        # Four heads at 1MP use at most 128 MiB (32 MiB above the
        # 3-split scratch). Preflight checks all gradients on this path.
        wide = self.gb206 and 3840 <= n <= 4096
        if wide:
            group = 4
        out = tuple(
            torch.empty((1, n, self.heads, 128), device=q.device, dtype=q.dtype).transpose(1, 2)
            for _ in range(3)
        )
        dot = torch.empty((self.heads, nr), device=q.device, dtype=torch.float32)
        ds = torch.empty((group, nr, nr), device=q.device, dtype=q.dtype)
        values = (q, k, v, dy, o, lse, *out, ds, dot)
        ptrs = (ct.c_void_p * len(values))(*(t.data_ptr() for t in values))
        strides = (ct.c_longlong * 18)(*(s for t in values[:9] for s in t.stride()[1:3]))
        stream = torch.cuda.current_stream().cuda_stream
        check(self.mod.bwd(ptrs, strides, n, n, self.heads, scale, 4, stream))
        for start in range(0, self.heads, group):
            check(self.prod.bwd(ptrs, strides, n, n, self.heads, scale, start, group, stream))
            self.run(ds, k, out[0], n, nr, start, self.splits, (0, 4, 3) if wide else (1, 8, 4))
        return out
