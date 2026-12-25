"""Device-local Anima dKV (one PTX image) and dQ (Triton specialization)."""

import ctypes as ct
import math
from pathlib import Path
import torch
from .policy import partitions, Unsupported

here = Path(__file__).resolve().parent
scale = 1 / math.sqrt(128)


def check(rc):
    if rc != 0:
        raise RuntimeError(f"rs-fabwd CUDA error {rc}")


class Waves:
    def __init__(self, heads, device=None):
        import triton

        index = torch.cuda.current_device() if device is None else torch.cuda._utils._get_device_index(device)
        self.device = torch.device("cuda", index)
        dev = torch.cuda.get_device_properties(self.device)
        if not torch.version.cuda or torch.version.hip:
            raise Unsupported("requires NVIDIA CUDA")
        with torch.cuda.device(self.device):
            props = triton.runtime.driver.active.utils.get_device_properties(index)
            self.shared = props["max_shared_mem"]
            self.heads = heads
            self.splits = partitions(dev.major, dev.multi_processor_count, self.shared, heads)
            self.mod = ct.CDLL(str(here / "build" / "kv.so"))
            info = (ct.c_int * 4)()
            self.mod.setup.argtypes = [ct.POINTER(ct.c_int)]
            self.mod.setup.restype = ct.c_int
            rc = self.mod.setup(info)
            if rc:
                raise Unsupported(f"PTX initialization rejected by driver ({rc})")
            self.info = list(info)
            if tuple(info[:2]) != (81920, 256) or info[2] < 1:
                raise Unsupported("incompatible dKV resource requirements")
        self.mod.bwd.argtypes = [
            ct.POINTER(ct.c_void_p),
            ct.POINTER(ct.c_longlong),
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_float,
            ct.c_int,
            ct.c_void_p,
        ]
        self.mod.bwd.restype = ct.c_int

    def valid_operand(self, t, n, device):
        # Triton computes head and row offsets using signed 32-bit indices.
        # numel alone does not bound those offsets for a strided input.
        if (
            t.layout != torch.strided
            or t.shape != (1, self.heads, n, 128)
            or t.dtype != torch.bfloat16
            or t.device != device
            or t.is_neg()
            or t.is_conj()
            or t.data_ptr() % 16
            or t.stride(-1) != 1
        ):
            return False
        h, r = t.stride()[1:3]
        # The address calculation includes masked lanes in the tail tile.
        last = (n + 127) // 128 * 128 - 1
        return (
            h > 0
            and r > 0
            and h % 8 == 0
            and r % 8 == 0
            and (self.heads - 1) * h + last * r + 127 < 2**31
            and (h >= 128 and r >= self.heads * h or r >= 128 and h >= n * r)
        )

    def indexable(self, n, nk):
        # Triton's partial, masked tail and final reduction indices are signed int32.
        return (min(n, nk) > 0
                and self.splits * self.heads * ((n + 127) // 128 * 128) * 128 < 2**31
                and self.heads * ((nk + 127) // 128 * 128) * 128 < 2**31)

    def compatible(self, q, k, v, dy, o, lse):
        if q.ndim != 4 or k.ndim != 4:
            return False
        n, nk = q.shape[2], k.shape[2]
        return (
            torch.are_deterministic_algorithms_enabled()
            and self.indexable(n, nk)
            and lse.shape == (1, self.heads, n)
            and lse.is_contiguous()
            and lse.dtype == torch.float32
            and lse.device == q.device
            and q.is_cuda
            and q.device == self.device
            and torch.cuda.current_device() == q.device.index
            and lse.data_ptr() % 16 == 0
            and not lse.is_neg()
            and not lse.is_conj()
            and all(self.valid_operand(t, n, q.device) for t in (q, dy, o))
            and all(self.valid_operand(t, nk, q.device) for t in (k, v))
        )

    def __call__(self, q, k, v, dy, o, lse):
        if not self.compatible(q, k, v, dy, o, lse):
            raise ValueError([(t.shape, t.stride(), t.dtype) for t in (q, k, v, dy, o, lse)])
        n, nk = q.shape[2], k.shape[2]
        nr = (n + 127) // 128 * 128
        out = tuple(
            torch.empty((1, length, self.heads, 128), device=q.device, dtype=q.dtype).transpose(1, 2)
            for length in (n, nk, nk)
        )
        acc = torch.empty((self.splits, self.heads, nr, 128), device=q.device, dtype=torch.float32)
        dot = torch.empty((self.heads, nr), device=q.device, dtype=torch.float32)
        values = (q, k, v, dy, o, lse, *out, acc, dot)
        ptrs = (ct.c_void_p * len(values))(*(t.data_ptr() for t in values))
        strides = (ct.c_longlong * 18)(*(s for t in values[:9] for s in t.stride()[1:3]))
        check(
            self.mod.bwd(ptrs, strides, n, nk, self.heads, scale, 3, torch.cuda.current_stream().cuda_stream)
        )
        from .query import dq

        dq(q, k, v, dy, lse, dot, acc, out[0], n, nr)
        return out
