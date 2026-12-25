"""Optional Linux CPU kernel for the flat MOSS host optimizer."""
import ctypes as c
import math
from pathlib import Path
import subprocess
import tempfile

import torch


class NativeAdam:
    def __init__(self):
        flags = Path('/proc/cpuinfo').read_text().split('\n\n')[0].split()
        if not {'avx512f', 'avx512bw'}.issubset(flags):
            raise RuntimeError('Host Adam needs AVX-512 F + BW')
        with tempfile.TemporaryDirectory() as tmp:
            lib = tmp + '/adam.so'
            subprocess.run(['gcc', '-O3', '-shared', '-fPIC', '-fopenmp',
                            '-mavx512f', '-mavx512bw', '-ffp-contract=off',
                            str(Path(__file__).with_suffix('.c')), '-o', lib], check=True)
            self.fn = c.CDLL(lib).adam_pack
        self.fn.argtypes = [c.c_void_p]*5 + [c.c_size_t, c.c_int] + [c.c_float]*4
        self.fn.restype = None

    def __call__(self, w, m, v, g, dest, scale, step, lr):
        if w.numel() % 16 or any(
                t.device.type != 'cpu' or t.shape != w.shape or t.dtype != dtype
                or not t.is_contiguous() or t.is_neg()
                for t, dtype in [(x, torch.float32) for x in (w, m, v, g)]
                + ([(dest, torch.bfloat16)] if dest is not None else [])):
            raise ValueError('Expected equal contiguous CPU buffers, FP32 with optional BF16 output')
        self.fn(w.data_ptr(), m.data_ptr(), v.data_ptr(), g.data_ptr(),
                dest.data_ptr() if dest is not None else None,
                w.numel(), torch.get_num_threads(), float(scale) if scale is not None else 1.,
                1-lr*.01, lr/(1-.9**step), math.sqrt(1-.999**step))
