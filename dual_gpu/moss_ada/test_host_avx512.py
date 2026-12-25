import shutil
import unittest
from pathlib import Path

import torch

from cache_adamw import CacheAdamW
from host_avx512 import NativeAdam


def supported():
    info = Path('/proc/cpuinfo')
    return (shutil.which('gcc') and info.exists()
            and {'avx512f', 'avx512bw'} <= set(info.read_text().split('\n\n')[0].split()))


@unittest.skipUnless(supported(), 'Requires Linux AVX-512 and GCC')
class NativeTest(unittest.TestCase):
    def test_native(self):
        rng = torch.Generator().manual_seed(123)
        size = 4096 * 2 + 17
        weights = torch.randn(size, generator=rng)
        actual = CacheAdamW(weights.clone(), 1e-4, 4096, avx512=True)
        ref = CacheAdamW(weights.clone(), 1e-4, 4096)
        a, b = [torch.empty(size, dtype=torch.bfloat16) for _ in range(2)]
        for step in range(1, 201):
            grad = torch.randn(size, generator=rng)
            count = [5, 2, 3][step % 3]
            clip = [1., 0., 1e5, .2][step % 4]
            publish = step % 7 != 0
            ref.update(grad.clone(), count, clip, a if publish else None)
            actual.update(grad, count, clip, b if publish else None)
            for x, y in [(ref.w, actual.w), (ref.m, actual.m), (ref.v, actual.v), (a, b)]:
                self.assertTrue(torch.equal(x.view(torch.uint8), y.view(torch.uint8)), step)
        grad[-1] = float('inf')
        with self.assertRaises(RuntimeError):
            actual.update(grad, 1, 1., b)
        self.assertEqual(actual.step.item(), 200)
        self.assertTrue(torch.equal(actual.w, ref.w))

    def test_invalid_buffers(self):
        fn = NativeAdam()
        x = torch.zeros(64)
        for out in [x, x.bfloat16()[::2], x.bfloat16()[:-1]]:
            with self.assertRaises(ValueError):
                fn(x, x, x, x, out, None, 1, .0001)
