"""Use original GB206 mm or its shared packing and product stages at selected sites."""
import importlib.util
from pathlib import Path

import torch


class DirectMM:
    def __init__(self, *, wide=False, routed=False):
        # Private instance so counting successful products cannot affect other users.
        path = Path(__file__).with_name('gb206_original.py')
        spec = importlib.util.spec_from_file_location('gb206_original', path)
        self.api = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.api)
        self.routed = routed
        self.flags = []
        self.wide = wide
        if wide:
            # Only alter the two measured break-even thresholds in this private copy.
            self.api.MIN_DIMENSION = self.api.DIRECT_MIN_OUTPUT_DIMENSION = 1
        product = self.api._product
        self.completed = 0

        def counted(a, b):
            out = product(a, b)
            self.completed += 1
            return out

        self.api._product = counted

    @staticmethod
    def selected(a, b, site):
        width = {'q': 3072, 'k': 3072, 'v': 3072, 'out': 3072, 'up': 16384}.get(site)
        return (width is not None and 4096 <= a.size(0) <= 4224 and a.size(1) == 3072
                and b.shape == (3072, width) and a.dtype == b.dtype == torch.bfloat16
                and a.is_contiguous() and b.T.is_contiguous())

    def check_inputs(self):
        flags, self.flags = self.flags, []
        if flags and not bool(torch.stack(flags).all()):
            raise FloatingPointError('Nonfinite routed GB206 input; update cancelled')

    def _pack(self, x):
        values, scales, finite = self.api._compiled_fp8_packer()(x)
        self.flags.append(finite)
        return self.api._Packed(values, scales)

    def __call__(self, a, b, stats, site, shared=None):
        # Never detach operands. MOSS runs these products inside its own
        # Function.forward and once_differentiable backward, already no-grad.
        if torch.is_grad_enabled() or b.requires_grad or a.ndim != 2 or b.ndim != 2:
            return None
        if self.routed and not self.selected(a, b, site):
            return None
        rows = a.size(0)
        if not rows or (not self.wide and not self.api.DIRECT_MIN_OUTPUT_DIMENSION <= rows <= 8192):
            return None
        with torch.autocast('cuda', enabled=False):
            if not self.api._supported(a):
                return None
            x = torch.nn.functional.pad(a, (0, 0, 0, -rows % 16)) if rows % 16 else a
            if not self.api._eligible(x, b):
                return None
            stats['calls'] += 1
            before = self.completed
            if self.routed:
                # Shared only within one QKV.forward with the same input.
                if shared:
                    left = shared[0]
                    stats['shared'] = stats.get('shared', 0) + 1
                else:
                    left = self._pack(x)
                    if shared is not None:
                        shared.append(left)
                out = self.api._product(left, self._pack(b.T))
                stats['accepted'] += 1
            else:
                out = self.api.mm(x, b.T.contiguous().T, precision='fp8')
            if self.completed == before:
                # Let MOSS run its original fused path for rejected operands.
                stats['fallback'] += 1
                return None
            stats['products'] += 1
            stats[site] = stats.get(site, 0) + 1
            return out[:rows].to(a.dtype)


def wide_mm(projection, a, b, site):
    from .matmul import mm
    out = projection.direct(a, b, projection.stats, site)
    if out is None:
        projection.stats['native'] = projection.stats.get('native', 0) + 1
        return mm(a, b)
    projection.stats['accepted'] += 1
    return out
