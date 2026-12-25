"""GB206 mode selection and legacy FFN up/gate projection."""
import torch
from .timing import mark
from . import gb206_accel as accel


class Projection:
    def __init__(self, mode):
        if mode not in ('exact', 'fp8', 'spill8', 'fp8-spill8', 'ffn-spill8', 'matrix8', 'direct-mm', 'direct-wide', 'direct-route', 'fused-up8', 'linear8', 'linear8-cal', 'linear8-pack', 'linear8-dense'):
            raise ValueError(mode)
        self.transport8 = mode in ('spill8', 'fp8-spill8', 'ffn-spill8')
        self.request = mode
        self.direct = None
        if mode in ('direct-mm', 'direct-wide', 'direct-route'):
            from .direct_mm import DirectMM
            self.direct = DirectMM(wide=mode != 'direct-mm', routed=mode == 'direct-route')
        self.mode = 'fp8' if mode == 'fp8-spill8' else ('spill8' if mode == 'ffn-spill8' else mode)
        # Keys are logical modules, not addresses in the two-slot swap ring.
        # Only the immutable base weights live here, never the LoRA update.
        self.weights = {}
        self.rejected = set()
        self.limit = 0
        self.stats = {}
        self.bad = None

    def reserve(self, n, budget, host, layout, *, prefer_activations=False):
        self.stats = dict(mode=self.request, calls=0, products=0, accepted=0, hits=0)
        if self.direct is not None:
            self.stats.update(up=0, down_dx=0, fallback=0)
            return budget
        if self.request == 'fused-up8':
            from .layout import fill_spare
            full = budget + sum(w.values.nbytes + w.scales.nbytes for w in self.weights.values())
            def slots(room):
                choice = layout(n, room, host)
                return None if choice is None else (choice[0], fill_spare(n, room, *choice))
            self.enabled = 2048 <= n <= 8192
            target = slots(full) if self.enabled else None
            self.limit = 0
            # 48 MiB E4M3 + 1.5 MiB scales. Never evict a partial activation column.
            if target is not None:
                while self.limit < 42 and slots(full - ((self.limit + 1) * 99 << 19)) == target:
                    self.limit += 1
            while len(self.weights) > self.limit:
                self.weights.popitem()
            self.stats['limit'] = self.limit
            return full - (self.limit * 99 << 19)
        if self.request in ('matrix8', 'linear8', 'linear8-cal', 'linear8-pack', 'linear8-dense'):
            self.enabled = True
            return budget - (32 << 20)
        # memory_allocated already includes the persistent encodings.
        full = budget + sum(p.values.nbytes + p.scales.nbytes for p in self.weights.values())
        target = layout(n, full, host)
        self.enabled = False
        self.limit = 0
        if self.mode != "spill8" and target is not None and 2048 <= n <= 8192 and len(self.rejected) < 42:
            scratch = (96 << 20) if self.mode == 'fp8' else (256 << 20) + n * 16384 * 6
            # Keep the identical activation layout, including partial columns.
            for count in range(42 if self.mode == 'fp8' and not prefer_activations else 0, -1, -1):
                room = full - scratch - count * (50 << 20)
                if layout(n, room, host) == target:
                    self.enabled = True
                    self.limit = count
                    break
        while len(self.weights) > self.limit:
            self.weights.popitem()
        self.stats['limit'] = self.limit
        return room if self.enabled else full

    def fused_up(self, layer, a, w, h, u, table, scale):
        from .gb206_kernels import encode
        from .fused_up8 import run
        self.stats['calls'] += 1
        if (not self.enabled or torch.is_grad_enabled() or w.requires_grad
                or a.shape[1:] != (3072,) or w.shape != (3072, 16384)
                or h.ndim != 2 or h.size(0) != len(a) or u.shape != (16384, h.size(1))
                or table.numel() != 131072
                or any(t.device != a.device or not t.is_contiguous() or t.dtype != torch.bfloat16
                       for t in (a, w.T, h, u, table))):
            return None
        with torch.autocast('cuda', enabled=False):
            if not accel._supported(a):
                return None
            if self.bad is None:
                self.bad = torch.zeros((), device=a.device, dtype=torch.int32)
            pw = self.weights.get(layer)
            if pw is None:
                pw = encode(w.T, self.bad)
                if len(self.weights) < self.limit:
                    self.weights[layer] = pw
            else:
                self.stats['hits'] += 1
            mark("weight_pad")
            pa = encode(a, self.bad)
            mark("pack")
            result = run(pa, pw, h, u, table, scale)
            mark("gemm")
            self.stats['products'] += 1
            self.stats['accepted'] += 1
            return result

    def product(self, layer, a, w):
        if self.direct is not None:
            return self.direct(a, w, self.stats, 'up')
        if not self.enabled or torch.is_grad_enabled() or w.requires_grad:
            return None
        self.stats['calls'] += 1
        with torch.autocast('cuda', enabled=False):
            if not (accel._supported(a) and accel._supported(w)):
                return None
            # The public PreparedWeight also clones BF16 for fallback.
            # Retain just the encoded operand and fall back to MOSS itself.
            exact = self.mode == 'exact'
            if layer in self.rejected:
                return None
            if not exact and a.is_cuda and a.is_contiguous() and w.T.is_contiguous():
                return self._fast(layer, a, w)
            pw = self.weights.get(layer)
            if pw is not None:
                self.stats['hits'] += 1
            else:
                pw = accel._pack_weight(w.T) if exact else accel._pack_fp8(w.T)
                if pw is None:
                    if exact:
                        self.rejected.add(layer)
                    return None
                if len(self.weights) < self.limit:
                    self.weights[layer] = pw
            rows = a.size(0)
            if rows % 16:
                a = torch.nn.functional.pad(a, (0, 0, 0, -rows % 16))
            mark("weight_pad")
            pa = accel._pack_unit(a) if exact else accel._pack_fp8(a)
            if pa is None:
                return None
            mark("pack")
            result = accel._product(pa, pw)
            mark("gemm")
            result = result[:rows].bfloat16()
            self.stats['products'] += 1
            return result

    def _fast(self, layer, a, w):
        from .gb206_kernels import encode
        if self.bad is None:
            self.bad = torch.zeros((), device=a.device, dtype=torch.int32)
        bad = self.bad
        pw = self.weights.get(layer)
        if pw is None:
            pw = encode(w.T, bad)
        else:
            self.stats['hits'] += 1
        mark("weight_pad")
        pa = encode(a, bad)
        if len(self.weights) < self.limit:
            self.weights[layer] = pw
        mark("pack")
        result = accel._product(pa, pw, output_dtype=torch.bfloat16)
        mark("gemm")
        self.stats['products'] += 1
        return result[:a.size(0)]

    def check_inputs(self):
        # Reading a CUDA flag on every layer serializes the copy and compute
        # pipeline. Detect invalid inputs once before backprop or any update.
        if self.direct is not None and self.direct.routed:
            self.direct.check_inputs()
        if self.bad is not None:
            bad, self.bad = self.bad, None
            if bool(bad):
                self.weights.clear()
                raise FloatingPointError("Nonfinite GB206 operand or saved activation; update cancelled")

    def accept(self, candidate, reference):
        if reference is not None and not all(
                torch.equal(x.view(torch.uint8), y.view(torch.uint8))
                for x, y in zip(candidate, reference)):
            return reference
        self.stats['accepted'] += 1
        return candidate
