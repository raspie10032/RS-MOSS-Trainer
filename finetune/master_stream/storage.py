"""Per-parameter FP32 masters. The live BF16 parameter is part of the encoding."""
import torch

from .codec import _encode, unpack
from .routing import ROUTES, select


class MasterStore:
    """One writer per name per step. Call finish before the next forward/export.

    Missing entries initially use the exact FP32 expansion of the BF16 weight.
    For original FP32 checkpoints, seed each entry via write before training.
    """

    def __init__(self, named_parameters, *, split=True, min_elements=65536,
                 overlap=False, depth=1, resident_small=False, route=None,
                 reserve_mib=3072, host_reserve_mib=4096, fused_lr=None, pipeline=False):
        self.params = {}
        for name, p in named_parameters:
            if not p.requires_grad:
                continue
            if name in self.params:
                raise ValueError(f"Duplicate parameter name: {name}")
            self.params[name] = p
        if not self.params or min_elements < 1:
            raise ValueError("Need trainable parameters and a positive size threshold")
        self.device = next(iter(self.params.values())).device
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Expected CPU or CUDA")
        if self.device.type == "cuda" and self.device.index != torch.cuda.current_device():
            raise ValueError("Select the parameter device as the current CUDA device first")
        pointers = set()
        self.anchors = {}
        for name, p in self.params.items():
            if (p.device != self.device or p.dtype != torch.bfloat16 or not p.numel()
                    or p.layout != torch.strided or not p.is_leaf or not p.is_contiguous()):
                raise ValueError(f"Need dense contiguous nonempty BF16 leaves on one device: {name}")
            ptr = p.untyped_storage().data_ptr()
            if ptr in pointers:
                raise ValueError(f"Shared parameter storage: {name}")
            pointers.add(ptr)
            self.anchors[name] = (p.data_ptr(), p._version, p.shape)
        if route is not None and route not in ROUTES:
            raise ValueError(f"Unknown master route: {route}")
        if overlap and (not 1 <= depth <= 6 or self.device.type != "cuda"):
            raise ValueError("Overlap requires CUDA and depth 1 to 6")
        if route is None and overlap and not split:
            raise ValueError("Use route='raw' for asynchronous FP32 offload")
        if route == "auto":
            self.decision = select(self.params, min_elements, overlap, depth, reserve_mib,
                                   host_reserve_mib, fused_lr, resident_small, pipeline=pipeline)
        else:
            self.decision = dict(mode=route or ("split" if split else "raw"), reason="manual")
        self.mode = self.decision["mode"]
        self.large = {k: p for k, p in self.params.items() if p.numel() >= min_elements}
        self.packed = self.large if self.mode == "split" else {}
        self.transfers = None
        if overlap and self.large and self.mode != "resident":
            from .transfer import MasterTransfers
            if self.packed:
                self.transfers = MasterTransfers(self.large, depth)
            else:
                self.transfers = MasterTransfers(self.large, depth, raw=True)
        self.resident_small = resident_small
        self.buffers = {}
        self.norms = {}  # Derived from the exact current master, never serialized.
        self.written = set()
        self.checks = []
        self.failed = False

    def _check(self, name):
        if self.failed or name in self.written:
            raise RuntimeError("Failed store or duplicate update before finish")
        p = self.params[name]
        if (not p.requires_grad or (p.data_ptr(), p._version, p.shape) != self.anchors[name]
                or p.device != self.device or p.dtype != torch.bfloat16 or not p.is_contiguous()):
            raise RuntimeError(f"BF16 anchor was changed externally: {name}")
        return p

    @torch.no_grad()
    def read(self, name):
        """Fresh, mutable FP32 working tensor. Does not alias the backing store."""
        p = self._check(name)
        value = self.buffers.get(name)
        if value is None:
            return p.float()
        if self.transfers and name in self.large:
            buf = self.transfers.load(name, self.device)
            return unpack(buf, p) if name in self.packed else buf
        if name in self.packed:
            return unpack(value.to(self.device), p)
        if value.is_cuda:
            value.record_stream(torch.cuda.current_stream(self.device))
        return value.to(self.device, copy=True)

    @torch.no_grad()
    def write(self, name, master):
        """Commit an FP32 update, deriving its own BF16 anchor."""
        p = self._check(name)
        if master.dtype != torch.float32 or master.shape != p.shape or master.device != p.device:
            raise ValueError(f"Expected corresponding FP32 tensor on {self.device}: {name}")
        master = master.contiguous()
        rounded = master.bfloat16()
        if name in self.packed:
            value = _encode(master, rounded)
        else:
            # A slot may be detached or mutated immediately after write().
            if self._resident(name) or (self.transfers and name in self.large):
                value = master.clone()
            else:
                value = master.to("cpu", copy=True)
        p.copy_(rounded)
        self._commit(name, value, torch.isfinite(rounded).all())

    def _resident(self, name):
        return self.mode == "resident" or (self.resident_small and name not in self.large)

    def _commit(self, name, value, valid):
        # Fused callers have already read the previous master and set the anchor.
        p = self.params[name]
        self.written.add(name)
        self.anchors[name] = (p.data_ptr(), p._version, p.shape)
        self.checks.append(valid)
        self.norms.pop(name, None)  # Includes restore, reseed and non-fused updates.
        try:
            if self.transfers and name in self.large:
                value = self.transfers.store(name, value)
            elif not self._resident(name):
                value = value.cpu()
            self.buffers[name] = value
        except Exception:
            self.failed = True
            raise

    def abort(self):
        """Drain queued DMA. A partial update cannot be rolled back in place."""
        self.failed = True
        if self.transfers:
            self.transfers.finish(learn=False)

    @torch.no_grad()
    def reseed(self, name, master):
        """Reset one anchor after an intentional in-place edit, between steps.

        The caller must also reset or replace the corresponding optimizer state.
        Parameter replacement or device changes require a new store.
        """
        if self.failed or self.written or self.checks:
            raise RuntimeError("Reseed only at a clean step boundary")
        p = self.params[name]
        ptr, _, shape = self.anchors[name]
        if p.data_ptr() != ptr or p.shape != shape:
            raise RuntimeError("Storage changed, rebuild the store")
        try:
            self.anchors[name] = (ptr, p._version, shape)
            self.write(name, master)
            self.finish(learn=False)
        except Exception:
            self.abort()
            raise

    def finish(self, *, learn=True):
        if self.failed:
            raise RuntimeError("Discard failed store")
        if self.transfers:
            self.transfers.finish(learn=learn)
        # Join all compute streams before finish. Checks may be produced on a worker.
        if self.device.type == "cuda":
            for check in self.checks:
                check.record_stream(torch.cuda.current_stream(self.device))
        if self.checks and not torch.stack(self.checks).all().item():
            self.failed = True
            raise FloatingPointError("Nonfinite gradient or weight, discard step and reload")
        self.checks.clear()
        self.written.clear()

    @torch.no_grad()
    def tensors(self):
        """Stream ordinary FP32 checkpoint tensors one at a time on CPU."""
        if self.failed or self.written or self.checks:
            raise RuntimeError("Only export after successful finish")
        for name in self.params:
            p = self._check(name)
            value = self.buffers.get(name)
            if value is None:
                yield name, p.cpu().float()
            elif name in self.packed:
                yield name, unpack(value.to(self.device), p).cpu()
            else:
                yield name, value.to("cpu", copy=True)
