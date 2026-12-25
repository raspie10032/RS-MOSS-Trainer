"""Optional saved-tensor adapter for one eager forward on a single CUDA stream."""
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from .tensor import TensorPacket


@dataclass
class SavedStats:
    calls: int = 0
    packed: int = 0
    skipped: int = 0
    over_budget: int = 0
    incompressible: int = 0
    restored: int = 0
    original_bytes: int = 0
    packet_bytes: int = 0


@contextmanager
def saved_tensors(store, *, budget, host=False, minimum=1 << 20, select=None):
    """Snapshot selected contiguous BF16/FP16 values for first-order backward.

    The budget caps retained packet payloads for this forward. Reserve the
    worst case before allocating. Unselected saves keep their original storage.
    Use with immutable activations only: PyTorch hooks replace its normal saved
    tensor version checks. Do not nest with checkpoint or other save hooks.
    Supply select(x) to skip long-lived tensors or veto specific shapes.
    """
    if type(budget) is not int or budget < 0 or type(minimum) is not int or minimum < 256:
        raise ValueError("invalid saved tensor budget or minimum size")
    stats = SavedStats()

    def pack(x):
        stats.calls += 1
        if (type(x) is not torch.Tensor or x.device != store.device or x.is_nested
                or x.layout != torch.strided or x.dtype not in (torch.bfloat16, torch.float16)
                or not x.is_contiguous() or x.is_neg() or x.nbytes < minimum
                or (select is not None and not select(x))):
            stats.skipped += 1
            return x.detach()
        if x.nbytes > budget - stats.packet_bytes:
            stats.over_budget += 1
            return x.detach()
        packet = store.pack(x, host=host)
        if packet.stored == x.nbytes:
            stats.incompressible += 1
            return x.detach()
        stats.original_bytes += x.nbytes
        stats.packet_bytes += packet.stored
        stats.packed += 1
        return packet

    def unpack(obj):
        if isinstance(obj, TensorPacket):
            value = store.unpack(obj)
            stats.restored += 1
            return value
        return obj

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        yield stats
