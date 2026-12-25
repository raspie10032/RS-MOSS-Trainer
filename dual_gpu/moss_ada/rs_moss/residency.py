"""Keep immutable, decoded weights in memory vacated by local checkpoints."""
from dataclasses import dataclass

from .budget import MiB, ROW_BYTES


@dataclass(frozen=True)
class Plan:
    carry: tuple
    stay: tuple


def plan(stream, slots, host_blocks, local_bytes, block_bytes, spare, wanted, persistent):
    """Carry across updates only in the host-only prefix of the stack.

    Both ends already enjoy free reuse from the native ring. A new allocation
    starts B ranks before use in backward. Its slot is overwritten B ranks
    after use in forward. Both events must be outside the local checkpoint set.
    """
    if (slots != 2 or block_bytes <= 0 or min(wanted, persistent, local_bytes) < 0
            or persistent > wanted or tuple(sorted(set(stream))) != tuple(stream)):
        raise ValueError("invalid residency budget or stream")
    keys = tuple(stream[j] for j in range(slots, len(stream) - slots)
                 if stream[j + slots] < host_blocks)
    # Keep an extra full block free for overlap with the outgoing slot.
    keys = keys[:min(wanted, max(0, local_bytes // block_bytes - 1))]
    # Only the part covered by measured slack can survive the activation peak.
    stays = min(persistent, max(0, spare - 768 * MiB) // block_bytes)
    return Plan(keys, keys[:stays])


class Residency:
    """A decoded buffer can temporarily take the place of one ring slot.

    The offloader still evicts and binds its own Parameter references. Hits
    borrow the same immutable allocation (no VRAM-to-VRAM copy). The normal
    ring pair is returned before every ordinary copy.
    """
    def __init__(self, weights, wanted, persistent):
        import torch
        self.weights = weights
        self.off = off = weights.off
        if (type(off).__name__ != 'LoRAStreamOffloader' or off.B != 2 or
                len(weights.cache) != off.S or not 0 <= persistent <= wanted <= off.S):
            raise ValueError("requires verified compressed weights and a two-slot training ring")
        self.wanted, self.persistent = wanted, persistent
        self.original = list(zip(off.ring_flat, off.ring_param, strict=True))
        self.block_bytes = self.original[0][0].numel()
        self.main = torch.cuda.current_stream(off.device)
        self.cache = {}
        self.plan = None
        self.previous = None
        self.masters = self.master_state()

    def master_state(self):
        # The offloader assigns Parameter.data to views of the CPU buffer.
        # In-place edits via the Parameter leave the flat buffer's version alone.
        return tuple((id(t), t.data_ptr(), t._version, t.requires_grad)
                     for key in self.off.stream_idx for t in self.off.cpu_master[key])

    def take_back(self):
        # At a step boundary all carry entries are parked and can be discarded
        # before the first retained rank (2) is requested. Never credit ring bytes.
        if self.plan is not None or any(self.off.in_slot[i] in self.cache or
                self.off.ring_flat[i] is not flat for i, (flat, _) in enumerate(self.original)):
            raise RuntimeError("weights are still bound at checkpoint planning")
        return len(self.cache) * self.block_bytes

    def begin(self, pages, capacity, available):
        if pages.main != self.main or not self.weights.enabled:
            raise RuntimeError("residency requires a single training stream and compressed weights")
        if self.master_state() != self.masters:
            raise RuntimeError("frozen master parameter changed")
        spare = 0
        local = pages.gpu * pages.size
        self.workspace = pages.size * pages.workspace
        self.local = local
        if self.previous:
            peak, workspace, checkpoints, kept = self.previous
            # Peak is a running upper bound. Never extrapolate a saving from
            # smaller buckets. Charge growth of both scratch and local packets.
            growth = max(0, self.workspace - workspace) + max(0, local - checkpoints)
            spare = capacity - peak + kept - growth
        if not pages.hits.get('verified_' + str(pages.size // ROW_BYTES)):
            # Leave the probe its scratch space when a new bucket is encountered.
            local = min(local, max(0, available - 4096 * MiB))
        p = plan(self.off.stream_idx, self.off.B, pages.host_blocks, local,
                 self.block_bytes, spare, self.wanted, self.persistent)
        for key in tuple(self.cache):
            if key not in p.carry:
                del self.cache[key]
        self.plan = p
        self.visits = {}
        self.capacity = capacity
        self.stats = dict(carry=list(p.carry), stay=list(p.stay), hits_forward=[], hits_backward=[],
                          block_bytes=self.block_bytes, incoming=len(self.cache), saved_bytes=0,
                          fills=0, skipped=0)
        self.weights.row['residency'] = self.stats
        print("RESIDENT", len(p.carry), len(p.stay), len(self.cache), flush=True)

    def allocate(self, key, template):
        import torch
        off = self.off
        flat = torch.empty_like(template)
        views = off._flat_views(flat, off.cpu_master[key], off._layout)
        params = [torch.nn.Parameter(t, requires_grad=False) if param else t
                  for (_, _, param), t in zip(off._jobs(key), views, strict=True)]
        return flat, params

    def submit(self, key, dst, src, gate):
        import torch
        w, off = self.weights, self.off
        slot = off.rank[key] % off.B
        if (off.ring_flat[slot] is not dst or torch.cuda.current_stream(off.device) != self.main
                or off.forward_only or not off.supports_backward):
            raise RuntimeError("unexpected offloader slot or stream")
        # _load has unbound the previous key. Its compute is ordered on main.
        flat, params = self.original[slot]
        off.ring_flat[slot], off.ring_param[slot] = flat, params
        if self.plan is None or key not in self.plan.carry:
            return w.transfer(key, flat, src, gate)
        visit = self.visits[key] = self.visits.get(key, 0) + 1
        if visit > 2 or gate is None:
            raise RuntimeError("unexpected weight schedule")
        chunk, master, version = w.cache[key]
        if src is not master or src._version != version:
            raise RuntimeError("frozen master changed")
        if key in self.cache:
            flat, params, ready = self.cache[key]
            if visit == 1 and key not in self.plan.stay:
                # The ring itself now owns the last references, until eviction.
                del self.cache[key]
            w.engine._events[key] = ready
            self.stats["hits_forward" if visit == 1 else "hits_backward"].append(key)
            self.stats["saved_bytes"] += chunk.stored
        elif visit == 2 or key in self.plan.stay:
            if torch.cuda.memory_allocated(off.device) + self.block_bytes > self.capacity:
                self.stats['skipped'] += 1
                return w.transfer(key, self.original[slot][0], src, gate)
            try:
                flat, params = self.allocate(key, flat)
            except torch.cuda.OutOfMemoryError:
                self.stats['skipped'] += 1
                return w.transfer(key, self.original[slot][0], src, gate)
            # The allocator may recycle main-stream activation storage. Fence
            # after allocation, then let the original wait_for_block join DMA.
            w.transfer(key, flat, src, self.main.record_event())
            self.cache[key] = (flat, params, w.engine.wait(key))
            self.stats['fills'] += 1
        else:
            return w.transfer(key, flat, src, gate)
        off.ring_flat[slot], off.ring_param[slot] = flat, params

    def finish(self):
        import torch
        if self.plan is None or self.visits != dict.fromkeys(self.plan.carry, 2):
            raise RuntimeError("incomplete residency cycle")
        self.stats['outgoing'] = len(self.cache)
        kept = len(self.stats['hits_backward']) * self.block_bytes
        self.previous = (torch.cuda.max_memory_allocated(self.off.device), self.workspace,
                         self.local, kept)
        self.plan = None
        self.take_back()

    def close(self):
        # Also unwind a partial forward. The copy stream is joined by runtime.
        self.main.synchronize()
        off = self.off
        for i, (flat, params) in enumerate(self.original):
            if off.ring_flat[i] is not flat:
                key = off.in_slot[i]
                if key is not None:
                    off._bind(key, off.cpu_master[key])
                off.in_slot[i] = None
                off.ring_flat[i], off.ring_param[i] = flat, params
        self.cache.clear()
