"""Opt-in variable-length Ada and Blackwell training. Keep the original graph, spill selected tensors once.
Each saved projection weight refers to its block, never to a recycled ring slot.
"""

from contextlib import ExitStack, contextmanager
from functools import partial
import os

import torch

from rs_moss import replay, staging, training
from rs_moss.guard import isolate_probes
from rs_moss.pages import Pages
from rs_moss.ops import adapter, packed
from rs_moss.transfer import Weights

from . import checks, layout, bw_copy

MiB = 1 << 20


class Slot:
    def __init__(self, source, host=None):
        self.host = host
        self.shape, self.stride = source.shape, source.stride()
        self.x = None if host is not None else source.detach()

    def copy_parts(self, t, *, restore, limit):
        # save() guarantees a dense BF16 storage interval, including BHTD
        # views. Traverse physical addresses so no GPU transpose, concatenation
        # or intermediate copy is required at page boundaries.
        flat = t.as_strided((t.numel(),), (1,))
        offset = 0
        for part in self.host:
            view = flat.narrow(0, offset, part.numel())
            dst, src = (view, part) if restore else (part, view)
            bw_copy.copy(dst, src, limit)
            offset += part.numel()
        if offset != t.numel():
            raise RuntimeError("incomplete MOSS activation")

    def load(self):
        return self.x


class Derived:
    def __init__(self, fn, source, heads=False):
        self.heads = heads
        self.fn = fn
        self.src = source
        self.x = None

    def load(self):
        if self.x is None:
            with torch.no_grad():
                self.x = self.fn(self.src.load())
        return self.x


class Graph:
    def __init__(self, device, hits, weights, rank, scale):
        self.rank, self.scale = rank, scale
        self.hits = hits
        self.weights = weights
        self.device = device
        self.main = torch.cuda.current_stream(device)
        self.out = torch.cuda.Stream(device=device)
        self.blackwell = torch.cuda.get_device_capability(device) == (12, 0)
        # FIFO on SM 12.0: enqueue activation restores on the weight copier.
        # D2H saves and the checkpointed path retain their own streams.
        self.back = weights.engine.copy_stream if self.blackwell else torch.cuda.Stream(device=device)
        # Same physical pinned pages on both paths. Order page reuse across
        # the two sets of copy streams, including changes of path mid-epoch.
        self.replay = Pages(device, hits, "host")
        self.replay.split_replay = True
        self.replay.flash_first = True
        self.pool = self.replay.pages
        self.held = []
        self.slots = {}
        # One block of H2D lookahead. Choose residency once per update.
        self.ahead = 1
        self.plans = {}
        self.plan = None
        self.tail = 1
        self.chunk = 8 * MiB if self.blackwell else 0
        bw_copy.limit_weights(weights, self.chunk)
        self.limit = self.replay.cap
        # Extra slack for allocator fragmentation when bucket shapes change.
        self.layout_reserve = int(os.getenv("MOSS_LAYOUT_RESERVE_MIB", "0")) * MiB
        if self.layout_reserve < 0:
            raise ValueError("MOSS_LAYOUT_RESERVE_MIB must be nonnegative")
        self.reset()

    def reset(self):
        self.row = self.weights.start(self, "r")
        self.row.update(chunk=self.chunk, returned=0, flash=0, local_bytes=0, derived=0)
        self.active = 0
        self.ready = {}

    def save(self, t):
        if not (
            t.dtype == torch.bfloat16
            and (t.is_contiguous() or t.ndim == 4 and t.transpose(1, 2).is_contiguous())
        ):
            raise ValueError(("unsupported activation", t.shape, t.stride(), t.dtype))
        n = len(self.slots[self.i])

        end = 42 - self.tail
        extra_skip = self.i >= end - self.extra
        if self.i >= end or n < self.local + extra_skip:
            slot = Slot(t)
            self.row["local_bytes"] += t.nbytes
        else:
            dest = tuple(s.view(torch.bfloat16) for s in self.replay.slices(t.nbytes))
            self.row["page_crossings"] += len(dest) - 1
            slot = Slot(t, dest)
            self.out.wait_stream(self.main)
            with torch.no_grad(), torch.cuda.stream(self.out):
                slot.copy_parts(t, restore=False, limit=self.chunk)
                done = self.out.record_event()
            self.row["a_sent"] += t.nbytes
            self.row["a_raw"] += t.nbytes
            self.row["a_calls"] += 1
            # Back-pressure bounds outstanding D2H tensors on the main allocator.
            self.held.append((done, t.detach()))
            while len(self.held) > 4:
                self.main.wait_event(self.held.pop(0)[0])
        self.slots[self.i].append(slot)
        return slot

    def pack(self, t):
        key = t.data_ptr()
        if key in self.mods:
            if not t.is_set_to(self.mods[key].weight.T):
                raise ValueError(("weight view", t.shape, t.stride()))
            return self.mods[key]
        # Keep inverse RMS, LSE, adapters and scalar metadata out of the page pool.
        # A small image still needs exactly the same seven activation slots.
        if t.dtype != torch.bfloat16 or not layout.activation(t.shape, self.n):
            return t.detach()
        if key not in self.saved:
            self.saved[key] = self.save(t)
            self.refs.append(t.detach())
        return self.saved[key], t.shape, t.stride()

    def unpack(self, obj):
        if isinstance(obj, torch.Tensor):
            return obj
        if isinstance(obj, torch.nn.Module):
            w = obj.weight
            if w.device != self.device:
                raise RuntimeError("missing frozen weight")
            return w.T
        slot, shape, stride = obj
        if isinstance(slot, Derived) and slot.heads:
            k = slot.load()
            if k.shape != shape or not k.is_contiguous() or stride[1:] != (128, 3072, 1):
                raise ValueError("unexpected saved K view")
            return k
        return slot.load().as_strided(shape, stride)

    def derive(self, source, output, fn, *, heads=False):
        self.saved[output.data_ptr()] = Derived(fn, self.saved[source.data_ptr()], heads)
        self.refs.append(output.detach())
        self.row["derived"] += 1
        return output

    def fetch(self, i):
        self.back.wait_stream(self.main)
        for s in self.slots[i]:
            if s.host is not None:
                s.x = torch.empty_strided(
                    s.shape, s.stride, device=self.device, dtype=torch.bfloat16
                )
                with torch.cuda.stream(self.back):
                    s.copy_parts(s.x, restore=True, limit=self.chunk)
                self.row["returned"] += s.x.nbytes
        self.ready[i] = self.back.record_event()

    def backward(self, i, grad):
        if self.active != i + 1 or torch.cuda.current_stream() != self.main:
            raise RuntimeError("unexpected backward schedule")
        self.active = i
        if i == 41:
            self.back.wait_stream(self.out)
            for j in range(i, max(-1, i - self.ahead - 1), -1):
                self.fetch(j)
        elif i >= self.ahead:
            self.fetch(i - self.ahead)
        self.main.wait_event(self.ready.pop(i))
        del self.slots[i]
        return grad

    def prepare(self, n):
        self.n = n
        self.out.wait_stream(self.back)
        self.row.update(rows=n, rank=self.rank, scale=self.scale)
        free, total = torch.cuda.mem_get_info(self.device)
        ceiling = int(total * torch.cuda.get_per_process_memory_fraction(self.device))
        budget = min(ceiling, free + torch.cuda.memory_reserved(self.device))
        budget -= torch.cuda.memory_allocated(self.device)
        # Before the first update AdamW moments and optimizer buffers do not
        # exist yet. Include them to avoid overcommitting a cold allocator.
        if self.hits["checkpoint_pass"] == 0:
            budget -= 512 * MiB
        # Six BF16 adapter intermediates per block are always local.
        # Account for growth beyond the original rank-32 calibration.
        extra_rank = max(0, self.rank - 32)
        budget -= extra_rank * n * 6 * 42 * 2
        # Optimizer moments survive between steps, but gradients and the
        # BF16 adapter views are allocated again on every update. Account
        # for both, plus a full-width BF16 scratch for non-unit scaling.
        extra_params = extra_rank * 42 * (4 * 6144 + 19456 + 11264)
        budget -= extra_params * (14 if not self.hits["checkpoint_pass"] else 6)
        if self.scale != 1.0:
            budget -= n * 16384 * 2
        reserve = max(self.replay.guard, 10 << 30)
        host = min(self.limit, len(self.pool) * layout.PAGE + max(0, staging.available() - reserve))
        decision = layout.layout(n, budget - self.layout_reserve, host)
        self.local, self.extra = decision if decision is not None else (None, 0)
        if self.local is not None and n not in self.plans:
            from triton.errors import TritonError

            try:
                with isolate_probes(), torch.autocast("cuda", enabled=False):
                    self.plans[n] = checks.probe(n, self.device, self.rank, self.scale)
                self.hits["checked_" + str(n)] += 1
            except (torch.cuda.OutOfMemoryError, TritonError) as exc:
                # All graph slots are still empty. Switch the entire update
                # before modifying any saved tensors or advancing the model.
                self.row["probe_error"] = type(exc).__name__
                self.local = None
        self.row.update(local=self.local, available_MiB=budget // MiB)
        self.plan = None
        if self.local is None:
            self.replay.out.wait_stream(self.back)
            self.replay.row = self.row
            self.row["unpacked"] = 0
            self.hits["checkpoint_steps"] += 1
            return
        self.out.wait_stream(self.replay.back)
        self.hits["checkpoint_pass"] += 1
        self.replay.cursor = 0
        self.replay.budget = host
        self.row.update(page_crossings=0, extra_local=self.extra)
        self.plan = self.plans[n]
        if self.blackwell:
            self.row["h2d_fifo"] = self.back is self.weights.engine.copy_stream
            self.row["bw_reduce"] = self.plan.get("bw_reduce", False)
        self.row["situ_fused"] = bool(self.plan.get("bw_reduce") or self.plan.get("bw_situ"))
        self.row["native_ops"] = [k for k, v in self.plan.items() if v is False]
        if self.plan["dd"] and self.plan["dp"]:
            self.row["ffn_tile"] = self.plan["tile"]
        self.hits["single_pass_steps"] += 1

    def forward(self, i, b, old, x, rope, mod, attn):
        if (
            i != self.active
            or not x.requires_grad
            or x.ndim != 3 or x.shape != (1, x.shape[1], 3072) or x.shape[1] < 1
            or not torch.is_grad_enabled()
        ):
            raise ValueError(
                "MOSS single-pass training requires an ordered training pass, batch size one. "
                f"Got {x.shape} in block {i} (expected {self.active})."
            )
        if i == 0:
            self.prepare(x.size(1))
        if self.n != x.size(1):
            raise ValueError("sequence length changed within a single model call")
        if self.plan is None:
            self.active = (i + 1) % 42
            return replay.cached(i, self.hits, self.replay, b, old, x, rope, mod, attn)
        self.i = i
        self.active += 1
        self.slots[i] = []
        self.saved = {}
        self.refs = []
        self.mods = {m.weight.data_ptr(): m for m in b.proj.children()}
        with torch.autograd.graph.saved_tensors_hooks(self.pack, self.unpack):
            y = self.run(b, x, rope, mod, attn, hits=self.hits)
        self.refs.clear()
        self.saved.clear()
        self.mods.clear()
        if len(self.slots[i]) != 7:
            raise RuntimeError(("unexpected activation count", len(self.slots[i]), self.row))
        if i == 41:
            self.main.wait_stream(self.out)
            self.held.clear()
        y.register_hook(partial(self.backward, i))
        return y

    def close(self):
        self.out.synchronize()
        self.back.synchronize()
        self.main.synchronize()
        self.replay.close()

    def __call__(self):
        if self.active or self.slots or self.ready or self.row["a_sent"] != self.row["returned"]:
            raise RuntimeError("incomplete single pass")
        if self.plan is None:
            self.replay.check_cycle()
        elif self.replay.cursor != self.row["a_sent"]:
            raise RuntimeError("unbalanced pinned storage")
        self.stats = dict(self.row, allocated=len(self.pool) * layout.PAGE)
        self.reset()


@contextmanager
def activate(model, *, split):
    from rs_moss import routing

    from . import cached, ffn, joint, rank32
    from .matmul import tuned
    from .producer import Producer
    from .replay import reuse

    if not split or model.blocks_to_swap != 18:
        raise ValueError("MOSS single-pass training requires split backward and 18 swapped blocks")
    with ExitStack() as stack:
        hits = stack.enter_context(adapter.run(model))
        stack.enter_context(tuned(hits))
        cached.attach(stack)
        det = torch.utils.deterministic
        stack.callback(setattr, det, "fill_uninitialized_memory", det.fill_uninitialized_memory)
        det.fill_uninitialized_memory = False
        weights = Weights(model, "r")
        weights.engine.submit = weights.submit
        stack.callback(setattr, weights.engine, "submit", weights.old)
        stack.callback(weights.engine.sync)
        owner = model.layers[0].proj.q.forward.args[1].__self__
        graph = Graph(model.device, hits, weights, owner.lora_down.out_features, float(owner.scale))
        stack.callback(graph.close)
        graph.counters = hits

        def variant(kernel, n, name):
            runner = routing.variant(kernel, n, name)
            if name == "wide" and layout.streamable(n, runner.splits):
                hits["producer_" + str(n)] += 1
                grouped = Producer(runner, n)
                hits["ds_heads_" + str(n)] = grouped.heads
                return grouped
            return runner

        checked = training._bind(routing.qualify, variant=variant)
        sdpa = training._bind(training.make_sdpa, qualify=checked)(hits)

        def modulation(layer, x, s, b, hits):
            return reuse(graph, layer, x, s, b, None, branch=True)

        feed_forward = ffn.bind(modulation)

        def residual(b, x, rope, mod, attn, *, hits):
            shift, scale, gate = mod.unbind(1)[:3]
            y, skip = modulation(b.norm1, x, scale, shift, hits)
            q, k, v = joint.group(b, y, hits, graph.plan)
            q = reuse(graph, b.q_norm, q, None, None, rope)
            k = reuse(graph, b.k_norm, k, None, None, rope, heads=True)
            if (
                attn.split_attn
                or attn.attn_mode != "torch"
                or q.size(0) != 1
                or (
                    attn.attention_mask is not None
                    and (
                        attn.seqlens is None
                        or attn.seqlens.item() != q.size(1)
                        or attn.max_seqlen != q.size(1)
                    )
                )
            ):
                raise ValueError("expected a full, unpadded batch")
            a = sdpa(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            graph.row["flash"] += 1
            z = packed.project(b.proj.o, a.transpose(1, 2).flatten(2), skip, gate, hits)
            return feed_forward(b, z, mod, hits=hits, plan=graph.plan)

        def projection(layer, original, x, residual_pair=None, *, shared, down):
            if graph.plan is None:
                if down:
                    return replay.split_tail(layer, original, x, residual_pair)
                return original(x, residual_pair=residual_pair)
            return rank32.install(layer, original, x, residual_pair, hits=hits, plan=graph.plan, shared=shared)

        graph.run = residual
        functional = training._proxy(torch.nn.functional, scaled_dot_product_attention=sdpa)
        local = training._proxy(torch, nn=training._proxy(torch.nn, functional=functional))
        attention = training._bind(packed.mm.attention, torch=local)
        checkpointed = training._bind(packed.block_forward, mm=training._proxy(packed.mm, attention=attention))
        for i, block in enumerate(model.layers):
            stack.callback(setattr, block, "_forward", block._forward)
            block._forward = partial(checkpointed, block, hits=hits)
            for layer in block.proj.children():
                adapter._override(
                    stack,
                    layer,
                    partial(projection, shared=layer in (block.proj.q, block.proj.k), down=layer is block.proj.ffn_down),
                )
                layer.forward.rs_epilogue = True
            adapter._override(stack, block, partial(graph.forward, i))
        yield graph
