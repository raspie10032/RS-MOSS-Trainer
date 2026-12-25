"""Opt-in variable-length Ada and Blackwell training. Keep the original graph, spill selected tensors once.
Each saved projection weight refers to its block, never to a recycled ring slot.
"""

import os
from contextlib import ExitStack, contextmanager
from functools import partial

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
        self.packet_size = 0
        self.exact_packet = False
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
        self.bank = None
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
        self.layout_reserve = int(os.getenv("MOSS_LAYOUT_RESERVE_MIB", "0")) * MiB
        if self.layout_reserve < 0:
            raise ValueError("MOSS_LAYOUT_RESERVE_MIB must be nonnegative")
        self.chunk = 8 * MiB if self.blackwell else 0
        bw_copy.limit_weights(weights, self.chunk)
        self.limit = self.replay.cap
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
            compress = self.spill8 and (self.projection.request != 'ffn-spill8' or t.shape[-1] == 16384)
            if compress and self.projection.bad is None:
                self.projection.bad = torch.zeros((), device=t.device, dtype=torch.int32)
            packet = None
            if self.exact_spill and t.shape[-1] == 16384 and t.is_contiguous() and 0 < t.numel() <= 2**28:
                from . import spill12
                packet = spill12.pack(t.detach())
                if packet is None:
                    self.row["a_fallback"] += 1
            self.out.wait_stream(self.main)
            with torch.no_grad(), torch.cuda.stream(self.out):
                # Short-lived packets stay on the DMA stream so they reuse
                # the same allocation instead of fragmenting the model heap.
                wire = t if packet is None else packet
                if compress:
                    from .spill8 import pack
                    wire = pack(t, self.projection.bad)
                dest = tuple(s.view(torch.bfloat16) for s in self.replay.slices(wire.nbytes))
                self.row["page_crossings"] += len(dest) - 1
                slot = Slot(t, dest)
                if packet is not None:
                    slot.exact_packet = True
                    slot.packet_size = packet.numel()
                if compress:
                    slot.packet_size = wire.numel()
                slot.copy_parts(wire, restore=False, limit=self.chunk)
                done = self.out.record_event()
            self.row["a_sent"] += wire.nbytes
            self.row["a_raw"] += t.nbytes
            self.row["a_calls"] += 1
            # Back-pressure bounds outstanding D2H tensors on the main allocator.
            self.held.append((done, wire.detach() if packet is not None else t.detach()))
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
            if self.bank is None and w.device != self.device:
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

    def rebuild_pair(self, i):
        return (i < 42 - self.tail and self.local < 6 and
                (self.pair_cache == "all" or
                 (self.pair_cache == "resident" and i not in self.bank.host)))

    def fetch(self, i):
        self.back.wait_stream(self.main)
        for s in self.slots[i]:
            if s.host is not None:
                s.x = torch.empty_strided(s.shape, s.stride, device=self.device, dtype=torch.bfloat16)
                with torch.cuda.stream(self.back):
                    if s.packet_size:
                        from .spill8 import unpack
                        packet = torch.empty(s.packet_size, device=self.device, dtype=torch.bfloat16)
                        s.copy_parts(packet, restore=True, limit=self.chunk)
                        if s.exact_packet:
                            from . import spill12
                            spill12.restore(packet, s.x)
                        else:
                            unpack(packet, s.shape, s.stride, out=s.x)
                        self.row["returned"] += packet.nbytes
                        del packet
                    else:
                        s.copy_parts(s.x, restore=True, limit=self.chunk)
                        self.row["returned"] += s.x.nbytes
        self.ready[i] = self.back.record_event()

    def backward(self, i, grad):
        if self.active != i + 1 or torch.cuda.current_stream() != self.main:
            raise RuntimeError("unexpected backward schedule")
        self.active = i
        if i == 41:
            if self.bank is not None:
                self.bank.direction(True)
            if self.plan is not None and self.plan.get("projection") is not None:
                self.plan["projection"].check_inputs()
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
        reserve_bytes = self.layout_reserve
        if self.bank is not None and self.projection.request == "linear8-dense":
            # Variable sequence lengths leave holes in expandable segments.
            # A 66 MiB backward pack failed with 527 MiB stranded under the cap.
            # Keep three additional 66 MiB buffers plus allocator rounding.
            reserve_bytes = max(reserve_bytes, 768 * MiB)
            self.row["dense_reserve_MiB"] = reserve_bytes // MiB
        budget -= reserve_bytes
        if self.bank is not None and self.rank % 32:
            # Native SiTU backward and non-aligned LoRA GEMMs need separate temporaries.
            budget -= 1024 * MiB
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
        if getattr(self, 'projection', None) is not None:
            budget = self.projection.reserve(n, budget, host, layout.layout, prefer_activations=True)
        self.pair_cache = (os.getenv("RS_DENSE_PAIR_CACHE", "") if self.bank is not None
                           and self.projection.request == "linear8-dense" else "")
        if self.pair_cache == "all":
            # Save a stable copy of the forward operand before the DMA ring rotates.
            budget -= len(self.bank.host) * (3072 * 16384 * 33 // 32)
        decision = layout.layout(n, budget, host)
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
        if self.bank is not None:
            if self.local is None:
                raise ValueError('Prepared FP8 requires enough memory for a single pass')
            self.bank.direction(False)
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
        if getattr(self, "projection", None) is not None and (self.bank is not None or 2048 <= n <= 8192):
            self.extra = layout.fill_spare(n, budget, self.local, self.extra)
        self.spill8 = (getattr(getattr(self, 'projection', None), 'transport8', False)
                       and self.blackwell and 2048 <= n <= 8192)
        self.exact_spill = (self.bank is not None and self.projection.request == 'linear8-dense'
                            and not self.spill8 and os.getenv("RS_DENSE_SPILL12", "1") == "1")
        if self.exact_spill:
            self.row["activation_format"] = "bf16-lossless12"
        if self.spill8:
            self.row['activation_format'] = 'int8-g64'
        self.row.update(page_crossings=0, extra_local=self.extra)
        self.plan = self.plans[n]
        if getattr(self, 'projection', None) is not None:
            self.plan = dict(self.plan, projection=self.projection)
            if self.projection.request == 'direct-route':
                self.plan.update(route=self.projection)
            if self.projection.request == 'direct-wide':
                # Expose the base products otherwise hidden inside fused epilogues.
                self.plan.update(wide=self.projection, square=False, chain=False, reverse=False, dx=False)
            if self.bank is not None:
                if self.bank.fuse_pack:
                    if not self.plan.get('bw_situ'):
                        self.bank.stats['native_situ'] = True
                        self.plan.update(dd=False, dp=False, du=False)
                    # Only the validated SiTU Jacobian also emits the packed dY.
                    self.plan['bw_reduce'] = False
                self.plan.update(bank=self.bank, pair=self.projection.request in ('linear8', 'linear8-cal', 'linear8-pack', 'linear8-dense'), square=False, chain=False, reverse=False, dx=False)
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
            if self.bank is not None:
                x.register_hook(self.bank.finish)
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
        if len(self.slots[i]) != 7 - int(self.rebuild_pair(i)):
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
        self.row["attention_bwd"] = self.hits.get(f"selected_{self.n}")
        self.row["attention_heads"] = self.hits.get(f"ds_heads_{self.n}")
        self.stats = dict(self.row, allocated=len(self.pool) * layout.PAGE)
        if getattr(self, "projection", None) is not None:
            self.stats["ada_fp8" if self.projection.request == "ada-fp8" else "gb206"] = self.projection.stats.copy()
        self.reset()


@contextmanager
def activate(model, *, split, projection=None):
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
        graph.projection = projection
        stack.callback(graph.close)
        if projection is not None and projection.request in ('ada-fp8', 'matrix8', 'linear8', 'linear8-cal', 'linear8-pack', 'linear8-dense'):
            if projection.request == "ada-fp8":
                from .ada_fp8 import AdaBank as MatrixBank
            else:
                from .matrix206 import MatrixBank
            graph.bank = MatrixBank(graph)
            if graph.bank.fuse_pack:
                # MatrixBank.send and activation copies share this DMA bound.
                graph.chunk = 16 * MiB
                graph.row["chunk"] = graph.chunk
            stack.callback(graph.bank.close)
            with torch.autocast('cuda', enabled=False):
                graph.bank.prepare(model)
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
