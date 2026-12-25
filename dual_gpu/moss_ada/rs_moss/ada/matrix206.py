"""Prepared right operands for the six frozen MOSS projections and their VJPs."""
import os
import torch
from . import gb206_accel as accel, bw_copy
from .gb206_kernels import encode
from .. import staging

NAMES = ('q', 'k', 'v', 'o', 'ffn_up_gate', 'ffn_down')


def operand(buf, offset, n, k):
    size = n*k
    v = buf[offset:offset+size].view(torch.float8_e4m3fn).view(n,k)
    offset += size
    s = buf[offset:offset+size//32].view(torch.float8_e8m0fnu).view(n//128,k//128,32,4,4)
    return accel._Packed(v, s)


class MatrixBank:
    ada_fp8 = False
    fuse_pack = False
    calibrate = False

    def __init__(self, graph):
        self.graph = graph
        self.off = graph.weights.off
        self.source = {}
        self.restore = {}
        self.host = {}
        self.active = {}
        self.bad = torch.zeros((), device=graph.device, dtype=torch.int32)
        self.count = 0
        self.fuse_pack = graph.projection.request in ('linear8-pack', 'linear8-dense')
        self.calibrate = self.fuse_pack or graph.projection.request == 'linear8-cal'
        self.nv4 = graph.projection.request == 'linear8-dense' and os.getenv('RS_NVFP4_DX') == '1'
        self.gains = {}
        self.profile = [] if os.getenv("RS_PROFILE_MM") == "1" else None

    @torch.no_grad()
    def prepare(self, model):
        off = self.off
        off.copier.sync()
        if staging.available() < (24 << 30):
            raise MemoryError('not enough host memory for packed FP8 and BF16 originals')
        # Ada FP8 occupies 32/64 and MXFP8 occupies 33/64 of each BF16 ring slot. Use only the
        # suffix for permanent operands. DMA writes only to the prefix.
        raw = off.ring_flat[0].numel()
        units = 32 if self.ada_fp8 else 33
        prefix = raw * units // 64
        tails = [buf[prefix:] for buf in off.ring_flat]
        # Avoid hundreds of small persistent allocations between temporary GEMM buffers.
        room = (len(model.layers)-len(off.cpu_master))*2*prefix
        reserved = 2 * ((raw-prefix) // (3072*3072*units//32)) * (3072*3072*units//32)
        if self.nv4:
            # One 33/64 forward and one 18/64 backward panel per BF16 layer.
            local = len(model.layers) - len(off.cpu_master)
            room = local * raw * 51 // 64
            # Each ring suffix can waste less than one large square panel.
            reserved = min(local * 4 * 3072**2 * 51 // 32,
                           len(tails) * max(0, raw - prefix - 3072**2 * 33 // 32))
        for i, block in enumerate(model.layers):
            if i not in off.cpu_master:
                for name in NAMES:
                    layer = getattr(block.proj, name)
                    self.restore[layer] = layer.weight.detach().cpu()
                    layer.weight.data = self.restore[layer]
        tails.append(torch.empty(room-reserved, device=self.graph.device, dtype=torch.uint8))
        # Allocate only once BF16 originals have moved to CPU.
        self.dirty = True
        for i, block in enumerate(model.layers):
            streamed = i in off.cpu_master
            masters = {}
            if streamed:
                masters = {m: t for (m, name, _), t in zip(off._jobs(i), off.cpu_master[i], strict=True)
                           if name == 'weight'}
                if set(masters) != {getattr(block.proj, name) for name in NAMES} or len(off._jobs(i)) != 6:
                    raise ValueError('unexpected streamed parameters')
            offset = 0
            if streamed:
                ring = off.ring_flat[off.rank[i] % off.B]
                size = sum(t.numel() for t in masters.values()) * units // 32
                if size != prefix:
                    raise ValueError('unexpected ring layout')
                self.host[i] = [torch.empty(length, dtype=torch.uint8, pin_memory=True)
                                for length in (size, size//33*18 if self.nv4 else size)]
            for name in NAMES:
                layer = getattr(block.proj, name)
                w = masters.get(layer, layer.weight)
                if w.requires_grad or w.dtype != torch.bfloat16 or any(d % 128 for d in w.shape):
                    raise ValueError('expected immutable BF16 projection')
                gpu = w.detach().to(self.graph.device).contiguous()
                if not self.ada_fp8 and not accel._supported(gpu):
                    raise RuntimeError('MXFP8 requires GB206 and scaled_mm')
                for reverse in (False, True):
                    # Forward packs W for X @ W.T. For dY @ W, Ada reuses the tensor scale
                    # and transposes the bytes. MXFP8 must rescale along the other axis.
                    x = (gpu.T if self.ada_fp8 else gpu.T.contiguous()) if reverse else gpu
                    if reverse and self.nv4:
                        from . import nvfp4
                        encoded, tensor_scale = nvfp4.encode(x, self.bad)
                        size = x.numel()*9//16
                        if streamed:
                            pos = offset//33*18
                            dst = nvfp4.view(self.host[i][reverse], pos, *x.shape)
                            p = nvfp4.view(ring, pos, *x.shape)
                        else:
                            slot = next(j for j, t in enumerate(tails)
                                        if t.numel() >= size and (j == 2 or x.shape == (3072, 3072)))
                            dst = p = nvfp4.view(tails[slot], 0, *x.shape)
                            tails[slot] = tails[slot][size:]
                        dst.values.copy_(encoded.values, non_blocking=True)
                        dst.scales.copy_(encoded.scales, non_blocking=True)
                        p = (p, tensor_scale)
                        del encoded
                    elif self.ada_fp8:
                        if not reverse:
                            forward = self.pack(gpu)
                        values = forward.values.T.contiguous() if reverse else forward.values
                        size = values.numel()
                        if streamed:
                            self.host[i][reverse][offset:offset+size].copy_(values.view(torch.uint8).flatten(), non_blocking=True)
                            buf = ring[offset:offset+size]
                        else:
                            slot = next(j for j, t in enumerate(tails)
                                        if t.numel() >= size and (j == 2 or x.shape == (3072, 3072)))
                            buf = tails[slot][:size]
                            tails[slot] = tails[slot][size:]
                            buf.copy_(values.view(torch.uint8).flatten())
                        p = accel._Packed(buf.view(values.dtype).view(x.shape), forward.scales)
                    else:
                        if self.calibrate and not reverse:
                            from .calibrated import calibrated_weight
                            p, self.gains[layer] = calibrated_weight(x, self.bad)
                        else:
                            p = encode(x, self.bad)
                        if streamed:
                            dst = operand(self.host[i][reverse], offset, *x.shape)
                            dst.values.copy_(p.values, non_blocking=True)
                            dst.scales.copy_(p.scales, non_blocking=True)
                            p = operand(ring, offset, *x.shape)
                        else:
                            size = p.values.nbytes + p.scales.nbytes
                            for slot, tail in enumerate(tails):
                                if tail.numel() >= size and (slot == 2 or x.shape == (3072, 3072)):
                                    dst = operand(tail, 0, *x.shape)
                                    dst.values.copy_(p.values)
                                    dst.scales.copy_(p.scales)
                                    p = dst
                                    tails[slot] = tail[size:]
                                    break
                            else:
                                raise RuntimeError("unexpected projection sizes")
                    self.source[layer, reverse] = (p, i, name)
                    del x, p
                offset += gpu.numel()*units//32
                del gpu
        if bool(self.bad) or len(self.source) != 504:
            raise ValueError('invalid FP8 bank')
        self.graph.weights.residency = self
        print('Prepared MXFP8 forward + NVFP4 dX' if self.nv4 else 'Prepared Ada FP8 operands' if self.ada_fp8 else 'Prepared MXFP8 operands', len(self.source), flush=True)

    def submit(self, key, dst_flat, src_flat, gate_event=None):
        if src_flat is not self.off.cpu_flat[key]:
            raise RuntimeError('unexpected offloader source')
        self.send(key, dst_flat, gate_event)

    def send(self, key, dst, gate):
        engine = self.off.copier
        src = self.host[key][self.reverse]
        with torch.cuda.stream(engine.copy_stream):
            if gate is not None:
                engine.copy_stream.wait_event(gate)
            bw_copy.copy(dst[:src.numel()], src, self.graph.chunk)
            engine._events[key] = engine.copy_stream.record_event()
        self.active[self.off.rank[key] % self.off.B] = (key, self.reverse)
        row = self.graph.row
        row['w_calls'] += 1
        row['w_raw'] += dst.nbytes
        row['w_sent'] += src.nbytes

    def direction(self, reverse):
        self.reverse = reverse
        if not reverse:
            self.seen = set()
            self.stats = self.graph.projection.stats
            self.stats.update(prepared=len(self.source), prepared_this_step=0 if self.count else len(self.source))
        # The offloader retains both boundary blocks. Their encodings
        # change at each turn, so reload even when the BF16 key matches.
        gate = self.graph.main.record_event()
        for slot, key in enumerate(self.off.in_slot):
            self.send(key, self.off.ring_flat[slot], gate)
        # wait_for_block() waits on each event before the matching GEMM.
        edge = 41 if reverse else 0
        if edge in self.host:
            self.graph.main.wait_event(self.off.copier.wait(edge))

    def gain(self, layer):
        return self.gains[layer] if getattr(self, 'calibrate', False) else None

    def pack(self, a):
        return encode(a.contiguous(), self.bad)

    def gradient(self, g, scale, gate=None, *, peaks=None):
        if self.nv4:
            from .nvfp4 import encode
            self.stats['nv4_pack'] = self.stats.get('nv4_pack', 0) + 1
            return encode(g, self.bad, peaks=peaks, factor=scale, gate=gate)
        from .producer8 import gradient
        z, p = gradient(g, scale, self.bad, gate)
        self.stats['pack_grad'] = self.stats.get('pack_grad', 0) + 1
        return z, p

    def mm(self, layer, a, reverse=False, packed=None, *, epilogue=None):
        pw, i, name = self.source[layer, reverse]
        if reverse != self.reverse or (i in self.host and self.active[self.off.rank[i] % self.off.B] != (i, reverse)):
            raise RuntimeError(('incorrect FP8 slot', i, name, reverse))
        if self.profile is not None:
            start = torch.cuda.Event(enable_timing=True)
            start.record()
        with torch.autocast('cuda', enabled=False):
            pa = self.pack(a) if packed is None else packed
            if self.fuse_pack:
                key = 'producer_pack' if packed is not None and (reverse or name == 'ffn_down') else 'input_mm'
                self.stats[key] = self.stats.get(key, 0) + 1
            if reverse and self.nv4:
                from .nvfp4 import product
                if packed is None or epilogue is not None:
                    raise RuntimeError('expected packed NVFP4 gradient')
                y = product(pa, pw)[:len(a)]
                self.stats['nv4_dx'] = self.stats.get('nv4_dx', 0) + 1
            elif epilogue is None:
                y = (self.product(pa, pw) if self.ada_fp8 else accel._product(pa, pw, output_dtype=torch.bfloat16))[:a.size(0)]
            else:
                h, u, lut, scale = epilogue
                if (reverse or name != 'ffn_up_gate' or a.shape[1:] != (3072,)
                        or h.shape != (len(a), self.graph.rank) or u.shape != (16384, self.graph.rank)
                        or lut.numel() != 131072
                        or any(t.device != a.device or t.dtype != torch.bfloat16
                               or not t.is_contiguous() for t in (h, u, lut))):
                    raise ValueError('invalid linear8 FFN epilogue')
                if self.graph.projection.request == 'linear8-dense':
                    from .gb206_kernels import finish
                    base = accel._product(pa, pw, output_dtype=torch.bfloat16)[:len(a)]
                    y = finish(base, h, u, lut, scale, reuse=True, gains=self.gain(layer), bad=self.bad)
                    self.stats['dense_up'] = self.stats.get('dense_up', 0) + 1
                else:
                    from .fused_up8 import run
                    y = run(pa, pw, h, u, lut, scale, self.gain(layer), bad=self.bad if self.fuse_pack else None)
                    self.stats['fused_up'] = self.stats.get('fused_up', 0) + 1
        if self.profile is not None:
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self.profile.append((name, reverse, start, end))
        self.seen.add((layer, reverse))
        key = ('dx_' if reverse else 'fwd_') + name
        self.stats[key] = self.stats.get(key, 0) + 1
        for key in ('calls', 'hits', 'products', 'accepted'):
            self.stats[key] += 1
        return y

    def finish(self, grad):
        if len(self.seen) != 504 or self.stats['products'] != 504:
            raise RuntimeError('incomplete FP8 pass')
        if self.graph.projection.request in ('linear8', 'linear8-cal', 'linear8-pack') and self.stats.get('fused_up') != 42:
            raise RuntimeError('incomplete fused FFN pass')
        if self.graph.projection.request == 'linear8-dense' and self.stats.get('dense_up') != 42:
            raise RuntimeError('incomplete scaled_mm FFN pass')
        if self.calibrate and self.stats.get('fused_qkv_dx') != 126:
            raise RuntimeError('incomplete fused QKV gradient pass')
        if self.nv4 and (self.stats.get('nv4_dx') != 252 or self.stats.get('nv4_pack') != 252):
            raise RuntimeError('incomplete NVFP4 backward')
        if self.fuse_pack and not self.nv4 and (self.stats.get('pack_grad') != 210
                               or self.stats.get('producer_pack') != (252 if self.stats.get('native_situ') else 294)):
            raise RuntimeError('incomplete MXFP8 producer fusion')
        if bool(self.bad):
            raise FloatingPointError('nonfinite FP8 operand')
        if self.profile is not None:
            times = {}
            self.profile[-1][-1].synchronize()
            for name, reverse, start, end in self.profile:
                key = ('dx_' if reverse else 'forward_') + name
                times[key] = times.get(key, 0.) + start.elapsed_time(end)
            self.stats['mm_ms'] = times
            self.profile.clear()
        self.count += 1
        return grad

    @torch.no_grad()
    def close(self):
        torch.cuda.synchronize(self.graph.device)
        if self.graph.weights.residency is self:
            self.graph.weights.residency = None
        if getattr(self, "dirty", False):
            for slot, key in enumerate(self.off.in_slot):
                self.off.ring_flat[slot].copy_(self.off.cpu_flat[key])
        self.source.clear()
        self.host.clear()
        self.gains.clear()
        for layer, cpu in self.restore.items():
            layer.weight.data = cpu.to(self.graph.device)
        self.restore.clear()
