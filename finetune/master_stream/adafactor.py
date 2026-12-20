"""Single-device FP32 Adafactor on trainable BF16 leaves."""
import torch

from .storage import MasterStore


class StreamStep:
    """One independent FP32 Adafactor update per leaf. No gradient accumulation."""
    def __init__(self, model, lr, deferred=False, split=False, overlap=False, fused=False, depth=1, parallel=False,
                 *, route=None, reserve_mib=3072, host_reserve_mib=4096, pipeline=False, fused_vectors=False):
        if fused_vectors and not parallel:
            raise ValueError("Fused vectors require parallel mode with resident small masters")
        if pipeline and not (fused and overlap):
            raise ValueError("Pipelining requires fused updates and asynchronous transfers")
        if parallel and (deferred or not (fused and overlap)):
            raise ValueError("Parallel matrix updates require --fused --overlap without --deferred")
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            raise ValueError("In-backward updates require single-process training")
        self.store = MasterStore(model.named_parameters(remove_duplicate=False), split=split, overlap=overlap,
                                 depth=depth, resident_small=parallel, route=route, reserve_mib=reserve_mib,
                                 host_reserve_mib=host_reserve_mib, fused_lr=lr if fused else None,
                                 pipeline=pipeline)
        self.params = self.store.params
        device = self.store.device
        if fused and ((not split and route is None) or device.type != "cuda" or device.index != torch.cuda.current_device()):
            raise ValueError("Fused updates require split or explicit routing on the current CUDA device")
        self.worker = torch.cuda.Stream(device=device) if parallel else None
        self.factor = None
        self.fused_count = 0
        self.pipeline = pipeline and self.store.transfers is not None
        self.fused_vectors = parallel and (pipeline or fused_vectors)
        self.direct_count = 0
        self.vector_count = 0
        if fused:
            from .fused_factor import MatrixFactor, RawFactor
            self.factor = (MatrixFactor if self.store.mode == "split" else RawFactor)(lr)
        self.master = self.store.buffers
        self.deferred = deferred
        self.opts, self.pending, self.seen = {}, {}, set()
        self.handles = []
        for name, p in self.params.items():
            # Keep factored statistics on device. Only the current FP32 weight
            # and gradient have to fit beside the checkpointed BF16 model.
            slot = torch.empty(0, device=p.device, dtype=torch.float32)
            opt = torch.optim.Adafactor([slot], lr=lr, foreach=False)
            self.opts[name] = (slot, opt)
            self.handles.append(p.register_post_accumulate_grad_hook(lambda w, n=name: self.consume(n, w)))

    @torch.no_grad()
    def consume(self, name, p):
        if name in self.seen:
            raise RuntimeError(f"Repeated gradient for {name}")
        self.seen.add(name)
        grad, p.grad = p.grad, None
        if self.deferred:
            self.pending[name] = grad.cpu()
        else:
            self.update(name, p, grad)

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        if self.worker is not None:
            self.worker.synchronize()
        self.store.abort()

    @torch.no_grad()
    def update(self, name, p, grad):
        slot, opt = self.opts[name]
        if (self.fused_vectors and p.ndim == 1
                and name not in self.store.large and grad.is_contiguous()):
            # Small resident vectors normally cause two device-to-host
            # synchronizations each, stalling subsequent backward launches.
            w = self.store.read(name)
            out, finite = self.factor.vector_update(p, w, grad, opt.state[slot])
            torch.autograd.graph.increment_version(p)
            self.store._commit(name, out, finite)
            self.vector_count += 1
            return
        if (self.factor is not None and p.ndim == 2 and name in self.store.large and p.numel() <= 2**31 - 1024
                and p.is_cuda and p.dtype == torch.bfloat16 and p.is_contiguous() and grad.is_contiguous()):
            if self.worker is not None:
                # This leaf's last backward consumer is done. Only the optimizer
                # stream reads its gradient now. Join before the next forward.
                self.worker.wait_stream(torch.cuda.current_stream(p.device))
                grad.record_stream(self.worker)
            with torch.cuda.stream(self.worker):
                if self.pipeline:
                    self.direct_count += int(self.factor.pipeline_update(self.store, name, grad, opt.state[slot]))
                else:
                    w = self.store.read(name)
                    buf, finite = self.factor.update(p, w, grad.to(p.device).float(), opt.state[slot])
                    torch.autograd.graph.increment_version(p)
                    self.store._commit(name, buf, finite)
            self.fused_count += 1
            return
        slot.set_(self.store.read(name))
        try:
            slot.grad = grad.to(p.device).float()
            self.store.checks.append(torch.isfinite(slot.grad).all())
            opt.step()
            self.store.write(name, slot)
        finally:
            slot.grad = None
            slot.set_()

    @torch.no_grad()
    def finish(self):
        if self.params.keys() != self.seen:
            raise RuntimeError(f"Missing gradients: {self.params.keys() - self.seen}")
        if self.deferred:
            for name, p in self.params.items():
                self.update(name, p, self.pending.pop(name))
        if self.worker is not None:
            torch.cuda.current_stream(self.store.device).wait_stream(self.worker)
        self.store.finish()
        self.seen.clear()

    def tensors(self):
        if self.seen:
            raise RuntimeError("Cannot export partial step")
        for name, master in self.store.tensors():
            slot, opt = self.opts[name]
            yield "master." + name, master
            for key, val in sorted(opt.state[slot].items()):
                yield f"{key}.{name}", val.cpu()

    @torch.no_grad()
    def restore(self, f, step):
        for name, p in self.params.items():
            slot, opt = self.opts[name]
            w = f.get_tensor("master." + name)
            if w.shape != p.shape or w.dtype != torch.float32:
                raise ValueError(name)
            if not torch.isfinite(w).all():
                raise ValueError(f"Nonfinite master: {name}")
            local = w.to(p.device)
            self.store.write(name, local)
            del local
            keys = ["row_var", "col_var"] if w.ndim > 1 else ["variance"]
            state = opt.state[slot]
            state["step"] = f.get_tensor("step." + name)
            if state["step"].item() != step:
                raise ValueError("Inconsistent optimizer step")
            for k in keys:
                v = f.get_tensor(f"{k}.{name}")
                shape = list(w.shape)
                if k != "variance":
                    shape[-1 if k == "row_var" else -2] = 1
                if (list(v.shape) != shape or v.dtype != torch.float32 or
                        not torch.isfinite(v).all() or (v < 0).any()):
                    raise ValueError(f"Bad optimizer state {k}.{name}")
                state[k] = v.to(p.device)
        self.store.finish(learn=False)
