"""Adapter for optimizers whose updates are independent across parameters."""
import torch

from .storage import MasterStore


class LeafStep:
    """One persistent optimizer per leaf, one temporary FP32 parameter at a time.

    Call step() after backward (and optional clipping). For backward-in-step
    integration call update() per finished leaf, then finish() at the barrier.
    The caller owns gradient clearing, model serialization and RNG state.
    """
    def __init__(self, named_parameters, make_optimizer, **storage):
        self.store = MasterStore(named_parameters, **storage)
        self.slots, self.optimizers = {}, {}
        for name, p in self.store.params.items():
            slot = torch.empty(0, device=p.device, dtype=torch.float32)
            opt = make_optimizer(name, slot)
            if (len(opt.param_groups) != 1 or len(opt.param_groups[0]["params"]) != 1
                    or opt.param_groups[0]["params"][0] is not slot):
                raise ValueError("Factory must return an optimizer of its single FP32 slot")
            self.slots[name], self.optimizers[name] = slot, opt

    def _step_one(self, name, slot):
        self.optimizers[name].step()

    @torch.no_grad()
    def update(self, name, grad):
        p = self.store.params[name]
        slot = self.slots[name]
        try:
            if (grad.device != p.device or grad.shape != p.shape or grad.layout != torch.strided
                    or grad.dtype not in (torch.bfloat16, torch.float32)):
                raise ValueError(f"Expected dense BF16/FP32 gradient for {name}")
            slot.set_(self.store.read(name))
            slot.grad = grad.detach().to(dtype=torch.float32, copy=True)
            self.store.checks.append(torch.isfinite(slot.grad).all())
            self._step_one(name, slot)
            self._check_state(name, slot)
            self.store.write(name, slot)
        except Exception:
            self.store.abort()
            raise
        finally:
            slot.grad = None
            slot.set_()

    def _state(self, name, slot):
        return self.optimizers[name].state.get(slot, {})

    def _check_state(self, name, slot):
        for t in self._state(name, slot).values():
            if torch.is_tensor(t) and t.is_floating_point():
                ok = torch.isfinite(t).all()
                if ok.device == self.store.device:
                    self.store.checks.append(ok)
                elif not ok.item():
                    raise FloatingPointError(f"Nonfinite optimizer state for {name}")

    def finish(self):
        self.store.finish()

    def backward(self, loss):
        """One unscaled backward and update. Unused leaves stay untouched.

        Only for single-device graphs where each leaf finishes once, with no
        accumulation, distributed reduction, AMP scaler or global clipping.
        """
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            raise RuntimeError("In-backward updates require single-process training")
        if self.store.failed or self.store.written or any(p.grad is not None for p in self.store.params.values()):
            raise RuntimeError("Need a clean step and gradients cleared to None")
        handles = []
        def consume(p, name):
            self.update(name, p.grad)
            p.grad = None
        try:
            for name, p in self.store.params.items():
                self.store._check(name)
                handles.append(p.register_post_accumulate_grad_hook(lambda w, k=name: consume(w, k)))
            loss.backward()
            if not self.store.written:
                raise RuntimeError("No stream parameter received a gradient")
            self.finish()
        except Exception:
            self.store.abort()
            raise
        finally:
            for handle in handles:
                handle.remove()

    def step(self):
        try:
            for name, p in self.store.params.items():
                if p.grad is not None:
                    self.update(name, p.grad)
            self.finish()
        except Exception:
            self.store.abort()
            raise

    def _layout(self):
        return {"optimizers": {k: _typename(opt) for k, opt in self.optimizers.items()}}

    def _save_optimizer(self):
        return {k: opt.state_dict() for k, opt in self.optimizers.items()}

    def _restore_optimizer(self, state):
        if state.keys() != self.optimizers.keys():
            raise ValueError("Missing or extra optimizers")
        for k, opt in self.optimizers.items():
            opt.load_state_dict(state[k])

    def state_dict(self):
        """Materializes all FP32 masters on CPU. Save model and RNG separately."""
        return {"format": 1, "layout": self._layout(), "masters": dict(self.store.tensors()),
                "optimizer": self._save_optimizer()}

    def load_state_dict(self, checkpoint):
        if self.store.buffers or self.store.failed:
            raise RuntimeError("Restore into a new stepper")
        masters = checkpoint["masters"]
        if (checkpoint["format"] != 1 or checkpoint["layout"] != self._layout()
                or masters.keys() != self.slots.keys()):
            raise ValueError("Optimizer, parameter names or group ordering changed")
        for k, p in self.store.params.items():
            if masters[k].shape != p.shape or masters[k].dtype != torch.float32:
                raise ValueError(f"Bad master: {k}")
        try:
            self._restore_optimizer(checkpoint["optimizer"])
            for k, slot in self.slots.items():
                self._check_state(k, slot)
            self.store.finish(learn=False)
            for k, p in self.store.params.items():
                self.store.write(k, masters[k].to(p.device))
            self.store.finish(learn=False)
        except Exception:
            self.store.abort()
            raise


def _typename(obj):
    cls = type(obj)
    return f"{cls.__module__}.{cls.__qualname__}"


class GroupedStep(LeafStep):
    """One optimizer with a step_param(slot, group) method, e.g. sd-scripts.

    The factory gets a name -> empty FP32 slot mapping. Group membership is
    fixed, LR and other group options are live. Caller advances LR once per
    complete step. Never call optimizer.step() on the empty slots.
    """

    def __init__(self, named_parameters, make_optimizer, **storage):
        self.store = MasterStore(named_parameters, **storage)
        self.slots = {name: torch.empty(0, dtype=torch.float32, device=p.device)
                      for name, p in self.store.params.items()}
        self.optimizer = make_optimizer(dict(self.slots))
        if not callable(getattr(self.optimizer, "step_param", None)):
            raise TypeError("Expected a parameter-local step_param(slot, group)")
        self.names = self._bind()

    def _bind(self):
        by_id = {id(v): k for k, v in self.slots.items()}
        self.groups = {}
        layout = []
        for group in self.optimizer.param_groups:
            names = []
            for slot in group["params"]:
                name = by_id.get(id(slot))
                if name is None or name in self.groups:
                    raise ValueError("Unknown or duplicate FP32 slot")
                names.append(name)
                self.groups[name] = group
            layout.append(names)
        if self.groups.keys() != self.slots.keys():
            raise ValueError("Missing FP32 slots")
        return layout

    def _step_one(self, name, slot):
        self.optimizer.step_param(slot, self.groups[name])

    def _state(self, name, slot):
        return self.optimizer.state.get(slot, {})

    def _layout(self):
        if self._bind() != self.names:
            raise ValueError("Parameter groups changed")
        return {"groups": [list(g) for g in self.names], "type": _typename(self.optimizer)}

    def _save_optimizer(self):
        return self.optimizer.state_dict()

    def _restore_optimizer(self, state):
        # PyTorch matches state by positional IDs, even for equal-shaped parameters.
        groups = [g["params"] for g in state["param_groups"]]
        expected = [g["params"] for g in self._save_optimizer()["param_groups"]]
        if groups != expected:
            raise ValueError("Restored optimizer parameter IDs changed")
        self.optimizer.load_state_dict(state)
        self._layout()
