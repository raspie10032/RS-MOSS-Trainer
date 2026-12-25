"""Per-model lifetime. No changes to sd-scripts or the public trainer."""
from contextlib import ExitStack, contextmanager
import os
import torch
from . import replay, training
from .pages import Pages
from .transfer import Weights

@contextmanager
def activate(model, *, split):
    route=os.getenv('MOSS_ROUTE','auto')
    if route not in {'a','b','w','r','auto'}:
        raise ValueError("Expected auto, r (raw), a (activations), w (weights) or b (both)")
    with ExitStack() as stack:
        store=None
        def factory(*args):
            nonlocal store
            store=Pages(*args)
            if not split and "MOSS_WORKSPACE" not in os.environ:
                store.workspace=36 + 2 * int(store.prioritize_qk) + 4 * int(store.all_qkv)
            return store
        hits=stack.enter_context(replay.run(model,factory))
        if split:
            stack.enter_context(training.activate(model,hits,3))
        det=torch.utils.deterministic
        stack.callback(setattr,det,"fill_uninitialized_memory",det.fill_uninitialized_memory)
        det.fill_uninitialized_memory=False
        weights=Weights(model,route)
        carry = int(os.getenv("MOSS_WEIGHT_CARRY", "0"))
        stay = int(os.getenv("MOSS_WEIGHT_STAY", "0"))
        if carry or stay:
            from .residency import Residency
            if (route != 'b' or store.ffn_packets or not split or
                    not (store.qkv_mode == 'vram' or (store.all_qkv and store.qkv_mode == 'mixed'))):
                raise ValueError("weight residency requires compressed local or mixed all-QKV split training")
            store.residency = weights.residency = Residency(weights, carry, stay)
            stack.callback(weights.residency.close)
        def reset():
            row=weights.start(store,route)
            row.update(returned=0,unpacked=0)
        reset()
        weights.engine.submit=weights.submit
        stack.callback(setattr,weights.engine,"submit",weights.old)
        stack.callback(weights.engine.sync)
        print("RS Training Boost",dict(hits),route,flush=True)
        def check():
            store.check_cycle()
            if weights.residency is not None:
                weights.residency.finish()
            check.stats=store.row.copy()
            reset()
        check.counters=hits
        check.weight_cache = weights.summary.copy()
        # Audit-only ablation. Preserve placement, codec decisions and transfers.
        check.set_reuse=lambda enabled: setattr(store, "reuse", enabled)
        yield check
        print("RS counters",dict(hits),flush=True)
