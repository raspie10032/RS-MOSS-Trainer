"""Overlap intermediate local exports with training using an independent CPU snapshot."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace


class LocalExports:
    def __init__(self, stack):
        self.executor = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        self.pending = None
        stack.callback(self.wait)

    def wait(self):
        if self.pending is not None:
            future, self.pending = self.pending, None
            future.result()

    def snapshot(self, network, dtype):
        import torch
        self.wait()
        # Match upstream's CPU cast. Never give the writer a live module or GPU tensor.
        state = {k: v.detach().to(device="cpu", copy=True, non_blocking=True)
                 for k, v in network.state_dict().items()}
        torch.cuda.current_stream().synchronize()
        save = type(network).save_weights
        frozen = SimpleNamespace(state_dict=lambda: state)

        def submit(file, requested, metadata):
            if requested != dtype:
                raise ValueError("Unexpected Anima checkpoint dtype")
            self.pending = self.executor.submit(save, frozen, file, dtype, dict(metadata))

        return SimpleNamespace(save_weights=submit)
