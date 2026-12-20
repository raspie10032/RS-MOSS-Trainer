"""Run with -B, optionally --cuda on one free GPU. Only uses synthetic values."""
import argparse
import unittest
from unittest.mock import Mock, patch

import torch
from master_stream import MasterStore, StreamStep
from master_stream.routing import decide, _probe
from check_common import same


class Routing(unittest.TestCase):
    def test_limits(self):
        skip = Mock(side_effect=AssertionError("probe not expected"))
        def pick(vram, ram, **kw):
            return decide(100, 55, vram, 20, ram, skip, **kw)[0]
        self.assertEqual(pick(120, 0), "resident")
        self.assertEqual(pick(119, 55), "split")
        self.assertEqual(pick(119, 45, small=10), "split")
        self.assertEqual(pick(60, 100, raw_stage=80, split_stage=60), "split")
        with self.assertRaises(MemoryError):
            pick(59, 100, raw_stage=80, split_stage=60)
        with self.assertRaises(MemoryError):
            pick(119, 54)
        with self.assertRaises(MemoryError):
            pick(120, -1)
        self.assertEqual(decide(100, 100, 90, 20, 100, skip)[0], "raw")

    def test_timing(self):
        for t, expected in ((94, "split"), (95, "raw"), (110, "raw")):
            self.assertEqual(decide(100, 55, 90, 20, None,
                             lambda: dict(raw=100, split=t))[0], expected)
        self.assertEqual(decide(100, 55, 90, 20, 100,
                         Mock(side_effect=torch.cuda.OutOfMemoryError))[0], "split")
        with self.assertRaisesRegex(RuntimeError, "bit check"):
            decide(100, 55, 90, 20, 100, Mock(side_effect=RuntimeError("bit check")))

    def test_cpu(self):
        p = torch.nn.Parameter(torch.ones(65537, dtype=torch.bfloat16))
        s = MasterStore([("p", p)], route="auto")
        self.assertEqual(s.mode, "resident")
        s.write("p", p.float() + 1e-5)
        s.finish()
        a = s.read("p")
        a.zero_()
        self.assertTrue(s.read("p").min() > 0)
        with self.assertRaises(ValueError):
            MasterStore([("p", p)], route="invalid")


def check_cuda():
    device = torch.device("cuda:0")
    assert torch.cuda.device_count() == 1
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(89)
    rng = torch.cuda.get_rng_state()
    for overlap in (True, False):
        for lr in (None, 1e-4):
            ms = _probe(device, 257*259, overlap, 2, lr)
            assert min(ms.values()) > 0
    assert min(_probe(device, 257*259, True, 2, 1e-4, pipeline=True).values()) > 0
    assert torch.equal(rng, torch.cuda.get_rng_state())

    from master_stream.fused_factor import preflight_vectors
    assert preflight_vectors(device, 1e-4) == 25
    assert torch.equal(rng, torch.cuda.get_rng_state())

    # A replacement can change the scale even with the same shape. Do not
    # reuse the norm of the previous master after reseeding a live store.
    from master_stream.fused_factor import MatrixFactor
    p = torch.nn.Parameter(torch.ones(257, 259, device=device, dtype=torch.bfloat16))
    store = MasterStore([("w", p)], route="split", overlap=True)
    try:
        factor = MatrixFactor(1e-4)
        grad, state = torch.ones_like(p), {}
        for i in range(2):
            if i:
                store.reseed("w", torch.full_like(p, 0.1234, dtype=torch.float32))
                assert "w" not in store.norms
                state = {}
            ref = store.read("w")
            opt = torch.optim.Adafactor([ref], lr=1e-4, foreach=False)
            for j in range(2):
                ref.grad = grad.float()
                opt.step()
                assert factor.pipeline_update(store, "w", grad, state) == bool(j)
                store.finish()
                same(store.read("w"), ref, "reseed")
                same(state, opt.state[ref], "reseed.state")
                assert torch.equal(grad, torch.ones_like(grad))
    finally:
        store.abort()

    def execute(route, picked=None, pipeline=False, fused_vectors=False):
        torch.manual_seed(31)
        model = torch.nn.Sequential(torch.nn.Linear(259, 257), torch.nn.Linear(257, 261)).to(
            device=device, dtype=torch.bfloat16)
        with patch("master_stream.routing._probe", return_value=dict(
                raw=1, split=0.8 if picked == "split" else 1.2)):
            stepper = StreamStep(model, 1e-4, route=route, overlap=True, fused=True, parallel=True,
                                 depth=2, reserve_mib=65536 if picked else 128, pipeline=pipeline,
                                 fused_vectors=fused_vectors)
        try:
            expected = picked or ("resident" if route == "auto" else route)
            assert stepper.store.mode == expected
            assert (stepper.store.transfers is None) == (expected == "resident")
            for k, p in stepper.params.items():
                stepper.store.write(k, p.detach().float() + 0.00001)
            stepper.store.finish(learn=False)
            for _ in range(4):
                x = torch.randn(2, 259, device=device, dtype=torch.bfloat16)
                model(x).float().square().mean().backward()
                stepper.finish()
            assert stepper.fused_count == 8
            assert stepper.vector_count == (8 if pipeline or fused_vectors else 0)
            assert stepper.direct_count == (6 if pipeline and expected == "split" else 0)
            return dict(stepper.tensors()), {k: t.cpu() for k, t in model.state_dict().items()}
        finally:
            stepper.close()
    ref, anchor = execute("raw")
    for route, picked in (("auto", None), ("auto", "raw"), ("auto", "split"),
                          ("resident", None), ("split", None)):
        for pipeline, fused_vectors in ((False, False), (False, True), (True, False)):
            masters, bf = execute(route, picked, pipeline, fused_vectors)
            same(masters, ref, "masters+optimizer")
            same(bf, anchor, "bf16")
    print("PASS CUDA probe RNG, auto and manual resident/raw/split, 4 identical updates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    unittest.main(argv=["check_routing"], exit=False).result.wasSuccessful() or exit(1)
    if args.cuda:
        check_cuda()
