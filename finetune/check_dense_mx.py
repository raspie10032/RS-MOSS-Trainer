"""Run with CUDA_VISIBLE_DEVICES set to an SM120 device."""
from types import SimpleNamespace
import unittest
import torch

@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0), "SM120")
class DenseChecks(unittest.TestCase):
    def test_restore_fill(self):
        from unittest.mock import patch
        import train
        settings = torch.utils.deterministic
        previous = settings.fill_uninitialized_memory
        try:
            for initial in (True, False):
                settings.fill_uninitialized_memory = initial
                def fail(args):
                    self.assertFalse(settings.fill_uninitialized_memory)
                    raise ValueError("stop")
                with patch.object(train, "_run", fail), self.assertRaisesRegex(ValueError, "stop"):
                    train.run(SimpleNamespace(mxfp8_dense=True))
                self.assertEqual(settings.fill_uninitialized_memory, initial)
        finally:
            settings.fill_uninitialized_memory = previous

    def test_pack_tiles(self):
        from dense_mx import pack, pack_both
        torch.manual_seed(19)
        bad = torch.zeros((), device="cuda", dtype=torch.int32)
        for shape in ((1, 31), (65, 129), (273, 256)):
            x = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
            x[0].zero_()
            both = pack_both(x, bad)
            for transpose in (False, True):
                v, scales = pack(x, bad, transpose)
                for single, fused in zip((v, scales), both[int(transpose)], strict=True):
                    self.assertTrue(torch.equal(single.view(torch.uint8), fused.view(torch.uint8)))
                a = x.T if transpose else x
                m, n = a.shape
                padded = a.new_zeros((scales.size(0)*128, v.size(1)), dtype=torch.float32)
                padded[:m, :n] = a
                groups = padded.view(len(padded), -1, 32)
                peak = groups.abs().amax(-1)
                exp = torch.where(peak == 0, 0, torch.ceil(torch.log2(peak.double()/448))).int()
                ref = (groups * torch.exp2(-exp.float()).unsqueeze(-1)).view_as(padded)
                ref = ref[:len(v)].to(v.dtype)
                swizzled = (exp + 127).byte().view(len(padded)//128, 4, 32, -1, 4).permute(0, 3, 2, 1, 4)
                self.assertTrue(torch.equal(v.view(torch.uint8), ref.view(torch.uint8)))
                self.assertTrue(torch.equal(scales.view(torch.uint8), swizzled))
        self.assertEqual(bad.item(), 0)

    def test_shared_inputs(self):
        from dense_mx import install, pack, product
        names = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
        proj = SimpleNamespace(**{name: torch.nn.Linear(256, 256, bias=False, device="cuda",
                                                        dtype=torch.bfloat16) for name in names})
        model = SimpleNamespace(layers=[SimpleNamespace(proj=proj)])
        install(model, torch.device("cuda"))
        stats = model.mx_stats
        x = torch.randn(1, 129, 256, device="cuda", dtype=torch.bfloat16)
        for change in ("none", "mutation", "replacement"):
            stats.shared = 0
            proj.q(x)
            if change == "mutation":
                x.neg_()
            elif change == "replacement":
                x = x.roll(1, dims=1)
            for layer in (proj.k, proj.v):
                expected = product(pack(x[0], stats.bad), pack(layer.weight.detach(), stats.bad))
                self.assertTrue(torch.equal(layer(x)[0].view(torch.int16), expected[:129].view(torch.int16)))
            self.assertEqual(stats.shared, 2 if change == "none" else 0)
            proj.k(x)
            self.assertEqual(stats.shared, 2 if change == "none" else 0)

    def test_gradients(self):
        from dense_mx import Dense, pack, product
        torch.manual_seed(31)
        stats = SimpleNamespace(bad=torch.zeros((), dtype=torch.int32, device="cuda"), forward=0, backward=0)
        w = torch.randn(512, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        # Reuse the parameter object through an in-place update, with an odd K for dW.
        x = torch.randn(3, 91, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        g = torch.randn(3, 91, 512, device="cuda", dtype=torch.bfloat16)
        for _ in range(2):
            y = Dense.apply(x, w, stats)
            y.backward(g)
            with torch.no_grad():
                a, b = x.flatten(0, 1), g.flatten(0, 1)
                def ref(l, r):
                    return product(pack(l.contiguous(), stats.bad), pack(r.contiguous(), stats.bad))[:len(l)]
                self.assertTrue(torch.equal(y.flatten(0, 1), ref(a, w)))
                self.assertTrue(torch.equal(x.grad.flatten(0, 1), ref(b, w.T)))
                self.assertTrue(torch.equal(w.grad, ref(b.T, a.T)))
                for actual, expected in ((y.flatten(0, 1), a.float() @ w.float().T),
                                         (x.grad.flatten(0, 1), b.float() @ w.float()),
                                         (w.grad, b.float().T @ a.float())):
                    self.assertLess((actual.float()-expected).norm()/expected.norm(), .06)
                w.add_(w.grad, alpha=-.01)
                w.grad = x.grad = None
        self.assertEqual(stats.bad.item(), 0)
        pack(torch.full_like(w, float("nan")), stats.bad)
        self.assertEqual(stats.bad.item(), 1)

    def test_checkpoint(self):
        from batching import BlockInputs
        for offload in (True, False):
            for overflow in (True, False):
                x = torch.ones(1, 7, 3072, device="cuda", dtype=torch.bfloat16)
                x.flatten()[::8 if overflow else 256] = -1e-20
                buf = BlockInputs(x.shape, 1, x.device, compress=True, offload=offload)
                actual = buf.unpack(buf.pack(x))
                self.assertEqual(buf.compressed, int(not overflow))
                self.assertTrue(torch.equal(actual.view(torch.int16), x.view(torch.int16)))

if __name__ == "__main__":
    unittest.main()
