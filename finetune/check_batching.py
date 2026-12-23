"""Run with python finetune/check_batching.py. No CUDA or model required."""
import unittest
import sys
from pathlib import Path
import torch
from batching import collate, draw_inputs, epoch_batches, input_reserve_mib, make_buckets, split_checkpoints


class TestBatches(unittest.TestCase):
    def test_input_budget(self):
        def row(h, n):
            return torch.empty(1, 32, h, 128), torch.empty(1, n, 32), None
        data = [row(128, 9), row(128, 32), row(192, 17)]
        tokens = {}
        buckets = make_buckets(data, lambda x: x, tokens)
        self.assertEqual(tokens, {(128, 128): 4128, (192, 128): 6161})
        self.assertEqual(input_reserve_mib(buckets, tokens, 4, 3072, 84), 64 * 84)
        self.assertEqual(input_reserve_mib(buckets, tokens, 1, 3072, 42), 64 * 42)

    def test_split_replay_and_isolation(self):
        sd = Path(__file__).resolve().parents[1] / ".runtime" / "accelerated"
        if not (sd / "library/moss_image_models.py").exists():
            self.skipTest("Run bootstrap.py for the tiny MOSS integration test")
        sys.path.insert(0, str(sd))
        self.addCleanup(sys.path.remove, str(sd))
        from library.moss_image_models import MossImage
        torch.manual_seed(12)
        model = MossImage(dim=64, num_heads=2, num_layers=2, text_dim=32,
                          ffn_dim=128, split_attn=True)
        model.enable_gradient_checkpointing()
        x, t = torch.randn(4,128,3,5), torch.rand(4) * 1000
        c = torch.randn(4,7,32)
        mask = (torch.arange(7)[None,:] < torch.tensor([2,3,7,6])[:,None]).int()
        def step():
            model.zero_grad(set_to_none=True)
            y = model(x,t,c,mask)
            y.float().square().mean().backward()
            return [y.detach()] + [p.grad.clone() for p in model.parameters()]

        expected = step()
        split_checkpoints(model)
        observed = step()
        for a,b in zip(expected, observed, strict=True):
            self.assertTrue(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))
        with torch.no_grad():
            c[mask == 0] = 123
            self.assertTrue(torch.equal(observed[0], model(x,t,c,mask)))
            c[1] *= -1
            x[1] *= -1
            changed = model(x,t,c,mask)
            self.assertTrue(torch.equal(observed[0][[0,2,3]], changed[[0,2,3]]))
            self.assertFalse(torch.equal(observed[0][1], changed[1]))

    def test_order_and_tail(self):
        data = [(torch.empty(1, 32, 2, n), None, None) for n in [4, 6, 4, 6, 4, 4, 6, 6, 4]]
        buckets = make_buckets(data, lambda x: x)
        original = {k: list(v) for k, v in buckets.items()}
        flat = None
        for size in (1, 2, 4):
            groups = list(epoch_batches(buckets, size, 43))
            for ids in groups:
                self.assertLessEqual(len(ids), size)
                self.assertEqual(len({data[i][0].shape for i in ids}), 1)
            order = sum(groups, [])
            self.assertEqual(sorted(order), list(range(len(data))))
            if flat is not None:
                self.assertEqual(flat, order)
            flat = order
        self.assertEqual(buckets, original)
        self.assertEqual(sorted(map(len, groups)), [1, 4, 4])

    def test_padding(self):
        def row(h, n):
            return torch.rand(1, 32, h, 4), torch.rand(1, n, 8).bfloat16(), torch.ones(1, n, dtype=torch.int32)
        a, b = row(6, 3), row(6, 7)
        z, ctx, mask = collate([a, b])
        self.assertEqual(z.shape, (2, 32, 6, 4))
        self.assertTrue(torch.equal(a[1][0], ctx[0,:3]))
        self.assertTrue(torch.equal(b[1][0], ctx[1]))
        self.assertFalse(ctx[0,3:].any())
        self.assertEqual(mask.sum(1).tolist(), [3,7])
        self.assertEqual(mask.dtype, torch.int32)
        with self.assertRaises(ValueError):
            collate([a, row(8, 2)])

    def test_noise_timestep(self):
        x = torch.empty(4,128,5,6)
        torch.manual_seed(42)
        ref = [draw_inputs(v) for v in x.split(1)]
        end = torch.get_rng_state()
        for size in (2,4):
            torch.manual_seed(42)
            batch = [draw_inputs(v) for v in x.split(size)]
            for a, b in zip(zip(*ref), zip(*batch), strict=True):
                self.assertTrue(torch.equal(torch.cat(a), torch.cat(b)))
            self.assertTrue(torch.equal(torch.get_rng_state(), end))


if __name__ == '__main__':
    unittest.main()
