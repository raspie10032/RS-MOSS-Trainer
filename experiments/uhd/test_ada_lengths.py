"""CPU tests for variable-length dispatch and the host page budget."""

import tempfile
import tomllib
import unittest
from pathlib import Path

from prepare_ada_lengths import BOUNDARY, CASES, CAPTIONS, CONTEXT, TRANSITIONS, prepare
from rs_moss.ada import configure
from rs_moss.ada.layout import WIDTHS, activation, head_group, layout, streamable
from rs_moss.budget import BLOCKS, MiB, PAGE


class AdaLayoutTests(unittest.TestCase):
    def test_pinned_ram_cap(self):
        for value in ("", "0", "-1", "1.5", "255", "auto"):
            env = {"MOSS_RAM": value}
            with self.assertRaisesRegex(ValueError, "MOSS_RAM"):
                configure(env)
            self.assertEqual(env, {"MOSS_RAM": value})
        env = {}
        configure(env)
        self.assertEqual(env["MOSS_RAM"], "13312")
        env["MOSS_RAM"] = "20480"
        configure(env)
        self.assertEqual(env["MOSS_RAM"], "20480")
        self.assertIsNone(layout(8192, 6200 * MiB, 13312 * MiB))
        self.assertIsNotNone(layout(8192, 6200 * MiB, 20480 * MiB))

    def test_activation_not_adapter(self):
        self.assertFalse(activation((32, 3072), 32))
        self.assertFalse(activation((1, 3072), 32))
        self.assertFalse(activation((1, 33, 3072), 32))
        for shape in ((1, 32, 3072), (1, 24, 32, 128), (1, 32, 24, 128), (32, 16384)):
            self.assertTrue(activation(shape, 32))

    def test_same_length_different_budgets(self):
        self.assertEqual(layout(4096, 13600 * MiB, 0), (7, 0))
        self.assertIsNone(layout(4096, 6500 * MiB, 0))
        self.assertIsNone(layout(4096, 500 * MiB, 13312 * MiB))
        self.assertIsNotNone(layout(4096, 6500 * MiB, 13312 * MiB))

    def test_page_boundary_and_partial_column(self):
        # Just enough GPU storage to move the last few slots off a partial page.
        n = 6144
        size = 2 * n * WIDTHS[0]
        total = 2 * n * sum(WIDTHS)
        room = 52 * PAGE
        extra = ((total - 2 * size) * (BLOCKS - 1) - room + size - 1) // size
        self.assertTrue(0 < extra < BLOCKS - 1)
        free = 352 * MiB + 192 * 1024 * n + total + (2 * (BLOCKS - 1) + extra) * size
        self.assertEqual(layout(n, free, room), (2, extra))
        self.assertIsNone(layout(n, free - 1, room))
        self.assertIsNone(layout(n, free, room - 1))

    def test_plans_fit_both_pools(self):
        for n in (16, 32, 33, 63, 64, 129, 4224, 4225, 6144, 6656, 8192, 16399, 32415):
            sizes = [2 * n * w for w in WIDTHS]
            for vram in (4000, 6200, 7300, 13000):
                for ram in (0, 512, 10240, 13312):
                    plan = layout(n, vram * MiB, ram * MiB)
                    if plan is None:
                        continue
                    k, extra = plan
                    self.assertTrue(0 <= k <= len(sizes) and 0 <= extra < BLOCKS)
                    kept = sum(sizes) + (BLOCKS - 1) * sum(sizes[:k])
                    if extra:
                        kept += extra * sizes[k]
                    self.assertLessEqual(kept + 352 * MiB + 192 * 1024 * n, vram * MiB)
                    self.assertLessEqual(BLOCKS * sum(sizes) - kept, ram * MiB // PAGE * PAGE)

    def test_attention_wave_boundary(self):
        self.assertEqual(head_group(4224, 3, 66), 1)
        self.assertEqual(head_group(4225, 3, 66), 4)
        self.assertFalse(streamable(128, 3))
        self.assertTrue(streamable(129, 3))
        self.assertFalse(streamable(32415, 3))
        with self.assertRaises(ValueError):
            head_group(32415, 3, 66)
        for sms in (24, 46, 66, 128):
            for n in range(129, 18433, 63):
                group = head_group(n, 3, sms)
                nr = (n + 127) // 128 * 128
                self.assertEqual(24 % group, 0)
                self.assertLessEqual(group * nr * 2, 3 * 3072 * 4)
                if group > 1:
                    self.assertLessEqual(group * nr * nr * 2, 192 * MiB)

    def test_fixtures(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("Altai", "Coast"):
                f = root / name / "contents/images/5120x2880.png"
                f.parent.mkdir(parents=True)
                f.write_bytes(b"fixture")
            for name, cases in (("lengths", CASES), ("captions", CAPTIONS), ("boundary", BOUNDARY),
                                ("context", CONTEXT), ("transitions", TRANSITIONS)):
                prepare(root, root, name)
                sets = tomllib.loads((root / f"{name}.toml").read_text())["datasets"]
                for ds, (w, h, n) in zip(sets, cases, strict=True):
                    self.assertEqual(ds["resolution"], [w, h])
                    folder = Path(ds["subsets"][0]["image_dir"])
                    self.assertEqual(len(next(folder.glob("*.txt")).read_text().split()) + 10, n)
                with self.assertRaises(FileExistsError):
                    prepare(root, root, name)
