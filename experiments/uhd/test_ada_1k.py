"""CPU-only contract checks for the experimental Ada profile."""

import io
import os
import tempfile
import tomllib
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import train
from rs_moss import ada
from rs_moss.ada import dataset


def options(*extra):
    paths = ("dit", "text-encoder", "vae", "dataset", "output")
    return train.options([*(f"--{key}=example" for key in paths), *extra])


class TestAda(unittest.TestCase):
    def test_lossy(self):
        self.assertIsNone(options("--blackwell").gb206)
        for rank in (8, 32, 37, 64):
            for mode in ("linear8-pack", "linear8-dense"):
                a = options("--blackwell", "--gb206", mode, "--rank", str(rank))
                self.assertEqual((a.gb206, a.rank), (mode, rank))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            options("--ada-1k", "--gb206", "linear8-pack")

    def test_default_unchanged(self):
        with patch.dict(os.environ, {}, clear=True):
            a = options()
            cmd = train.command(a)
            self.assertFalse(a.ada_1k)
            self.assertIsNone(a.audit_warmup)
            self.assertEqual(cmd[cmd.index("--blocks_to_swap") + 1], "32")

    def test_flags(self):
        with patch.dict(os.environ, {}, clear=True):
            a = options("--ada-1k", "--audit", "18", "--audit-warmup", "6")
            ada.configure(os.environ)
            cmd = train.command(a)
            self.assertTrue(a.ada_1k)
            self.assertEqual(a.audit_warmup, 6)
            self.assertEqual(cmd[cmd.index("--blocks_to_swap") + 1], "18")
            self.assertEqual(os.environ["MOSS_ROUTE"], "r")
            self.assertIn("--moss_deterministic", cmd)
            self.assertNotIn("--ada-1k", cmd)

    def test_variable_adapters(self):
        for flags in [("--ada-1k",), ("--blackwell",), ("--mode", "stock")]:
            with self.subTest(flags=flags):
                a = options(*flags, "--rank", "37", "--alpha", "19.125")
                self.assertEqual(a.single_pass, a.mode != "stock")
                cmd = train.command(a)
                self.assertEqual(cmd[cmd.index("--network_dim") + 1], "37")
                self.assertEqual(cmd[cmd.index("--network_alpha") + 1], "19.125")
                self.assertEqual(options(*flags, "--rank", "64").alpha, 64)

    def test_incompatible_flags(self):
        for flags in (
            ("--ada-1k", "--native-backward"),
            ("--blackwell", "--native-backward"),
            ("--mode", "stock", "--blackwell"),
            ("--ada-1k", "--blackwell"),
            ("--rank", "37"),
            ("--ada-1k", "--rank", "0"),
            ("--blackwell", "--alpha", "-1"),
            ("--blackwell", "--alpha", "nan"),
            ("--ada-1k", "--alpha", "inf"),
            ("--mode", "stock", "--ada-1k"),
            ("--audit-warmup", "6"),
            ("--audit", "6", "--audit-warmup", "6"),
            ("--audit", "6", "--audit-warmup", "0"),
        ):
            with (
                self.subTest(flags=flags),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                options(*flags)

    def test_reject_overrides_before_mutation(self):
        for k, v in (
            ("MOSS_SWAP", "32"),
            ("MOSS_ROUTE", "b"),
            ("MOSS_BWD", "auto"),
            ("MOSS_DQ_HEADS", "1"),
        ):
            env = {k: v}
            with self.assertRaisesRegex(ValueError, k):
                ada.configure(env)
            self.assertEqual(env, {k: v})

    def test_check_device_and_build(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(ada, "__file__", str(Path(d) / "ada" / "__init__.py")),
        ):

            def check(sm, version="13.0", blackwell=False):
                ada.check_device(
                    SimpleNamespace(
                        cuda=SimpleNamespace(get_device_capability=lambda: sm),
                        version=SimpleNamespace(cuda=version),
                    ), blackwell=blackwell
                )

            for sm, version in [((12, 0), "13.0"), ((8, 6), "13.0"), ((8, 9), "13.1")]:
                with self.assertRaisesRegex(SystemExit, "Ada"):
                    check(sm, version)
            build = Path(d) / "build"
            build.mkdir()
            for name in ("kv.so", "ada_dstream.so"):
                with self.assertRaisesRegex(SystemExit, name):
                    check((8, 9))
                (build / name).touch()
            check((8, 9))
            check((12, 0), blackwell=True)
            for sm, version in [((8, 9), "13.0"), ((12, 0), "13.1")]:
                with self.assertRaisesRegex(SystemExit, "Blackwell"):
                    check(sm, version, blackwell=True)

    def test_three_mixed_groups(self):
        with tempfile.TemporaryDirectory() as d:
            images = Path(d) / "local"
            root = Path(d) / "example 캡션"
            with self.assertRaises(FileNotFoundError):
                dataset.prepare(root, images)
            for name in dataset.NAMES:
                src = images / name / "contents/images/5120x2880.png"
                src.parent.mkdir(parents=True)
                src.write_bytes(name.encode())
            path = dataset.prepare(root, images)
            train.dataset_check(path)
            groups = tomllib.loads(path.read_text(encoding="utf-8"))["datasets"]
            self.assertEqual([tuple(g["resolution"]) for g in groups], list(dataset.SIZES))
            for g in groups:
                sub = g["subsets"][0]
                folder = Path(sub["image_dir"])
                self.assertEqual((g["batch_size"], sub["num_repeats"]), (1, 1))
                for name in dataset.NAMES:
                    self.assertEqual((folder / f"{name}.png").read_bytes(), name.encode())
                    self.assertEqual(
                        (folder / f"{name}.txt").read_text(), f"landscape wallpaper, {name}\n"
                    )
            with self.assertRaises(FileExistsError):
                dataset.prepare(root, images)


class TestAdaComparison(unittest.TestCase):
    def setUp(self):
        from compare_ada_1k import compare_ada

        self.compare = compare_ada

        def digest(n):
            return dict(n=n, sha256="0" * 64)

        def report(mode, swap):
            rows = []
            for step in range(1, 19):
                row = dict(
                    step=step,
                    shape=[[96, 168], [128, 128], [168, 96]][step % 3],
                    lr=1e-4,
                    output=digest(2),
                )
                if step <= 6 or step == 18:
                    row.update(
                        weights=digest(504),
                        gradients=digest(504),
                        adam=digest(1512),
                        rng=digest(2),
                        host_rng="0" * 64,
                    )
                rows.append(row)
            return dict(
                mode=mode,
                swap=swap,
                steps=rows,
                rank=32,
                alpha=32,
                deterministic=True,
                optimizer="AdamW",
                warmup=6,
                mean=1,
                loop_seconds=12,
                original=digest(504),
                rng_initial=digest(2),
                host_initial="0" * 64,
                first_batch_host="1" * 64,
                seed=42,
                dataset="mix1k",
                tile=1280,
                overlap=192,
                gpu="Ada",
                torch="2.14.0+cu130",
                torch_cuda="13.0",
            )

        self.stock = report("stock", 32)
        self.boost = report("boost", 18)
        self.boost["host_initial"] = "2" * 64
        hits = self.boost["kernels"] = dict(
            split_bwd=756, shared_bwd=756, chain_dx=756, ffn_compact=756, tail_first_enabled=756
        )
        for n in ada.ROWS:
            hits[f"producer_{n}"] = 1
            hits[f"verified_{n}"] = 2

    def test_reports_initial_host_difference(self):
        self.assertFalse(self.compare(self.stock, self.boost)["host_initial_equal"])

    def test_reject_bad_first_batch(self):
        self.boost["first_batch_host"] = "3" * 64
        with self.assertRaisesRegex(ValueError, "first_batch_host"):
            self.compare(self.stock, self.boost)

    def test_reject_missing_kernel(self):
        self.boost["kernels"]["split_bwd"] -= 1
        with self.assertRaisesRegex(ValueError, "split_bwd"):
            self.compare(self.stock, self.boost)

    def test_reject_gradient_difference(self):
        self.boost["steps"][-1]["gradients"]["sha256"] = "4" * 64
        with self.assertRaisesRegex(ValueError, "gradients"):
            self.compare(self.stock, self.boost)

    def test_variable_pair_and_blackwell_copy_contract(self):
        from compare_ada_lengths import compare_lengths
        for audit in (self.stock, self.boost):
            audit.update(swap=18, rank=37, alpha=19.125, reference_host=False, peak_MiB=100)
        self.boost["blackwell"] = True
        self.boost["kernels"].update(single_pass_steps=18, checked_4225=1, verified_4225=2, n_4225=756)
        for step in self.boost["steps"]:
            step["transfer"] = dict(local=5, route="r", rows=4225, a_sent=17, returned=17,
                                    a_calls=82, chunk=8 * 1024**2, h2d_fifo=True)
        self.assertEqual(compare_lengths(self.stock, self.boost)["profile"], "blackwell")
        for key, value in [("rank", 64), ("alpha", 19.0), ("swap", 32)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare_lengths(dict(self.stock, **{key: value}), self.boost)
        self.boost["steps"][0]["transfer"]["h2d_fifo"] = False
        with self.assertRaisesRegex(ValueError, "FIFO"):
            compare_lengths(self.stock, self.boost)
