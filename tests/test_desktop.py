"""Desktop job tests. No trained weights, GPU or display required."""
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from desktop import plan


class JobTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = base = Path(temp.name) / "모스 & data"
        data = base / "training"
        data.mkdir(parents=True)
        (data / "img.png").touch()
        (data / "img_moss_te.npz").touch()
        (data / "img_1024x1024_moss.npz").touch()
        (base / "examples").mkdir()
        (base / "examples/dataset.toml").write_bytes((plan.ROOT / "examples/dataset.toml").read_bytes())
        uhd = base / "experiments/uhd"
        for folder in (base, uhd):
            (folder / ".runtime").mkdir(parents=True)
            (folder / ".runtime/revision").touch()
        build = uhd / "rs_moss/build"
        build.mkdir(parents=True)
        for name in ("kv.so", "ada_dstream.so"):
            (build / name).touch()
        paths = {}
        for key, (sub, name) in plan.FILES.items():
            (base / sub).mkdir()
            (base / sub / name).touch()
            paths[key] = str(base / sub / name)
        self.assertEqual(plan.discover(base), paths)
        self.enterContext(patch.multiple(plan, ROOT=base, UHD=uhd))
        self.job = plan.Job("stock", sys.executable, "1", str(data), str(base / "run"),
                            epochs=10, rank=64, alpha=24.5, save_state=True, **paths)

    def test_stock(self):
        j = self.job
        j.validate(platform="win32")
        j.prepare()
        self.assertEqual(plan.Job(**json.loads((j.run / "settings.json").read_text(encoding="utf8"))), j)
        spec = tomllib.loads((j.run / "dataset.toml").read_text(encoding="utf8"))
        self.assertEqual(spec["datasets"][0]["subsets"][0]["image_dir"], j.dataset)
        self.assertIn(j.dit, j.argv())
        self.assertEqual(j.argv()[-1], "stock")
        self.assertEqual(j.environment()["MOSS_SWAP"], "32")
        with self.assertRaises(ValueError):
            j.prepare()

    def test_full_mx(self):
        j = replace(self.job, profile="full")
        for option in ("--mxfp8-dense", "--compress-inputs"):
            self.assertNotIn(option, j.argv())
            self.assertIn(option, replace(j, mxfp8_dense=True, compress_inputs=True).argv())
            self.assertNotIn(option, replace(self.job, mxfp8_dense=True, compress_inputs=True).argv())

    def test_profiles(self):
        for profile in ("ada", "blackwell", "blackwell_pack", "blackwell_dense", "cache", "full"):
            j = replace(self.job, profile=profile)
            if profile == "cache":
                j.validate(platform="win32")
            else:
                with self.assertRaises(ValueError):
                    j.validate(platform="win32")
            j.validate(platform="linux")
            args = j.argv()
            with patch.dict(os.environ, {"MOSS_CACHED": "1", "PYTHONPATH": "other"}):
                env = j.environment()
            self.assertNotIn("MOSS_CACHED", env)
            self.assertNotIn("PYTHONPATH", env)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "1")
            if profile in ("ada", "blackwell", "blackwell_pack", "blackwell_dense"):
                self.assertIn("--ada-1k" if profile == "ada" else "--blackwell", args)
                self.assertEqual(args[args.index("--alpha")+1], "24.5")
                self.assertEqual(env["MOSS_RAM"], "13312")
            if profile == "cache":
                self.assertNotIn("--dit", args)
                self.assertNotIn("--save-state", args)
            self.assertEqual("linear8-pack" in args, profile == "blackwell_pack")
            self.assertEqual("linear8-dense" in args, profile == "blackwell_dense")
            if profile in ("blackwell_pack", "blackwell_dense"):
                self.assertIn("PYTORCH_ALLOC_CONF", env)
            if profile == "full":
                self.assertNotIn("--rank", args)
                self.assertIn("--pipeline", args)
                self.assertEqual(args[args.index("--cache")+1], j.dataset)

    def test_reserve(self):
        j = replace(self.job, profile="ada", reserve=2048, limit=14400)
        j.validate(platform="linux")
        self.assertEqual(j.environment()["MOSS_LAYOUT_RESERVE_MIB"], "2048")
        self.assertEqual(j.environment()["MOSS_SWAP"], "18")
        self.assertNotIn("MOSS_LAYOUT_RESERVE_MIB", self.job.environment())
        for invalid in (-1, 14400):
            with self.assertRaises(ValueError):
                replace(j, reserve=invalid).validate(platform="linux")

    def test_tokenizer(self):
        model = self.root / "models--OpenMOSS-Team--MOSS-Image-Base"
        (model / "refs").mkdir(parents=True)
        revision = "f" * 40
        (model / "refs/main").write_text(revision)
        folder = model / "snapshots" / revision / "tokenizer"
        folder.mkdir(parents=True)
        with patch.dict(os.environ, {"HF_HUB_CACHE": str(self.root)}):
            self.assertIsNone(plan.cached_tokenizer())
            for f in ("tokenizer_config.json", "tokenizer.json", "chat_template.jinja"):
                (folder / f).touch()
            self.assertEqual(plan.cached_tokenizer(), str(folder))

    def test_errors(self):
        for bad in (dict(gpu="0,1"), dict(alpha=float("nan")), dict(rank=0),
                    dict(seed=-1), dict(resolution=1025), dict(resume=str(self.root))):
            with self.assertRaises(ValueError):
                replace(self.job, **bad).validate()

    def test_parse(self):
        self.assertEqual(plan.progress("steps: 26%|██▋ | 2345/8890 [42:44<1:59:20, 1.09s/it]")[:2], (2345, 8890))
        self.assertEqual(plan.progress('{"step": 5, "seconds": 2.1, "epoch": 1, "loss": 0.15}')[0], 5)
        self.assertIsNone(plan.progress('{"step": 5, '))


try:
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QMessageBox
    from desktop.window import Window
except ImportError:
    QApplication = None


@unittest.skipUnless(QApplication and os.environ.get("QT_QPA_PLATFORM") == "offscreen",
                     "requires PySide6 and QT_QPA_PLATFORM=offscreen")
class WindowTests(unittest.TestCase):
    setUp = JobTests.setUp

    def test_language_switch_and_restart(self):
        app = QApplication.instance() or QApplication([])
        path = str(self.root / "language.ini")
        w = Window(QSettings(path, QSettings.IniFormat))
        self.addCleanup(w.close)
        w.probe.waitForFinished(2000)
        self.assertEqual(w.language.currentData(), "en")
        self.assertEqual(w.start.text(), "Start training")
        for k, field in w.fields.items():
            field.setText(str(getattr(self.job, k)))
        w.gpu.setEditText("17")
        w.route.setCurrentIndex(1)
        for key in plan.PROFILES:
            w.profile.setCurrentIndex(w.profile.findData(key))
            w.fields["resume"].setText("재개/state.safetensors")
            job = w.job()
            argv = job.argv()
            w.language.setCurrentIndex(1)
            self.assertEqual(w.tabs.tabText(1), "학습 설정")
            self.assertEqual(w.start.text(), "캐시 만들기" if key == "cache" else "학습 시작")
            self.assertEqual(w.job(), job)
            self.assertEqual(w.job().argv(), argv)
            self.assertEqual(w.selected_gpu(), "17")
            with self.assertRaisesRegex(ValueError, "GPU 번호"):
                replace(job, gpu="invalid").validate(platform="linux", translate=w.ui)
            w.language.setCurrentIndex(0)
            self.assertEqual(w.job(), job)
            self.assertEqual(w.tabs.tabText(1), "Training settings")
        w.language.setCurrentIndex(1)
        w.settings.sync()
        w.close()
        reopened = Window(QSettings(path, QSettings.IniFormat))
        self.addCleanup(reopened.close)
        reopened.probe.waitForFinished(2000)
        self.assertEqual(reopened.language.currentData(), "ko")
        self.assertEqual(reopened.start.text(), "학습 시작")

    def test_fields_and_worker(self):
        app = QApplication.instance() or QApplication([])
        w = Window(QSettings(str(self.root / "test.ini"), QSettings.IniFormat))
        self.addCleanup(w.close)
        w.probe.waitForFinished(2000)
        w.gpu.setEditText("1")
        for k, field in w.fields.items():
            field.setText(str(getattr(self.job, k)))
        w.fields["reserve"].setText("2048")
        for key in plan.PROFILES:
            w.profile.setCurrentIndex(w.profile.findData(key))
            for tab in (0, 1):
                w.tabs.setCurrentIndex(tab)
                job = w.job()
                self.assertEqual(job.dataset, self.job.dataset)
                self.assertEqual(job.reserve, 2048 if key in ("ada", "blackwell", "blackwell_pack", "blackwell_dense") else 0)
                self.assertEqual(job.epochs, 1 if key == "cache" else 10)
                self.assertEqual(job.alpha, 32 if key in ("cache", "full") else 24.5)
                self.assertEqual(job.dit, "" if key == "cache" else self.job.dit)
        w.profile.setCurrentIndex(0)
        self.job.prepare()
        w.fields["rank"].setText("128")
        w.fields["resume"].setText("old")
        with patch("desktop.window.QFileDialog.getOpenFileName", return_value=(str(self.job.run / "settings.json"), "")):
            w.load_job()
        self.assertEqual(w.job().rank, 64)
        self.assertEqual(w.job().resume, "")
        self.assertNotEqual(w.job().run, self.job.run)
        for suffix, code, expected in (("done", "print('finished')", "Completed"),
                                       ("failed", "raise SystemExit(7)", "Run failed"),
                                       ("stop", "import time; time.sleep(12)", "Stopped")):
            w.fields["output"].setText(str(self.root / suffix))
            with patch.object(plan.Job, "argv", return_value=[sys.executable, "-c", code]), \
                 patch.object(QMessageBox, "warning", side_effect=AssertionError("launch failed")):
                w.launch()
                proc = w.process
                self.assertTrue(proc.waitForStarted(3000))
                if suffix == "stop":
                    with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
                        w.cancel()
                self.assertTrue(proc.waitForFinished(4000))
                app.processEvents()
                self.assertIsNone(w.process)
                self.assertIn(expected, w.status.text())
        log = self.root / "external.log"
        line = "steps: 26%|██▋ | 2345/8890 [42:44<1:59:20, 1.09s/it]\n"
        log.write_text(line * 2, encoding="utf8")
        w.follow(log, "Read only")
        self.assertEqual(w.bar.value(), 263)
        self.assertEqual(w.log.blockCount(), 1)
        self.assertFalse(w.stop.isEnabled())
        self.assertEqual(log.read_text(encoding="utf8"), line * 2)
