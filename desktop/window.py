"""Single-job RS MOSS desktop client. No CUDA context is created here."""
from datetime import datetime
from functools import partial
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from PySide6.QtCore import QProcess, QProcessEnvironment, QTimer, Qt, QSettings
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QGridLayout,
    QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QScrollArea, QTabWidget, QVBoxLayout, QWidget,
)

from .i18n import english, korean
from .plan import Job, PROFILES, ROOT, discover, progress, supported, training_python


def button(text, action, name=""):
    item = QPushButton(text)
    item.setObjectName(name)
    item.clicked.connect(lambda: action())
    return item


def label(text, name=""):
    item = QLabel(text)
    item.setObjectName(name)
    item.setWordWrap(name == "note")
    item.setTextFormat(Qt.PlainText)
    return item


def row(*items):
    widget = QWidget()
    layout = QHBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    for item in items:
        layout.addWidget(item)
    return widget


class Window(QMainWindow):
    def __init__(self, settings=None):
        super().__init__()
        self.settings = settings or QSettings("RS", "MOSS-Trainer")
        self.setWindowTitle("RS MOSS Trainer")
        self.resize(1120, 800)
        self.setMinimumSize(860, 580)
        self.setStyleSheet(Path(__file__).with_name("style.qss").read_text(encoding="utf8"))
        self.process = None
        self.log_path = None
        self.snapshot = None
        self.stopping = False
        self.fields = {}
        self.paths = {}
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(24, 18, 24, 20)
        outer.setSpacing(15)
        header = QHBoxLayout()
        header.addWidget(label("RS  /  MOSS", "brand"))
        header.addWidget(label("TRAINER", "subtitle"))
        header.addStretch()
        header.addWidget(label("BF16    ·    Deterministic    ·    Batch 1", "pill"))
        self.language = QComboBox()
        self.language.setAccessibleName("Language / 언어")
        self.language.addItem("English", "en")
        self.language.addItem("한국어", "ko")
        self.language.setCurrentIndex(1 if self.settings.value("language") == "ko" else 0)
        header.addWidget(self.language)
        outer.addLayout(header)
        body = QHBoxLayout()
        body.setSpacing(16)
        outer.addLayout(body, 1)
        self.controls = QWidget()
        self.controls.setMinimumWidth(468)
        left = QVBoxLayout(self.controls)
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(10)
        body.addWidget(self.controls, 11)
        left.addWidget(label("Runtime", "section"))
        self.profile = QComboBox()
        for key, name in PROFILES.items():
            enabled = supported(key)
            self.profile.addItem(name, key)
            self.profile.model().item(self.profile.count()-1).setEnabled(enabled)
        self.gpu = QComboBox()
        self.gpu.setEditable(True)
        self.gpu.setInsertPolicy(QComboBox.NoInsert)
        self.gpu.setMinimumContentsLength(14)
        self.gpu.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.gpu.setEditText(self.settings.value("gpu", "0"))
        left.addWidget(self.profile)
        gpu_row = row(self.gpu, button("Refresh GPUs", self.scan_gpu))
        gpu_row.layout().setStretch(0, 1)
        left.addWidget(gpu_row)
        self.tabs = QTabWidget()
        left.addWidget(self.tabs, 1)
        for title in ("Data and models", "Training settings"):
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            pane = QWidget()
            form = QFormLayout(pane)
            form.setContentsMargins(14, 16, 14, 16)
            form.setVerticalSpacing(10)
            form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
            scroll.setWidget(pane)
            self.tabs.addTab(scroll, title)
            if self.tabs.count() == 1:
                self.files = form
            else:
                self.params = form
        for key, title, hint in (
            ("dataset", "Dataset", "Matching .txt caption for each image"),
            ("output", "Run directory", "Select a parent for the new run"),
            ("dit", "DiT", "MOSS Image Base"),
            ("encoder", "Text encoder", "Qwen3.5 9B"),
            ("vae", "VAE", "FLUX.2"),
            ("tokenizer", "Tokenizer", "Optional · Auto-download if blank"),
            ("python", "Training Python", "python or python.exe"),
            ("resume", "Resume state", "Optional · Only load your own trusted runs"),
        ):
            edit = QLineEdit()
            edit.setPlaceholderText(hint)
            self.fields[key] = edit
            self.paths[key] = row(edit, button("Browse", lambda k=key: self.browse(k)))
            self.files.addRow(title, self.paths[key])
        self.files.addRow(row(button("Scan model folder", self.detect),
                              button("Load settings", self.load_job)))
        self.note = label("", "note")
        self.files.addRow(self.note)
        for key, title, value in (
            ("epochs", "Total epochs", 1), ("rank", "Rank", 32), ("alpha", "Alpha", 32),
            ("lr", "Learning rate", "0.0001"), ("seed", "Seed", 42), ("resolution", "Base resolution", 1024),
            ("limit", "VRAM limit (MiB)", 13312), ("ram", "Activation RAM (MiB)", 13312),
            ("reserve", "Extra VRAM headroom (MiB)", 0),
        ):
            self.fields[key] = QLineEdit(str(value))
            self.params.addRow(title, self.fields[key])
        self.fields["reserve"].setToolTip("Leave this much extra VRAM free when choosing which activations to keep on the GPU. Use 0 for the default behavior.")
        self.route = QComboBox()
        for key, name in (("auto", "Automatic"), ("split", "Lossless split"), ("raw", "Uncompressed transfer"),
                          ("resident", "Keep on GPU")):
            self.route.addItem(name, key)
        self.params.addRow("FP32 master weights", self.route)
        self.mx = QCheckBox("Blackwell Lossy Boost · MXFP8 Dense (SM120, experimental)")
        self.compress = QCheckBox("Compress block inputs losslessly")
        self.params.addRow(self.mx)
        self.params.addRow(self.compress)
        self.save = QCheckBox("Save resume state after each epoch")
        self.params.addRow(self.save)
        self.save_hint = label("Weights are saved every epoch. When resuming, include completed epochs in the total.", "note")
        self.params.addRow(self.save_hint)
        self.preview = button("Preview command", self.show_plan)
        self.start = button("Start training", self.launch, "primary")
        left.addWidget(row(self.preview, self.start))
        right = QVBoxLayout()
        right.setSpacing(10)
        body.addLayout(right, 10)
        status = QHBoxLayout()
        status.addWidget(label("Run log", "section"))
        status.addStretch()
        self.watch = button("Open log", self.open_log)
        status.addWidget(self.watch)
        right.addLayout(status)
        self.status = label("Idle", "status")
        self.info = label("Start training or open an existing log.", "note")
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        right.addWidget(self.status)
        right.addWidget(self.bar)
        right.addWidget(self.info)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(350)
        self.log.setPlaceholderText("Training logs will appear here.")
        right.addWidget(self.log, 1)
        self.stop = button("Stop run", self.cancel, "stop")
        self.stop.setEnabled(False)
        right.addWidget(self.stop)
        self.timer = QTimer(self)
        self.timer.setInterval(1100)
        self.timer.timeout.connect(self.refresh_log)
        self.profile.currentIndexChanged.connect(self.switch)
        self.fields["python"].setText(training_python())
        for key, path in discover().items():
            self.fields[key].setText(path)
        for key in ("python", "vae", "dit", "encoder", "tokenizer"):
            remembered = self.settings.value(key, "")
            if remembered and Path(remembered).exists():
                self.fields[key].setText(remembered)
        self.new_run(self.settings.value("parent", os.getenv("MOSS_OUTPUT", str(ROOT / "runs"))))
        self.gpu_details = {}
        self.status_message = "Idle"
        self.status_args = {}
        self.bind_translations()
        self.change_language()
        self.language.currentIndexChanged.connect(self.change_language)
        self.switch()
        self.scan_gpu()

    def bind_translations(self):
        # Capture only fixed UI strings, never editable values or log contents.
        self.translations = []
        for cls in (QLabel, QPushButton, QCheckBox):
            for widget in self.findChildren(cls):
                if widget not in (self.info, self.status, self.note) and widget.text():
                    self.translations.append((widget.setText, widget.text()))
        for edit in (*self.fields.values(), self.log):
            if edit.placeholderText():
                self.translations.append((edit.setPlaceholderText, edit.placeholderText()))
        reserve = self.fields["reserve"]
        self.translations.append((reserve.setToolTip, reserve.toolTip()))
        for index in range(self.tabs.count()):
            self.translations.append((partial(self.tabs.setTabText, index), self.tabs.tabText(index)))
        for index in range(self.route.count()):
            self.translations.append((partial(self.route.setItemText, index), self.route.itemText(index)))

    def change_language(self):
        language = self.language.currentData()
        self.settings.setValue("language", language)
        self.ui = korean if language == "ko" else english
        for setter, source in self.translations:
            setter(self.ui(source))
        for index in range(self.profile.count()):
            key = self.profile.itemData(index)
            suffix = "" if supported(key) else self.ui("   ·   Requires WSL2")
            self.profile.setItemText(index, self.ui(PROFILES[key]) + suffix)
        self.update_gpu_labels(self.selected_gpu())
        self.profile_text()
        self.set_status(self.status_message, **self.status_args)
        if self.log_path is None:
            self.info.setText(self.ui("Start training or open an existing log."))

    def set_status(self, message, **args):
        self.status_message, self.status_args = message, args
        self.status.setText(self.ui(message).format(**args))

    def new_run(self, parent):
        self.fields["output"].setText(str(Path(parent) / datetime.now().strftime("MOSS-%Y%m%d-%H%M%S")))

    def scan_gpu(self):
        if getattr(self, "probe", None) and self.probe.state() != QProcess.NotRunning:
            return
        if hasattr(self, "probe"):
            self.probe.deleteLater()
        self.probe = QProcess(self)
        self.probe.finished.connect(self.populate_gpu)
        self.probe.start("nvidia-smi", ["--query-gpu=index,name,uuid,memory.free", "--format=csv,noheader,nounits"])

    def selected_gpu(self):
        index = self.gpu.currentIndex()
        if index >= 0 and self.gpu.currentText() == self.gpu.itemText(index):
            return self.gpu.itemData(index)
        return self.gpu.currentText().strip()

    def populate_gpu(self):
        selected = self.selected_gpu()
        for line in bytes(self.probe.readAllStandardOutput()).decode(errors="replace").splitlines():
            fields = [part.strip() for part in line.split(",")]
            if len(fields) != 4:
                continue
            idx, name, uuid, free = fields
            name = name.removeprefix("NVIDIA GeForce ")
            self.gpu_details[uuid] = (idx, name, free)
            if selected == idx:
                selected = uuid
        self.update_gpu_labels(selected)

    def update_gpu_labels(self, selected):
        for uuid, (idx, name, free) in self.gpu_details.items():
            if self.gpu.findData(uuid) < 0:
                self.gpu.addItem("", uuid)
            text = self.ui("{idx}   {name}   ·   {free} MiB free").format(idx=idx, name=name, free=free)
            self.gpu.setItemText(self.gpu.findData(uuid), text)
        index = self.gpu.findData(selected)
        if index >= 0:
            self.gpu.setCurrentIndex(index)
            self.gpu.setEditText(self.gpu.itemText(index))
            self.gpu.lineEdit().setCursorPosition(0)
        else:
            self.gpu.setEditText(selected)

    def switch(self):
        mode = self.profile.currentData()
        cache, full = mode == "cache", mode == "full"
        for key in ("dit", "encoder", "tokenizer", "resume"):
            self.files.setRowVisible(self.paths[key], not ((full and key in ("encoder", "tokenizer")) or
                                                          (cache and key in ("dit", "resume"))))
        self.fields["resume"].clear()
        for key in ("rank", "alpha", "epochs", "lr", "limit", "ram", "reserve", "resolution"):
            enabled = {"rank": not full and not cache, "alpha": not full and not cache,
                       "ram": mode in ("ada", "blackwell", "blackwell_pack", "blackwell_dense"), "reserve": mode in ("ada", "blackwell", "blackwell_pack", "blackwell_dense"),
                       "resolution": not full}.get(key, not cache)
            self.params.setRowVisible(self.fields[key], enabled)
        self.params.setRowVisible(self.route, full)
        self.params.setRowVisible(self.mx, full)
        self.params.setRowVisible(self.compress, full)
        self.params.setRowVisible(self.save, not cache)
        self.params.setRowVisible(self.save_hint, not cache)
        self.profile_text()

    def profile_text(self):
        mode = self.profile.currentData()
        cache, full = mode == "cache", mode == "full"
        self.files.labelForField(self.paths["dataset"]).setText(self.ui("Cache directory") if full else self.ui("Dataset"))
        self.fields["dataset"].setPlaceholderText(self.ui("Paired VAE and text encoder caches") if full else self.ui("Matching .txt caption for each image"))
        self.start.setText(self.ui("Build cache") if cache else self.ui("Start training"))
        self.note.setText(self.ui("Training includes all subfolders. Full weights require about 9.47 GiB per epoch.") if full else
                          self.ui("MXFP8 quantization changes training results. Image quality has not been verified.") if mode in ("blackwell_pack", "blackwell_dense") else
                          self.ui("Caches are written to the image folder. Keep old caches separate if you edit captions."))

    def browse(self, key):
        if key in ("dataset", "output", "tokenizer") or (key == "resume" and self.profile.currentData() != "full"):
            value = QFileDialog.getExistingDirectory(self, self.ui("Select folder"))
        else:
            value = QFileDialog.getOpenFileName(self, self.ui("Select file"))[0]
        if value:
            if key == "output":
                self.new_run(value)
            else:
                self.fields[key].setText(value)

    def detect(self):
        folder = QFileDialog.getExistingDirectory(self, self.ui("Select the model folder or ComfyUI/models"))
        if folder:
            found = discover(folder)
            for key, value in found.items():
                self.fields[key].setText(value)
            self.note.setText(self.ui("Scan results  ·  ") + (", ".join(found) or self.ui("No known filenames found. Select the files manually.")))

    def load_job(self):
        filename = QFileDialog.getOpenFileName(self, self.ui("Select settings"), "", "Settings (settings.json)")[0]
        if not filename:
            return
        try:
            job = Job(**json.loads(Path(filename).read_text(encoding="utf8")))
            idx = self.profile.findData(job.profile)
            if idx < 0 or not self.profile.model().item(idx).isEnabled():
                raise ValueError(self.ui("This profile is unavailable on this system."))
            self.profile.setCurrentIndex(idx)
            # Keep the local interpreter/GPU, and never silently load a resume file.
            for key, edit in self.fields.items():
                if key not in ("python", "output", "resume") and not (key in ("dit", "encoder", "vae") and not getattr(job, key)):
                    edit.setText(str(getattr(job, key)))
            self.fields["resume"].clear()
            self.route.setCurrentIndex(max(0, self.route.findData(job.route)))
            self.mx.setChecked(job.mxfp8_dense)
            self.compress.setChecked(job.compress_inputs)
            self.save.setChecked(job.save_state)
            self.new_run(Path(filename).parent.parent)
        except (OSError, TypeError, ValueError) as error:
            QMessageBox.warning(self, self.ui("Check settings"), str(error))

    def job(self):
        args = {}
        for key, edit in self.fields.items():
            layout = self.files if key in self.paths else self.params
            if not layout.isRowVisible(self.paths.get(key, edit)):
                continue
            value = edit.text().strip()
            try:
                args[key] = {"lr": float, "alpha": float}.get(key, int if key in
                    ("epochs", "rank", "resolution", "limit", "ram", "reserve", "seed") else str)(value)
            except ValueError:
                raise ValueError(self.ui("Check the value for {key}.").format(key=key)) from None
        return Job(profile=self.profile.currentData(), gpu=self.selected_gpu(), route=self.route.currentData(),
                   mxfp8_dense=self.mx.isChecked() and self.profile.currentData() == "full",
                   compress_inputs=self.compress.isChecked() and self.profile.currentData() == "full",
                   save_state=self.save.isChecked() and self.profile.currentData() != "cache", **args)

    def show_plan(self):
        try:
            job = self.job()
            cmd = subprocess.list2cmdline(job.argv()) if os.name == "nt" else shlex.join(job.argv())
            info = [self.ui("Working directory  {job.cwd}").format(job=job), self.ui("Dataset  {job.data}").format(job=job), self.ui("Run directory  {job.run}").format(job=job)]
            info.extend(f"{k}={v}" for k, v in job.environment().items() if k.startswith(("MOSS_", "CUDA_")))
            try:
                job.validate(translate=self.ui)
                state = self.ui("Settings validated")
            except ValueError as error:
                state = str(error)
            box = QMessageBox(self)
            box.setWindowTitle(self.ui("Command preview"))
            box.setTextFormat(Qt.PlainText)
            box.setText(state)
            box.setInformativeText("\n".join(info))
            box.setDetailedText(cmd)
            box.exec()
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, self.ui("Check settings"), str(error))

    def launch(self):
        if self.process:
            return
        try:
            job = self.job()
            job.validate(translate=self.ui)
            if job.profile == "full":
                size = self.ui("28.41 GiB (including resume state)") if job.save_state else "9.47 GiB"
                if QMessageBox.question(self, self.ui("Full fine-tuning"),
                        self.ui("Train the full DiT on all cache pairs under {job.data}?\n").format(job=job)
                        + self.ui("Each epoch saves about {size} to\n{job.run}").format(size=size, job=job)) != QMessageBox.Yes:
                    return
                self.sample_count = sum(1 for p in job.data.rglob("*_moss_te.npz") if p.is_file())
            job.prepare(translate=self.ui)
        except (ValueError, TypeError, OSError) as error:
            QMessageBox.warning(self, self.ui("Cannot start"), str(error))
            return
        for key in ("python", "dit", "encoder", "vae", "tokenizer"):
            self.settings.setValue(key, self.fields[key].text())
        self.settings.setValue("parent", str(job.run.parent))
        self.settings.setValue("gpu", job.gpu)
        self.controls.setEnabled(False)
        self.stop.setEnabled(True)
        self.watch.setEnabled(False)
        self.stopping = False
        self.follow(job.run / "train.log", "Starting")
        if job.profile == "full":
            self.total = self.sample_count * job.epochs
        proc = self.process = QProcess(self)
        env = QProcessEnvironment()
        for key, value in job.environment().items():
            env.insert(key, value)
        proc.setProcessEnvironment(env)
        proc.setWorkingDirectory(str(job.cwd))
        proc.setProcessChannelMode(QProcess.MergedChannels)
        proc.setStandardOutputFile(str(self.log_path))
        proc.started.connect(lambda: self.set_status("Running"))
        proc.errorOccurred.connect(self.failed)
        proc.finished.connect(self.finished)
        exe, *argv = job.argv()
        proc.start(exe, argv)

    def follow(self, path, title):
        self.log_path = path
        self.total = None
        self.set_status(title)
        self.info.setText(path.name)
        self.bar.setValue(0)
        self.log.clear()
        self.snapshot = None
        self.refresh_log()
        self.timer.start()

    def open_log(self):
        filename = QFileDialog.getOpenFileName(self, self.ui("Open read-only log"), "", "Logs (*.log *.jsonl *.txt);;All (*)")[0]
        if filename:
            self.follow(Path(filename), "Read only")

    def refresh_log(self):
        try:
            stat = self.log_path.stat()
            key = stat.st_size, stat.st_mtime_ns
            if key == self.snapshot:
                return
            with self.log_path.open("rb") as stream:
                stream.seek(max(0, stat.st_size - 32768))
                lines = stream.read().decode("utf8", errors="replace").splitlines()
            self.snapshot = key
        except OSError as error:
            if self.process is None:
                self.info.setText(str(error))
            return
        display = []
        previous_step = None
        for line in lines[-300:]:
            parsed = progress(line.strip()) if "steps:" in line else None
            if parsed and parsed[1]:
                step, total, description = parsed
                if previous_step == (step, total):
                    display.pop()
                previous_step = step, total
                display.append(description)
            else:
                previous_step = None
                display.append(line)
        self.log.setPlainText("\n".join(display))
        bar = self.log.verticalScrollBar()
        bar.setValue(bar.maximum())
        for line in reversed(lines):
            result = progress(line.strip())
            if result:
                done, total, info = result
                self.info.setText(info)
                total = total or self.total
                if total:
                    self.bar.setValue(min(1000, int(1000 * done / total)))
                break

    def failed(self, error):
        if error == QProcess.FailedToStart:
            self.info.setText(self.process.errorString())
            self.finished(-1, QProcess.CrashExit)

    def finished(self, code, exit_status):
        self.timer.stop()
        self.refresh_log()
        self.controls.setEnabled(True)
        self.stop.setEnabled(False)
        self.watch.setEnabled(True)
        self.process.deleteLater()
        self.process = None
        if self.stopping:
            self.set_status("Stopped")
        elif code == 0 and exit_status == QProcess.NormalExit:
            self.set_status("Completed")
            self.bar.setValue(1000)
        else:
            self.set_status("Run failed  ·  {code}", code=code)
        self.new_run(self.log_path.parent.parent)

    def cancel(self):
        if self.process and QMessageBox.question(self, self.ui("Stop run"), self.ui("Unsaved steps will be lost. Stop the run?")) == QMessageBox.Yes and self.process:
            self.stopping = True
            self.stop.setEnabled(False)
            self.process.terminate()
            proc = self.process
            QTimer.singleShot(6000, lambda: proc.kill() if self.process is proc else None)

    def closeEvent(self, event):
        if self.process:
            event.ignore()
            QMessageBox.information(self, self.ui("Training in progress"), self.ui("Wait for training to finish or stop the run before closing."))
        else:
            if self.probe.state() != QProcess.NotRunning:
                self.probe.kill()
                self.probe.waitForFinished(1000)
            super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    window = Window()
    if len(sys.argv) == 3 and sys.argv[1] == "--log":
        window.follow(Path(sys.argv[2]), "Read only")
    window.show()
    return app.exec()
