"""Single-job RS MOSS desktop client. No CUDA context is created here."""
from datetime import datetime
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
        header.addWidget(label("BF16    ·    결정론    ·    배치 1", "pill"))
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
        left.addWidget(label("실행 환경", "section"))
        self.profile = QComboBox()
        for key, name in PROFILES.items():
            enabled = supported(key)
            self.profile.addItem(name + ("" if enabled else "   ·   WSL2 필요"), key)
            self.profile.model().item(self.profile.count()-1).setEnabled(enabled)
        self.gpu = QComboBox()
        self.gpu.setEditable(True)
        self.gpu.setInsertPolicy(QComboBox.NoInsert)
        self.gpu.setMinimumContentsLength(14)
        self.gpu.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.gpu.setEditText(self.settings.value("gpu", "0"))
        left.addWidget(self.profile)
        gpu_row = row(self.gpu, button("GPU 갱신", self.scan_gpu))
        gpu_row.layout().setStretch(0, 1)
        left.addWidget(gpu_row)
        self.tabs = QTabWidget()
        left.addWidget(self.tabs, 1)
        for title in ("데이터와 모델", "학습 설정"):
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
            ("dataset", "데이터", "이미지와 같은 이름의 .txt"),
            ("output", "실행 폴더", "상위 폴더를 고르면 새 경로 생성"),
            ("dit", "DiT", "MOSS Image Base"),
            ("encoder", "텍스트 인코더", "Qwen3.5 9B"),
            ("vae", "VAE", "FLUX.2"),
            ("tokenizer", "토크나이저", "선택 · 비우면 자동 다운로드"),
            ("python", "학습 Python", "python 또는 python.exe"),
            ("resume", "재개 상태", "선택 · 신뢰하는 본인 작업만"),
        ):
            edit = QLineEdit()
            edit.setPlaceholderText(hint)
            self.fields[key] = edit
            self.paths[key] = row(edit, button("찾기", lambda k=key: self.browse(k)))
            self.files.addRow(title, self.paths[key])
        self.files.addRow(row(button("모델 폴더 검색", self.detect),
                              button("설정 불러오기", self.load_job)))
        self.note = label("", "note")
        self.files.addRow(self.note)
        for key, title, value in (
            ("epochs", "총 에포크", 1), ("rank", "Rank", 32), ("alpha", "Alpha", 32),
            ("lr", "학습률", "0.0001"), ("seed", "시드", 42), ("resolution", "기준 해상도", 1024),
            ("limit", "VRAM 한도 (MiB)", 13312), ("ram", "중간값 RAM (MiB)", 13312),
            ("reserve", "추가 VRAM 여유 (MiB)", 0),
        ):
            self.fields[key] = QLineEdit(str(value))
            self.params.addRow(title, self.fields[key])
        self.fields["reserve"].setToolTip("GPU에 보관할 중간값을 정할 때 이만큼 더 비워 둡니다. 0이면 기존 방식입니다.")
        self.route = QComboBox()
        for key, name in (("auto", "자동 선택"), ("split", "무손실 분할"), ("raw", "무압축 전송"),
                          ("resident", "GPU 상주")):
            self.route.addItem(name, key)
        self.params.addRow("FP32 마스터", self.route)
        self.mx = QCheckBox("Blackwell 손실 가속 · MXFP8 Dense (SM120 실험)")
        self.compress = QCheckBox("블록 입력 무손실 압축")
        self.params.addRow(self.mx)
        self.params.addRow(self.compress)
        self.save = QCheckBox("에포크마다 재개 상태도 저장")
        self.params.addRow(self.save)
        self.save_hint = label("가중치는 매 에포크 저장합니다. 재개 시 완료한 에포크를 포함한 총횟수를 입력하세요.", "note")
        self.params.addRow(self.save_hint)
        self.preview = button("명령 확인", self.show_plan)
        self.start = button("학습 시작", self.launch, "primary")
        left.addWidget(row(self.preview, self.start))
        right = QVBoxLayout()
        right.setSpacing(10)
        body.addLayout(right, 10)
        status = QHBoxLayout()
        status.addWidget(label("실행 기록", "section"))
        status.addStretch()
        self.watch = button("기존 로그 열기", self.open_log)
        status.addWidget(self.watch)
        right.addLayout(status)
        self.status = label("대기 중", "status")
        self.info = label("학습을 시작하거나 기존 로그를 선택하세요.", "note")
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        right.addWidget(self.status)
        right.addWidget(self.bar)
        right.addWidget(self.info)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(350)
        self.log.setPlaceholderText("이곳에 학습 로그가 표시됩니다.")
        right.addWidget(self.log, 1)
        self.stop = button("실행 중단", self.cancel, "stop")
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
        self.switch()
        self.scan_gpu()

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
            if self.gpu.findData(uuid) < 0:
                self.gpu.addItem("", uuid)
            self.gpu.setItemText(self.gpu.findData(uuid), f"{idx}   {name}   ·   여유 {free} MiB")
            if selected == idx:
                selected = uuid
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
        self.files.labelForField(self.paths["dataset"]).setText("캐시 폴더" if full else "데이터")
        self.fields["dataset"].setPlaceholderText("VAE + TE 캐시 쌍" if full else "이미지와 같은 이름의 .txt")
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
        self.start.setText("캐시 만들기" if cache else "학습 시작")
        self.note.setText("하위 폴더까지 학습합니다. 전체 가중치 저장에 에포크당 약 9.47 GiB가 필요합니다." if full else
                          "MXFP8 양자화로 학습 결과가 달라집니다. 생성 품질은 미검증입니다." if mode in ("blackwell_pack", "blackwell_dense") else
                          "이미지 폴더에 캐시를 씁니다. 캡션 변경 시 이전 캐시와 분리하세요.")

    def browse(self, key):
        if key in ("dataset", "output", "tokenizer") or (key == "resume" and self.profile.currentData() != "full"):
            value = QFileDialog.getExistingDirectory(self, "폴더 선택")
        else:
            value = QFileDialog.getOpenFileName(self, "파일 선택")[0]
        if value:
            if key == "output":
                self.new_run(value)
            else:
                self.fields[key].setText(value)

    def detect(self):
        folder = QFileDialog.getExistingDirectory(self, "모델 폴더 또는 ComfyUI/models 선택")
        if folder:
            found = discover(folder)
            for key, value in found.items():
                self.fields[key].setText(value)
            self.note.setText("검색 결과  ·  " + (", ".join(found) or "알려진 파일명이 없습니다. 직접 선택하세요."))

    def load_job(self):
        filename = QFileDialog.getOpenFileName(self, "설정 선택", "", "Settings (settings.json)")[0]
        if not filename:
            return
        try:
            job = Job(**json.loads(Path(filename).read_text(encoding="utf8")))
            idx = self.profile.findData(job.profile)
            if idx < 0 or not self.profile.model().item(idx).isEnabled():
                raise ValueError("이 환경에서 사용할 수 없는 프로필입니다.")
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
            QMessageBox.warning(self, "설정 확인", str(error))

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
                raise ValueError(f"{key} 입력값을 확인하세요.") from None
        return Job(profile=self.profile.currentData(), gpu=self.selected_gpu(), route=self.route.currentData(),
                   mxfp8_dense=self.mx.isChecked() and self.profile.currentData() == "full",
                   compress_inputs=self.compress.isChecked() and self.profile.currentData() == "full",
                   save_state=self.save.isChecked() and self.profile.currentData() != "cache", **args)

    def show_plan(self):
        try:
            job = self.job()
            cmd = subprocess.list2cmdline(job.argv()) if os.name == "nt" else shlex.join(job.argv())
            info = [f"작업 폴더  {job.cwd}", f"데이터  {job.data}", f"실행 폴더  {job.run}"]
            info.extend(f"{k}={v}" for k, v in job.environment().items() if k.startswith(("MOSS_", "CUDA_")))
            try:
                job.validate()
                state = "입력 확인 완료"
            except ValueError as error:
                state = str(error)
            box = QMessageBox(self)
            box.setWindowTitle("실행 미리보기")
            box.setTextFormat(Qt.PlainText)
            box.setText(state)
            box.setInformativeText("\n".join(info))
            box.setDetailedText(cmd)
            box.exec()
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, "설정 확인", str(error))

    def launch(self):
        if self.process:
            return
        try:
            job = self.job()
            job.validate()
            if job.profile == "full":
                size = "28.41 GiB (재개 상태 포함)" if job.save_state else "9.47 GiB"
                if QMessageBox.question(self, "전체 파인튜닝",
                        f"{job.data} 아래 모든 캐시 쌍으로 전체 DiT를 학습할까요?\n"
                        f"에포크당 약 {size}를 저장합니다.\n{job.run}") != QMessageBox.Yes:
                    return
                self.sample_count = sum(1 for p in job.data.rglob("*_moss_te.npz") if p.is_file())
            job.prepare()
        except (ValueError, TypeError, OSError) as error:
            QMessageBox.warning(self, "시작할 수 없습니다", str(error))
            return
        for key in ("python", "dit", "encoder", "vae", "tokenizer"):
            self.settings.setValue(key, self.fields[key].text())
        self.settings.setValue("parent", str(job.run.parent))
        self.settings.setValue("gpu", job.gpu)
        self.controls.setEnabled(False)
        self.stop.setEnabled(True)
        self.watch.setEnabled(False)
        self.stopping = False
        self.follow(job.run / "train.log", "시작 중")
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
        proc.started.connect(lambda: self.status.setText("실행 중"))
        proc.errorOccurred.connect(self.failed)
        proc.finished.connect(self.finished)
        exe, *argv = job.argv()
        proc.start(exe, argv)

    def follow(self, path, title):
        self.log_path = path
        self.total = None
        self.status.setText(title)
        self.info.setText(path.name)
        self.bar.setValue(0)
        self.log.clear()
        self.snapshot = None
        self.refresh_log()
        self.timer.start()

    def open_log(self):
        filename = QFileDialog.getOpenFileName(self, "읽기 전용 로그", "", "Logs (*.log *.jsonl *.txt);;All (*)")[0]
        if filename:
            self.follow(Path(filename), "읽기 전용")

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
            self.status.setText("중단됨")
        elif code == 0 and exit_status == QProcess.NormalExit:
            self.status.setText("완료")
            self.bar.setValue(1000)
        else:
            self.status.setText(f"실행 실패  ·  {code}")
        self.new_run(self.log_path.parent.parent)

    def cancel(self):
        if self.process and QMessageBox.question(self, "실행 중단", "저장되지 않은 스텝은 사라집니다. 중단할까요?") == QMessageBox.Yes and self.process:
            self.stopping = True
            self.stop.setEnabled(False)
            self.process.terminate()
            proc = self.process
            QTimer.singleShot(6000, lambda: proc.kill() if self.process is proc else None)

    def closeEvent(self, event):
        if self.process:
            event.ignore()
            QMessageBox.information(self, "학습 실행 중", "완료 후 닫거나 실행 중단을 먼저 눌러주세요.")
        else:
            if self.probe.state() != QProcess.NotRunning:
                self.probe.kill()
                self.probe.waitForFinished(1000)
            super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    window = Window()
    if len(sys.argv) == 3 and sys.argv[1] == "--log":
        window.follow(Path(sys.argv[2]), "읽기 전용")
    window.show()
    return app.exec()
