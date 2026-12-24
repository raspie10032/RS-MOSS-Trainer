"""Build trainer invocations without importing Qt, Torch or CUDA."""
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import sys

from .i18n import english

ROOT = Path(__file__).resolve().parents[1]
UHD = ROOT / "experiments" / "uhd"
PROFILES = {
    "stock": "LoRA   ·   Stock",
    "ada": "LoRA   ·   Ada Boost",
    "blackwell": "LoRA   ·   Blackwell Boost",
    "blackwell_pack": "LoRA   ·   Blackwell Lossy Boost (MXFP8)",
    "blackwell_dense": "LoRA   ·   Blackwell Lossy Boost (MXFP8 Dense, experimental)",
    "cache": "Full DiT   ·   Build cache",
    "full": "Full DiT   ·   Fine-tune",
}
FILES = {
    "dit": ("diffusion_models", "moss_image_base_bf16.safetensors"),
    "encoder": ("text_encoders", "qwen3.5_9b_int8_convrot.safetensors"),
    "vae": ("vae", "flux2-vae.safetensors"),
}


def supported(profile, platform=sys.platform):
    return profile in PROFILES and (platform == "linux" or profile in ("stock", "cache"))


def cached_tokenizer():
    home = Path(os.getenv("HF_HOME", Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "huggingface"))
    hub = Path(os.getenv("HF_HUB_CACHE", home / "hub"))
    model = hub / "models--OpenMOSS-Team--MOSS-Image-Base"
    try:
        revision = (model / "refs/main").read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return None
    if re.fullmatch("[a-f0-9]{40}", revision):
        path = model / "snapshots" / revision / "tokenizer"
        if all((path / f).is_file() for f in ("tokenizer_config.json", "tokenizer.json", "chat_template.jinja")):
            return str(path.absolute())
    return None


def discover(folder=None):
    roots = [Path(folder)] if folder else [
        ROOT / "models", UHD / "models", Path.home() / "AI/ComfyUI/models",
        Path.home() / "ComfyUI/models", ROOT.parent.parent / "ComfyUI/models"
    ]
    if not folder and os.getenv("MOSS_MODELS"):
        roots.insert(0, Path(os.environ["MOSS_MODELS"]))
    found = {}
    for root in roots:
        for key, (subdir, name) in FILES.items():
            for p in (root / name, root / subdir / name):
                if key not in found and p.is_file():
                    found[key] = str(p.absolute())
        if (root / "tokenizer/tokenizer_config.json").is_file():
            found.setdefault("tokenizer", str((root / "tokenizer").absolute()))
    if not folder and "tokenizer" not in found:
        cached = cached_tokenizer()
        if cached:
            found["tokenizer"] = cached
    return found


def training_python():
    if os.environ.get("MOSS_PYTHON"):
        return os.environ["MOSS_PYTHON"]
    exe = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    for base in (ROOT / ".venv", UHD / ".venv"):
        if (base / exe).is_file():
            return str(base / exe)
    return sys.executable


@dataclass(frozen=True)
class Job:
    profile: str
    python: str
    gpu: str
    dataset: str
    output: str
    dit: str = ""
    vae: str = ""
    encoder: str = ""
    tokenizer: str = ""
    resume: str = ""
    epochs: int = 1
    rank: int = 32
    alpha: float = 32
    lr: float = 1e-4
    seed: int = 42
    resolution: int = 1024
    save_state: bool = False
    limit: int = 13312
    ram: int = 13312
    route: str = "auto"
    mxfp8_dense: bool = False
    compress_inputs: bool = False
    reserve: int = 0

    @property
    def cwd(self):
        return ROOT if self.profile in ("cache", "full") else UHD

    @property
    def run(self):
        return Path(self.output).expanduser().absolute()

    @property
    def data(self):
        return Path(self.dataset).expanduser().absolute()

    def validate(self, platform=sys.platform, *, translate=english):
        if not supported(self.profile, platform):
            raise ValueError(translate("This profile requires Linux. On Windows, run the GUI inside WSL2."))
        if not re.fullmatch(r"[0-9]+|GPU-[a-fA-F0-9-]+", self.gpu):
            raise ValueError(translate("Enter a single GPU index or GPU UUID."))
        if not self.output or self.run.exists() or self.run.is_symlink():
            raise ValueError(translate("Choose a new output directory that does not already exist."))
        required = {"Training Python": self.python, "VAE": self.vae}
        if self.profile != "cache":
            required["DiT"] = self.dit
        if self.profile != "full":
            required["Text encoder"] = self.encoder
            if self.tokenizer and not Path(self.tokenizer).expanduser().is_dir():
                raise ValueError(translate("Check the tokenizer directory."))
        for key, value in required.items():
            if not value or not Path(value).expanduser().is_file():
                raise ValueError(translate("Check the file path for {key}.").format(key=translate(key)))
        if not self.dataset or not self.data.is_dir():
            raise ValueError(translate("Check the dataset directory."))
        if self.profile == "full":
            if not any(self.data.rglob("*_moss_te.npz")):
                raise ValueError(translate("No cache found. Build the Full DiT cache first."))
            if self.route not in ("auto", "raw", "split", "resident"):
                raise ValueError(translate("Check the master weight transfer mode."))
        else:
            if not any(p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp") and p.is_file()
                       for p in self.data.iterdir()):
                raise ValueError(translate("Place training images directly in the selected directory."))
            if self.resolution < 256 or self.resolution % 16:
                raise ValueError(translate("Resolution must be a multiple of 16 and at least 256."))
        if not 0 <= self.seed < 2**32:
            raise ValueError(translate("Enter a seed between 0 and 4,294,967,295."))
        if self.profile != "cache":
            if not (self.epochs > 0 and 0 < self.lr <= 1):
                raise ValueError(translate("Check the epoch count and learning rate."))
            if self.resume:
                path = Path(self.resume).expanduser()
                if self.profile == "full":
                    if not path.is_file() or not path.name.endswith(".state.safetensors"):
                        raise ValueError(translate("Check the state.safetensors file selected for resuming."))
                elif not (path / "train_state.json").is_file():
                    raise ValueError(translate("The resume directory must contain train_state.json."))
        if self.cwd == UHD and not (self.rank > 0 and 0 < self.alpha < math.inf):
            raise ValueError(translate("Rank and alpha must both be positive."))
        if self.profile != "cache" and self.limit <= 0:
            raise ValueError(translate("Check the VRAM limit."))
        if self.profile in ("ada", "blackwell", "blackwell_pack", "blackwell_dense") and self.ram < 256:
            raise ValueError(translate("Activation RAM must be at least 256 MiB."))
        if self.profile in ("ada", "blackwell", "blackwell_pack", "blackwell_dense") and not 0 <= self.reserve < self.limit:
            raise ValueError(translate("Extra VRAM headroom must be nonnegative and below the VRAM limit."))
        if not (self.cwd / ".runtime/revision").is_file():
            raise ValueError(translate("Run python bootstrap.py in {self.cwd} first.").format(self=self))
        if self.profile in ("ada", "blackwell", "blackwell_pack", "blackwell_dense"):
            for name in ("kv.so", "ada_dstream.so"):
                if not (UHD / "rs_moss/build" / name).is_file():
                    raise ValueError(translate("Build {name} first. See experiments/uhd/ADA.md.").format(name=name))

    def environment(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("MOSS_")}
        env.update(CUDA_VISIBLE_DEVICES=self.gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONHASHSEED=str(self.seed),
                   PYTHONUTF8="1", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="3",
                   MKL_NUM_THREADS="3", TOKENIZERS_PARALLELISM="false", WANDB_DISABLED="true")
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        if sys.platform == "linux" and self.profile in ("full", "blackwell_pack", "blackwell_dense"):
            env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
        if self.cwd == UHD:
            env.update(MOSS_LIMIT=str(self.limit), MOSS_SWAP="32" if self.profile == "stock" else "18")
        if self.profile in ("ada", "blackwell", "blackwell_pack", "blackwell_dense"):
            env.update(MOSS_RAM=str(self.ram), MOSS_STATS="1", MOSS_LAYOUT_RESERVE_MIB=str(self.reserve))
        return env

    def argv(self):
        def absolute(value):
            return str(Path(value).expanduser().absolute())

        script = {"full": "finetune/train.py", "cache": "finetune/prepare_cache.py"}.get(self.profile, "train.py")
        cmd = [absolute(self.python), "-u", str(self.cwd / script),
               "--vae", absolute(self.vae), "--seed", str(self.seed)]
        if self.profile != "full":
            cmd += ["--text-encoder", absolute(self.encoder), "--dataset", str(self.run / "dataset.toml")]
            if self.tokenizer:
                cmd += ["--tokenizer", absolute(self.tokenizer)]
        if self.profile == "cache":
            return cmd
        cmd += ["--dit", absolute(self.dit), "--output", str(self.run / "weights"),
                "--epochs", str(self.epochs), "--lr", str(self.lr)]
        if self.save_state:
            cmd += ["--save-state"]
        if self.resume:
            cmd += ["--resume", absolute(self.resume)]
        if self.profile == "full":
            if self.mxfp8_dense:
                cmd.append("--mxfp8-dense")
            if self.compress_inputs:
                cmd.append("--compress-inputs")
            return cmd + ["--cache", str(self.data), "--limit-mib", str(self.limit),
                          "--boost", "--master-route", self.route, "--overlap", "--depth", "4",
                          "--fused", "--parallel", "--pipeline"]
        cmd += ["--rank", str(self.rank), "--alpha", str(self.alpha), "--mode"]
        return cmd + {"stock": ["stock"], "ada": ["boost", "--ada-1k"],
                      "blackwell": ["boost", "--blackwell"],
                      "blackwell_dense": ["boost", "--blackwell", "--gb206", "linear8-dense"],
                      "blackwell_pack": ["boost", "--blackwell", "--gb206", "linear8-pack"]}[self.profile]

    def prepare(self, *, translate=english):
        self.validate(translate=translate)
        self.run.mkdir(mode=0o700, parents=True, exist_ok=False)
        if self.profile != "full":
            template = (ROOT / "examples/dataset.toml").read_text(encoding="utf-8")
            spec = template.replace("resolution = 1024", f"resolution = {self.resolution}")
            spec = spec.replace('"./data"', json.dumps(str(self.data), ensure_ascii=False))
            (self.run / "dataset.toml").write_text(spec, encoding="utf-8")
        (self.run / "settings.json").write_text(json.dumps(vars(self), ensure_ascii=False, indent=2), encoding="utf-8")


def progress(line):
    match = re.search(r"steps:\s*\d+%.*?\|\s*(\d+)/(\d+)\s*\[([^\]]*)", line)
    if match:
        done, total, info = match.groups()
        return int(done), int(total), f"{int(done):,} / {int(total):,}    {info}"
    if line.startswith("{"):
        try:
            event = json.loads(line)
            return int(event["step"]), 0, (f'Epoch {event["epoch"]}   ·   Step {event["step"]}   ·   '
                                           f'{event["seconds"]:.2f} s/it   ·   Loss {event["loss"]:.5f}')
        except (KeyError, ValueError, TypeError, OverflowError):
            pass
    return None
