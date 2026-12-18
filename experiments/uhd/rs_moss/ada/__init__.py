"""Experimental MOSS-Image Base variable-length training on NVIDIA Ada and Blackwell."""

from pathlib import Path

# Historical six-image audit fixture only. Dispatch must not consult this list.
ROWS = (4046, 4047, 4110, 4111)


def configure(env):
    """Pin the tested raw transfer profile before the trainer parses its flags."""
    settings = {
        "MOSS_SWAP": "18",
        "MOSS_BWD": "wide",
        "MOSS_DQ_HEADS": "24",
        "MOSS_ROUTE": "r",
        "MOSS_SITU": "base",
        "MOSS_SPLIT_REPLAY": "0",
        "MOSS_PROJ": "off",
        "MOSS_QKV": "off",
        "MOSS_HOST": "0",
        "MOSS_FUSE_QK": "0",
    }
    # The host pool grows lazily and is shared by direct and replay updates.
    # Only count whole pages. The check in Pages.slices keeps a system reserve.
    ram = env.get("MOSS_RAM", "13312")
    if not ram.isascii() or not ram.isdecimal() or int(ram) < 256:
        raise ValueError("MOSS_RAM must allow at least one 256 MiB page")
    settings["MOSS_RAM"] = ram
    for key, value in settings.items():
        if env.get(key, value) != value:
            raise ValueError(f"MOSS single-pass training requires {key}={value}")
    env.update(settings)


def check_device(torch, *, blackwell=False):
    expected = (12, 0) if blackwell else (8, 9)
    if torch.cuda.get_device_capability() != expected or torch.version.cuda != "13.0":
        profile = "Blackwell" if blackwell else "Ada"
        raise SystemExit(f"{profile} requires SM {expected[0]}.{expected[1]} and the cu130 PyTorch build")
    build = Path(__file__).resolve().parents[1] / "build"
    for name in ("kv.so", "ada_dstream.so"):
        if not (build / name).is_file():
            raise SystemExit(f"Missing {name}. Run both build commands in ADA.md or BLACKWELL.md.")
