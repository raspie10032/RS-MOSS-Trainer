"""Build the six-example mixed-1K smoke dataset from local wallpapers."""

import json
import os
import shutil
from pathlib import Path

SIZES = ((1344, 768), (768, 1344), (1024, 1024))
NAMES = ("Altai", "Coast")


def prepare(root, images):
    root = root.resolve()
    config = root / "mix1k.toml"
    folder = root / "mix1k"
    if config.exists() or folder.exists():
        raise FileExistsError("Choose a new MOSS_RUNS directory for the mixed-1K dataset")
    sources = {name: images / name / "contents/images/5120x2880.png" for name in NAMES}
    for path in sources.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    folder.mkdir(parents=True)
    lines = ["[general]", 'caption_extension = ".txt"', "shuffle_caption = false"]
    for w, h in SIZES:
        dest = folder / f"{w}x{h}"
        dest.mkdir()
        for name, path in sources.items():
            shutil.copyfile(path, dest / f"{name}.png")
            (dest / f"{name}.txt").write_text(f"landscape wallpaper, {name}\n", encoding="utf-8")
        lines.extend(
            [
                "[[datasets]]",
                f"resolution = [{w}, {h}]",
                "batch_size = 1",
                "enable_bucket = false",
                "[[datasets.subsets]]",
                f"image_dir = {json.dumps(str(dest), ensure_ascii=False)}",
                "num_repeats = 1",
            ]
        )
    with config.open("x", encoding="utf-8") as out:
        out.write("\n".join(lines) + "\n")
    return config


if __name__ == "__main__":
    print(
        prepare(
            Path(os.getenv("MOSS_RUNS", "runs")),
            Path(os.getenv("MOSS_WALLPAPERS", "/usr/share/wallpapers")),
        )
    )
