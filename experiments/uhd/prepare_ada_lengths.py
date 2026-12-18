"""Reproducible variable-length MOSS smoke set, using only public desktop wallpapers."""
import json
import os
import shutil
import sys
from pathlib import Path

# Patch count + chat-template tokens. Exercise partial and full 32/64/128-row tiles.
CASES = ((384, 384, 16), (896, 896, 19), (768, 1344, 80), (1024, 1024, 32),
         (1024, 1024, 63), (1024, 1024, 128), (1024, 1024, 129), (1280, 1024, 33))


# Hold image size fixed across FFN tile boundaries and the host replay crossover.
CAPTIONS = tuple((1024, 1024, n) for n in (16, 33, 64, 65, 127, 255, 513, 1024, 1536, 2048))

# Include the unmodified MOSS text limit. The total sequence can be longer.
CONTEXT = tuple((1024, 1024, n) for n in (2049, 2559, 2560, 4096))

# Same image grid on either side of square()'s 4096-row tile change.
BOUNDARY = tuple((768, 1344, n) for n in (63, 64, 65))


# Alternate a tiny partial attention, the rank-32 boundary and actual
# checkpointed batches. DataLoader shuffles independently of this order.
TRANSITIONS = ((64, 64, 16), (128, 128, 64), (1024, 1024, 31),
               (1280, 1024, 32), (1280, 1280, 64), (1536, 1536, 16))


def prepare(root, images, name_of_set="lengths"):
    cases = {"lengths": CASES, "transitions": TRANSITIONS, "boundary": BOUNDARY,
             "captions": CAPTIONS, "context": CONTEXT}[name_of_set]
    folder = root.resolve() / name_of_set
    config = folder.parent / f"{name_of_set}.toml"
    if config.exists() or folder.exists():
        raise FileExistsError("Choose a fresh MOSS_RUNS directory for this dataset")
    sources = {k: images / k / "contents/images/5120x2880.png" for k in ("Altai", "Coast")}
    for source in sources.values():
        if not source.is_file():
            raise FileNotFoundError(source)
    folder.mkdir(parents=True)
    lines = ["[general]", 'caption_extension = ".txt"', "shuffle_caption = false"]
    for i, (w, h, tokens) in enumerate(cases):
        name = ("Altai", "Coast")[i % 2]
        dest = folder / str(i)
        dest.mkdir()
        shutil.copyfile(sources[name], dest / f"{name}.png")
        # One token per word and ten framing tokens on the official tokenizer.
        words = "sky light blue clouds green hills lake water trees rocks sun mountain".split()
        caption = " ".join((words * (tokens // len(words) + 1))[:tokens - 10])
        (dest / f"{name}.txt").write_text(caption + "\n", encoding="utf-8")
        lines.extend(["[[datasets]]", f"resolution = [{w}, {h}]", "batch_size = 1",
                      "enable_bucket = false", "[[datasets.subsets]]",
                      f"image_dir = {json.dumps(str(dest))}", "num_repeats = 1"])
    with config.open("x", encoding="utf-8") as output:
        output.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    prepare(Path(os.environ["MOSS_RUNS"]), Path(os.getenv("MOSS_WALLPAPERS", "/usr/share/wallpapers")),
            *sys.argv[1:])
