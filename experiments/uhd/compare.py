"""Verify matched stock and RS audit reports using only the standard library."""

import argparse
import json
import math
import re
from pathlib import Path

STATE = ("weights", "gradients", "adam", "rng", "host_rng")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_digest(d, count):
    require(
        d.get("n") == count and re.fullmatch("[0-9a-f]{64}", d.get("sha256", "")),
        "Missing or invalid tensor hash",
    )

def encoding(d):
    # Tiled audits before the filename change all used a 192-pixel overlap.
    tile = d.get("tile")
    return (int(tile), int(d.get("overlap", 192))) if tile else None


def validate(d, *, variable_adapter=False):
    rows = d["steps"]
    warm = d["warmup"]
    require(0 < warm < len(rows), "Expected warmup and measured steps")
    require(
        d["deterministic"] is True and 2 <= d["swap"] <= 40,
        "Not the MOSS reference profile",
    )
    require(type(d["rank"]) is int and d["rank"] > 0, "Invalid rank")
    require(type(d["alpha"]) in (int, float) and 0 < d["alpha"] < math.inf, "Invalid alpha")
    if not variable_adapter:
        require(d["rank"] == d["alpha"] == 32, "Expected the 32/32 reference adapter")
    require(d["optimizer"] == "AdamW", "Expected AdamW")
    require(
        d["mean"] > 0
        and math.isfinite(d["mean"])
        and math.isclose(d["mean"] * (len(rows) - warm), d["loop_seconds"]),
        "Invalid loop time",
    )
    check_digest(d["original"], 504)
    check_digest(d["rng_initial"], 2)
    require(re.fullmatch("[0-9a-f]{64}", d["host_initial"]), "Missing host RNG")
    for i, row in enumerate(rows):
        require(row["step"] == rows[0]["step"] + i, "Nonconsecutive updates")
        require(len(row["shape"]) == 2 and all(n > 0 for n in row["shape"]), "Invalid latent size")
        require(math.isfinite(row["lr"]) and row["lr"] > 0, "Invalid learning rate")
        check_digest(row["output"], 2)
        if i < warm or i == len(rows) - 1:
            for field, count in zip(STATE, (504, 504, 1512, 2)):
                check_digest(row[field], count)
            require(re.fullmatch("[0-9a-f]{64}", row["host_rng"]), "Invalid host RNG")
        else:
            require(not set(STATE).intersection(row), "Unexpected sampling pattern")


def compare(a, b):
    require(a["mode"] == "stock" and b["mode"] == "boost", "Provide stock first, then boost")
    for d in (a, b):
        validate(d)
    for field in ("gpu", "torch", "warmup", "swap", "seed", "original", "rng_initial", "host_initial"):
        require(field in a and a[field] == b[field], "Mismatch in " + field)
    require(encoding(a) == encoding(b), "Different VAE tiling")
    for field in ("dataset",):
        if field in a or field in b:
            require(a.get(field)==b.get(field), "Mismatch in " + field)
    # Source builds can have the same torch version string across CUDA minors.
    # The original benchmark pairs predate this field.
    if "torch_cuda" in a or "torch_cuda" in b:
        require(a.get("torch_cuda") and a["torch_cuda"] == b.get("torch_cuda"), "Mismatch in torch_cuda")
    require(len(a["steps"]) == len(b["steps"]), "Unequal step counts")
    for x, y in zip(a["steps"], b["steps"]):
        for field in ("step", "shape", "lr", "output", *STATE):
            require(x.get(field) == y.get(field), f"Step {x['step']} mismatch in {field}")
    t, u = a["mean"], b["mean"]
    return dict(
        gpu=a["gpu"],
        mode=b["mode"],
        stock_s=t,
        rs_s=u,
        saved_percent=round(100 * (1 - u / t), 2),
        throughput_ratio=round(t / u, 3),
        loss_and_norm=len(a["steps"]),
        state_samples=a["warmup"] + 1,
        reference_host=a.get("reference_host",False),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("rs", type=Path)
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                compare(json.loads(args.stock.read_text()), json.loads(args.rs.read_text())), indent=2
            )
        )
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
