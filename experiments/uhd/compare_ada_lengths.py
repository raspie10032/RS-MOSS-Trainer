"""Compare stock (optionally host checkpoints) and Ada or Blackwell for the same cached dataset."""

import argparse
import json
import re
from pathlib import Path

from compare import STATE, encoding, require, validate
from rs_moss.budget import BLOCKS


def compare_lengths(stock, boost):
    profiles = ("ada_1k", "blackwell")
    require(stock["mode"] == "stock" and boost["mode"] == "boost"
            and not any(stock.get(k) for k in profiles)
            and sum(boost.get(k) is True for k in profiles) == 1,
            "Expected stock and exactly one Ada or Blackwell profile")
    blackwell = boost.get("blackwell", False)
    require(boost["swap"] == 18 and not boost["reference_host"], "Unexpected boost profile")
    if blackwell:
        require(stock["swap"] == boost["swap"], "Use the same swap count on Blackwell")
    for d in (stock, boost):
        validate(d, variable_adapter=True)
        require(not any(d.get(k) for k in ("stock_stream", "norm_control", "inplace_control",
                                         "sliced_control", "native_backward")), "Unexpected control")
        require(re.fullmatch("[0-9a-f]{64}", d["first_batch_host"]), "Missing first batch RNG")
    for name in ("rank", "alpha", "gpu", "torch", "torch_cuda", "dataset", "seed", "warmup", "first_batch_host",
                 "original", "rng_initial"):
        require(stock[name] == boost[name], "Mismatch in " + name)
    require(encoding(stock) == encoding(boost), "Different VAE tiling")
    count = len(stock["steps"])
    require(count == len(boost["steps"]), "Unequal step counts")
    direct = 0
    lengths = set()
    for a, b in zip(stock["steps"], boost["steps"]):
        for name in ("step", "shape", "lr", "output", *STATE):
            require(a.get(name) == b.get(name), f"Step {a['step']} mismatch in {name}")
        route = b["transfer"]
        require("local" in route and route["route"] == "r", "Expected raw transfer")
        n = route["rows"]
        require(type(n) is int and n > 0, "Missing input length")
        require(route["a_sent"] == route["returned"], "Unbalanced activation traffic")
        if route["local"] is None:
            require(route["a_calls"] == route["unpacked"] == route["reloads"] ==
                    BLOCKS + route["flash"] + route["midpoints"], "Missing replay activations")
        else:
            require(type(route["local"]) is int and 0 <= route["local"] <= 7, "Invalid retention")
            if blackwell:
                require(route.get("h2d_fifo") is True and route.get("chunk") == 8 * 1024**2,
                        "Missing Blackwell FIFO or 8 MiB chunk limit")
            extra = route.get("extra_local", 0)
            require(type(extra) is int and 0 <= extra < BLOCKS, "Invalid partial retention")
            require(route["a_calls"] == (BLOCKS - 1) * (7 - route["local"]) - extra, "Missing saved tensors")
            require(boost["kernels"].get(f"checked_{n}") == 1, f"Missing projection probe for {n}")
            direct += 1
        lengths.add(n)
    hits = boost["kernels"]
    require(hits.get("single_pass_steps", 0) == direct and
            hits.get("checkpoint_steps", 0) == count - direct, "Route count mismatch")
    # Native forward fallbacks may also be counted on checkpoint replay.
    # Require actual split backward coverage and per-length qualification for
    # these benchmark pairs. Normal training may legitimately use native SDPA.
    require(hits.get("split_bwd") == BLOCKS * count, "Incomplete split backward coverage")
    for n in lengths:
        expected = BLOCKS * sum(b["transfer"]["rows"] == n for b in boost["steps"])
        require(hits.get(f"verified_{n}") and hits.get(f"n_{n}") == expected,
                f"Missing backward verification for {n}")
    return dict(profile="blackwell" if blackwell else "ada_1k", gpu=boost["gpu"],
                rank=boost["rank"], alpha=boost["alpha"], dataset=boost["dataset"], reference_host=stock["reference_host"],
                reference_s=stock["mean"], boost_s=boost["mean"], ratio=stock["mean"] / boost["mean"],
                lengths=sorted(lengths), swapped_blocks=[stock["swap"], boost["swap"]],
                warmup=boost["warmup"], loss_and_norm=count, state_samples=boost["warmup"] + 1,
                host_initial_equal=stock["host_initial"] == boost["host_initial"],
                single_pass=direct, checkpoint=count-direct, split_bwd=hits.get("split_bwd", 0),
                peak_MiB=[stock["peak_MiB"], boost["peak_MiB"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("boost", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(compare_lengths(json.loads(args.stock.read_text()),
                                         json.loads(args.boost.read_text())), indent=2))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
