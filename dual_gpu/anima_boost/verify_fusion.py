"""Audit an Anima CPU-master run and its two final safetensors exports."""
import json
import math
import sys
from pathlib import Path

import torch
from safetensors import safe_open


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(root, name, unique_epoch_size=None):
    workers = [root / d for d in ("ada", "blackwell")]
    logs = [[json.loads(line) for line in (d / "fusion.jsonl").read_text().splitlines()]
            for d in workers]
    host = [json.loads(line) for line in (root / "host.log").read_text().splitlines()
            if line.startswith("{")]
    events = {(e["rank"], e["step"]): e for e in host}
    check(len(events) == len(host) == 2 * len(logs[0]) and host, "Missing or repeated host events")
    counts = [0, 0]
    versions = [0, 0]
    for step, pair in enumerate(zip(*logs, strict=True), 1):
        positions = []
        check(pair[0]["ids"] == pair[1]["ids"], f"Order mismatch at {step}")
        for rank, row in enumerate(pair):
            update = row["update"]
            claimed = update["positions"]
            event = events[rank, step]
            check(versions[rank] == update["base"] == event["base"] <= update["snapshot"],
                  f"Snapshot mismatch at {step} on worker {rank}")
            versions[rank] = update["snapshot"]
            check(row["step"] == step and len(claimed) == len(row["loss"]) == event["count"],
                  f"Count mismatch at {step}")
            check(all(math.isfinite(x) for x in row["loss"] + [row["local_norm"]]), "Nonfinite loss or norm")
            positions.extend(claimed)
            counts[rank] += len(claimed)
        check(sorted(positions) == list(range(len(pair[0]["ids"]))), f"Invalid claims at {step}")
    if unique_epoch_size is not None:
        # Optional because repeats and identical latents are valid in general.
        expected = None
        ids = []
        for row in logs[0]:
            ids.extend(row["ids"])
            if len(ids) >= unique_epoch_size:
                current = set(ids)
                check(len(ids) == len(current) == unique_epoch_size, "Duplicate or extra latent within epoch")
                check(expected is None or current == expected, "Different latent set across epochs")
                expected = current
                ids.clear()
        check(not ids and expected, "Incomplete epoch")
        print(unique_epoch_size, "unique latent hashes per epoch")
    commits = sum(e["count"] > 0 for e in host)
    check(all(log[-1]["update"]["flush"] and log[-1]["update"]["snapshot"] == commits
              for log in logs), "Final snapshot mismatch")
    paths = [d / "weights" / (name + ".safetensors") for d in workers]
    torch.set_num_threads(4)
    with safe_open(paths[0], framework="pt") as a, safe_open(paths[1], framework="pt") as b:
        check(a.keys() == b.keys() and a.keys(), "Missing keys")
        trained = False
        for key in a.keys():
            x, y = a.get_tensor(key), b.get_tensor(key)
            check(x.dtype == y.dtype and x.shape == y.shape and torch.isfinite(x).all()
                  and torch.equal(x.reshape(-1).view(torch.uint8), y.reshape(-1).view(torch.uint8)), key)
            if key.endswith("lora_up.weight") and x.count_nonzero():
                trained = True
        check(trained, "No trained up projections")
        print(len(a.keys()), "matching finite tensors")
    elapsed = max(l[-1]["end"] for l in logs) - min(l[0]["end"] - l[0]["seconds"] for l in logs)
    print(counts, "images by GPU,", commits, "updates,", round(elapsed, 3), "s,",
          round(sum(counts)*3600/elapsed), "images/h (worker window)")


if __name__ == "__main__":
    verify(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
