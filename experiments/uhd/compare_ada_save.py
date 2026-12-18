"""Compare saved LoRA tensor bytes by name, excluding metadata and file ordering."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct


def tensors(path):
    data = path.read_bytes()
    start = 8 + struct.unpack_from("<Q", data)[0]
    header = json.loads(data[8:start])
    header.pop("__metadata__", None)
    if not header:
        raise ValueError("Missing LoRA tensors")
    for name in sorted(header):
        entry = header[name]
        a, b = entry["data_offsets"]
        if not (0 <= a < b <= len(data) - start):
            raise ValueError(f"Invalid tensor bounds for {name}")
        yield name, entry["dtype"], entry["shape"], data[start + a:start + b]


def compare_files(stock, ada):
    result = sha256()
    count = 0
    for ref, trial in zip(tensors(stock), tensors(ada), strict=True):
        if ref != trial:
            raise ValueError(f"Tensor mismatch at {ref[0]} / {trial[0]}")
        result.update(json.dumps(ref[:3]).encode())
        result.update(ref[-1])
        count += 1
    return {"identical_tensors": count, "sha256": result.hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("ada", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare_files(args.stock, args.ada), indent=2))
