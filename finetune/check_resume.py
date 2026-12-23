"""Temporary two-block MOSS test of serialization and exact continuation."""
from argparse import Namespace
import gc
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file, load_file
import train


def compare(a, b):
    x, y = load_file(a), load_file(b)
    assert x.keys() == y.keys()
    assert train.digest(sorted(x.items())) == train.digest(sorted(y.items()))
    return len(x)


def check_transfers():
    """Vary hook order and force prediction misses, including a partial last byte."""
    from master_stream.transfer import MasterTransfers
    params = {k: torch.empty(65537 + i * 4096, dtype=torch.bfloat16, device="cuda")
              for i, k in enumerate("abcdefg")}
    worker = torch.cuda.Stream()
    for depth in (1, 4, 6):
        tx = MasterTransfers(params, depth)
        for step, order in enumerate(("abcdefg", "abcdefg", "bdgafec", "gfedcba")):
            flags = []
            for i, name in enumerate(order):
                stream = worker if i % 2 else torch.cuda.default_stream()
                with torch.cuda.stream(stream):
                    if step:
                        if step == 1:
                            buf = tx.load(name, "cuda")
                        else:
                            ticket = tx.request(name, "cuda")
                            buf = tx.acquire(ticket)
                        flags.append((buf == ord(name) + step - 1).all())
                        del buf
                    tx.store(name, torch.full_like(tx.host[name], ord(name) + step, device="cuda"))
            tx.finish()
            torch.cuda.synchronize()
            assert all(flag.item() for flag in flags)
            assert all((buf == ord(name) + step).all() for name, buf in tx.host.items())
    print("PASS: reordered lookahead at depths 1, 4 and 6")


def check(root, mx=False):
    sys.path.insert(0, str(train.SD))
    from library import moss_image_models as models
    assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
    check_transfers()
    torch.manual_seed(83)
    cache = root / "cache"
    cache.mkdir()
    for i, length in enumerate([8, 9]):
        np.savez(cache / f"{i}_128x128_moss.npz", latents=torch.randn(32, 16, 16).numpy())
        np.savez(cache / f"{i}_moss_te.npz",
                 prompt_embeds=torch.randn(length, 4096).bfloat16().view(torch.uint16).numpy(),
                 attn_mask=np.ones(length, dtype=np.int32))
    dit, vae = root / "tiny.safetensors", root / "bn.safetensors"
    save_file({"bn.running_mean": torch.zeros(128), "bn.running_var": torch.ones(128)}, vae)
    cls = models.MossImage
    def tiny(**kwargs):
        return cls(dim=256, num_heads=2, num_layers=2, ffn_dim=512, **kwargs)
    base = tiny().bfloat16()
    base.rope.bands = base.rope._default_bands(torch.device("cpu"))
    save_file(dict(train.export_state(base)), dit)

    def execute(name, epochs, resume=None, stream=True, route=None, pipeline=False):
        args = Namespace(mxfp8_dense=mx, compress_inputs=mx, cache=cache, dit=dit, vae=vae, sd_scripts=train.SD, expect_gpu=None,
                         output=root / name, limit_mib=2048, seed=42, lr=1e-4, resume=resume,
                         epochs=epochs, deferred=not stream, split=stream and route is None, overlap=stream,
                         master_route=route, master_reserve_mib=512, pipeline=pipeline,
                         audit_only=False, save_state=True, boost=False, fused=stream, parallel=stream, depth=4 if stream else 1)
        train.run(args)
        gc.collect()
        torch.cuda.empty_cache()
        return [json.loads(line)["loss"] for line in (args.output/"steps.jsonl").read_text().splitlines()
                if "loss" in json.loads(line)]

    with patch.object(models, "MossImage", tiny):
        control = execute("control", 2, stream=False)
        first = execute("first", 1)
        resumed = execute("resume", 2, root/"first/moss-e001.state.safetensors")
        assert control == first + resumed
        for route in ("raw", "auto", "split"):
            continued = execute(route, 2, root/"first/moss-e001.state.safetensors", route=route, pipeline=True)
            assert control == first + continued
            cfg = json.loads((root/route/"steps.jsonl").read_text().splitlines()[0])
            assert cfg["routing"]["mode"] == ("resident" if route == "auto" else route)
            for suffix in (".safetensors", ".state.safetensors"):
                file = "moss-e002" + suffix
                print(route, file, compare(root/"control"/file, root/route/file), "tensors bit-exact")
        for suffix in (".safetensors", ".state.safetensors"):
            file = "moss-e002" + suffix
            print(file, compare(root/"control"/file, root/"resume"/file), "tensors bit-exact")
        trained = root / "resume/moss-e002.safetensors"
        loaded = train.load_model(trained, "cuda")
        assert train.digest(sorted(train.export_state(loaded))) == train.digest(sorted(load_file(trained).items()))
        assert not torch.equal(load_file(dit)["layers.0.proj.qkv.weight"], load_file(trained)["layers.0.proj.qkv.weight"])
        print("PASS: 4 updates, interrupted after step 2, reload and fused QKV round trip")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp), mx="--mxfp8-dense" in sys.argv)
