"""Create MOSS latent and text caches with the pinned sd-scripts runtime."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def options():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "text-encoder", "vae"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def cache_args(mt, opts):
    command = [
        "--dataset_config", str(opts.dataset),
        "--text_encoder", str(opts.text_encoder),
        "--vae", str(opts.vae),
        "--mixed_precision", "bf16",
        "--network_train_unet_only",
        "--cache_latents_to_disk", "--vae_batch_size", "1",
        "--cache_text_encoder_outputs_to_disk", "--text_encoder_batch_size", "1",
        "--max_data_loader_n_workers", "0", "--seed", str(opts.seed),
    ]
    if opts.tokenizer:
        command.extend(["--tokenizer_cache_dir", str(opts.tokenizer)])
    args = mt.setup_parser().parse_args(command)
    mt.args_util.verify_command_line_training_args(args)
    return args


def prepare(mt, args):
    class CachesReady(Exception):
        pass

    class CacheOnly(mt.MossImageNetworkTrainer):
        def load_unet_lazily(self, *args, **kwargs):
            # In v0.12.2 this runs immediately after both dataset cache passes.
            raise CachesReady

    try:
        CacheOnly().train(args)
    except CachesReady:
        print("Cache passes completed. No DiT loaded.")
        return
    raise RuntimeError("Cache preparation ended early. Check dataset paths and input files.")


if __name__ == "__main__":
    opts = options()
    if not __debug__ or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise SystemExit("Use a single process with assertions enabled")
    for path in (opts.vae, opts.text_encoder, opts.dataset, opts.tokenizer):
        if path is not None and not path.exists():
            raise SystemExit(f"Missing input: {path}")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.umask(0o077)
    sys.path.insert(0, str(ROOT))
    from bootstrap import RUNTIME, COMMIT
    if not (RUNTIME / "revision").exists() or (RUNTIME / "revision").read_text().strip() != COMMIT:
        raise SystemExit("Run python bootstrap.py in the repository root first")
    import torch
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise SystemExit("Select one BF16 GPU with CUDA_VISIBLE_DEVICES")
    torch.use_deterministic_algorithms(True)
    sys.path.insert(0, str(RUNTIME / "stock"))
    import moss_image_train_network as mt
    prepare(mt, cache_args(mt, opts))
