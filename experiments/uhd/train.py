"""Train a MOSS-Image Base LoRA with the reference or RS profile."""

import argparse
import json
from contextlib import ExitStack
import os
from pathlib import Path
import sys
import tomllib
from bootstrap import COMMIT, RUNTIME


def positive(value):
    x = int(value)
    if x < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return x


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("stock", "boost"), default="boost")
    profiles = p.add_mutually_exclusive_group()
    profiles.add_argument("--blackwell", action="store_true", help="Opt in to SM 12.0 MOSS training (see BLACKWELL.md)")
    profiles.add_argument("--ada-1k", action="store_true", help="Opt in to variable-length Ada MOSS training (see ADA.md)")
    p.add_argument("--audit-warmup", type=int, help="Number of updates to exclude from --audit timing")
    p.add_argument("--native-backward", action="store_true", help="Disable custom attention backward")
    for name in ("dit", "text-encoder", "vae", "dataset", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, help="Local MOSS tokenizer directory")
    p.add_argument("--epochs", type=positive, default=1, help="Total epochs, including resumed epochs")
    p.add_argument("--resume", type=Path, help="Trusted epoch-end state directory from this trainer")
    p.add_argument("--save-state", action="store_true", help="Also save optimizer and RNG state each epoch")
    p.add_argument("--rank", type=positive, default=32, help="LoRA rank for stock or Ada/Blackwell")
    p.add_argument("--alpha", type=float, help="Positive LoRA alpha (defaults to rank)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument(
        "--audit",
        type=positive,
        help="Measure this many updates, then exit without saving a LoRA. Default warmup is at most two updates.",
    )
    p.add_argument("--gb206", "--moss-gb206", choices=("exact", "linear8", "linear8-cal", "linear8-pack", "linear8-dense"),
                   help="Blackwell LoRA only. linear8 modes use lossy MXFP8 forward and input gradients.")
    a = p.parse_args(argv)
    if a.gb206 and not a.blackwell:
        p.error("--gb206 requires --blackwell")
    a.single_pass = a.ada_1k or a.blackwell
    if a.single_pass and (a.mode != "boost" or a.native_backward):
        p.error("Ada and Blackwell require --mode boost and custom backward")
    if a.alpha is None:
        a.alpha = a.rank
    if not 0 < a.alpha < float("inf"):
        p.error("--alpha must be positive and finite")
    if a.mode == "boost" and not a.single_pass and (a.rank, a.alpha) != (32, 32):
        p.error("Variable rank and alpha require --ada-1k or --blackwell for boost")
    if a.audit_warmup is not None and (not a.audit or not 0 < a.audit_warmup < a.audit):
        p.error("--audit-warmup requires --audit with at least one warmup and one timed update")
    if not 0 < a.lr < float("inf") or a.audit and a.audit <= 0:
        p.error("Require a finite positive LR and at least one update if auditing")
    if not __debug__ or int(os.getenv("WORLD_SIZE", "1")) != 1:
        p.error("Run a single Python process without -O")
    return a


def dataset_check(path):
    with path.open("rb") as f:
        spec = tomllib.load(f)
    if not spec.get("datasets"):
        raise ValueError("No datasets found")
    for ds in spec["datasets"]:
        if (
            not ds.get("subsets")
            or ds.get("validation_split")
            or spec.get("general", {}).get("validation_split")
        ):
            raise ValueError("Expected training subsets without validation")
        if ds.get("batch_size", spec.get("general", {}).get("batch_size", 1)) != 1:
            raise ValueError("Only batch size 1 is supported")
        for subset in ds["subsets"]:
            if (
                subset.get("validation_split")
                or not subset.get("image_dir")
                or not Path(subset["image_dir"]).is_dir()
            ):
                raise ValueError("Expected an existing image_dir without validation_split")


def resume_position(folder, total):
    state = json.loads((folder / "train_state.json").read_text())
    epoch, step = state["current_epoch"], state["current_step"]
    if (
        type(epoch) is not int
        or type(step) is not int
        or not 0 < epoch < total
        or step <= 0
        or step % epoch
    ):
        raise ValueError("Expected a completed epoch boundary below the total --epochs")
    return epoch, step


def record_cumulative_step(offset, output_dir):
    # sd-scripts v0.12.2 saves the step within this invocation when resuming.
    # Its own save-state pre-hook writes train_state.json before this one.
    path = Path(output_dir) / "train_state.json"
    state = json.loads(path.read_text())
    state["current_step"] += offset
    path.write_text(json.dumps(state))


def command(a):
    cmd = [
        "--pretrained_model_name_or_path",
        str(a.dit),
        "--dataset_config",
        str(a.dataset),
        "--output_dir",
        str(a.output),
        "--output_name",
        "moss_lora",
        "--save_model_as",
        "safetensors",
        "--mixed_precision",
        "bf16",
        "--save_precision",
        "bf16",
        "--network_module",
        "networks.lora_generic",
        "--network_dim",
        str(a.rank),
        "--network_alpha",
        str(a.alpha),
        "--network_train_unet_only",
        "--learning_rate",
        str(a.lr),
        "--optimizer_type",
        "AdamW",
        "--lr_scheduler",
        "constant",
        "--gradient_checkpointing",
        "--cache_latents_to_disk",
        "--vae_batch_size",
        "1",
        "--gradient_accumulation_steps",
        "1",
        "--max_data_loader_n_workers",
        "0",
        "--seed",
        str(a.seed),
        "--save_every_n_epochs",
        "1",
        "--attn_mode",
        "torch",
        "--text_encoder",
        str(a.text_encoder),
        "--vae",
        str(a.vae),
        "--cache_text_encoder_outputs_to_disk",
        "--blocks_to_swap",
        os.environ.get("MOSS_SWAP","32"),
        "--block_swap_h2d_only",
        "--block_swap_ring_size",
        "2",
        "--use_pinned_memory_for_block_swap",
        "--max_train_epochs",
        str(a.epochs),
    ]
    if a.save_state:
        cmd += ["--save_state", "--save_state_on_train_end"]
    if a.resume:
        epoch, _ = resume_position(a.resume, a.epochs)
        cmd += ["--resume", str(a.resume), "--initial_epoch", str(epoch + 1)]
    if a.tokenizer:
        cmd += ["--tokenizer_cache_dir", str(a.tokenizer)]
    if a.mode != "stock":
        cmd += ["--moss_boost", "--moss_deterministic"]
    return cmd


def main():
    a = options()
    if a.single_pass:
        from rs_moss import ada
        ada.configure(os.environ)
    control = os.getenv("MOSS_STOCK_STREAM") == "1"
    if control and (a.mode != "stock" or not a.audit or a.native_backward or
                    os.getenv("MOSS_ROUTE") != "a" or os.getenv("MOSS_HOST") == "1"):
        raise ValueError("MOSS_STOCK_STREAM requires a stock audit, route a, no extra host hooks")
    dataset_check(a.dataset)
    if a.resume:
        resume_position(a.resume, a.epochs)
    fast = a.mode != "stock"
    if not (RUNTIME / "revision").is_file() or (RUNTIME / "revision").read_text().strip() != COMMIT:
        raise SystemExit("Run python bootstrap.py first")
    if a.output.exists() and (not a.output.is_dir() or any(a.output.iterdir())):
        raise SystemExit("Choose a new output directory to protect existing runs")
    if a.resume and not (a.resume / "train_state.json").is_file():
        raise SystemExit("Expected a saved Accelerate state directory")
    for item in [a.dit, a.text_encoder, a.vae, a.tokenizer]:
        if item is not None and not item.exists():
            raise SystemExit(f"Missing path {item}")
    if os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8") not in (":4096:8", ":16:8"):
        raise SystemExit("Use CUBLAS_WORKSPACE_CONFIG=:4096:8")
    if sys.platform == "linux":
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    import torch

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise SystemExit("Select one BF16 CUDA device with CUDA_VISIBLE_DEVICES")
    projection = None
    if fast:
        import triton

        from rs_moss.compat import BOOST_REQUIREMENT, supports_boost
        from rs_moss.staging import available

        if not supports_boost(torch, triton):
            raise SystemExit(f"Boost requires {BOOST_REQUIREMENT}")
        if a.single_pass:
            ada.check_device(torch, blackwell=a.blackwell)
        if a.gb206:
            from rs_moss.ada.gb206 import Projection
            projection = Projection(a.gb206)
            if a.gb206 != "exact":
                print(f"Blackwell 손실 가속 {a.gb206} · MXFP8 changes training results", flush=True)
        if available() < 28000 * 2**20:
            raise SystemExit("Need at least 28000 MiB available system RAM to start Boost")
    if a.audit or 'MOSS_LIMIT' in os.environ:
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, int(os.getenv("MOSS_LIMIT","13600")) * 2**20 / torch.cuda.get_device_properties(0).total_memory)
        )
    torch.use_deterministic_algorithms(True)
    tree = RUNTIME / ("accelerated" if fast else "stock")
    tree = tree.resolve()
    sys.path.insert(0, str(tree))
    import moss_image_train_network as mt
    import library, train_network

    for mod in [mt, library, train_network]:
        if not Path(mod.__file__).resolve().is_relative_to(tree):
            raise RuntimeError("Another sd-scripts checkout was imported")
    tile_suffix = None
    if os.getenv("MOSS_TILE"):
        from rs_moss.tiled import cache_suffix, install
        tile = int(os.environ["MOSS_TILE"])
        overlap = int(os.getenv("MOSS_OVERLAP","192"))
        tile_suffix = cache_suffix(tile, overlap)
        install(mt.flux2_vae, tile, overlap)
    if os.getenv("MOSS_LIGHT_VAE")=="1":
        from rs_moss.cache import install
        install(mt.flux2_vae)
    if os.getenv("MOSS_CACHED")=="1":
        # Training only. When complete cache exists the frozen encoder never runs.
        # Missing/mismatched captions must fail closed rather than generate new data.
        class CachedOnly(torch.nn.Module):
            device = torch.device("cpu")
            dtype = torch.bfloat16
            def forward(self,*a,**kw):
                raise RuntimeError("Missing validated caption cache, disable MOSS_CACHED")
        mt.moss_image_utils.load_text_encoder = lambda *a, **kw: CachedOnly()
    args = mt.setup_parser().parse_args(command(a))
    mt.args_util.verify_command_line_training_args(args)
    a.output.mkdir(exist_ok=True, parents=True)

    resumed_steps = resume_position(a.resume, a.epochs)[1] if a.resume else 0

    from rs_moss.alpha_export import AlphaExportMixin

    class Trainer(AlphaExportMixin, mt.MossImageNetworkTrainer):
        cycle = None
        offset_registered = False

        def get_latents_caching_strategy(self, args):
            strategy = super().get_latents_caching_strategy(args)
            if tile_suffix:
                strategy.MOSS_IMAGE_LATENTS_NPZ_SUFFIX = tile_suffix
            return strategy

        def _save_model(self, *, steps, **kwargs):
            return super()._save_model(steps=steps + resumed_steps, **kwargs)

        def assert_extra_args(self, args, train_dataset_group, val_dataset_group):
            if val_dataset_group is not None:
                raise ValueError("Validation datasets are unsupported in this profile")
            return super().assert_extra_args(args, train_dataset_group, val_dataset_group)

        def on_step_start(
            self, args, accelerator, network, text_encoders, unet, batch, weight_dtype, is_train=True
        ):
            super().on_step_start(
                args, accelerator, network, text_encoders, unet, batch, weight_dtype, is_train
            )
            if resumed_steps and not self.offset_registered:
                if accelerator._schedulers[0].scheduler.state_dict()["last_epoch"] != resumed_steps:
                    raise ValueError("Expected matching optimizer schedule and saved step")
                if (
                    int(self._metadata["ss_num_batches_per_epoch"]) * (args.initial_epoch - 1)
                    != resumed_steps
                ):
                    raise ValueError("Batch count changed since epoch-end snapshot")
                handle = accelerator.register_save_state_pre_hook(
                    lambda models, weights, output_dir: record_cumulative_step(resumed_steps, output_dir)
                )
                stack.callback(handle.remove)
                self.offset_registered = True
            if not fast and os.getenv("MOSS_HOST")=="1" and not getattr(self,"host_setup",False):
                from rs_moss.reference import host_inputs
                stack.enter_context(host_inputs(accelerator.unwrap_model(unet)))
                self.host_setup=True
            if control and self.cycle is None:
                from rs_moss.low_control import stock_stream
                self.cycle = stack.enter_context(stock_stream(accelerator.unwrap_model(unet)))
            if fast and self.cycle is None:
                if a.single_pass:
                    from rs_moss.ada.single_pass import activate
                else:
                    from rs_moss.runtime import activate

                from rs_moss.guard import isolate_probes
                with isolate_probes():
                    self.cycle = stack.enter_context(
                        activate(accelerator.unwrap_model(unet), split=not a.native_backward,
                                 **({"projection": projection} if projection is not None else {}))
                    )

        def sample_images(self, accelerator, args, epoch, global_step, *rest, **kw):
            if self.cycle and epoch is None:
                self.cycle()
                if os.getenv("MOSS_STATS") == "1":
                    # Cumulative high-water marks in normal training, including setup.
                    # Host RSS also counts file-backed pages and pinned buffers.
                    import resource
                    extra = dict(peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                                 peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                                 host_maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                    with (a.output / "stream.jsonl").open("a") as out:
                        print(json.dumps(dict(step=global_step, **extra, **self.cycle.stats)), file=out)
            return super().sample_images(accelerator, args, epoch, global_step, *rest, **kw)

    with ExitStack() as stack:
        if fast:
            from rs_moss.guard import guard_kernel_check
            stack.enter_context(guard_kernel_check(mt.moss_image_models.MossImage))
        if a.audit:
            from rs_moss.measure import audit

            audit(Trainer, args, a)
        else:
            Trainer().train(args)


if __name__ == "__main__":
    main()
