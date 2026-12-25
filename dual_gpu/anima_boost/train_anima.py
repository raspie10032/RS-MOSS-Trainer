"""Anima training entry point. Keep the upstream CLI, loop and file formats."""

import os
from pathlib import Path
import sys


def source():
    # RS_LoRA_Trainer starts the command in the configured sd-scripts tree.
    return Path.cwd().resolve()


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    sys.path.insert(1, str(source()))

sys.path.append(str(Path(__file__).resolve().parents[1]))
import torch
from rs_lora_export import AlphaExportMixin
import anima_train_network as upstream
from boost.runtime import Session, status


class Trainer(AlphaExportMixin, upstream.AnimaNetworkTrainer):
    def __init__(self):
        super().__init__()
        self.session = Session()

    def train(self, *args, **kwargs):
        det = torch.utils.deterministic
        old = det.fill_uninitialized_memory
        try:
            self.session.original_fill = old
            return super().train(*args, **kwargs)
        finally:
            det.fill_uninitialized_memory = old

    def get_noise_pred_and_target(
        self,
        args,
        accelerator,
        noise_scheduler,
        latents,
        batch,
        text_encoder_conds,
        unet,
        network,
        weight_dtype,
        train_unet,
        is_train=True,
    ):
        def run(conds):
            return super(Trainer, self).get_noise_pred_and_target(
                args,
                accelerator,
                noise_scheduler,
                latents,
                batch,
                conds,
                unet,
                network,
                weight_dtype,
                train_unet,
                is_train=is_train,
            )

        if not is_train or not train_unet or weight_dtype != torch.bfloat16:
            return run(text_encoder_conds)
        with self.session.forward(
            args,
            accelerator,
            accelerator.unwrap_model(unet),
            accelerator.unwrap_model(network),
            latents,
            text_encoder_conds,
        ) as conds:
            return run(conds)


class FusionTrainer(Trainer):
    def __init__(self, fusion):
        super().__init__()
        self.fusion = fusion
        self.session.host_adam = "RS_HOST_FD" in os.environ
        self.updates = 0
        from fusion_export import LocalExports
        self.exports = LocalExports(fusion.stack)

    def _save_model(self, *, args, unwrapped_nw, save_dtype, **kwargs):
        self.exports.wait()
        if (not kwargs.get("force_sync_upload") and args.huggingface_repo_id is None
                and args.save_model_as == "safetensors" and save_dtype == torch.bfloat16
                and float(torch.tensor(args.network_alpha, dtype=torch.bfloat16)) == args.network_alpha):
            unwrapped_nw = self.exports.snapshot(unwrapped_nw, save_dtype)
        return super()._save_model(args=args, unwrapped_nw=unwrapped_nw, save_dtype=save_dtype, **kwargs)

    def _remove_model(self, **kwargs):
        self.exports.wait()
        return super()._remove_model(**kwargs)

    def cache_text_encoder_outputs_if_needed(self, args, accelerator, unet, vae, text_encoders, dataset, weight_dtype):
        from fusion_cache import stage_anima
        result = super().cache_text_encoder_outputs_if_needed(
            args, accelerator, unet, vae, text_encoders, dataset, weight_dtype)
        stage_anima(dataset)
        return result

    def assert_extra_args(self, args, train_dataset_group, val_dataset_group):
        super().assert_extra_args(args, train_dataset_group, val_dataset_group)
        if val_dataset_group is not None or any(ds.batch_size != 1 for ds in train_dataset_group.datasets):
            raise ValueError("Anima fusion expects batch 1 without validation")
        self.fusion.group_loader(train_dataset_group)

    def on_step_start(self, args, accelerator, network, text_encoders, unet, batch, weight_dtype, is_train=True):
        torch.cuda.reset_peak_memory_stats()
        self.fusion.begin(batch, accelerator.unwrap_model(network))
        return super().on_step_start(args, accelerator, network, text_encoders, unet, batch, weight_dtype, is_train)

    def cycle(self):
        # Anima closes its per-image session inside get_noise_pred_and_target.
        pass

    def process_batch(self, *args, **kwargs):
        return self.fusion.process(self, super().process_batch, *args, **kwargs)

    def all_reduce_network(self, accelerator, network):
        print("Fusion peak MiB", torch.cuda.max_memory_allocated() >> 20, torch.cuda.max_memory_reserved() >> 20, flush=True)
        if self.session.bank is not None:
            self.session.bank.check()
        return self.fusion.reduce()

    def sample_images(self, accelerator, args, epoch, global_step, *rest, **kwargs):
        if epoch is None and self.fusion.step > self.updates:
            self.fusion.finish()
            self.updates += 1
        return super().sample_images(accelerator, args, epoch, global_step, *rest, **kwargs)


def main():
    if Path(upstream.__file__).resolve().parent != source():
        raise RuntimeError("Unexpected trainer import. Launch in the configured sd-scripts directory.")
    parser = upstream.setup_parser()
    parser.add_argument("--rs_anima_ada", action="store_true", help="Qualify fused Ada MLP kernels")
    args = parser.parse_args()
    upstream.args_util.verify_command_line_training_args(args)
    args = upstream.args_util.read_config_from_file(args, parser)
    ada = args.rs_anima_ada
    del args.rs_anima_ada
    if args.attn_mode == "sdpa":
        args.attn_mode = "torch"
    if args.show_timesteps:
        return upstream.anima_train_utils.show_timesteps(args)
    torch.use_deterministic_algorithms(True)
    if "RS_ANIMA_RANK" in os.environ:
        from contextlib import ExitStack
        sys.path.append(str(Path(__file__).resolve().parents[1] / "moss_ada"))
        from fusion import Fusion
        if (args.gradient_accumulation_steps != 1 or not args.cache_latents_to_disk
                or not args.cache_text_encoder_outputs_to_disk or not args.network_train_unet_only
                or args.network_module != "networks.lora_anima" or args.mixed_precision != "bf16"):
            raise ValueError("Use cached BF16 DiT-only Anima LoRA with gradient accumulation 1")
        with ExitStack() as stack:
            args.rs_blackwell = bool(int(os.environ["RS_ANIMA_RANK"]))
            fusion = Fusion(args, stack)
            trainer = FusionTrainer(fusion)
            fusion.stage_caches(trainer)
            trainer.session.lossy = os.getenv("RS_ANIMA_LOSSY") == "1"
            try:
                run(trainer, args, True)
            finally:
                if trainer.session.bank is not None:
                    trainer.session.bank.close()
            if not fusion.step or fusion.step != trainer.updates or fusion.step != args.max_train_steps:
                raise RuntimeError("Incomplete Anima fusion updates")
    else:
        run(Trainer(), args, ada)


def run(trainer, args, ada):
    trainer.session.ada = ada
    if ada:
        status("Ada boost requested, using exact for unqualified blocks")
    try:
        trainer.train(args)
    finally:
        status(f"counters {dict(trainer.session.hits)}")


if __name__ == "__main__":
    main()
