"""Run variable-length MOSS Ada·Blackwell hooks in the unified trainer's sd-scripts process."""
import math
from contextlib import ExitStack
import ctypes
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
TILE, OVERLAP = 1280, 192
LIMIT_MIB = 13600


def main():
    # Only this child owns the experimental overrides. Do not inherit any
    # benchmark routing, cache bypass or compression flags from the shell.
    for key in list(os.environ):
        if key.startswith('MOSS_'):
            del os.environ[key]
    os.environ.pop('PYTORCH_CUDA_ALLOC_CONF', None)
    os.environ.update(PYTORCH_ALLOC_CONF='expandable_segments:True',
                      CUBLAS_WORKSPACE_CONFIG=':4096:8', MOSS_LIMIT=str(LIMIT_MIB))
    if not __debug__ or int(os.getenv('WORLD_SIZE', '1')) != 1:
        raise SystemExit('MOSS Ada·Blackwell 부스트는 최적화 플래그(-O)가 없는 단일 프로세스에서 실행하세요.')
    sys.path.insert(1, os.getcwd())
    sys.path.append(str(HERE.parent))
    from rs_lora_export import AlphaExportMixin
    from moss_vae_cache import MossVaeCacheMixin
    import torch
    import triton
    from rs_moss import ada, cache, staging, tiled
    from rs_moss.compat import supports_boost
    from rs_moss.guard import guard_kernel_check, isolate_probes
    if not supports_boost(torch, triton) or torch.version.cuda != '13.0':
        raise SystemExit('MOSS Ada·Blackwell 부스트는 PyTorch 2.14.0+cu130과 Triton 3.8.0이 필요합니다.')
    for lib in ('libcublasLt.so.13', HERE / 'rs_moss/build/kv.so', HERE / 'rs_moss/build/ada_dstream.so'):
        ctypes.CDLL(str(lib))

    import moss_image_train_network as mt
    import library, train_network
    for module in (mt, library, train_network):
        if not Path(module.__file__).resolve().is_relative_to(Path.cwd()):
            raise RuntimeError('선택한 sd-scripts 폴더와 실제 학습 모듈의 위치가 다릅니다.')
    parser = mt.setup_parser()
    parser.add_argument('--rs_ada_ram_mib', type=int, required=True)
    parser.add_argument('--rs_limit_mib', type=int, default=LIMIT_MIB)
    parser.add_argument('--rs_reserve_mib', type=int, default=0)
    parser.add_argument('--rs_blackwell', action='store_true')
    parser.add_argument('--rs_validate_only', action='store_true')
    parser.add_argument('--rs_gb206', choices=('linear8-dense',), help='MXFP8 Dense 손실 가속')
    parser.add_argument('--rs_ada_fp8', action='store_true', help='Ada SM89 E4M3 손실 가속')
    args = parser.parse_args()
    if args.rs_ada_fp8 and (args.rs_blackwell or args.sample_every_n_steps or args.sample_every_n_epochs or args.sample_at_first):
        parser.error('--rs_ada_fp8 requires Ada training without sampling')
    if not 0 <= args.rs_reserve_mib < args.rs_limit_mib:
        parser.error('Require 0 <= reserve < limit')
    os.environ.update(MOSS_LIMIT=str(args.rs_limit_mib), MOSS_LAYOUT_RESERVE_MIB=str(args.rs_reserve_mib))
    if args.rs_gb206 and not args.rs_blackwell:
        parser.error('--rs_gb206 requires --rs_blackwell')
    profile = 'Blackwell' if args.rs_blackwell else 'Ada'
    mt.args_util.verify_command_line_training_args(args)
    if not (args.network_module == 'networks.lora_generic'
            and args.network_dim > 0 and 0 < args.network_alpha < math.inf
            and args.mixed_precision == 'bf16' and args.attn_mode == 'torch'
            and args.gradient_checkpointing and args.gradient_accumulation_steps == 1
            and args.moss_boost and args.moss_deterministic and args.blocks_to_swap == 18
            and args.use_pinned_memory_for_block_swap and args.block_swap_h2d_only
            and args.block_swap_ring_size == 2 and args.cache_latents_to_disk
            and args.cache_text_encoder_outputs_to_disk and args.skip_until_initial_step
            and args.rs_ada_ram_mib >= 256 and args.rs_ada_ram_mib % 256 == 0):
        parser.error('통합 학습기의 MOSS Ada·Blackwell 설정을 확인하세요.')
    os.environ['MOSS_RAM'] = str(args.rs_ada_ram_mib)
    ada.configure(os.environ)
    if args.rs_validate_only:
        print(f'MOSS {profile} 학습 인자와 런타임 검증 통과')
        return

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise SystemExit('MOSS Ada·Blackwell 부스트는 BF16 CUDA GPU 한 장을 선택하세요.')
    ada.check_device(torch, blackwell=args.rs_blackwell)
    projection = None
    if args.rs_ada_fp8:
        from rs_moss.ada.ada_fp8 import AdaProjection
        projection = AdaProjection()
        print('Ada FP8 손실 가속 · 동결 가중치와 입력 양자화로 학습 결과가 달라집니다.', flush=True)
    if args.rs_gb206:
        from rs_moss.ada.gb206 import Projection
        if args.sample_every_n_steps or args.sample_every_n_epochs or args.sample_at_first or args.gradient_accumulation_steps != 1:
            raise SystemExit('linear8-dense requires training only and accumulation 1')
        projection = Projection(args.rs_gb206)
        print('MXFP8 Dense 손실 가속 · 양자화로 학습 결과가 달라질 수 있습니다.', flush=True)
    if staging.available() < 28000 * 2**20:
        raise SystemExit('MOSS Ada·Blackwell 시작 시 가용 시스템 RAM 28,000 MiB 이상이 필요합니다.')
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, args.rs_limit_mib * 2**20 / torch.cuda.get_device_properties(0).total_memory)
    )
    torch.use_deterministic_algorithms(True)
    from rs_moss.ada.single_pass import activate
    from rs_moss.ada import timing
    tiled.install(mt.flux2_vae, TILE, OVERLAP)
    cache.install(mt.flux2_vae)

    class BoostTrainer(MossVaeCacheMixin, AlphaExportMixin, mt.MossImageNetworkTrainer):
        cycle = None
        updates = 0

        def get_latents_caching_strategy(self, args):
            result = super().get_latents_caching_strategy(args)
            result.MOSS_IMAGE_LATENTS_NPZ_SUFFIX = tiled.cache_suffix(TILE, OVERLAP)
            return result

        def assert_extra_args(self, args, train_dataset_group, val_dataset_group):
            if val_dataset_group is not None or any(ds.batch_size != 1 for ds in train_dataset_group.datasets):
                raise ValueError('MOSS Ada·Blackwell 부스트는 검증 분할 없이 배치 1을 사용하세요.')
            if fusion:
                fusion.group_loader(train_dataset_group)
            return super().assert_extra_args(args, train_dataset_group, val_dataset_group)

        def on_step_start(self, args, accelerator, network, text_encoders, unet, batch, weight_dtype, is_train=True):
            if fusion:
                fusion.begin(batch, accelerator.unwrap_model(network))
            timing.start()
            super().on_step_start(args, accelerator, network, text_encoders, unet, batch, weight_dtype, is_train)
            if not is_train or batch['latents'].shape[0] != 1:
                raise ValueError('MOSS Ada·Blackwell 부스트는 배치 1 학습 전용입니다.')
            if self.cycle is None:
                with isolate_probes():
                    self.cycle = stack.enter_context(activate(accelerator.unwrap_model(unet), split=True, projection=projection))
                print(f'MOSS {profile} 가변 길이 부스트 활성화', flush=True)

        def process_batch(self, *a, **kw):
            if fusion:
                return fusion.process(self, super().process_batch, *a, **kw)
            return super().process_batch(*a, **kw)

        def all_reduce_network(self, accelerator, network):
            if fusion:
                return fusion.reduce()
            return super().all_reduce_network(accelerator, network)

        def sample_images(self, accelerator, args, epoch, global_step, *rest, **kwargs):
            if self.cycle is not None and epoch is None:
                if not fusion or fusion.local:
                    self.cycle()
                if fusion:
                    fusion.finish()
                self.updates += 1
                row = dict(self.cycle.stats if not fusion or fusion.local else {"idle": True}, step=global_step, profile=profile,
                           peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20)
                if projection is not None:
                    row['ada_fp8' if args.rs_ada_fp8 else 'gb206'] = dict(projection.stats, cached=projection.stats.get('prepared', len(projection.weights)))
                if timing.enabled: row["ms"] = timing.finish()
                print(json.dumps(row), file=stats, flush=True)
            return super().sample_images(accelerator, args, epoch, global_step, *rest, **kwargs)

    # This sd-scripts checkout already preserves the cumulative optimizer
    # step on resume. Leave save hooks and global_step entirely to it.
    with ExitStack() as stack:
        stack.enter_context(guard_kernel_check(mt.moss_image_models.MossImage))
        stats = stack.enter_context((Path(args.output_dir).parent / 'stream.jsonl').open('a', encoding='utf-8'))
        fusion = None
        if 'RS_PAIR' in os.environ:
            from fusion import Fusion
            fusion = Fusion(args, stack)
        trainer = BoostTrainer()
        if fusion:
            fusion.stage_caches(trainer)
        trainer.train(args)
        if fusion and (not fusion.step or not fusion.finished or fusion.step != trainer.updates):
            raise RuntimeError('Incomplete fusion update')
        if not trainer.updates:
            raise RuntimeError('MOSS Ada·Blackwell 업데이트가 없습니다.')
        if args.rs_blackwell:
            keys = ('single_pass_steps', 'checkpoint_steps', 'bw_reduce', 'bw_situ',
                    'qkv_merge', 'split_bwd', 'ffn_paired')
            print('MOSS Blackwell kernels', {k: trainer.cycle.counters.get(k, 0) for k in keys})
        print(f'MOSS {profile} 완료', trainer.updates, '스텝', flush=True)


if __name__ == '__main__':
    main()
