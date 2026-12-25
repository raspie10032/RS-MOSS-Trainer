"""CPU work stealing for disk-backed unified fusion datasets."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import copy
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
from time import monotonic


def dispatch(fusion, queue, slot, phase, paths, prepare, encode):
    # Both processes must index the same files before the first write.
    digest = sha256()
    for path in paths:
        digest.update(os.fsencode(path) + b'\0')
    manifest = [phase, slot, len(paths), digest.hexdigest()]
    if len(set(paths)) != len(paths):
        raise ValueError('Duplicate fusion cache destination')
    if fusion.exchange(cache=manifest)['cache'] != manifest:
        raise ValueError('Fusion cache manifests differ')
    start = monotonic()
    count = hits = 0
    root = Path(fusion.args.output_dir).parent.parent
    with (root/'cache.jsonl').open('a', buffering=1) as log, ThreadPoolExecutor(1) as cpu:
        def report():
            print(json.dumps([slot, phase, len(paths), fusion.rank, count, hits]), file=log)
        report()
        def take():
            index = queue.take(slot, len(paths))
            return None if index is None else (index, prepare(index))
        def complete(write, hit):
            nonlocal count, hits
            if write is not None:
                write.result()
            count += 1
            hits += hit
            report()

        pending = cpu.submit(take)
        previous = None
        while (job := pending.result()) is not None:
            index, data = job
            pending = cpu.submit(take)
            write = None if data is None else encode(index, data)
            if previous is not None:
                complete(*previous)
            previous = (write, data is None)
        if previous is not None:
            complete(*previous)
    peer = fusion.exchange(finished=slot, count=count)
    if peer['finished'] != slot or count + peer['count'] != len(paths):
        raise RuntimeError('Incomplete fusion cache')
    print(f'Fusion {phase} · {count} images · {hits} hits · {monotonic()-start:.3f}s', flush=True)


def install(fusion, trainer, queue):
    original = trainer.assert_extra_args

    def setup(args, train_dataset_group, val_dataset_group):
        result = original(args, train_dataset_group, val_dataset_group)
        datasets = train_dataset_group.datasets
        if fusion.exchange(datasets=len(datasets))['datasets'] != len(datasets):
            raise ValueError('Fusion dataset count mismatch')
        for i, ds in enumerate(datasets):
            bind(ds, fusion, queue, i+1, len(datasets))
        return result
    trainer.assert_extra_args = setup


def bind(ds, fusion, queue, slot, size):
    from library import strategy_base as strategies
    from library.dataset import load_image
    from moss_vae_cache import _atomic, _accelerated
    moss = 'new_cache_latents' in vars(ds)

    def latents(model, accelerator):
        strategy = strategies.LatentsCachingStrategy.get_strategy()
        if not strategy.cache_to_disk:
            raise ValueError('Dual VAE cache requires disk storage')
        infos = sorted(ds.image_data.values(), key=lambda x: (tuple(x.bucket_reso), x.absolute_path))
        for info in infos:
            info.latents_npz = strategy.get_latents_npz_path(info.absolute_path, info.image_size)
        paths = [i.latents_npz for i in infos]

        def prepare(i):
            info = infos[i]
            sub = ds.image_to_subset[info.image_key]
            if strategy.is_disk_cached_latents_expected(info.bucket_reso, paths[i], sub.flip_aug, sub.alpha_mask):
                return None
            return sub, load_image(info.absolute_path, sub.alpha_mask)

        def save(path, *args):
            path = Path(path)
            with _atomic(path) as tmp:
                if path.exists():  # preserve other resolutions on merge
                    shutil.copyfile(path, tmp)
                strategy.save_latents_to_disk(str(tmp), *args)

        local = copy(strategy)
        previous_res = None

        def encode(i, data):
            nonlocal previous_res
            sub, pixels = data
            item = copy(infos[i])
            item.image = pixels
            if moss and previous_res is not None and previous_res != item.bucket_reso:
                from library import device_utils
                device_utils.clean_memory_on_device(model.device)
            previous_res = item.bucket_reso
            # Both VAE strategies hand CPU tensors to the saver. Keep at
            # most one previous write in flight while running the next VAE.
            writes = []
            local.save_latents_to_disk = lambda *args: writes.append(writer.submit(save, *args))
            local.cache_batch_latents(model, [item], sub.flip_aug, sub.alpha_mask, sub.random_crop)
            write, = writes
            return write

        with ExitStack() as stack:
            writer = stack.enter_context(ThreadPoolExecutor(1))
            if moss:
                stack.enter_context(_accelerated(dict(fused=0)))
            dispatch(fusion, queue, slot, 'VAE', paths, prepare, encode)

    def text(models, accelerator):
        strategy = strategies.TextEncoderOutputsCachingStrategy.get_strategy()
        tokenizer = strategies.TokenizeStrategy.get_strategy()
        encoder = strategies.TextEncodingStrategy.get_strategy()
        multi = strategy.supports_multiple_caption_candidates
        if not strategy.cache_to_disk or (ds.has_multiple_caption_candidates and not multi):
            raise ValueError('Unsupported fusion text disk cache configuration')
        infos = sorted(ds.image_data.values(), key=lambda x: x.absolute_path)
        for info in infos:
            info.text_encoder_outputs_npz = strategy.get_outputs_npz_path(info.absolute_path)
        paths = [i.text_encoder_outputs_npz for i in infos]

        def prepare(i):
            info = infos[i]
            captions = ds.process_caption_candidates_for_cache(ds.image_to_subset[info.image_key], info.caption)
            if strategy.is_disk_cached_outputs_expected(paths[i], *([captions] if multi else [])):
                return None
            return captions

        def save(path, blob):
            with _atomic(Path(path)) as tmp:
                tmp.write_bytes(blob)

        def encode(i, captions):
            item = copy(infos[i])
            # np.savez accepts a stream. Keep the backend's exact NPZ schema.
            with BytesIO() as buffer:
                item.text_encoder_outputs_npz = buffer
                if multi:
                    strategy.cache_batch_outputs_multi(tokenizer, models, encoder, [item], [captions])
                else:
                    strategy.cache_batch_outputs(tokenizer, models, encoder, [item], [captions[0]])
                return writer.submit(save, paths[i], buffer.getvalue())

        with ThreadPoolExecutor(1) as writer:
            dispatch(fusion, queue, slot+size, 'TE', paths, prepare, encode)
        # Drop model/IPC closures before training.
        del ds.new_cache_latents, ds.new_cache_text_encoder_outputs

    ds.new_cache_latents = latents
    ds.new_cache_text_encoder_outputs = text
