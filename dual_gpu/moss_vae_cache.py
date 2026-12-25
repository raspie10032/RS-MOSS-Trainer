"""Bounded, deterministic FLUX.2 cache pipeline for the RS MOSS training child."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import copy
from hashlib import sha256
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import tempfile
from time import perf_counter

LOG = logging.getLogger(__name__)
INDEX = '.rs-vae-v1.json'


def _digest(*parts):
    return sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def _fingerprint(vae, strategy):
    """Use the loaded encoder, including split checkpoints and any converted weights."""
    import numpy as np
    from importlib.metadata import PackageNotFoundError, version
    import PIL
    import cv2
    import torch
    import torchvision
    from library import caching, dataset, utils, flux2_vae, strategy_base, strategy_moss_image
    import sys

    props = torch.cuda.get_device_properties(vae.device)
    if (not torch.are_deterministic_algorithms_enabled() or torch.backends.cudnn.benchmark
            or not getattr(props, 'uuid', None)):
        return None
    state = sha256()
    for name, value in vae.encoder.state_dict().items():
        state.update(str((name, value.dtype, tuple(value.shape))).encode())
        state.update(value.detach().cpu().contiguous().numpy().tobytes())
    modules = [caching, dataset, utils, flux2_vae, strategy_base, strategy_moss_image, sys.modules[__name__]]
    modules.extend(sys.modules[m] for m in ('rs_moss.tiled', 'rs_moss.cache') if m in sys.modules)
    code = [sha256(Path(m.__file__).read_bytes()).hexdigest() for m in modules]
    code.append(sha256(Path(__file__).with_name('moss_vae_swish.py').read_bytes()).hexdigest())
    try:
        code.append(version('triton'))
    except PackageNotFoundError:
        code.append(None)
    cuda = torch.backends.cuda
    return _digest(state.hexdigest(), strategy.cache_suffix, code, str(props.uuid), torch.__version__,
                   torch.version.cuda, torch.backends.cudnn.version(), torch.backends.cudnn.enabled,
                   torch.backends.cudnn.allow_tf32, cuda.flash_sdp_enabled(), cuda.math_sdp_enabled(),
                   cuda.mem_efficient_sdp_enabled(), cuda.cudnn_sdp_enabled(),
                   cuda.matmul.allow_tf32, torch.get_float32_matmul_precision(), torch.backends.cudnn.deterministic,
                   os.getenv('CUBLAS_WORKSPACE_CONFIG'), np.__version__, PIL.__version__, cv2.__version__,
                   torchvision.__version__, os.getenv('RS_MOSS_VAE_SWISH', '1'))


def _key(namespace, info, source):
    return _digest(namespace, sha256(source).hexdigest(), info.image_size, info.bucket_reso,
                   info.resized_size, info.resize_interpolation)


def _history(directory, namespace):
    """Keep a small manifest next to each run. No shared copies of training data."""
    if not namespace:
        return {}
    result = {}
    try:
        indexes = sorted(directory.parent.parent.glob(f'*/dataset/{INDEX}'), reverse=True)
    except OSError:
        return {}
    for path in indexes:
        if path.parent == directory or path.is_symlink() or path.parent.is_symlink():
            continue
        try:
            doc = json.loads(path.read_bytes())
            if doc['encoder'] != namespace:
                continue
            for key, (name, digest) in doc['entries'].items():
                if Path(name).name == name and name.endswith('.npz'):
                    result.setdefault(key, (path.parent / name, digest))
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            continue
    return result


@contextmanager
def _atomic(path):
    fd, name = tempfile.mkstemp(suffix=path.suffix, prefix='.rs-', dir=path.parent)
    os.close(fd)
    temp = Path(name)
    try:
        temp.unlink()  # sd-scripts attempts to open and merge existing NPZ files.
        yield temp
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _read(info, namespace, history):
    from library.dataset import load_image

    if not namespace:
        return None, None, load_image(info.absolute_path, False)
    source = Path(info.absolute_path).read_bytes()
    key = _key(namespace, info, source)
    if key in history:
        old, expected = history[key]
        try:
            if old.is_symlink() or not old.is_file():
                raise FileNotFoundError(old)
            data = old.read_bytes()
            if sha256(data).hexdigest() == expected:
                return key, data, None
        except OSError:
            pass
    return key, None, load_image(BytesIO(source), False)


def _write(path, key, save, args, data):
    with _atomic(path) as temp:
        if data is None:
            save(str(temp), *args)
            if key:
                data = temp.read_bytes()
        else:
            temp.write_bytes(data)
    if key:
        return key, (path.name, sha256(data).hexdigest())


@contextmanager
def _accelerated(stats):
    import torch
    from library import accelerator_setup, flux2_vae

    old_mode, old_swish = accelerator_setup.HIGH_VRAM, flux2_vae.swish
    checked = set()
    enabled = os.getenv('RS_MOSS_VAE_SWISH', '1') != '0' and torch.version.cuda is not None

    def checked_swish(x):
        nonlocal enabled
        if (not enabled or torch.is_grad_enabled() or not x.is_cuda or x.dtype != torch.float32
                or not x.is_contiguous() or not 0 < x.numel() < 2**31 - 1024):
            return old_swish(x)
        # Disposable GroupNorm output only. Compare a real activation before
        # permitting an in-place launch for this specialization.
        key = (x.device, tuple(x.shape), x.data_ptr() % 16)
        try:
            from moss_vae_swish import swish
            if key not in checked:
                sample = x.flatten()[:262144]
                probe = swish(sample.clone())
                if not torch.equal(probe.view(torch.int32), old_swish(sample).view(torch.int32)):
                    raise ValueError('FP32 bits differ')
                checked.add(key)
            result = swish(x)
            stats['fused'] += 1
            return result
        except Exception as exc:
            enabled = False
            LOG.warning('MOSS VAE Swish 기본 연산 사용 (%s)', exc)
            return old_swish(x)

    try:
        accelerator_setup.HIGH_VRAM = True
        flux2_vae.swish = checked_swish
        yield
    finally:
        flux2_vae.swish = old_swish
        accelerator_setup.HIGH_VRAM = old_mode


def _eligible(dataset, strategy, accelerator, vae):
    import torch
    from library.strategy_moss_image import MossImageLatentsCachingStrategy
    if (not isinstance(strategy, MossImageLatentsCachingStrategy) or not strategy.cache_to_disk
            or strategy.batch_size != 1 or accelerator.num_processes != 1
            or vae.device.type != 'cuda' or vae.training or vae.dtype != torch.float32
            or not getattr(dataset, 'image_data', None)):
        return False
    for info in dataset.image_data.values():
        subset = dataset.image_to_subset[info.image_key]
        if (subset.random_crop or subset.flip_aug or subset.alpha_mask or info.image is not None
                or info.latents_npz is not None):
            return False
    return True


def wrap_cache(original, dataset, run_dir):
    def cache(vae, accelerator):
        from library.strategy_base import LatentsCachingStrategy
        strategy = LatentsCachingStrategy.get_strategy()
        if not _eligible(dataset, strategy, accelerator, vae):
            return original(vae, accelerator)
        infos = sorted(dataset.image_data.values(), key=lambda i: i.bucket_reso[0] * i.bucket_reso[1])
        targets = [Path(strategy.get_latents_npz_path(i.absolute_path, i.image_size)) for i in infos]
        # Preserve upstream's resume, multi-resolution merge and validation rules.
        if len(set(targets)) != len(targets) or any(p.exists() or p.is_symlink() for p in targets):
            return original(vae, accelerator)
        return _pipeline(vae, strategy, infos, targets, run_dir)
    return cache


def _pipeline(vae, strategy, infos, targets, run_dir):
    from library import device_utils
    from tqdm import tqdm
    start = perf_counter()
    namespace = None
    directory = Path(run_dir) / 'dataset'
    if os.getenv('RS_MOSS_VAE_REUSE', '1') != '0' and all(p.parent == directory for p in targets):
        try:
            namespace = _fingerprint(vae, strategy)
        except Exception as exc:
            LOG.warning('MOSS VAE 재사용 생략 (%s)', exc)
    history = _history(directory, namespace)
    entries = {}
    stats = dict(fused=0, reused=0, encoded=0)
    local = copy(strategy)
    saved = []

    def capture(path, *args):
        # sd-scripts has already copied the latent to CPU synchronously here.
        saved.append(args)

    local.save_latents_to_disk = capture
    pending = None
    previous = None
    # On a cache hit read the image and matching NPZ ahead of the writer.
    # Keep the cold path at one prefetched image even with large datasets.
    ahead = 2 if history else 1
    with _accelerated(stats), ThreadPoolExecutor(ahead) as reader, ThreadPoolExecutor(1) as writer:
        incoming = deque(reader.submit(_read, i, namespace, history) for i in infos[:ahead])
        print('MOSS VAE · caching latents...', flush=True)
        for idx, info in enumerate(tqdm(infos)):
            path = targets[idx]
            key, data, pixels = incoming.popleft().result()
            if idx + ahead < len(infos):
                incoming.append(reader.submit(_read, infos[idx + ahead], namespace, history))
            info.latents_npz = str(path)
            args = None
            if data is None:
                if previous is not None and previous != info.bucket_reso:
                    device_utils.clean_memory_on_device(vae.device)
                previous = info.bucket_reso
                info.image = pixels
                try:
                    local.cache_batch_latents(vae, [info], False, False, False)
                finally:
                    info.image = None
                args = saved.pop()
                stats['encoded'] += 1
            else:
                stats['reused'] += 1
            if pending is not None and (entry := pending.result()):
                entries[entry[0]] = entry[1]
            pending = writer.submit(_write, path, key, strategy.save_latents_to_disk, args, data)
        if pending is not None and (entry := pending.result()):
            entries[entry[0]] = entry[1]
    if namespace:
        try:
            with _atomic(directory / INDEX) as temp:
                temp.write_text(json.dumps(dict(encoder=namespace, entries=entries)), encoding='utf8')
        except OSError as exc:
            LOG.warning('MOSS VAE 인덱스 저장 생략 (%s)', exc)
    print(f'MOSS VAE · {perf_counter()-start:.2f}s · {stats}', flush=True)


class MossVaeCacheMixin:
    """Install only for the one cache pass, before DataLoader worker creation."""
    def assert_extra_args(self, args, train_dataset_group, val_dataset_group):
        result = super().assert_extra_args(args, train_dataset_group, val_dataset_group)
        if not args.cache_latents_to_disk or os.getenv('RS_MOSS_VAE_FAST', '1') == '0':
            return result
        from library.dataset import BaseDataset
        for dataset in getattr(train_dataset_group, 'datasets', ()):
            if ('new_cache_latents' not in vars(dataset)
                    and getattr(type(dataset), 'new_cache_latents', None) is BaseDataset.new_cache_latents):
                _install_once(dataset, Path(args.output_dir).parent)
        return result


def _install_once(dataset, run_dir):
    original = dataset.new_cache_latents

    def once(vae, accelerator):
        del dataset.new_cache_latents
        return wrap_cache(original, dataset, run_dir)(vae, accelerator)

    dataset.new_cache_latents = once
