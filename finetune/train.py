"""Single-GPU full DiT tuning for MOSS Image Base, from sd-scripts disk caches."""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from master_stream import StreamStep
from batching import (BlockInputs, collate, draw_inputs, epoch_batches, input_reserve_mib,
                      make_buckets, split_checkpoints)

ROOT = Path(__file__).resolve().parents[1]
SD = ROOT / ".runtime" / "accelerated"
BF = torch.bfloat16


def examples(root):
    # Require one unambiguous VAE cache for each TE cache and vice versa.
    te, vae = {}, {}
    for f in sorted(root.rglob("*.npz")):
        if f.name.endswith("_moss_te.npz"):
            te[f.with_name(f.name.removesuffix("_moss_te.npz"))] = f
        elif m := re.fullmatch(r"(.+)_\d+x\d+_moss(?:tilev\d+t\d+o\d+)?\.npz", f.name):
            key = f.with_name(m[1])
            if key in vae:
                raise ValueError(f"Multiple latent caches for {key}")
            vae[key] = f
    if not te or te.keys() != vae.keys():
        raise ValueError(f"Expected paired MOSS caches in {root}, unmatched: {list(te.keys() ^ vae.keys())[:3]}")
    return [(vae[k], te[k]) for k in sorted(te)]


def load_example(pair):
    with np.load(pair[0], allow_pickle=False) as d:
        keys = [k for k in d if re.fullmatch(r"latents_\d+x\d+|latents", k)]
        if len(keys) != 1:
            raise ValueError(f"Need one latent resolution per file: {pair[0]}")
        z = torch.from_numpy(d[keys[0]]).float()
    with np.load(pair[1], allow_pickle=False) as d:
        if int(d.get("num_candidates", 1)) != 1 or float(d.get("caption_dropout_rate", 0)) != 0:
            raise ValueError("Use single-caption caches without dropout")
        suffix = "_0" if "prompt_embeds_0" in d else ""
        ctx = torch.from_numpy(d["prompt_embeds" + suffix])
        if ctx.dtype != torch.uint16:
            raise ValueError("Expected BF16 bits as uint16 from sd-scripts")
        ctx = ctx.view(BF)
        mask = torch.from_numpy(d["attn_mask" + suffix]).int()
    if (z.ndim != 3 or z.shape[0] != 32 or z.shape[1] % 2 or z.shape[2] % 2
            or ctx.ndim != 2 or ctx.shape[1] != 4096 or mask.shape != (len(ctx),)
            or not mask.sum() or not torch.all((mask == 0) | (mask == 1))
            or torch.any(mask[1:] > mask[:-1]) or not z.isfinite().all() or not ctx.isfinite().all()):
        raise ValueError(f"Malformed cache: {pair}")
    return tuple(x.unsqueeze(0) for x in (z, ctx, mask))


def load_model(path, device):
    from library.moss_image_models import MossImage
    with torch.device("meta"):
        model = MossImage(attn_mode="torch")
    weights = {}
    with safe_open(path, framework="pt") as f:
        for name in f.keys():
            value = f.get_tensor(name)
            if value.dtype != (torch.float32 if name == "rope.bands" else BF):
                raise ValueError(f"Expected BF16 MOSS Image Base, got {name} {value.dtype}")
            value = value.to(device)
            if name.endswith(".proj.qkv.weight"):
                for key, chunk in zip("qkv", value.chunk(3), strict=True):
                    weights[name.replace(".qkv.", f".{key}.")] = chunk.clone()
            else:
                weights[name] = value
    model.load_state_dict(weights, strict=True, assign=True)
    model.train().requires_grad_(True)
    model.enable_gradient_checkpointing()
    return model


def export_state(model):
    src = model.state_dict()
    for name, t in src.items():
        if name.endswith((".proj.k.weight", ".proj.v.weight")):
            continue
        if name.endswith(".proj.q.weight"):
            yield name.replace(".q.", ".qkv."), torch.cat(
                [src[name.replace(".q.", f".{p}.")].cpu() for p in "qkv"])
        else:
            yield name, t.cpu().contiguous()


def digest(tensors):
    h = hashlib.sha256()
    for name, t in tensors:
        h.update(str((name, tuple(t.shape), t.dtype)).encode())
        h.update(memoryview(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()))
    return h.hexdigest()


def save_checked(path, tensors, meta):
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".partial")
    save_file(tensors, tmp, metadata=meta)
    with safe_open(tmp, framework="pt") as f:
        if set(f.keys()) != set(tensors) or f.metadata() != meta:
            raise ValueError("Checkpoint header mismatch")
        for k, t in tensors.items():
            other = f.get_tensor(k)
            if (t.shape != other.shape or t.dtype != other.dtype or
                    not torch.equal(t.reshape(-1).view(torch.uint8), other.reshape(-1).view(torch.uint8))):
                raise ValueError(f"Checkpoint write mismatch: {k}")
    tmp.rename(path)


def run(args):
    if not getattr(args, "mxfp8_dense", False):
        return _run(args)
    # Dense pack kernels explicitly write zero padding and every scale.
    # Keep deterministic algorithms enabled, skip debug fills of scratch.
    settings = torch.utils.deterministic
    previous = settings.fill_uninitialized_memory
    try:
        settings.fill_uninitialized_memory = False
        return _run(args)
    finally:
        settings.fill_uninitialized_memory = previous


def _run(args):
    library = args.sd_scripts.resolve() / "library"
    for name in ("moss_image_models.py", "flux2_vae.py", *(("moss_training_ops.py",) if args.boost else ())):
        if not (library / name).is_file():
            raise FileNotFoundError(f"Missing {library / name}. Run python bootstrap.py in the repository root.")
    sys.path.insert(0, str(library.parent))
    import library as loaded_library
    if library != Path(loaded_library.__file__).resolve().parent:
        raise RuntimeError("Imported a different sd-scripts checkout")
    if sys.platform != "linux":
        raise RuntimeError("This experiment requires Linux with /proc/meminfo")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Select exactly one GPU with CUDA_VISIBLE_DEVICES")
    dev = torch.device("cuda:0")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable NVIDIA GPU is required")
    gpu = torch.cuda.get_device_name(dev)
    if args.expect_gpu and args.expect_gpu not in gpu:
        raise RuntimeError(f"Unexpected GPU: {gpu}")
    route = getattr(args, "master_route", None)
    pipeline = getattr(args, "pipeline", False)
    fused_vectors = getattr(args, "fused_vectors", False)
    reserve = getattr(args, "master_reserve_mib", 3072)
    host_reserve = getattr(args, "host_reserve_mib", 4096)
    free, total = torch.cuda.mem_get_info(dev)
    limit = args.limit_mib
    if limit is None:
        limit = 13312
        if route == "auto":
            # A fixed 16 GiB-card ceiling would hide larger devices from the router.
            limit = min(int(total * torch.cuda.get_per_process_memory_fraction(dev)) >> 20,
                        (free >> 20) - 1024)
    avail = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) // 1024
    # Auto checks the exact master footprint once the model is on device.
    host_min = 42000 if args.deferred or args.save_state or not args.audit_only else 30000
    if route == "auto":
        host_min = host_reserve
    if limit <= 0 or free < (limit + 512) * 2**20 or avail < host_min:
        raise RuntimeError(f"Insufficient headroom: free GPU {free//2**20} MiB, available RAM {avail} MiB")
    torch.cuda.set_per_process_memory_fraction(limit * 2**20 / total, dev)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(args.seed)
    data = examples(args.cache)
    batch_size = getattr(args, "batch_size", 1)
    bucketed = batch_size > 1 or getattr(args, "bucket_by_resolution", False)
    offload = getattr(args, "offload_inputs", False)
    max_tokens = {}
    shapes = make_buckets(data, load_example, max_tokens) if bucketed or offload else None
    buckets = shapes if bucketed else {None: list(range(len(data)))}
    updates = sum((len(group) + batch_size - 1) // batch_size for group in buckets.values())
    if args.audit_only and args.steps > updates * args.epochs:
        raise ValueError("Not enough cache pairs for the requested audit. Increase --epochs.")
    manifest = [(str(p.relative_to(args.cache)), p.stat().st_size, p.stat().st_mtime_ns)
                for pair in data for p in pair]
    cfg = dict(seed=args.seed, lr=args.lr, gpu=gpu, torch=str(torch.__version__),
               dataset=hashlib.sha256(json.dumps(manifest).encode()).hexdigest(),
               dit=str(args.dit.resolve()), dit_mtime=args.dit.stat().st_mtime_ns,
               boost=args.boost, vae=str(args.vae.resolve()), vae_mtime=args.vae.stat().st_mtime_ns)
    if getattr(args, "compress_inputs", False):
        cfg["compress_inputs"] = True
    if bucketed:
        cfg.update(batch_size=batch_size, bucket_by_resolution=True, updates_per_epoch=updates)
    if getattr(args, "split_attention", False):
        cfg["split_attention"] = True
    if offload:
        cfg["offload_inputs"] = True
    if getattr(args, "split_checkpoints", False):
        cfg["split_checkpoints"] = True
    with safe_open(args.vae, framework="pt") as f:
        bn = [f.get_tensor("bn.running_" + k).float().to(dev) for k in ("mean", "var")]
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    log = args.output / "steps.jsonl"

    def record(**kw):
        line = json.dumps(kw, ensure_ascii=False, allow_nan=False)
        print(line, flush=True)
        with log.open("a") as fp:
            print(line, file=fp)

    if route in ("auto", "split") or (route is None and args.split):
        from master_stream.codec import pack, unpack
        # Exercise both directions of exact halfway rounding, signed zero,
        # subnormals, all low words, and a non-aligned final tile.
        bits = torch.arange(65536, device=dev, dtype=torch.int32)
        values = torch.cat([(bits + h).view(torch.float32) for h in
                            (0, 0x3f800000, 0x3f810000, -0x80000000, -0x407f0000)])[:-3]
        b = values.bfloat16()
        if not torch.equal(unpack(pack(values, b), b).view(torch.int32), values.view(torch.int32)):
            raise RuntimeError("FP32 split preflight failed")
        split_checked = values.numel()
        del values, b, bits
    else:
        split_checked = 0
    fused_checked = {}
    if args.fused:
        from master_stream.fused_factor import preflight, preflight_vectors
        if args.parallel and (pipeline or fused_vectors):
            fused_checked["vectors"] = preflight_vectors(dev, args.lr)
        modes = ("split", "raw") if route == "auto" else (
            "raw" if route in ("raw", "resident") else "split",)
        for mode in modes:
            fused_checked[mode] = preflight(dev, args.lr, raw=mode == "raw")
            if pipeline and route != "resident":
                fused_checked[mode + "_pipeline"] = preflight(dev, args.lr, raw=mode == "raw", pipeline=True)
    model = load_model(args.dit, dev)
    if getattr(args, "mxfp8_dense", False):
        from dense_mx import install
        install(model, dev)
        cfg["mxfp8_dense"] = True
    if cfg.get("split_attention"):
        model.split_attn = True
        make_params = model._attention_params
        def lengths_on_cpu(img_len, mask):
            params = make_params(img_len, mask)
            if params.seqlens is not None:
                params.seqlens = params.seqlens.cpu()
            return params
        model._attention_params = lengths_on_cpu
    if args.boost:
        model.set_moss_boost(True, dev)
    if cfg.get("split_checkpoints"):
        split_checkpoints(model)
    if offload:
        count = len(model.layers) * (2 if cfg.get("split_checkpoints") else 1)
        host_reserve += input_reserve_mib(shapes, max_tokens, batch_size, model.dim, count)
    if route == "auto" or offload:
        # CPU gradients are released before exporting an epoch. Budget the larger peak.
        elems = sum(p.numel() for p in model.parameters())
        checkpoint = 0 if args.audit_only else elems * (4 if args.save_state else 2)
        gradients = 2 * elems if args.deferred else 0
        host_reserve += (max(checkpoint, gradients) + 2**20 - 1) // 2**20
        if route != "auto":
            packed = route == "split" or (route is None and args.split)
            master = (elems * (17 if packed else 32) + 7) // 8
            if route != "resident":
                host_reserve += (master + 2**20 - 1) // 2**20
            available = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) // 1024
            if available < host_reserve:
                raise MemoryError(f"Need about {host_reserve} MiB available RAM with block offload, got {available} MiB")
    stepper = StreamStep(model, args.lr, args.deferred, args.split, args.overlap, args.fused,
                         args.depth, args.parallel, route=route, reserve_mib=reserve,
                         host_reserve_mib=host_reserve, pipeline=pipeline, fused_vectors=fused_vectors)
    with closing(stepper):
        record(**cfg, parallel=args.parallel, depth=args.depth, fused=args.fused, pipeline=stepper.pipeline,
               fused_vectors=stepper.fused_vectors,
               overlap=stepper.store.transfers is not None, split=stepper.store.mode == "split",
               master_route=route, limit_mib=limit, routing=stepper.store.decision, samples=len(data),
               deferred=args.deferred, audit_only=args.audit_only)
        if split_checked:
            record(split_checked=split_checked)
        if fused_checked:
            record(fused_checked=fused_checked)
        train_epochs(args, model, stepper, cfg, data, bn, dev, record, buckets, updates)


def train_epochs(args, model, stepper, cfg, data, bn, dev, record, buckets, updates):
    from library.flux2_vae import normalize_latents, patchify_latents
    start = 0
    if args.resume:
        with safe_open(args.resume, framework="pt") as f:
            meta = f.metadata()
            start = int(meta["epoch"])
            if (json.loads(meta["config"]) != cfg or not 0 < start < args.epochs
                    or int(meta["step"]) != start * updates):
                raise ValueError("Resume needs identical settings and a higher total epoch count")
            stepper.restore(f, start * updates)
            torch.cuda.set_rng_state(f.get_tensor("rng"), dev)
    record(parameters=sum(p.numel() for p in model.parameters()), tensors=len(stepper.params),
           initial_epoch=start, train_layers=len(model.layers))
    for epoch in range(start + 1, args.epochs + 1):
        batches = epoch_batches(buckets, cfg.get("batch_size", 1), args.seed + epoch)
        for i, indices in enumerate(batches, 1):
            step = (epoch - 1) * updates + i
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            tic = time.perf_counter()
            z, ctx, mask = (x.to(dev) for x in collate([load_example(data[j]) for j in indices]))
            x = normalize_latents(patchify_latents(z), *bn)
            noise, sigma = draw_inputs(x)
            scale = sigma.view(-1, 1, 1, 1)
            noisy = (1 - scale) * x + scale * noise
            if cfg.get("offload_inputs") or cfg.get("compress_inputs"):
                length = x.size(2) * x.size(3) + ctx.size(1)
                count = len(model.layers) * (2 if cfg.get("split_checkpoints") else 1)
                inputs = BlockInputs((len(indices), length, model.dim), count, dev,
                                     compress=cfg.get("compress_inputs", False), offload=cfg.get("offload_inputs", False))
                with inputs.hooks():
                    pred = model(noisy, sigma * 1000, ctx, mask)
                if inputs.stored != count:
                    raise RuntimeError(f"Expected {count} checkpoint inputs, found {inputs.stored}")
            else:
                pred = model(noisy, sigma * 1000, ctx, mask)
            loss = torch.nn.functional.mse_loss(pred.float(), noise - x)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            loss.backward()
            stepper.finish()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - tic
            extra = {"compressed_inputs": inputs.compressed} if cfg.get("compress_inputs") else {}
            if cfg.get("mxfp8_dense"):
                stats = model.mx_stats
                if stats.bad.item():
                    raise FloatingPointError("Non-finite MXFP8 operand, discarding this run")
                extra.update(mx_forward=stats.forward, mx_dx=stats.backward, mx_dw=stats.backward)
                extra.update(mx_shared=stats.shared)
                stats.forward = stats.backward = stats.shared = 0
            record(**extra, epoch=epoch, step=step, sample=indices if cfg.get("batch_size", 1) > 1 else indices[0], fused_total=stepper.fused_count,
                   direct_total=stepper.direct_count, vector_total=stepper.vector_count, hw=[v*8 for v in z.shape[-2:]],
                   loss=loss.item(), seconds=elapsed, master_bytes=sum(t.nbytes for t in stepper.master.values()), peak_mib=torch.cuda.max_memory_allocated() / 2**20)
            if args.audit_only and step >= args.steps:
                record(bf16_sha256=digest(export_state(model)), state_sha256=digest(stepper.tensors()))
                return
        if not args.audit_only:
            meta = {"epoch":str(epoch), "step":str(step)}
            path = args.output / f"moss-e{epoch:03}.safetensors"
            save_checked(path, dict(export_state(model)), meta)
            if args.save_state:
                state = dict(stepper.tensors())
                state["rng"] = torch.cuda.get_rng_state(dev)
                save_checked(path.with_suffix(".state.safetensors"), state, {**meta,"config":json.dumps(cfg)})
                del state
            record(saved=str(path), verified=True)
    if args.audit_only:
        record(bf16_sha256=digest(export_state(model)), state_sha256=digest(stepper.tensors()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sd-scripts", type=Path, default=SD)
    parser.add_argument("--dit", type=Path, required=True)
    parser.add_argument("--vae", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expect-gpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1, help="Independent images per update, grouped by latent resolution")
    parser.add_argument("--bucket-by-resolution", action="store_true", help="Use the same bucket order even at batch size one")
    parser.add_argument("--offload-inputs", action="store_true", help="Save main block checkpoint inputs in pinned RAM")
    parser.add_argument("--split-checkpoints", action="store_true", help="Checkpoint attention and FFN independently to lower backward peaks")
    parser.add_argument("--split-attention", action="store_true", help="Run each unpadded attention separately, retaining batched projections")
    parser.add_argument("--limit-mib", type=int,
                        help="Allocator cap in MiB (default 13312, auto uses free VRAM minus 1024 MiB)")
    parser.add_argument("--compress-inputs", action="store_true", help="Lossless BF16 checkpoint compression with raw fallback")
    parser.add_argument("--mxfp8-dense", action="store_true", help="Lossy SM120 projection GEMMs including dX and dW")
    parser.add_argument("--boost", action="store_true", help="Use sd-scripts SiTU and RoPE kernels after device preflight")
    parser.add_argument("--fused", action="store_true", help="Fuse matrix Adafactor and master writes (defaults to split)")
    parser.add_argument("--parallel", action="store_true", help="Use a second compute stream for fused matrix updates")
    parser.add_argument("--pipeline", action="store_true", help="Overlap gradient statistics and fuse split master reads into updates")
    parser.add_argument("--fused-vectors", action="store_true", help="Keep small-vector Adafactor RMS scalars on device (included in --pipeline with --parallel)")
    parser.add_argument("--depth", type=int, choices=range(1, 7), default=1, help="Number of offloaded masters to prefetch with --overlap")
    parser.add_argument("--overlap", action="store_true", help="Overlap offloaded transfers (defaults to split)")
    parser.add_argument("--master-route", choices=("auto", "resident", "raw", "split"),
                        help="Choose once after model load. auto probes raw vs split when FP32 cannot stay on GPU")
    parser.add_argument("--master-reserve-mib", type=int, default=3072,
                        help="VRAM kept for training beyond resident masters in auto mode")
    parser.add_argument("--host-reserve-mib", type=int, default=4096,
                        help="Host RAM kept beyond offloaded masters in auto mode")
    parser.add_argument("--split", action="store_true", help="Store low bits + rounding carry for large FP32 masters")
    parser.add_argument("--deferred", action="store_true", help="Control: retain all gradients on CPU until backward completes")
    parser.add_argument("--audit-only", action="store_true", help="Discard weights after hashing model and optimizer")
    parser.add_argument("--steps", type=int, help="Step cap for audit only (default 2)")
    parser.add_argument("--save-state", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    if not __debug__ or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("Use a single process with assertions enabled")
    if os.environ["CUBLAS_WORKSPACE_CONFIG"] not in (":4096:8", ":16:8"):
        parser.error("Use CUBLAS_WORKSPACE_CONFIG=:4096:8")
    if args.output.exists():
        parser.error("--output must be a new directory")
    for path in (args.dit, args.vae, args.resume):
        if path is not None and not path.is_file():
            parser.error(f"Missing input file: {path}")
    if args.fused_vectors and not args.parallel:
        parser.error("--fused-vectors requires --parallel")
    if args.pipeline and not (args.fused and args.overlap):
        parser.error("--pipeline requires --fused --overlap")
    if args.parallel and (args.deferred or not (args.fused and args.overlap)):
        parser.error("--parallel requires --fused --overlap without --deferred")
    if args.depth > 1 and not args.overlap:
        parser.error("--depth > 1 requires --overlap")
    if args.split and args.master_route not in (None, "split"):
        parser.error("--split conflicts with this --master-route")
    if min(args.master_reserve_mib, args.host_reserve_mib) < 0:
        parser.error("Memory reserves must be nonnegative")
    if args.master_route is None and (args.overlap or args.fused):
        args.split = True
    if args.steps is not None and not args.audit_only:
        parser.error("--steps requires --audit-only")
    if args.steps is None:
        args.steps = 2
    if not (0 < args.lr <= 1 and args.epochs > 0 and args.steps > 0 and (args.limit_mib is None or args.limit_mib > 0)):
        parser.error("Invalid lr, epochs, steps or memory limit")
    if args.audit_only and (args.save_state or args.resume):
        parser.error("Audit is a fresh run without checkpoints")
    os.umask(0o077)
    run(args)
