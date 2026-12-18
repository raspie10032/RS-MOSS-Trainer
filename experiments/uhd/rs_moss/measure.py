"""Opt-in, bounded audit of real optimizer updates in the same trainer."""

import os
import hashlib
import json
import pickle
import random
import time

import numpy as np
import torch


def digest(tensors):
    h = hashlib.sha256()
    count = 0
    for tensor in tensors:
        t = tensor.detach().cpu().contiguous()
        if not torch.isfinite(t).all():
            raise FloatingPointError("non-finite training tensor")
        h.update(f"{tuple(t.shape)} {t.dtype} ".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().data)
        count += 1
    if not count:
        raise RuntimeError("empty comparison")
    return {"n": count, "sha256": h.hexdigest()}


def host():
    return hashlib.sha256(pickle.dumps((random.getstate(), np.random.get_state()))).hexdigest()


class Finished(Exception):
    """Unwind the trainer before another epoch or a final checkpoint."""


def audit(trainer, args, config):
    rows = []
    total = config.audit
    warm = config.audit_warmup if config.audit_warmup is not None else min(2, total//3)
    if not 0 <= warm < total:
        raise ValueError("Warmup must leave at least one measured step")
    schedule = os.getenv("MOSS_AUDIT_REUSE")
    if schedule is not None and (len(schedule) != total or set(schedule) - {"0","1"}
                                 or config.mode != "boost" or os.getenv("MOSS_PROJ") != "both"):
        raise ValueError("MOSS_AUDIT_REUSE needs MOSS_PROJ=both and one 0 or 1 per boost update")
    args.save_every_n_epochs = None
    args.save_state = args.save_state_on_train_end = False
    report = dict(
        mode=config.mode,
        stock_stream=os.getenv("MOSS_STOCK_STREAM") == "1",
        norm_control=os.getenv("MOSS_NORM_CONTROL") == "1",
        inplace_control=os.getenv("MOSS_INPLACE_CONTROL") == "1",
        sliced_control=os.getenv("MOSS_SLICED_CONTROL") == "1",
        situ_mode=os.getenv("MOSS_SITU", "base"),
        reference_host=os.getenv('MOSS_HOST')=='1',
        dataset=config.dataset.stem,
        tile=os.getenv('MOSS_TILE'),
        overlap=os.getenv('MOSS_OVERLAP','192') if os.getenv('MOSS_TILE') else None,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        torch_cuda=torch.version.cuda,
        warmup=warm,
        steps=rows,
        rank=args.network_dim,
        alpha=args.network_alpha,
        optimizer=args.optimizer_type,
        swap=args.blocks_to_swap,
        deterministic=True,
        seed=config.seed,
        native_backward=config.native_backward,
    )

    # Serialize one immutable snapshot at a time. Propagate writer errors and
    # count drains at the measured boundaries, outside the state-hash work.
    pool = None
    pending = None
    if config.single_pass:
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="progress")
        report["async_progress"] = True
        report["blackwell" if config.blackwell else "ada_1k"] = True

    class Measure(trainer):
        def on_step_start(
            self, args, accelerator, network, text_encoders, unet, batch, weight_dtype, is_train=True
        ):
            super().on_step_start(
                args, accelerator, network, text_encoders, unet, batch, weight_dtype, is_train
            )
            if not is_train or not torch.are_deterministic_algorithms_enabled():
                raise RuntimeError("expected deterministic training")
            if schedule is not None:
                self.cycle.set_reuse(schedule[len(rows)] == "1")
            if not rows:
                report["first_batch_host"] = host()
                print("RNG before loop / first batch",report["host_initial"][:12],host()[:12],
                      random.getstate()[1][-1],np.random.get_state()[2],flush=True)
                if os.getenv("MOSS_AUDIT_RNG")=="1":
                    (config.output/"init.json").write_text(json.dumps(report))
                    raise Finished
                torch.cuda.reset_peak_memory_stats()
                old = accelerator.clip_grad_norm_

                def clip(*a, **kw):
                    n = old(*a, **kw)
                    self.norm = n.detach()
                    if len(rows) < warm or len(rows) + 1 == total:
                        self.grads = [p.grad.detach() for p in self.ps]
                    return n

                accelerator.clip_grad_norm_ = clip
            self.shape = list(batch["latents"].shape[-2:])
            self.norm = None
            torch.cuda.synchronize()
            if len(rows) == 1 and os.getenv("MOSS_AUDIT_ALLOC") == "1":
                self.alloc_start = torch.cuda.memory_allocated()
                torch.cuda.memory._record_memory_history(
                    enabled="all", context="alloc", stacks="python",
                    max_entries=150000, clear_history=True)
            if len(rows) == warm and pending is not None:
                pending.result()
            self.t0 = time.perf_counter()
            if len(rows) == warm:
                self.begin = self.t0

        def process_batch(self, *a, **kw):
            loss = super().process_batch(*a, **kw)
            self.loss = loss.detach()
            if not torch.isfinite(self.loss).item():
                raise FloatingPointError("non-finite loss")
            return loss

        def sample_images(self, accelerator, args, epoch, global_step, *a, **kw):
            nonlocal pending
            opt = accelerator._optimizers[0]
            if epoch == 0:
                self.ps = [p for g in opt.param_groups for p in g["params"] if p.requires_grad]
                report.update(
                    original=digest(self.ps),
                    rng_initial=digest([torch.get_rng_state(), torch.cuda.get_rng_state()]),
                    host_initial=host(),
                    py_initial_index=random.getstate()[1][-1],
                    np_initial_index=np.random.get_state()[2],
                )
                return
            if epoch is not None:
                return
            if accelerator.optimizer_step_was_skipped or self.norm is None:
                raise RuntimeError("missing optimizer step or gradient norm")
            torch.cuda.synchronize()
            end = time.perf_counter()
            if len(rows) == 1 and hasattr(self, "alloc_start"):
                from .alloc_peak import summarize
                try:
                    events = torch.cuda.memory._snapshot()["device_traces"][torch.cuda.current_device()]
                finally:
                    torch.cuda.memory._record_memory_history(enabled=None)
                result = summarize(self.alloc_start, events, torch.cuda.max_memory_allocated())
                (config.output / "peak.json").write_text(json.dumps(result, indent=2))
                report["traced_step"] = 2
            if self.cycle:
                self.cycle()
            step = accelerator._schedulers[0].scheduler.state_dict()["last_epoch"]
            row = dict(
                step=step,
                shape=self.shape,
                seconds=end - self.t0,
                output=digest([self.loss, self.norm]),
                lr=opt.param_groups[0]["lr"],
            )
            if len(rows) < warm or len(rows) + 1 == total:
                if len(opt.state) != len(self.ps) or not all(
                    s["step"].item() == step for s in opt.state.values()
                ):
                    raise RuntimeError("optimizer and scheduler disagree")
                row.update(
                    weights=digest(self.ps),
                    gradients=digest(self.grads),
                    adam=digest(
                        v
                        for p in self.ps
                        for k, v in sorted(opt.state[p].items())
                        if isinstance(v, torch.Tensor)
                    ),
                    rng=digest([torch.get_rng_state(), torch.cuda.get_rng_state()]),
                    host_rng=host(),
                )
                self.grads = None
            if self.cycle:
                row['transfer']=self.cycle.stats.copy()
            row['peak_MiB']=torch.cuda.max_memory_allocated()/2**20
            row['reserved_MiB']=torch.cuda.max_memory_reserved()/2**20
            rows.append(row)
            progress = config.output / "progress.json"
            if pool is None:
                progress.write_text(json.dumps(rows))
            else:
                final = len(rows) == total
                start_write = time.perf_counter()
                if pending is not None:
                    pending.result()
                pending = pool.submit(progress.write_text, json.dumps(rows))
                if final:
                    pending.result()
                    report["last_progress_seconds"] = time.perf_counter() - start_write
                    end += report["last_progress_seconds"]
            print("STEP", step, round(row["seconds"], 4), flush=True)
            if len(rows) == total:
                report.update(
                    loop_seconds=end - self.begin,
                    mean=(end - self.begin) / (total - warm),
                    peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
                )
                if self.cycle:
                    report["kernels"] = dict(self.cycle.counters)
                    if hasattr(self.cycle, "weight_cache"):
                        report["weight_cache"] = self.cycle.weight_cache
                path = config.output / "audit.json"
                with path.open("x") as f:
                    json.dump(report, f, indent=2, allow_nan=False)
                from safetensors.torch import save_file
                save_file({f"parameter_{k}":p.detach().cpu().contiguous() for k,p in enumerate(self.ps)},str(config.output/"verify.safetensors"))
                print("RESULT", path, report["mean"], report["peak_MiB"], flush=True)
                raise Finished

        def _save_model(self, *args, **kwargs):
            raise RuntimeError("Not enough updates for --audit. Increase --epochs.")

    try:
        if os.getenv("MOSS_AUDIT_RNG")=="1":
            from .trace_rng import trace
            with trace():
                Measure().train(args)
        else:
            Measure().train(args)
    except Finished:
        return
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
            if pending is not None:
                pending.result()
    raise RuntimeError("Not enough updates for --audit. Increase --epochs.")
