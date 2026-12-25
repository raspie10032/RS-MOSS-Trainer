"""Scope acceleration to the DiT training forward, never sampling or validation."""

from collections import Counter
from contextlib import ExitStack, contextmanager
import sys
import random
import numpy as np
import torch
from .training import install_attention, make_sdpa
from .policy import Unsupported
from .routing import budget_bytes, plan


def status(message):
    # Upstream uses Rich. Its style/link IDs draw from random, which can
    # change caption dropout and future shuffles if logged mid-training.
    print("RS Anima", message, file=sys.stderr, flush=True)


FLAGS = ("lora", "norm", "frozen", "lean", "remat")


def budget_mib():
    free, total = torch.cuda.mem_get_info()
    limit = int(total * torch.cuda.get_per_process_memory_fraction())
    stats = torch.cuda.memory_stats()
    return (
        budget_bytes(
            free,
            limit,
            stats["reserved_bytes.all.current"],
            stats["allocated_bytes.all.current"],
            stats.get("inactive_split_bytes.all.current", 0),
        )
        >> 20
    )


def dimensions(latents, text):
    if (
        not isinstance(text, (list, tuple))
        or len(text) < 4
        or not all(isinstance(t, torch.Tensor) for t in text[:4])
    ):
        raise Unsupported("missing cached text tensors")
    if any(t.requires_grad or not t.is_leaf or t.grad_fn is not None for t in text[:4]):
        raise Unsupported("text encoder graph")
    if latents.ndim not in (4, 5) or latents.shape[:-2] not in ((1, 16), (1, 16, 1)):
        raise Unsupported("expected one Anima image")
    h, w = latents.shape[-2:]
    n = h * w // 4
    ids = text[2]
    if h % 2 or w % 2 or n <= 0 or ids.ndim != 2 or ids.shape[0] != 1 or ids.size(1) < 1:
        raise Unsupported("invalid image or text shape")
    return n, ids.size(1)


def validate(args, acc, model, net):
    from library import anima_models as am
    from networks.lora_anima import LoRAModule, LoRANetwork

    if torch.__version__ != "2.14.0+cu130":
        raise Unsupported("untested PyTorch build")
    if (
        acc.num_processes != 1
        or acc.device.type != "cuda"
        or not torch.are_deterministic_algorithms_enabled()
        or not args.network_train_unet_only
        or not args.cache_text_encoder_outputs
        or not args.gradient_checkpointing
        or args.mixed_precision != "bf16"
        or args.network_module != "networks.lora_anima"
        or args.network_dim is None
        or args.network_dim < 1
        or any(
            getattr(args, k, False)
            for k in (
                "fp8_scaled",
                "full_bf16",
                "full_fp16",
                "compile",
                "blocks_to_swap",
                "unsloth_offload_checkpointing",
                "cpu_offload_checkpointing",
                "network_dropout",
                "network_args",
                "split_attn",
                "xformers",
                "train_llm_adapter",
            )
        )
    ):
        raise Unsupported(
            "requires single-device deterministic BF16 DiT-only cached LoRA, positive rank, no swaps/offload/dropout"
        )
    if (
        type(model) is not am.Anima
        or type(net) is not LoRANetwork
        or model.attn_mode != "torch"
        or model.split_attn
        or len(model.blocks) != 28
        or model.model_channels != 2048
        or model.patch_spatial != 2
        or type(model.pos_embedder) is not am.VideoRopePosition3DEmb
        or not model.use_llm_adapter
        or not model.training
        or any(name in vars(model.pos_embedder) for name in ("forward", "generate_embeddings"))
        or model.pos_embedder._forward_hooks
        or model.pos_embedder._forward_pre_hooks
    ):
        raise Unsupported("unknown DiT layout or attention mode")
    if (
        any(p.requires_grad for p in model.llm_adapter.parameters())
        or any(
            "forward" in vars(m) or m._forward_hooks or m._forward_pre_hooks
            for m in model.llm_adapter.modules()
        )
        or net.text_encoder_loras
    ):
        raise Unsupported("adapter or encoder is trainable or patched")
    found = set()
    for b in model.blocks:
        if (
            type(b) is not am.Block
            or not b.gradient_checkpointing
            or type(b.mlp) is not am.GPT2FeedForward
            or type(b.mlp.activation) is not torch.nn.GELU
            or b.mlp.activation.approximate != "none"
            or b.mlp.layer1.out_features > 8192
        ):
            raise Unsupported("unrecognized checkpoint or feed-forward block")
        layers = [b.mlp.layer1, b.mlp.layer2]
        for a in (b.self_attn, b.cross_attn):
            if (
                type(a) is not am.Attention
                or (a.n_heads, a.head_dim, a.qkv_format) != (16, 128, "bshd")
                or any(
                    type(r) is not am.RMSNorm
                    or r.eps != 1e-6
                    or r.weight.requires_grad
                    or r.weight.dtype != torch.bfloat16
                    for r in (a.q_norm, a.k_norm)
                )
            ):
                raise Unsupported("unrecognized Q/K normalization")
            layers.extend((a.q_proj, a.k_proj, a.v_proj, a.output_proj))
        for proj in layers:
            l = getattr(proj.forward, "__self__", None)
            if (
                type(proj) is not torch.nn.Linear
                or proj.weight.requires_grad
                or proj.weight.dtype != torch.bfloat16
                or type(l) is not LoRAModule
                or l.lora_dim != args.network_dim
                or not 0 < l.scale < float("inf") or l.multiplier != 1
                or any(v is not None for v in (l.module_dropout, l.rank_dropout, l.dropout))
            ):
                raise Unsupported("unsupported projection or LoRA")
            found.add(l)
    if found != set(net.unet_loras):
        raise Unsupported("additional LoRA targets")


def probe_norm(model):
    """Test both paths, under BF16 autocast, with a private RNG."""
    from library.anima_models import apply_rotary_pos_emb
    from .norm import Fused

    rng = torch.Generator(device="cuda").manual_seed(8952)
    from . import modulation

    modulation.probe(rng)
    lora = model.blocks[0].self_attn.q_proj.forward.__self__
    from . import qkv

    # A different cuBLAS reduction order should affect only the LoRA
    # projection. Keep the independently qualified attention / norm paths.
    from triton.errors import TritonError
    projections = True
    try:
        qkv.probe(rng, float(lora.scale), lora.lora_dim)
    except (Unsupported, TritonError) as exc:
        projections = False
        status(f"using native LoRA projections: {exc}")
    layer = model.blocks[0].self_attn.q_norm
    x = torch.randn(
        (1, 257, 16, 128), device="cuda", dtype=torch.bfloat16, generator=rng, requires_grad=True
    )
    g = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=rng)
    f = torch.randn((257, 1, 1, 64), device=x.device, generator=rng)
    for rotate in (False, True):
        with torch.enable_grad(), torch.autocast("cuda", dtype=x.dtype):
            y = layer(x)
            r = None
            if rotate:
                y = apply_rotary_pos_emb(y, torch.cat((f, f), -1), tensor_format="bshd")
                r = torch.cat((f.sin(), f.cos()), dim=-1).to(x.dtype)
            z = Fused.apply(x, layer.weight, None, None, r)
        for a, b in ((y, z), (torch.autograd.grad(y, x, g)[0], torch.autograd.grad(z, x, g)[0])):
            if not torch.equal(a.view(torch.int16), b.view(torch.int16)):
                raise Unsupported("RMSNorm/RoPE preflight mismatch")
    return projections


@contextmanager
def preserve_rng():
    """Do not let imports, JIT compilation or qualification perturb data sampling."""
    host = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            yield
    finally:
        random.setstate(host[0])
        np.random.set_state(host[1])


class Session:
    def __init__(self):
        self.hits = Counter()
        self.sdpa = None
        self.model = None
        self.disabled = None
        self.qualified = {}
        self.original_fill = None
        self.flags = FLAGS
        self.ada = False
        self.host_adam = False
        self.keep_qk = False
        self.lossy = False
        self.bank = None
        self.ada_plans = {}
        self.tables = None

    def ready(self, args, acc, model, net, latents, text):
        if self.disabled is not None:
            raise Unsupported(self.disabled)
        if self.model is not model or not model.training:
            validate(args, acc, model, net)
        n, nk = dimensions(latents, text)
        if not torch.are_deterministic_algorithms_enabled() or not torch.is_grad_enabled():
            raise Unsupported("expected deterministic training with gradients")
        if self.model is not model or (n, nk) not in self.qualified:
            with preserve_rng():
                self.qualify(model, n, nk)
        if self.lossy and self.bank is None:
            from .packed import Bank
            self.bank = Bank(model, self.hits)
        self_split, cross_split = self.qualified[n, nk]
        # Budget the extra adapter moments, gradients and narrow BF16
        # activations beyond the original rank-32 calibration.
        extra = max(0, args.network_dim - 32) * len(model.blocks)
        # CPU AdamW keeps both moments on the host. The flat gradient and
        # snapshot buffers are already counted by budget_bytes as live storage.
        # Keep a BF16 cast allowance for the additional adapter weights.
        has_snapshot = self.lossy and self.host_adam and all(
            (snap := getattr(p, "_rs_bf16", None)) is not None and snap[0] == p._version
            for p in net.parameters() if p.requires_grad)
        param_bytes = 0 if has_snapshot else (2 if self.host_adam else 14)
        reserve = extra * (53248 * param_bytes + (8 * n + 2 * nk) * 2)
        budget = budget_mib() - ((reserve + 2**20 - 1) >> 20)
        self.keep_qk = self.host_adam and plan(
            budget, n, nk, len(model.blocks), self_split=False, cross_split=False,
            splits=self.hits["splits"]).direct == len(model.blocks)
        if self.lossy and not self.keep_qk and {"norm", "remat"}.issubset(self.flags):
            self_split = cross_split = True
        return plan(
            budget,
            n,
            nk,
            len(model.blocks),
            self_split=self_split,
            cross_split=cross_split,
            splits=self.hits["splits"],
        )

    def qualify(self, model, n, nk):
        if self.model is not model:
            self.qualified.clear()
            self.ada_plans.clear()
            self.tables = None
            try:
                if self.lossy:
                    from .training import lossy_flash
                    self.sdpa = lossy_flash
                    self.hits["splits"] = 1
                else:
                    self.sdpa = make_sdpa(self.hits, 16, require_kernel=True)
                from triton.errors import TritonError

                try:
                    fast = probe_norm(model)
                    self.flags = FLAGS if fast else tuple(k for k in FLAGS if k != "lora")
                except TritonError as e:
                    raise Unsupported(f"kernel preflight failed: {e}") from e
            except torch.cuda.OutOfMemoryError as e:
                raise Unsupported("not enough memory for the block preflight") from e
            except (ImportError, Unsupported) as e:
                self.disabled = str(e)
                raise Unsupported(self.disabled) from e
            self.model = model
        # Each attention can independently use native SDPA without dropping
        # the faster path for other operations.
        try:
            self.qualified[n, nk] = self.sdpa.qualify(n, n), self.sdpa.qualify(n, nk)
        except torch.cuda.OutOfMemoryError as e:
            # Only preflight has run, no training state has been updated.
            # Retry qualification on the next visit instead of blacklisting the bucket.
            raise Unsupported("not enough memory for the attention preflight") from e

    def ada_plan(self, model, n):
        if n not in self.ada_plans:
            from triton.errors import TritonError

            device = model.blocks[0].mlp.layer1.weight.device
            lora = getattr(model.blocks[0].mlp.layer1.forward, "__self__", None)
            scale = getattr(lora, "scale", None)
            rank = getattr(lora, "lora_dim", 0)
            self.ada_plans[n] = None
            if (
                not 0 < n <= (2**31 // 8192) - 128
                or torch.cuda.get_device_capability(device) not in ((8, 9), (12, 0))
                or not rank or rank < 1 or (n + 128) * rank >= 2**31
                or scale is None or not 0 < scale < float("inf")
            ):
                status("Ada MLP unavailable for this configuration, keeping exact")
                return None
            scale = float(scale)
            try:
                with preserve_rng(), torch.no_grad(), torch.autocast("cuda", enabled=False):
                    from .ada import tables, probe

                    if self.tables is None:
                        self.tables = tables(device)
                    reduce = probe(n, device, scale, *self.tables, rank=rank)
                self.ada_plans[n] = (n, rank, scale, *self.tables, reduce)
                status(f"Ada MLP verified for {n} tokens, fused down gradient={reduce}")
            except (Unsupported, ImportError, TritonError, torch.cuda.OutOfMemoryError) as exc:
                status(f"Ada MLP skipped for {n} tokens, keeping exact: {exc}")
        return self.ada_plans[n]

    @contextmanager
    def forward(self, args, acc, model, net, latents, text):
        try:
            route = self.ready(args, acc, model, net, latents, text)
        except Unsupported as e:
            if self.lossy:
                raise
            key = "stock: " + str(e)
            if not self.hits[key]:
                status(key)
            self.hits[key] += 1
            route = None
        # Leave the exception handler first. A failed preflight can keep GPU
        # tensors alive through the exception's traceback until that point.
        # Leave deterministic allocation diagnostics alone when using the stock path.
        # Trainer.train restores the caller's setting even when backward fails.
        if self.original_fill is not None:
            torch.utils.deterministic.fill_uninitialized_memory = (
                self.original_fill if route is None else False
            )
        if route is None:
            yield text
            return
        from . import ops, stages, replay

        if not self.hits["accelerated"]:
            status("enabled for all 28 blocks")
        self.hits["accelerated"] += 1
        ada_plan = None
        if self.ada and "lora" in self.flags:
            ada_plan = self.ada_plan(model, dimensions(latents, text)[0])
        with ExitStack() as stack:
            install_attention(stack, model, self.hits, self.sdpa)
            ops.install(stack, model, self.hits, self.flags)
            flags = tuple(f for f in self.flags if f != "remat") if self.keep_qk else self.flags
            stages.install(stack, model, self.hits, route.direct, flags, ada_plan)
            if route.cached or route.replay:
                replay.install(stack, model, self.hits, self.sdpa, self.flags, route, ada_plan)
            tag = f"compact={route.direct} self_cache={route.cached} checkpoint={route.replay}"
            if not self.hits[tag]:
                status(tag)
            self.hits[tag] += 1
            # Cast the frozen cache before upstream sets requires_grad for
            # checkpointing. The cast otherwise looks like an encoder graph.
            cached = list(text)
            cached[0] = text[0].detach().to(device=acc.device, dtype=torch.bfloat16)
            yield cached
