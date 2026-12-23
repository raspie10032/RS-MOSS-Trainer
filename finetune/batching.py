"""Resolution buckets for independent full-tuning examples."""
from collections import defaultdict
import random
from types import MethodType

import torch
from torch.nn.utils.rnn import pad_sequence


def epoch_batches(buckets, batch_size, seed):
    # Shuffle samples within each bucket and bucket order independently of batch
    # size. This keeps the per-image RNG draws paired across batch-size audits.
    rng = random.Random(seed)
    groups = list(buckets.values())
    rng.shuffle(groups)
    for group in groups:
        order = list(group)
        rng.shuffle(order)
        for start in range(0, len(order), batch_size):
            yield order[start:start + batch_size]


def make_buckets(data, load_example, max_tokens=None):
    buckets = defaultdict(list)
    for idx, pair in enumerate(data):
        z, ctx, _ = load_example(pair)
        hw = tuple(z.shape[-2:])
        buckets[hw].append(idx)
        if max_tokens is not None:
            # MOSS patchifies the latent grid by 2x2 before appending text.
            tokens = hw[0] * hw[1] // 4 + ctx.size(1)
            max_tokens[hw] = max(max_tokens.get(hw, 0), tokens)
    return buckets


def input_reserve_mib(buckets, max_tokens, batch, dim, count):
    """Upper bound per batch with 8 MiB slabs and power-of-two host rounding."""
    elements = max(min(len(ids), batch) * max_tokens[hw] * dim
                   for hw, ids in buckets.items())
    mib = 8 * ((elements + 2**22 - 1) // 2**22)
    return count * (1 << (mib - 1).bit_length())


def collate(samples):
    if len(samples) == 1:
        return samples[0]
    zs, ctxs, masks = zip(*samples)
    if len({z.shape for z in zs}) != 1:
        raise ValueError("Mixed resolutions within a batch")
    def pad(items):
        return pad_sequence([v.squeeze(0) for v in items], batch_first=True, padding_value=0)
    return torch.cat(zs), pad(ctxs), pad(masks)


def draw_inputs(x):
    # Keep the exact alternating noise / timestep draws of the single-image path.
    if len(x) == 1:
        return torch.randn_like(x), torch.randn((1,), device=x.device).sigmoid()
    pairs = [draw_inputs(v) for v in x.split(1)]
    return tuple(torch.cat(items) for items in zip(*pairs))


def split_checkpoints(model):
    """Replay attention and FFN separately, with the original MOSS arithmetic.

    Share a single unbind so that gradients of shared modulation are collected
    in exactly the same graph order as the original block.
    """
    from library.moss_image_models import moss_attention, situ_glu
    from torch.utils.checkpoint import checkpoint

    def attention(block, x, rope, params, shift, scale, gate):
        y = block.norm1(x) * (1 + scale[:, None]) + shift[:, None]
        y = y.to(block.norm1.weight.dtype)
        shape = (block.heads, -1)
        q = block.q_norm(block.proj.q(y).unflatten(-1, shape))
        k = block.k_norm(block.proj.k(y).unflatten(-1, shape))
        v = block.proj.v(y).unflatten(-1, shape)
        del y
        boost = block.moss_boost and block.training and torch.is_grad_enabled()
        out = moss_attention(q, k, v, rope, params, boost)
        return x + block.proj.o(out) * gate[:, None]

    def ffn(block, x, shift, scale, gate):
        y = block.norm2(x) * (1 + scale[:, None]) + shift[:, None]
        # Match MossBlock._forward's shared projection dtype for both halves.
        h, g = block.proj.ffn_up_gate(y.to(block.norm1.weight.dtype)).chunk(2, -1)
        del y
        boost = block.moss_boost and block.training and torch.is_grad_enabled()
        return x + block.proj.ffn_down(situ_glu(h, g, boost)) * gate[:, None]

    def forward(block, x, rope, modulation, attn_params):
        mod = modulation.unbind(1)
        x = checkpoint(attention, block, x, rope, attn_params, *mod[:3], use_reentrant=False)
        return checkpoint(ffn, block, x, *mod[3:], use_reentrant=False)

    for block in model.layers:
        block.forward = MethodType(forward, block)


class BlockInputs:
    """Offload only non-reentrant checkpoint inputs, never weights or K/V.

    One instance per step. Copies use the autograd stream in both directions.
    Allocate in 8 MiB increments to reuse pinned allocations across text lengths.
    """
    def __init__(self, shape, count, device, *, compress=False, offload=True):
        self.compress = compress
        self.offload = offload
        self.compressed = 0
        self.shape = shape
        self.count = count
        self.device = device
        self.stored = 0

    def pack(self, x):
        if (x.shape != self.shape or x.device != self.device or
                x.dtype != torch.bfloat16 or not x.is_contiguous()):
            return x.detach()
        if self.stored >= self.count:
            raise RuntimeError("Unexpected additional block input")
        unit = 4 * 1024 * 1024
        self.stored += 1
        encoded = False
        if self.compress and x.numel() <= 2**28 and x.numel() % 1024 == 0:
            import spill12
            payload = spill12.pack(x)
            if payload is not None:
                self.compressed += 1
                x = payload
                encoded = True
        if not self.offload:
            return (x.detach(), None, encoded)
        n = x.numel()
        buf = torch.empty(((n + unit - 1) // unit) * unit, dtype=x.dtype,
                          device="cpu", pin_memory=True)
        host = buf[:n].view(x.shape)
        host.copy_(x, non_blocking=True)
        return (host, torch.cuda.current_stream(self.device).record_event(), encoded)

    def unpack(self, saved):
        if isinstance(saved, torch.Tensor):
            return saved
        payload, ready, encoded = saved
        if ready is not None:
            torch.cuda.current_stream(self.device).wait_event(ready)
            payload = payload.to(self.device, non_blocking=True)
        if not encoded:
            return payload
        import spill12
        out = payload.new_empty(self.shape)
        spill12.restore(payload, out)
        return out

    def hooks(self):
        return torch.autograd.graph.saved_tensors_hooks(self.pack, self.unpack)
