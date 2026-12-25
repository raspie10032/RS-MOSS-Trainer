"""GPU encoder for the existing planes-flat BF16 stream, with a hard raw-size cap."""
import torch
import triton
import triton.language as tl

from . import codec, decode
FMT = 'planes-flat'


@triton.jit
def _encode(src, counts, prefixes, planes, sf, G: tl.constexpr):
    # 256 consecutive words per v1 group, eight masks of 32 bits per plane.
    group = tl.program_id(0) * G + tl.arange(0, G)
    pos = group[:, None] * 256 + tl.arange(0, 256)[None, :]
    w = tl.load(src + pos).to(tl.int32) & 65535
    exp = (w >> 7) & 255
    # Any 7-wide window is reversible. Prefer the top 7 for dense projections.
    base = tl.maximum(tl.max(exp, 1) - 6, 0)
    code = tl.where(exp < base[:, None], 7, exp - base[:, None])
    tl.store(sf + pos, (w & 127) | ((w >> 8) & 128))
    escape = tl.reshape((code == 7).to(tl.int32), (G, 8, 32))
    count = tl.sum(escape, 2)
    tl.store(counts + 1 + group, tl.sum(count, 1))
    part = tl.arange(0, 8)
    prefix = tl.cumsum(count, 1) - count
    chunk = group[:, None] * 8 + part[None, :]
    tl.store(prefixes + chunk, tl.where(part[None, :] == 0, base[:, None], prefix))
    lanes = tl.arange(0, 32)
    c = tl.reshape(code, (G, 8, 32))
    for k in tl.static_range(3):
        bits = (((c >> k) & 1).to(tl.uint32) << lanes[None, None, :])
        tl.store(planes + chunk * 3 + k, tl.sum(bits, 2, dtype=tl.uint32))


@triton.jit
def _scatter(src, offsets, prefixes, escapes, cap, G: tl.constexpr):
    group = tl.program_id(0) * G + tl.arange(0, G)
    pos = group[:, None] * 256 + tl.arange(0, 256)[None, :]
    base = tl.load(prefixes + group * 8).to(tl.int32)
    exp = (tl.load(src + pos).to(tl.int32) >> 7) & 255
    exc = exp < base[:, None]
    start = tl.load(offsets + group)
    ix = start[:, None] + tl.cumsum(exc.to(tl.int32), 1) - 1
    tl.store(escapes + ix, exp, exc & (ix < cap))


def raw(t):
    if not t.is_contiguous() or not t.is_cuda or t.dtype not in (torch.bfloat16, torch.uint8):
        raise ValueError('contiguous BF16 or raw CUDA bytes required')
    return t.detach().view(torch.uint8).view(-1)


class Encoder:
    """One stream owns the buffers. Keep the source until the length is known."""
    def __init__(self, limit, device):
        self.data = torch.empty(limit, device=device, dtype=torch.uint8)
        self.count = torch.empty(limit // 512 + 1, device=device, dtype=torch.int32)
        self.prefix = torch.empty_like(self.count)
        self.length = torch.empty(1, dtype=torch.int32, pin_memory=True)

    def start(self, x):
        raw_x = raw(x)
        if (raw_x.numel() > self.data.numel() or raw_x.device != self.data.device
                or not 0 < raw_x.numel() < 2**31 or raw_x.numel() % 2048 or raw_x.data_ptr() % 2):
            raise ValueError('need whole groups of 1024 BF16 words within scratch capacity')
        n = raw_x.numel() // 2
        g = n // 256
        layout = codec._layout(FMT, n, 1)
        off, pre, plane, sf, tail = (self.data[a:b] for a, b, _ in layout)
        esc = self.data[layout[4][0]:2*n]
        words = raw_x.view(torch.int16)
        self.count[:1].zero_()
        # Ensure the format's one-byte empty escape stream is initialized.
        tail.zero_()
        _encode[(g//4,)](words, self.count, pre, plane.view(torch.int32), sf, 4)
        torch.cumsum(self.count[:g+1], 0, dtype=torch.int32, out=self.prefix[:g+1])
        offsets = off.view(torch.int32)
        offsets.copy_(self.prefix[:g])
        _scatter[(g//4,)](words, offsets, pre, esc, esc.numel(), 4)
        self.length.copy_(self.prefix[g:g+1], non_blocking=True)
        return torch.cuda.current_stream(x.device).record_event()

    def finish(self, x, ready):
        ready.synchronize()
        count = self.length.item()
        n = x.nbytes // 2
        layout = codec._layout(FMT, n, max(count, 1))
        size = layout[-1][1]
        if size >= x.nbytes:
            return raw(x), None
        return self.data[:size], layout


def restore(packet, layout, dst):
    target = raw(dst)
    if layout is None:
        if packet.numel() != target.numel():
            raise ValueError('bad raw packet size')
        target.copy_(packet)
    else:
        decode.decode_cuda(FMT, packet, layout, target.numel() // 2, target)
        # A custom kernel writing a ring slot must mark its views dirty.
        torch.autograd.graph.increment_version(target)
