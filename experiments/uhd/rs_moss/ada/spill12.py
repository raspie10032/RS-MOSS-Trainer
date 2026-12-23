"""Lossless dense BF16 transport. Encode two signs, mantissas and low
exponent nibbles in three bytes. Escape outliers with their index and
remaining exponent bits. On overflow send the original tensor instead.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _encode(X, P, E, COUNT, N, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + i).to(tl.int32) & 65535
    shifted = (x - (116 << 7)) & 32767
    tl.store(P + i, (x & 127) | ((x >> 8) & 128))
    lo, hi = tl.split(tl.reshape((shifted >> 7) & 15, (B // 2, 2)))
    tl.store(P + N + tl.program_id(0) * (B // 2) + tl.arange(0, B // 2), lo | (hi << 4))
    flag = (shifted >= 2048).to(tl.int32)
    count = tl.sum(flag, 0)
    if count > 0:
        start = tl.atomic_add(COUNT, count, sem='relaxed')
        j = start + tl.cumsum(flag, 0) - 1
        tl.store(E + j, (i << 4) | (shifted >> 11), (flag != 0) & (j < N // 64))


@triton.jit
def _decode(P, X, N, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    raw = tl.load(P + i).to(tl.int32)
    code = tl.load(P + N + i // 2).to(tl.int32)
    exp = ((code >> ((i & 1) * 4)) & 15) + 116
    tl.store(X + i, ((raw & 128) << 8) | (exp << 7) | (raw & 127))


@triton.jit
def _patch(E, X, M, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    e = tl.load(E + i, i < M, 0)
    addr = X + ((e >> 4) & 0xfffffff)
    x = tl.load(addr, i < M, 0).to(tl.int32)
    tl.store(addr, (x & 32768) | ((x + ((e & 15) << 11)) & 32767), i < M)


def pack(x):
    n = x.numel()
    if not (x.is_cuda and x.is_contiguous() and x.dtype == torch.bfloat16
            and 0 < n <= 2**28 and n % 1024 == 0):
        raise ValueError('expected dense BF16 activation')
    buf = x.new_empty(3*n//4 + n//32)
    count = torch.zeros((), device=x.device, dtype=torch.int32)
    _encode[(n//1024,)](x.view(torch.int16), buf.view(torch.uint8),
                        buf[3*n//4:].view(torch.int32), count, n, 1024)
    m = count.item()
    return buf[:3*n//4 + 2*m] if m <= n//64 else None


def restore(buf, out):
    n = out.numel()
    tail = buf.numel() - 3*n//4
    if not (out.is_cuda and buf.device == out.device and out.is_contiguous()
            and buf.is_contiguous() and buf.dtype == out.dtype == torch.bfloat16
            and 0 < n <= 2**28 and n % 1024 == 0 and 0 <= tail <= n//32 and tail % 2 == 0):
        raise ValueError('invalid BF16 transport buffer')
    _decode[(n//1024,)](buf.view(torch.uint8), out.view(torch.int16), n, 1024)
    if tail:
        _patch[(triton.cdiv(tail//2, 256),)](buf[3*n//4:].view(torch.int32),
                                             out.view(torch.int16), tail//2, 256)
