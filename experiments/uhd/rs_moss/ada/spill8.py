"""Opt-in INT8 transport for saved BF16 activations. Preserve storage order."""
import torch
import triton
import triton.language as tl


@triton.jit
def _pack(X, Q, P, BAD, GROUP: tl.constexpr):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    x = tl.load(X + i).to(tl.float32)
    if tl.max((tl.abs(x).to(tl.int32, bitcast=True) >= 0x7f800000).to(tl.int32), 0):
        tl.atomic_or(BAD, 1)
    v = tl.reshape(x, (1024 // GROUP, GROUP))
    peak = tl.max(tl.abs(v), 1)
    tl.store(P + tl.program_id(0) * (1024 // GROUP) + tl.arange(0, 1024 // GROUP), peak)
    r = v / tl.maximum(peak[:, None], 1.17549435e-38)
    q = r * 127. + tl.where(v < 0., -0.5, 0.5)
    tl.store(Q + i, tl.reshape(q, (1024,)).to(tl.int8))


@triton.jit
def _unpack(Q, P, X, GROUP: tl.constexpr):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    q = tl.load(Q + i).to(tl.float32)
    p = tl.load(P + tl.program_id(0) * (1024 // GROUP) + tl.arange(0, 1024 // GROUP))
    y = tl.reshape(q, (1024 // GROUP, GROUP)) * (1. / 127.) * p[:, None].to(tl.float32)
    tl.store(X + i, tl.reshape(y, (1024,)))


GROUP = 64


def pack(x, bad):
    n = x.numel()
    if (not x.is_cuda or x.dtype != torch.bfloat16 or not n or n % 1024 or n >= 2**31
            or not (x.is_contiguous() or x.ndim == 4 and x.transpose(1, 2).is_contiguous())
            or bad.device != x.device or bad.numel() != 1 or bad.dtype != torch.int32):
        raise ValueError('invalid spill8 source or flag')
    buf = x.new_empty(n // 2 + n // GROUP)
    _pack[(n // 1024,)](x, buf.view(torch.int8), buf[n//2:], bad, GROUP)
    return buf


def unpack(buf, shape, stride, *, out=None):
    x = out if out is not None else torch.empty_strided(shape, stride, device=buf.device, dtype=torch.bfloat16)
    n = x.numel()
    if (x.shape != shape or x.stride() != stride or x.device != buf.device or x.dtype != torch.bfloat16
            or not buf.is_cuda or not buf.is_contiguous() or buf.dtype != x.dtype or not n
            or not (x.is_contiguous() or x.ndim == 4 and x.transpose(1, 2).is_contiguous())
            or n % 1024 or n >= 2**31 or buf.numel() != n // 2 + n // GROUP):
        raise ValueError('invalid spill8 packet')
    _unpack[(n // 1024,)](buf.view(torch.int8), buf[n//2:], x, GROUP)
    return x
