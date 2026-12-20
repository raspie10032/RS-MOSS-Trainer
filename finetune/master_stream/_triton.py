"""Exact FP32 master storage using the live BF16 parameter as side information."""
import torch
import triton
import triton.language as tl


@triton.jit
def _pack(F, B, LOW, CARRY, N, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    u = tl.load(F+i, i<N, other=0).to(tl.uint32, bitcast=True)
    b = tl.load(B+i, i<N, other=0).to(tl.uint16, bitcast=True).to(tl.uint32)
    # Compare actual BF16 bits instead of inferring ties from the low word.
    up = (b != (u >> 16)).to(tl.int32)
    tl.store(LOW+i, (u & 65535).to(tl.int16), i<N)
    flags = tl.sum(tl.reshape(up << (i % 8), (TILE//8, 8)), axis=1)
    j = tl.program_id(0) * (TILE//8) + tl.arange(0, TILE//8)
    tl.store(CARRY+j, flags.to(tl.uint8), j*8 < N)


@triton.jit
def _decode(B, LOW, CARRY, i, N):
    b = tl.load(B+i, i<N, other=0).to(tl.uint16, bitcast=True).to(tl.uint32)
    lo = tl.load(LOW+i, i<N, other=0).to(tl.uint16).to(tl.uint32)
    flags = tl.load(CARRY+i//8, i<N, other=0).to(tl.uint32)
    up = (flags >> (i % 8)) & 1
    raw = ((b - up) << 16) | lo
    return raw.to(tl.float32, bitcast=True)


@triton.jit
def _unpack(B, LOW, CARRY, F, N, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    tl.store(F+i, _decode(B, LOW, CARRY, i, N), i<N)
