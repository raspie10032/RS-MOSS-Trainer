"""The residual is meaningful only with the corresponding live BF16 tensor."""
import torch


def packed_bytes(n):
    return 2 * n + (n + 7) // 8


def _kernels(bf):
    if bf.is_cuda and 0 < bf.numel() <= 2**31 - 1024:
        try:
            from . import _triton
        except ModuleNotFoundError as exc:
            if exc.name != "triton":
                raise
        else:
            return _triton
    return None


def pack(master, bf):
    """Checked public entry point. Reject NaNs, overflow and mismatched anchors."""
    if (master.shape != bf.shape or master.dtype != torch.float32 or bf.dtype != torch.bfloat16
            or not master.is_contiguous() or not bf.is_contiguous() or master.device != bf.device):
        raise ValueError("Expected matching contiguous FP32/BF16 tensors")
    if not torch.isfinite(bf).all() or not torch.equal(master.bfloat16().view(torch.int16), bf.view(torch.int16)):
        raise ValueError("Expected finite BF16 cast of the same FP32 values")
    return _encode(master, bf)


def _encode(master, bf):
    # Internal callers produce the cast themselves and check finiteness at the step boundary.
    n = bf.numel()
    buf = torch.empty(packed_bytes(n), device=bf.device, dtype=torch.uint8)
    low, carry = buf[:2*n].view(torch.int16), buf[2*n:]
    kernels = _kernels(bf)
    if kernels:
        kernels._pack[((n+1023)//1024,)](master, bf, low, carry, n, 1024)
    elif n:
        raw = master.view(torch.int32).reshape(-1)
        low.copy_(raw)
        up = (bf.view(torch.int16).reshape(-1) != (raw >> 16)).byte()
        shifts = torch.arange(8, device=bf.device, dtype=torch.uint8)
        groups = torch.nn.functional.pad(up, (0, (-n) % 8)).view(-1, 8)
        carry.copy_((groups << shifts).sum(1, dtype=torch.int32))
    return buf


def unpack(buf, bf):
    n = bf.numel()
    if (buf.shape != (packed_bytes(n),) or buf.dtype != torch.uint8 or bf.dtype != torch.bfloat16
            or not buf.is_contiguous() or not bf.is_contiguous() or buf.device != bf.device):
        raise ValueError("Malformed master buffer")
    if buf.storage_offset() % 2:
        buf = buf.clone()
    low, carry = buf[:2*n].view(torch.int16), buf[2*n:]
    kernels = _kernels(bf)
    out = torch.empty_like(bf, dtype=torch.float32)
    if kernels:
        kernels._unpack[((n+1023)//1024,)](bf, low, carry, out, n, 1024)
    elif n:
        shifts = torch.arange(8, device=bf.device, dtype=torch.uint8)
        up = (carry[:, None] >> shifts).flatten()[:n] & 1
        high = bf.view(torch.int16).reshape(-1).int() - up
        out.view(torch.int32).reshape(-1).copy_((high << 16) | (low.int() & 65535))
    return out
