"""Opt-in pipeline for full MOSS tile128 projection packets, one stream per stage."""
import torch

from rs_packets.gemm import _encode_panel
from .qk_encode import Rotary, _encode


def ranges(m, rows):
    # A tiny final panel could select a different GEMM reduction algorithm.
    start = 0
    while start < m:
        end = start + rows
        if m - end < rows // 2:
            end = m
        yield start, end
        start = end


def prepare(store, y, weight, reference):
    """Check the actual frozen projection on first use of each GEMM shape."""
    if (not torch.are_deterministic_algorithms_enabled() or y.dtype != torch.bfloat16
            or not y.is_contiguous() or y.is_neg() or y.shape[-1] != 3072
            or y.device != weight.device or torch.cuda.current_stream(y.device) != store.main):
        store.row['row_rejected'] += 1
        return None
    x = y.view(-1,3072)
    base = torch.empty_like(x)
    rows = store.projection_rows
    key = (len(x), rows, x.data_ptr()%256, weight.data_ptr()%256, base.data_ptr()%256)
    if key not in store.row_tests:
        ref = reference(y).view_as(x)
        with torch.autocast('cuda', enabled=False):
            for a, b in ranges(len(x), rows):
                torch.mm(x[a:b], weight.t(), out=base[a:b])
        store.row_tests[key] = torch.equal(base.view(torch.int16), ref.view(torch.int16))
    if not store.row_tests[key]:
        store.row['row_rejected'] += 1
        return None
    return RowProducer(x, weight, base, rows, store.encode_stream)


class RowProducer:
    """Accept a private raw buffer via Encoder.start. Never retain a ring weight."""
    def __init__(self, x, weight, base, rows, stream):
        self.x, self.weight, self.base = x, weight, base
        self.rows, self.stream = rows, stream
        self.add = None

    def __call__(self, src, *args):
        base, side, add = self.base, self.stream, self.add
        if (base is None or src.data_ptr() != base.data_ptr() or src.nbytes != base.nbytes
                or side.device != base.device or add is None):
            raise ValueError('expected one complete fresh MOSS projection')
        self.base = None
        rotary = isinstance(add, Rotary)
        if rotary:
            x = torch.empty_like(base).view(1,-1,24,128)
            inv = base.new_empty(base.numel()//128, dtype=torch.float32)
            out = torch.empty_like(x)
            add.result = (x, inv, out)
        else:
            delta, out = add
            if not all(t.is_contiguous() and t.device == base.device and t.dtype == base.dtype
                       and not t.is_neg() and t.numel() == base.numel() for t in add):
                raise ValueError('invalid LoRA addition')
        main = torch.cuda.current_stream(base.device)
        try:
            with torch.autocast('cuda', enabled=False):
                for a, b in ranges(len(base), self.rows):
                    buf = base[a:b]
                    torch.mm(self.x[a:b], self.weight.t(), out=buf)
                    side.wait_stream(main)
                    heads = (b-a)*24
                    with torch.cuda.stream(side):
                        if rotary:
                            _encode[(heads,)](src,*args,*add.args,x,inv,out,a*24,
                                             num_warps=1,enable_fp_fusion=False)
                        else:
                            _encode_panel[(heads//8,)](buf,delta,out,*args,a*24,3072,3072,8,
                                                       num_warps=4,enable_fp_fusion=False)
        finally:
            main.wait_stream(side)
            self.x = self.weight = self.add = None
