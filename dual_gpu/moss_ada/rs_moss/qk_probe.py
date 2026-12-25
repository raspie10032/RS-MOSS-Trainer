"""Opt-in paired measurement on actual replay packets. Exclude this run from step timing."""
import torch
from .ops import fused_norm as norm
from .ops.qk_decode import decode_rotary
from .packets import restore


@torch.no_grad()
def probe(store, i, key, packet, layout, delta, weight, rope):
    def materialize():
        base = torch.empty_like(delta)
        restore(packet, layout, base)
        x = (base + delta).view(1,-1,24,128)
        inv = x.new_empty(x.numel()//128, dtype=torch.float32)
        y = norm._launch(x,weight,inv,None,1.e-6,r=rope)
        return x, inv, y

    def direct():
        return decode_rotary(packet,layout,delta,weight,rope)

    torch.cuda.synchronize()
    a = materialize()
    b = direct()
    for t,u in zip(a,b,strict=True):
        if not torch.equal(t.view(torch.uint8), u.view(torch.uint8)):
            raise AssertionError((i,key,'Q/K replay changed bits'))
    del a,b,t,u
    times = {'materialize':[], 'direct':[]}
    for j in range(12):
        for fn in ((materialize,direct) if j%2==0 else (direct,materialize)):
            start, end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            end.synchronize()
            if j>=2:
                times[fn.__name__].append(start.elapsed_time(end))
    store.row.setdefault('qk_probe',[]).append(dict(layer=i,key=key,packed=packet.numel(),
                                                   exact=True,ms=times))
