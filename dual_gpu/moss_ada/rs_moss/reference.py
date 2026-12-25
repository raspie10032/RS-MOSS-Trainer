"""Keep stock checkpointing/math, move only block inputs to host RAM for the UHD reference."""
from contextlib import contextmanager, ExitStack
import torch
from .staging import available

@contextmanager
def host_inputs(model):
    with ExitStack() as stack:
        for idx,b in enumerate(model.layers):
            def forward(x,*args, original=b.forward, idx=idx, **kwargs):
                pointer=x.data_ptr()
                def save(t):
                    if t.data_ptr()!=pointer:
                        return t.detach()
                    if available() < (7<<30)+t.nbytes:
                        raise MemoryError("Insufficient host headroom for reference")
                    if idx == 0 and not getattr(model,"_host_debug",False):
                        print("INPUT",t.shape,t.dtype,flush=True)
                        model._host_debug=True
                    return (t.device, t.detach().cpu())
                def load(t):
                    if isinstance(t,tuple):
                        return t[1].to(t[0])
                    return t
                with torch.autograd.graph.saved_tensors_hooks(save,load):
                    return original(x,*args,**kwargs)
            stack.callback(delattr,b,"forward")
            b.forward=forward
        print("REFERENCE host-only block inputs",flush=True)
        yield
