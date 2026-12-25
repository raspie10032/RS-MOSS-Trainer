"""Device-local MOSS dKV (one PTX image) and dQ (Triton specialization)."""
import ctypes as ct
import math
from pathlib import Path
import torch
from .policy import partitions, Unsupported, SHARED

here = Path(__file__).resolve().parent
scale = 1 / math.sqrt(128)
def check(rc):
    if rc != 0:
        raise RuntimeError(f'rs-fabwd CUDA error {rc}')

class Waves:
    config=None
    inline=True
    stripe=0
    dq_heads=24
    def __init__(self, device=None):
        import triton
        index = torch.cuda.current_device() if device is None else torch.cuda._utils._get_device_index(device)
        self.device = torch.device("cuda",index)
        dev = torch.cuda.get_device_properties(self.device)
        if not torch.version.cuda or torch.version.hip:
            raise Unsupported("requires NVIDIA CUDA")
        with torch.cuda.device(self.device):
            props = triton.runtime.driver.active.utils.get_device_properties(index)
            self.shared = props["max_shared_mem"]
            self.splits = partitions(dev.major,dev.multi_processor_count,self.shared)
            self.config = None  # bounded linear scratch for arbitrary lengths
            self.mod=ct.CDLL(str(here/'build'/'kv.so'))
            info = (ct.c_int*4)()
            self.mod.setup.argtypes=[ct.POINTER(ct.c_int)]
            self.mod.setup.restype=ct.c_int
            rc=self.mod.setup(info)
            if rc:
                raise Unsupported(f"PTX initialization rejected by driver ({rc})")
            self.info=list(info)
            if tuple(info[:2]) != (81920,256) or info[2] < 1:
                raise Unsupported("incompatible dKV resource requirements")
        self.mod.bwd.argtypes=[ct.POINTER(ct.c_void_p),ct.POINTER(ct.c_longlong),
                               ct.c_int,ct.c_float,ct.c_int,ct.c_void_p]
        self.mod.bwd.restype=ct.c_int

    @staticmethod
    def valid_operand(t, n, device):
        # Triton computes head and row offsets using signed 32-bit indices.
        # numel alone does not bound those offsets for a strided input.
        if (t.layout != torch.strided or t.shape != (1,24,n,128)
                or t.dtype != torch.bfloat16 or t.device != device
                or t.is_neg() or t.is_conj() or t.data_ptr()%16 or t.stride(-1)!=1):
            return False
        h, r = t.stride()[1:3]
        # The address calculation includes masked lanes in the tail tile.
        last = (n + 127) // 128 * 128 - 1
        return (h>0 and r>0 and h%8==0 and r%8==0 and 23*h+last*r+127 < 2**31
                and (h>=128 and r>=24*h or r>=128 and h>=n*r))

    def compatible(self,q,k,v,dy,o,lse):
        if q.ndim!=4:
            return False
        n=q.shape[2]
        return (torch.are_deterministic_algorithms_enabled() and n>0 and ((n+127)//128*128*24*128*self.splits < 2**31)
            and lse.shape==(1,24,n) and lse.is_contiguous() and lse.dtype==torch.float32
            and lse.device==q.device and q.is_cuda and q.device==self.device and torch.cuda.current_device()==q.device.index
            and lse.data_ptr()%16==0 and not lse.is_neg() and not lse.is_conj()
            and all(Waves.valid_operand(t,n,q.device) for t in (q,k,v,dy,o)))

    def __call__(self,q,k,v,dy,o,lse,mode=3):
        if mode!=3 or not self.compatible(q,k,v,dy,o,lse):
            raise ValueError([(t.shape,t.stride(),t.dtype) for t in (q,k,v,dy,o,lse)])
        n=q.shape[2]
        nr=(n+127)//128*128
        out=tuple(torch.empty((1,n,24,128),device=q.device,dtype=q.dtype).transpose(1,2) for _ in range(3))
        cfg=self.config
        shared=bool(cfg and len(cfg)==9)
        inline=self.inline and shared
        # dKV never touches acc in mode 3. Shared dS has a separate layout.
        heads = 24 if shared else self.dq_heads
        if heads < 1 or 24 % heads:
            raise ValueError("dQ head group must divide 24")
        acc=torch.empty((0,) if inline else (self.splits,heads,nr,128),device=q.device,dtype=torch.float32)
        dot=torch.empty((24,nr),device=q.device,dtype=torch.float32)
        values=(q,k,v,dy,o,lse,*out,acc,dot)
        ptrs=(ct.c_void_p*len(values))(*(t.data_ptr() for t in values))
        strides=(ct.c_longlong*18)(*(s for t in values[:9] for s in t.stride()[1:3]))
        check(self.mod.bwd(ptrs,strides,n,scale,4 if cfg and len(cfg)==9 else mode,torch.cuda.current_stream().cuda_stream))
        from .query import dq
        if cfg and len(cfg)==9:
            from .shared import both
            both(q,k,v,dy,lse,dot,acc,out,n,nr,cfg,self.splits if inline else 0,self.stripe)
        else:
            dq(q,k,v,dy,lse,dot,acc,out[0],n,nr,*(cfg or ()))
        return out
