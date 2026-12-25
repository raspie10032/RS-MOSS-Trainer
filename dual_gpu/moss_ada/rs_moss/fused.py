"""dQ with ordered partials in registers and no global FP32 workspace."""
import triton
import triton.language as tl

@triton.jit
def _q2(DS,K,Out,n,nr,start,kh,kt,B:tl.constexpr,SPLITS:tl.constexpr,TRANS:tl.constexpr,lo,width):
    hh=tl.program_id(1)
    h=start+hh
    m=tl.program_id(0)*B+tl.arange(0,B)
    d=tl.arange(0,128)
    total=tl.full((B,128),0.,tl.float32)
    for s in tl.static_range(SPLITS):
        acc=tl.full((B,128),0.,tl.float32)
        for j in range(s*64,n,64*SPLITS):
            r=j+tl.arange(0,64)
            k=tl.load(K+h*kh+r[:,None]*kt+d[None,:],r[:,None]<n,other=0.)
            if TRANS:
                addr=DS+(hh*width+m[:,None])*nr+r[None,:]
            else:
                addr=DS+(hh*nr+r[None,:])*width+m[:,None]
            # Producer fills to a multiple of 64. B is at most 64.
            tl.static_assert(B==32 or B==64)
            ds=tl.load(addr)
            tmp=tl.dot(ds,k)
            acc=tl.inline_asm_elementwise('add.rn.ftz.f32 $0, $1, $2;',constraints='=f,f,f',
                                        args=[acc,tmp],dtype=tl.float32,is_pure=True,pack=1)
        total=tl.inline_asm_elementwise('add.rn.ftz.f32 $0, $1, $2;',constraints='=f,f,f',
                                      args=[total,acc],dtype=tl.float32,is_pure=True,pack=1)
    m=m+lo
    tl.store(Out+m[:,None]*3072+h*128+d[None,:],total*0.0883883461356163,m[:,None]<n)
