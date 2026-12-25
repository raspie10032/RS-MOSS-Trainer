"""Single writer CPU AdamW, with shared immutable snapshots for two CUDA readers."""
import fcntl
import json
import mmap
import os
import selectors
import socket
import sys
import time
from contextlib import contextmanager, ExitStack

import torch


def private_pages(size):
    return mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)


class RadeonPack:
    """Round FP32 pairs to BF16, nearest-even. Input must be finite."""
    def __init__(self, index):
        import moderngl
        self.ctx = moderngl.create_standalone_context(backend='egl', device_index=index, require=430)
        renderer = self.ctx.info['GL_RENDERER']
        print('Snapshot renderer', renderer, flush=True)
        if 'radeonsi' not in renderer.lower():
            raise ValueError('Select the Radeon Mesa EGL device')
        self.shader = self.ctx.compute_shader("""
            #version 430
            layout(local_size_x=256) in;
            layout(std430,binding=0) readonly buffer Src { uvec2 src[]; };
            layout(std430,binding=1) writeonly buffer Dst { uint dst[]; };
            uniform uint pairs;
            void main() {
                uint i=gl_GlobalInvocationID.x;
                if(i>=pairs) return;
                uvec2 v=src[i];
                v=(v+0x7fffu+((v>>16u)&1u))>>16u;
                dst[i]=v.x|(v.y<<16u);
            }
        """)
        self.chunk = 1 << 23
        self.src = self.ctx.buffer(reserve=self.chunk*4)
        self.dst = self.ctx.buffer(reserve=self.chunk*2)
        self.src.bind_to_storage_buffer(0)
        self.dst.bind_to_storage_buffer(1)

    def bind(self, weights):
        # Mesa accepts private anonymous pages but rejects shared file mappings.
        snapshots = [torch.frombuffer(private_pages(weights.numel()*2),dtype=torch.bfloat16)]
        # GL_AMD_pinned_memory requires page-aligned, persistent host storage.
        import ctypes as c
        if ('GL_AMD_pinned_memory' not in self.ctx.extensions or
                any(t.data_ptr()%4096 or t.nbytes%4096 for t in (weights,*snapshots))):
            return
        gl = c.CDLL('libGL.so.1')
        buffers = {}
        gl.glGetError()
        for t in (weights,*snapshots):
            name = c.c_uint()
            gl.glGenBuffers(1,c.byref(name))
            gl.glBindBuffer(0x9160,name)
            gl.glBufferData(0x9160,c.c_ssize_t(t.nbytes),c.c_void_p(t.data_ptr()),0x88E0)
            err = gl.glGetError()
            if err:
                raise RuntimeError(f'Radeon external memory registration error {err:#x}')
            buffers[t.data_ptr()] = name
        gl.glBindBuffer(0x9160,0)
        self.direct = gl, buffers, weights, snapshots
        print('Direct host memory enabled',flush=True)

    def run_direct(self, weights, dest):
        self.dispatch(weights, dest, weights.numel())
        self.finish()

    def dispatch(self, weights, dest, length):
        import ctypes as c
        gl, buffers, _, _ = self.direct
        for offset in range(0,length,self.chunk):
            size = min(self.chunk,length-offset)
            for i,t in enumerate((weights,dest)):
                stride = t.element_size()
                gl.glBindBufferRange(0x90D2,i,buffers[t.data_ptr()],
                                     c.c_ssize_t(offset*stride),c.c_ssize_t(size*stride))
            self.shader['pairs'].value = size//2
            self.shader.run((size+511)//512)
        self.ctx.memory_barrier()
        gl.glFlush()

    def finish(self):
        gl = self.direct[0]
        self.ctx.finish()
        err = gl.glGetError()
        if err:
            raise RuntimeError(f'Radeon dispatch error {err:#x}')

    direct = None

    def __call__(self, weights, dest):
        if self.direct:
            scratch = self.direct[3][0]
            self.run_direct(weights,scratch)
            dest.copy_(scratch)
            return
        for x, y in zip(weights.split(self.chunk), dest.split(self.chunk)):
            n = x.numel() // 2
            if n:
                self.src.write(x[:2*n].numpy())
                self.shader['pairs'].value = n
                self.shader.run((n+255)//256)
                self.ctx.memory_barrier()
                self.dst.read_into(y.view(torch.int16).numpy(), size=4*n)
            if x.numel()%2:
                y[-1].copy_(x[-1])


class Mailbox:
    def __init__(self, path, size):
        self.index = os.open(path+'.version', os.O_RDWR | os.O_CREAT, 0o600)
        self.snap = torch.from_file(path+'.bf', shared=True, size=2*size,
                                    dtype=torch.bfloat16).view(2,size)
        self.grads = torch.from_file(path+'.fp', shared=True, size=2*size).view(2,size)

    @contextmanager
    def lock(self, write=False):
        fcntl.flock(self.index, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(self.index, fcntl.LOCK_UN)

    def publish(self, version, weights, pack):
        # The previous flip drained all readers of the now inactive slot.
        pack(weights, self.snap[version%2])
        self.flip(version)

    def flip(self, version):
        with self.lock(True):
            os.pwrite(self.index, version.to_bytes(8,'little'), 0)

    def current(self):
        return int.from_bytes(os.pread(self.index,8,0),'little')


def send(s, obj):
    s.sendall((json.dumps(obj,allow_nan=False)+'\n').encode())


@torch.no_grad()
def serve(socks, path, device):
    with ExitStack() as stack:
        _serve(socks, path, device, stack)


def _serve(socks, path, device, stack):
    readers = [s.makefile('rb') for s in socks]
    cfg, peer = [json.loads(r.readline()) for r in readers]
    if cfg != peer:
        raise ValueError('CPU worker settings differ')
    size, lr, clip, steps = cfg
    box = Mailbox(path, size)
    stack.callback(os.close, box.index)
    pack = RadeonPack(device) if device >= 0 else lambda x,y: y.copy_(x)
    storage = private_pages(size*4)
    weights = torch.nn.Parameter(torch.frombuffer(storage,dtype=torch.float32).copy_(box.grads[0]))
    if device>=0:
        pack.bind(weights.detach())
        pack(weights.detach(),box.snap[0])
        if not torch.equal(box.snap[0],weights.bfloat16()):
            raise RuntimeError("Snapshot conversion mismatch")
    tile = int(os.environ.get('RS_HOST_TILE', '0'))
    if tile:
        from cache_adamw import CacheAdamW
        optimizer = CacheAdamW(weights, lr, tile, avx512=os.getenv('RS_HOST_AVX512') == '1')
        tiles = int(os.environ.get('RS_HIP_TILES', '0'))
        if tiles:
            from host_hip import HipAdam
            if device >= 0:
                raise ValueError('Cannot combine EGL and HIP AdamW')
            optimizer.hip = HipAdam(stack, optimizer, box, tiles)
            print('HIP AdamW prefix', optimizer.hip.n, 'of', size, flush=True)
        if optimizer.native:
            print('AVX512 AdamW + BF16 active', torch.get_num_threads(), flush=True)
    else:
        optimizer = torch.optim.AdamW([weights], lr=lr, fused=True)
    version = 0
    box.flip(version)  # Clear any stale snapshot before signaling readiness.
    sel = selectors.DefaultSelector()
    for i,s in enumerate(socks):
        sel.register(s, selectors.EVENT_READ, i)
        send(s, {'ready':True})
    pending, barrier = {}, {}
    done = [0,0]
    while min(done)<steps:
        for key,_ in sel.select():
            rank = key.data
            req = json.loads(readers[rank].readline())
            start = time.monotonic()
            step, count, ids, base, flush, *extra = req
            claimed = extra[0] if extra else None
            if extra and (len(claimed) != count or len(set(claimed)) != count
                          or not set(claimed) <= set(range(len(ids)))):
                raise RuntimeError('Invalid dynamic sample assignment')
            if step != done[rank]+1 or not 0 <= base <= version or (step==steps and not flush):
                raise RuntimeError('Invalid worker step, version or final flush')
            if step in pending:
                prev_ids, prev_flush, other = pending.pop(step)
                if (prev_ids, prev_flush) != (ids,flush) or (other is None) != (claimed is None):
                    raise RuntimeError('Worker order or checkpoint mismatch')
                if extra and sorted(other + claimed) != list(range(len(ids))):
                    raise RuntimeError('Duplicate or missing sample in shared pool')
            else:
                pending[step]=(ids,flush,claimed)
            age = version-base
            publish = count and (not flush or not barrier)
            if count and tile:
                optimizer.update(box.grads[rank], count, clip,
                                 box.snap[(version+1)%2] if publish else None,
                                 pack if device >= 0 else None)
                version += 1
            elif count:
                weights.grad = box.grads[rank].div_(count)
                if clip:
                    torch.nn.utils.clip_grad_norm_([weights],clip,error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                version += 1
            if tile and optimizer.hip and optimizer.hip.calls != version:
                raise RuntimeError('Incomplete HIP AdamW updates')
            applied = time.monotonic()
            if publish and tile:
                box.flip(version)
            elif publish:
                box.publish(version, weights.detach(), pack)
            done[rank]=step
            print(json.dumps(dict(rank=rank,step=step,base=base,age=age,commit=version,
                                  count=count,flush=flush,adam=applied-start,
                                  pack=time.monotonic()-applied,end=time.monotonic())),flush=True)
            if flush:
                barrier[rank]=step
                if len(barrier)==2:
                    if len(set(barrier.values()))!=1 or pending:
                        raise RuntimeError('Inconsistent checkpoint')
                    # Reset publication before either worker resumes. Both
                    # receive the FP32 master, including at the final step.
                    with box.lock(True):
                        os.pwrite(box.index,version.to_bytes(8,'little'),0)
                    for i,s in enumerate(socks):
                        box.grads[i].copy_(weights)
                        send(s,version)
                    barrier.clear()
            else:
                send(socks[rank],version)


class HostFusion:
    def __init__(self,w,args):
        self.w = w
        self.version = 0
        self.pending = False
        self.sock = w.stack.enter_context(socket.socket(fileno=int(os.environ['RS_HOST_FD'])))
        self.reader = w.stack.enter_context(self.sock.makefile('rb'))
        self.box = Mailbox(os.environ['RS_SHARED'], w.buf.numel())
        w.stack.callback(os.close,self.box.index)
        self.grad = self.box.grads[w.rank]
        for t in (self.grad,self.box.snap):
            rt = torch.cuda.cudart()
            if int(rt.cudaHostRegister(t.data_ptr(), t.nbytes, 0))==0:
                w.stack.callback(lambda buf=t, api=rt: api.cudaHostUnregister(buf.data_ptr()))
        w.stack.callback(torch.cuda.synchronize)
        # Independent DMA directions. Only Anima opts into snapshot prefetch.
        self.upload = (torch.cuda.Stream(device=w.buf.device)
                       if 'RS_ANIMA_RANK' in os.environ else None)
        self.packed = torch.empty_like(w.buf,dtype=torch.bfloat16)
        self.views = [x.view_as(p) for x,p in zip(
            self.packed.split([p.numel() for p in w.params]),w.params)]
        if not w.rank:
            self.grad.copy_(w.buf)
        send(self.sock,[w.buf.numel(),args.learning_rate,args.max_grad_norm,args.max_train_steps])
        if not json.loads(self.reader.readline())['ready']:
            raise RuntimeError('CPU master failed')

    @torch.no_grad()
    def update(self):
        w = self.w
        a = w.args
        flush = bool(w.step==a.max_train_steps or
                     (a.save_every_n_steps and w.step%a.save_every_n_steps==0) or
                     (a.save_every_n_epochs and w.step%(w.epoch_steps*a.save_every_n_epochs)==0))
        base = self.version
        if self.pending:
            # Only wait on buffer reuse, one full local batch after submission.
            json.loads(self.reader.readline())
        w.mark('reuse')
        fetched = base
        if w.local and not flush and self.upload is not None:
            # The host cannot consume the gradient before send(). Hold
            # the snapshot read lock only through the opposite-direction copy.
            self.upload.wait_stream(torch.cuda.current_stream(w.buf.device))
            with torch.cuda.stream(self.upload):
                self.grad.copy_(w.buf, non_blocking=True)
            with self.box.lock():
                fetched = self.box.current()
                if fetched > base:
                    self.packed.copy_(self.box.snap[fetched%2])
            self.upload.synchronize()
        elif w.local:
            self.grad.copy_(w.buf)
        w.mark('d2h')
        send(self.sock,[w.step,len(w.local),w.ids,base,flush,w.local])
        self.pending = not flush
        if flush:
            self.version = json.loads(self.reader.readline())
            w.buf.copy_(self.grad)
            torch._foreach_copy_([p.detach() for p in w.params],w.views)
        elif w.local:
            with self.box.lock():
                latest = self.box.current()
                if latest>fetched:
                    self.packed.copy_(self.box.snap[latest%2])
            if latest>base:
                torch._foreach_copy_([p.detach() for p in w.params],self.views)
                if self.upload is not None and os.getenv("RS_ANIMA_LOSSY") == "1":
                    # No forward or backward can span an update. A flush copies
                    # the FP32 master, invalidating these views by version.
                    for p, v in zip(w.params, self.views):
                        p._rs_bf16 = (p._version, v)
                self.version = latest
        return dict(base=base,snapshot=self.version,flush=flush,samples=len(w.local),positions=w.local)


if __name__=='__main__':
    serve([socket.socket(fileno=int(fd)) for fd in sys.argv[3:]],sys.argv[1],int(sys.argv[2]))
