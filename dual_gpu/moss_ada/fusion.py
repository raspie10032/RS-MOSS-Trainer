"""Single-host experimental LoRA trainer. One process per GPU, shared FP32 buffer."""
import argparse
import hashlib
import fcntl
import json
import math
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import tempfile
import time


class WorkQueue:
    """Shared per-step cursor. Workers may be arbitrarily many steps apart."""
    def __init__(self, path, stack):
        self.fd = os.open(path + '.claims', os.O_CREAT | os.O_RDWR, 0o600)
        stack.callback(os.close, self.fd)

    def take(self, step, size):
        offset = (step - 1) * 8
        fcntl.flock(self.fd, fcntl.LOCK_EX)
        try:
            index = int.from_bytes(os.pread(self.fd, 8, offset), 'little')
            if index >= size:
                return None
            if os.pwrite(self.fd, (index + 1).to_bytes(8, 'little'), offset) != 8:
                raise OSError("Short work cursor write")
            return index
        finally:
            fcntl.flock(self.fd, fcntl.LOCK_UN)


class CpuGroup:
    """Keep unclaimed rows out of Accelerate's recursive device transfer."""
    def __init__(self, rows):
        self.rows = rows


def split_size(n, total, secondary):
    """Keep Ada responsible for singletons and at least one item per update."""
    if n < 2:
        return 0
    return min(n-1, max(1, (n*secondary + total//2)//total))


def launch(*, anima=False):
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--devices', default='0,1', help='Ada,Blackwell or Ada alone for control')
    parser.add_argument('--split', default='3:1', help='Static modes only. CPU master uses only the sum as group size.')
    parser.add_argument('--group-size', type=int, help='Shared CPU-master sample pool per outer step')
    parser.add_argument('--async-adamw', action='store_true',
                        help='Experimental per-worker updates, maximum gradient delay 1')
    parser.add_argument('--async-unbounded', action='store_true',
                        help='Enable asynchronous AdamW without a gradient age limit')
    parser.add_argument('--cpu-adamw', action='store_true',
                        help='Unbounded async CPU master with delayed BF16 snapshots')
    parser.add_argument('--host-avx512', action='store_true',
                        help='Fuse CPU clipping, AdamW and BF16 snapshots (Linux, GCC, AVX512F/BW)')
    parser.add_argument('--host-tile', type=int, default=0, metavar='ELEMENTS',
                        help='Tile CPU AdamW and BF16 publication together (0 disables)')
    parser.add_argument('--host-threads', type=int, default=4, help='CPU master threads')
    parser.add_argument('--hip-adam-tiles', type=int, default=0, metavar='N',
                        help='Assign N leading AdamW tiles to gfx1036 HIP (implies AVX-512)')
    parser.add_argument('--radeon-pack', type=int, metavar='EGL_INDEX',
                        help='Use a Radeon EGL compute shader for CPU master snapshots')
    parser.add_argument('--nvfp4-dx', action='store_true',
                        help='Experimental lossy Blackwell base backward only (default MXFP8)')
    parser.add_argument('args', nargs=argparse.REMAINDER)
    if anima:
        parser.add_argument('--lossy', action='store_true', help='Frozen Ada FP8 and Blackwell MXFP8/NVFP4')
    opt = parser.parse_args()
    try:
        a,b = map(int,opt.split.split(':'))
        if min(a,b) < 1:
            raise ValueError
    except ValueError:
        parser.error('Expected two positive counts, e.g. 5:2')
    devices = opt.devices.split(',')
    if len(devices) not in (1,2) or len(set(devices)) != len(devices):
        parser.error('Expected one Ada GPU or Ada,Blackwell')
    if opt.nvfp4_dx and len(devices) != 2:
        parser.error('--nvfp4-dx requires a Blackwell worker')
    if opt.host_threads < 1 or opt.host_tile < 0 or opt.host_tile % 64:
        parser.error('Use positive threads and a nonnegative tile multiple of 64')
    if opt.hip_adam_tiles < 0 or (opt.hip_adam_tiles and opt.radeon_pack is not None):
        parser.error('Use nonnegative HIP tiles and only one Radeon backend')
    if opt.hip_adam_tiles:
        opt.host_avx512 = True
    if anima:
        if opt.nvfp4_dx or opt.hip_adam_tiles or opt.radeon_pack is not None:
            parser.error('Anima uses native Anima boost and CPU AdamW')
        opt.cpu_adamw = True
    if opt.host_avx512:
        opt.host_tile = opt.host_tile or (1 << 20)
    if opt.host_tile:
        opt.cpu_adamw = True
    if opt.radeon_pack is not None:
        if opt.radeon_pack < 0:
            parser.error('Expected a nonnegative Radeon EGL index')
        opt.cpu_adamw = True
    if opt.cpu_adamw and opt.async_adamw and not opt.async_unbounded:
        parser.error('CPU master requires unbounded mode')
    if opt.group_size is not None and (not opt.cpu_adamw or opt.group_size < 1):
        parser.error('--group-size requires CPU AdamW and a positive size')
    opt.async_unbounded |= opt.cpu_adamw
    opt.async_adamw |= opt.async_unbounded
    if opt.async_adamw and len(devices) != 2:
        parser.error('--async-adamw needs two GPUs')
    root = opt.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    args = opt.args[1:] if opt.args[:1] == ['--'] else opt.args
    jobs = []
    with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
        pair = socket.socketpair()
        channels = [socket.socketpair() for _ in devices] if opt.cpu_adamw else []
        metrics = None
        try:
            if channels:
                fds = [server.fileno() for server,_ in channels]
                host = [sys.executable, str(Path(__file__).with_name('host_fusion.py')),
                        tmp+'/grad', str(opt.radeon_pack if opt.radeon_pack is not None else -1),
                        *map(str,fds)]
                with (root/'host.log').open('w') as log:
                    jobs.append(subprocess.Popen(host,pass_fds=fds,stdout=log,stderr=subprocess.STDOUT,
                                env=dict(os.environ,OMP_NUM_THREADS=str(opt.host_threads),
                                         RS_HIP_TILES=str(opt.hip_adam_tiles),
                                         **({"HIP_VISIBLE_DEVICES": os.getenv("HIP_VISIBLE_DEVICES", "0")} if opt.hip_adam_tiles else {}),
                                         RS_HOST_AVX512=str(int(opt.host_avx512)),
                                         RS_HOST_TILE=str(opt.host_tile),CUDA_VISIBLE_DEVICES='')))
                for server,_ in channels:
                    server.close()
            for i, device in enumerate(devices):
                out = root / ('blackwell' if i else 'ada')
                (out/'weights').mkdir(parents=True)
                fd = pair[i].fileno()
                if anima:
                    worker = Path(__file__).resolve().parents[1] / 'anima_boost' / 'train_anima.py'
                    cmd = [sys.executable, str(worker), *args, '--output_dir', str(out/'weights')]
                    if not i:
                        cmd.append('--rs_anima_ada')
                else:
                    cmd = [sys.executable, str(Path(__file__).with_name('train_moss.py')), *args,
                           '--output_dir', str(out/'weights')]
                    cmd += ['--rs_blackwell','--rs_gb206','linear8-dense'] if i else ['--rs_ada_fp8']
                    if '--rs_reserve_mib' not in args:
                        cmd += ['--rs_reserve_mib', '768']
                env = dict(os.environ, RS_UNBOUNDED=str(int(opt.async_unbounded)), RS_ASYNC=str(int(opt.async_adamw)), RS_BATCH=str(opt.group_size or a+b), RS_SECONDARY=str(b), HF_HUB_OFFLINE='1', CUDA_VISIBLE_DEVICES=device, RS_PAIR=str(fd),
                           RS_SHARED=tmp+'/grad', RS_WORKERS=str(len(devices)),
                           PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4')
                if anima:
                    env['RS_ANIMA_RANK'] = str(i)
                    env['RS_ANIMA_LOSSY'] = str(int(opt.lossy))
                    if sys.platform == "linux" and "PYTORCH_CUDA_ALLOC_CONF" not in env:
                        env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
                if not anima and f'RS_TE_CACHE_{i}' in env:
                    env['TRITON_CACHE_DIR'] = env[f'RS_TE_CACHE_{i}']
                if i and opt.nvfp4_dx:
                    env['RS_NVFP4_DX'] = '1'
                passed = [fd]
                env.pop('RS_HOST_FD',None)
                if channels:
                    passed.append(channels[i][1].fileno())
                    env['RS_HOST_FD'] = str(passed[-1])
                with (out/'train.log').open('w') as log:
                    jobs.append(subprocess.Popen(cmd, env=env, pass_fds=passed, stdout=log,
                                                 stderr=subprocess.STDOUT))
            for _,client in channels:
                client.close()
            for s in pair:
                s.close()
            progress = os.getenv('RS_FUSION_STAGE') == '1'
            if progress:
                total = int(args[args.index('--max_train_steps') + 1])
                if __package__:
                    from .fusion_progress import FusionProgress
                else:
                    from fusion_progress import FusionProgress
                metrics = (root / 'metrics.csv').open('x', newline='', buffering=1)
                reporter = FusionProgress(root, total, metrics)
            while True:
                codes = [p.poll() for p in jobs]
                if progress:
                    reporter.poll()
                if any(c for c in codes):
                    for log in (root/'host.log', root/'ada/train.log', root/'blackwell/train.log'):
                        if log.exists():
                            with log.open('rb') as stream:
                                stream.seek(max(0, log.stat().st_size-1500))
                                print(log, stream.read().decode(errors='replace'), flush=True)
                    raise SystemExit(f'worker failure {codes}, see {root}')
                if all(c == 0 for c in codes):
                    break
                time.sleep(.25)
        finally:
            if metrics is not None:
                metrics.close()
            for p in jobs:
                if p.poll() is None:
                    p.terminate()
            for p in jobs:
                try:
                    p.wait(10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()


class Fusion:
    asynchronous = False
    queue = None
    def __init__(self, args, stack):
        import torch
        self.rank = int(args.rs_blackwell)
        self.dual = int(os.environ['RS_WORKERS']) == 2
        self.batch_size = int(os.environ.get('RS_BATCH',4))
        self.secondary = int(os.environ.get('RS_SECONDARY',1))
        if 'RS_HOST_FD' in os.environ:
            self.queue = WorkQueue(os.environ['RS_SHARED'], stack)
            print('Dynamic CPU-master work queue, group size', self.batch_size)
        self.step = 0
        self.seed = args.seed
        self.args = args
        self.asynchronous = os.environ.get('RS_ASYNC') == '1'
        self.unbounded = self.asynchronous and os.environ.get('RS_UNBOUNDED') == '1'
        if self.asynchronous and (args.lr_scheduler != 'constant' or args.lr_warmup_steps
                or args.optimizer_args or args.unet_lr or args.scale_weight_norms
                or args.network_args or args.max_train_epochs):
            raise ValueError('Async requires constant uniform LR, default AdamW, explicit step count and no weight rescaling')
        if args.resume or args.max_data_loader_n_workers or self.seed is None or args.initial_step or args.initial_epoch:
            raise ValueError('Fusion needs a fresh run, fixed seed and zero loader workers')
        if args.optimizer_type.lower() != 'adamw' or args.save_state or args.save_state_on_train_end:
            raise ValueError("Fusion currently supports AdamW and LoRA exports only")
        if self.dual:
            self.sock = stack.enter_context(socket.socket(fileno=int(os.environ['RS_PAIR'])))
            # A worker can reach a checkpoint minutes ahead of its peer.
            # The launcher terminates the pair on either process failing.
            self.sock.settimeout(None if self.unbounded else 600)
            self.reader = stack.enter_context(self.sock.makefile('rb'))
        self.log = stack.enter_context((Path(args.output_dir).parent/'fusion.jsonl').open('x'))
        self.stack = stack

    def stage_caches(self, trainer):
        if not self.dual or os.getenv('RS_FUSION_STAGE') != '1':
            return
        if __package__:
            from .dual_cache import install
        else:
            from dual_cache import install
        install(self, trainer, WorkQueue(os.environ['RS_SHARED'] + '.cache', self.stack))

    def exchange(self, **data):
        self.sock.sendall((json.dumps([self.step,data],allow_nan=False)+'\n').encode())
        step, peer = json.loads(self.reader.readline())
        if step != self.step or peer.keys() != data.keys():
            raise RuntimeError('Workers out of sync')
        return peer

    def group_loader(self, dataset):
        import torch
        self.epoch_steps = math.ceil(len(dataset)/self.batch_size)
        loader = torch.utils.data.DataLoader
        original = loader.__init__
        def init(obj, ds, *a, **kw):
            if ds is dataset and kw.get("batch_sampler") is None:
                collate = kw['collate_fn']
                if hasattr(collate, "current_epoch") and hasattr(ds, "set_current_epoch"):
                    # sd-scripts shuffles buckets on epoch change. Collate runs
                    # AFTER the first pool was fetched, too late for that pool.
                    cls = type(ds)
                    fetch = cls.__getitem__
                    def before_fetch(instance, index):
                        if instance is ds:
                            instance.set_current_epoch(collate.current_epoch.value)
                        return fetch(instance, index)
                    cls.__getitem__ = before_fetch
                    self.stack.callback(setattr, cls, "__getitem__", fetch)
                def grouped(rows):
                    group = [collate([r]) for r in rows]
                    # Hash on CPU and discard non-local tensors before Accelerate
                    # transfers the batch. A singleton needs a placeholder on rank 1.
                    ids = [hashlib.sha256(b['latents'].contiguous().view(torch.uint8)
                                          .numpy()).hexdigest()[:16] for b in group]
                    if self.queue:
                        return {'rs_group': CpuGroup(group), 'rs_ids': ids}
                    if self.dual and len(group) > 1:
                        k = split_size(len(group), self.batch_size, self.secondary)
                        group = group[-k:] if self.rank else group[:-k]
                    return {'rs_group': group, 'rs_ids': ids}
                kw.update(batch_size=self.batch_size, collate_fn=grouped)
            original(obj, ds, *a, **kw)
        loader.__init__ = init
        self.stack.callback(setattr, loader, '__init__', original)

    def setup(self, network):
        import torch
        named = [(n,p) for n,p in network.named_parameters() if p.requires_grad]
        self.params = [p for n,p in named]
        size = sum(p.numel() for p in self.params)
        if not size or any(p.dtype != torch.float32 for p in self.params):
            raise ValueError('Expected FP32 LoRA trainables')
        self.buf = torch.empty(size,device='cuda')
        self.views = [x.view_as(p) for x,p in zip(self.buf.split([p.numel() for p in self.params]),self.params)]
        if self.dual:
            self.host = torch.from_file(os.environ['RS_SHARED'],shared=True,size=size,dtype=torch.float32)
            torch._foreach_copy_(self.views, [p.detach() for p in self.params])
            digest = hashlib.sha256(self.buf.cpu().numpy().tobytes()).hexdigest()
            info = dict(layout=hashlib.sha256(str([(n,p.shape) for n,p in named]).encode()).hexdigest(),weights=digest)
            if self.exchange(**info) != info:
                raise RuntimeError('Initial LoRA mismatch')
            if 'RS_HOST_FD' in os.environ:
                from host_fusion import HostFusion
                self.updater = HostFusion(self,self.args)
                print('Fusion CPU AdamW parameters',size)
                return
            chunk = int(os.environ.get('RS_FUSION_CHUNK_MIB', '16'))
            if chunk < 0:
                raise ValueError("Negative transfer chunk size")
            status = None
            if chunk:
                runtime = torch.cuda.cudart()
                ptr = self.host.data_ptr()
                status = int(runtime.cudaHostRegister(ptr, self.host.nbytes, 0))
                if status == 0:
                    self.stack.callback(runtime.cudaHostUnregister, ptr)
                    self.stack.callback(torch.cuda.synchronize)
            peer = self.exchange(chunk=chunk, status=status)
            if peer['chunk'] != chunk:
                raise RuntimeError("Transfer size mismatch")
            if status == 0 and peer['status'] == 0:
                self.parts = self.host.split(chunk * 1024**2 // self.host.element_size())
                self.ready = [torch.cuda.Event() for _ in self.parts]
                print('Fusion pipelined chunks', len(self.parts))
            else:
                print('Fusion synchronous transfer', status, peer['status'])
        if self.asynchronous:
            from async_fusion import AsyncFusion
            self.updater = AsyncFusion(self, self.args)
        print('Fusion FP32 parameters', size)

    def begin(self, batch, network):
        import torch
        if self.step and not self.finished:
            raise RuntimeError('Previous update did not synchronize')
        self.finished = False
        if not self.step:
            self.setup(network)
        self.step += 1
        self.start = time.monotonic()
        group = batch.pop('rs_group')
        self.ids = batch.pop('rs_ids')
        self.count = len(self.ids)
        self.losses = []
        if self.queue:
            self.pool = group.rows
            self.local = []
            index = self.queue.take(self.step, self.count)
            if index is not None:
                self.local.append(index)
            batch.update(self.pool[index if index is not None else 0])
            return
        self.local = [] if self.rank and self.count == 1 else group
        self.offset = self.count-len(self.local) if self.rank else 0
        batch.update(self.local[0] if self.local else group[0])

    def process(self, trainer, forward, batch, *args, **kw):
        import numpy as np
        import torch
        if not self.local:
            # A singleton epoch tail belongs to Ada. Keep the outer backward
            # and synchronization hooks running without a second model pass.
            self.last = torch.zeros((), device=self.buf.device, requires_grad=True)
            return self.last
        accelerator = args[7]
        state = random.getstate(), np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[0]):
                for i,b in enumerate(self.local):
                    if self.queue:
                        from accelerate.utils import send_to_device
                        offset = b
                        b = send_to_device(self.pool[offset], self.buf.device)
                    else:
                        offset = self.offset+i
                    seed = (self.seed + self.batch_size*(self.step-1)+offset) % 2**32
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    loss = forward(b,*args,**kw)
                    self.losses.append(loss.detach())
                    if self.queue:
                        # Only claim more work after this image's backward.
                        # The outer trainer still calls backward once on a scalar.
                        accelerator.backward(loss)
                        nxt = self.queue.take(self.step, self.count)
                        if nxt is None:
                            self.last = loss.detach().clone().requires_grad_()
                            return self.last
                        self.local.append(nxt)
                        trainer.cycle()
                        self.collect(i)
                        continue
                    if i+1 == len(self.local):
                        self.last = loss
                        return loss
                    accelerator.backward(loss)
                    trainer.cycle()
                    self.collect(i)
        finally:
            random.setstate(state[0])
            np.random.set_state(state[1])
        raise RuntimeError('Empty local batch')

    def collect(self, i):
        import torch
        grads = [p.grad for p in self.params]
        if any(g is None for g in grads):
            raise RuntimeError('Missing LoRA gradients')
        if self.asynchronous:
            # Accumulate subsequent samples in place in the flat FP32 bucket.
            if not i:
                torch._foreach_copy_(self.views, grads)
            elif any(g is not v for g, v in zip(grads, self.views)):
                raise RuntimeError("Autograd replaced a fusion gradient view")
            if i+1 < len(self.local):
                if not i:
                    for p,v in zip(self.params,self.views):
                        p.grad = v
                return
        else:
            (torch._foreach_add_ if i else torch._foreach_copy_)(self.views, grads)
        for p in self.params:
            p.grad = None

    @staticmethod
    def norm(buf):
        import torch
        value = torch.linalg.vector_norm(buf).item()
        if not math.isfinite(value):
            raise FloatingPointError('Nonfinite gradient')
        return value

    def mark(self, phase):
        now = time.monotonic()
        self.timings[phase] = now - self.tick
        self.tick = now

    parts = None

    def send_buffer(self, buf=None):
        buf = self.buf if buf is None else buf
        # Only signal a chunk once its device-to-host DMA has completed.
        if not self.parts:
            self.host.copy_(buf)
            return
        for dst, src, event in zip(self.parts, buf.split(self.parts[0].numel()), self.ready):
            dst.copy_(src, non_blocking=True)
            event.record()
        for event in self.ready:
            event.synchronize()
            self.sock.sendall(b'+')

    def receive_buffer(self, dst):
        # Use the same buffered reader as exchange(), including read-ahead.
        if not self.parts:
            dst.copy_(self.host)
            return
        for src, part in zip(self.parts, dst.split(self.parts[0].numel())):
            if self.reader.read(1) != b'+':
                raise RuntimeError("Missing transfer signal")
            part.copy_(src, non_blocking=True)

    def reduce(self):
        import torch
        if self.local:
            self.collect(len(self.local)-1)
        elif self.queue:
            # No gradient or DMA for a group drained by the other GPU.
            self.timings = {}
            self.tick = time.monotonic()
            result = self.updater.update()
            self.mark("async_update")
            self.row = dict(step=self.step, ids=self.ids, loss=[], compute=0.,
                            local_norm=0., update=result)
            return
        else:
            self.buf.zero_()
        # Keep the FP32 norm reduction unchanged. Read all scalars in one sync.
        scalars = torch.stack([torch.linalg.vector_norm(self.buf), *(
            v.reshape(()) for v in self.losses)]).tolist()
        if not all(map(math.isfinite, scalars)):
            raise FloatingPointError('Nonfinite local loss or gradient')
        local, *values = scalars
        self.timings = {}
        self.tick = time.monotonic()
        compute = self.tick-self.start
        if self.asynchronous:
            # collect() cleared all grads, so the outer optimizer has no
            # parameters to update. The versioned master owns both moments.
            result = self.updater.update()
            self.mark("async_update")
            self.last.detach().fill_(sum(values)/max(1,len(values)))
            self.row = dict(step=self.step,ids=self.ids,loss=values,compute=compute,
                            local_norm=local,update=result)
            return
        if self.dual:
            if self.rank:
                self.send_buffer()
            elif self.parts:
                other = torch.empty_like(self.buf)
                self.receive_buffer(other)
            self.mark("grad_out")
            # The rank receiving weights finishes its H2D before it can send
            # the next gradient. Check sample order here before updating,
            # allowing the other rank to start its next forward immediately.
            peer = self.exchange(norm=local, loss=values, ids=self.ids)
            if peer['ids'] != self.ids:
                raise RuntimeError('Different global sample order')
            self.mark("grad_wait")
            if not self.rank:
                if not self.parts:
                    other = self.host.to(self.buf.device)
                self.buf.add_(other)
                values.extend(peer['loss'])
                del other
            else:
                values = peer['loss']+values
        if not self.rank:
            self.buf.div_(self.count)
            for p,v in zip(self.params,self.views):
                p.grad = v
        self.last.detach().fill_(sum(values)/self.count)
        self.row = dict(step=self.step,ids=self.ids,loss=values,compute=compute,local_norm=local,
                        mean_norm=self.norm(self.buf) if not self.rank else None)

        self.mark("reduce")

    def finish(self):
        import torch
        if self.dual and not self.asynchronous:
            self.mark("update_submit")
            # Grad views alias the outbound weights buffer.
            for p in self.params:
                p.grad = None
            if not self.rank:
                torch._foreach_copy_(self.views,[p.detach() for p in self.params])
                self.send_buffer()
            elif self.parts:
                self.receive_buffer(self.buf)
            self.mark("weight_out")
            self.exchange(updated=True)
            self.mark("weight_wait")
            if self.rank:
                if not self.parts:
                    self.buf.copy_(self.host)
                torch._foreach_copy_([p.detach() for p in self.params],self.views)
        if self.buf.is_cuda:
            # Async snapshots are already copied on this stream. The service
            # stream may be handling a different worker's next gradient.
            if self.asynchronous:
                torch.cuda.current_stream(self.buf.device).synchronize()
            else:
                torch.cuda.synchronize(self.buf.device)
        self.mark("finish")
        self.row["timing"] = self.timings
        self.finished = True
        self.row.update(seconds=time.monotonic()-self.start, end=time.monotonic())
        print(json.dumps(self.row,allow_nan=False),file=self.log,flush=True)


if __name__ == '__main__':
    launch()
