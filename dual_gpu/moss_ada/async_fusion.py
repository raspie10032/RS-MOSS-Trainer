"""Two-worker AdamW for fusion.py. Only Ada owns optimizer state."""
import json
import os
import threading
import time

import torch


class Master:
    def __init__(self, initial, lr, clip, *, unbounded=False):
        self.unbounded = unbounded
        self.weights = torch.nn.Parameter(initial.detach().clone())
        self.optimizer = torch.optim.AdamW([self.weights], lr=lr, fused=initial.is_cuda)
        self.clip = clip
        self.cv = threading.Condition()
        self.version = 0
        self.base = [0, 0]
        self.pending = {}
        self.flushing = set()
        self.error = None

    def wait(self, predicate):
        if not self.cv.wait_for(lambda: self.error or predicate(), timeout=None if self.unbounded else 600):
            raise TimeoutError('Timed out waiting for partner gradient')
        if self.error:
            raise RuntimeError('Remote updater failed') from self.error

    @torch.no_grad()
    def apply(self, rank, request, buf):
        start = time.monotonic()
        step, count, ids, base, flush = request
        with self.cv:
            if self.error:
                raise RuntimeError("Remote updater failed") from self.error
            if base != self.base[rank]:
                raise RuntimeError('Worker snapshot version mismatch')
            # Serialize optimizer mutations, but allow consecutive commits
            # from one worker when stale gradients are explicitly accepted.
            if not self.unbounded:
                self.wait(lambda: self.base[1-rank] == self.version)
            if step in self.pending:
                if self.pending.pop(step) != (ids, flush):
                    raise RuntimeError('Worker order or checkpoint mismatch')
            else:
                self.pending[step] = (ids, flush)
            age = self.version - base
            if age < 0 or (not self.unbounded and age > 1):
                raise RuntimeError('Gradient too old')
            wait = time.monotonic()-start
            if count:
                self.weights.grad = buf.div_(count)
                if self.clip:
                    torch.nn.utils.clip_grad_norm_([self.weights], self.clip, error_if_nonfinite=True)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.version += 1
            committed = self.version
            self.base[rank] = committed
            barrier = 0.
            if flush:
                if self.weights.is_cuda:
                    torch.cuda.current_stream().synchronize()
                # Neither caller may proceed to its next commit until both
                # snapshots have been copied from this same version.
                self.flushing.add((rank, step))
                self.cv.notify_all()
                entered = time.monotonic()
                self.wait(lambda: step not in self.pending)
                barrier = time.monotonic() - entered
                self.base[rank] = self.version
            buf.copy_(self.weights)
            if buf.is_cuda:
                torch.cuda.current_stream().synchronize()
            if flush:
                self.flushing.remove((rank, step))
            self.cv.notify_all()
            if flush:
                entered = time.monotonic()
                self.wait(lambda: (1-rank, step) not in self.flushing)
                barrier += time.monotonic() - entered
            return dict(base=base, age=age, commit=committed, snapshot=self.base[rank],
                        wait=wait, barrier=barrier, samples=count, flush=flush)


class AsyncFusion:
    def __init__(self, worker, args):
        self.worker = worker
        self.unbounded = os.environ.get("RS_UNBOUNDED") == "1"
        self.args = args
        self.version = 0
        self.steps = args.max_train_steps
        if not worker.rank:
            self.master = Master(worker.buf, args.learning_rate, args.max_grad_norm,
                                 unbounded=self.unbounded)
            self.remote = torch.empty_like(worker.buf)
            torch.cuda.synchronize()
            self.thread = threading.Thread(target=self.serve, daemon=True)
            self.thread.start()

    def serve(self):
        w = self.worker
        try:
            with torch.cuda.stream(torch.cuda.Stream(priority=-1)):
                for step in range(1, self.steps + 1):
                    request = json.loads(w.reader.readline())
                    if request[0] != step:
                        raise RuntimeError('Wrong remote step')
                    if not w.parts and w.reader.read(1) != b'+':
                        raise RuntimeError('Missing gradient signal')
                    started = time.monotonic()
                    w.receive_buffer(self.remote)
                    torch.cuda.current_stream().synchronize()
                    received = time.monotonic()
                    result = self.master.apply(1, request, self.remote)
                    applied = time.monotonic()
                    w.send_buffer(self.remote)
                    result.update(receive_s=received-started, apply_s=applied-received,
                                  send_s=time.monotonic()-applied)
                    if not w.parts:
                        w.sock.sendall(b'+')
                    w.sock.sendall((json.dumps(result)+'\n').encode())
        except Exception as e:
            with self.master.cv:
                self.master.error = e
                self.master.cv.notify_all()
            w.sock.shutdown(2)

    def update(self):
        w = self.worker
        interval = self.args.save_every_n_steps
        flush = bool((w.count == 1 and not self.unbounded) or w.step == self.steps
                     or (interval and w.step % interval == 0)
                     or (self.args.save_every_n_epochs and w.step % w.epoch_steps == 0
                         and (w.step // w.epoch_steps) % self.args.save_every_n_epochs == 0))
        request = [w.step, len(w.local), w.ids, self.version, flush]
        if w.rank:
            w.sock.sendall((json.dumps(request)+'\n').encode())
            w.send_buffer()
            w.mark("gradient_sent")
            if not w.parts:
                w.sock.sendall(b'+')
                if w.reader.read(1) != b'+':
                    raise RuntimeError('Missing snapshot signal')
            w.receive_buffer(w.buf)
            w.mark("snapshot_queued")
            result = json.loads(w.reader.readline())
        else:
            result = self.master.apply(0, request, w.buf)
            if w.step == self.steps:
                self.thread.join()
                if self.master.error:
                    raise self.master.error
        self.version = result['snapshot']
        torch._foreach_copy_([p.detach() for p in w.params], w.views)
        return result
