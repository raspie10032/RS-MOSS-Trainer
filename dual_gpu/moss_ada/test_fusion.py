"""CPU regression for the same FP32 collect/reduce/redistribute calls used by training."""
from concurrent.futures import ThreadPoolExecutor
import json
import socket
import io
import unittest

import torch

from fusion import Fusion, split_size


class TestFusion(unittest.TestCase):
    def test_split(self):
        self.assertEqual([split_size(n,4,1) for n in range(1,5)], [0,1,1,1])
        self.assertEqual([split_size(n,7,2) for n in range(1,8)], [0,1,1,1,1,2,2])

    def test_async_gradient_bucket(self):
        w = object.__new__(Fusion)
        w.asynchronous = True
        w.params = [torch.nn.Parameter(torch.ones(2)) for _ in range(2)]
        w.buf = torch.empty(4)
        w.views = list(w.buf.split(2))
        for count in (5, 2, 1):
            w.local = range(count)
            expected = torch.zeros_like(w.buf)
            for i in w.local:
                g = torch.rand(4)
                expected.add_(g)
                sum((p * grad).sum() for p,grad in zip(w.params,g.split(2))).backward()
                w.collect(i)
                self.assertTrue(torch.equal(w.buf, expected))
            self.assertTrue(all(p.grad is None for p in w.params))

    def test_pair(self):
        host = torch.empty(2)
        workers = []
        for rank, sock in enumerate(socket.socketpair()):
            self.addCleanup(sock.close)
            w = object.__new__(Fusion)
            w.dual, w.rank, w.step = True, rank, 1
            w.sock, w.reader = sock, sock.makefile('rb')
            sock.settimeout(5)
            self.addCleanup(w.reader.close)
            w.log = io.StringIO()
            w.buf, w.host = torch.empty_like(host), host
            w.views = [w.buf]
            w.params = [torch.nn.Parameter(torch.ones(2))]
            w.count, w.start = 4, 0
            w.ids = list(range(4))
            workers.append(w)

        def update(w):
            w.local = ([4] if w.rank else [1,2,3]) if w.count == 4 else ([] if w.rank else [1])
            w.losses = [torch.tensor(float(i)) for i in w.local]
            w.last = w.losses[-1] if w.local else w.process(None,None,None)
            for i, sample in enumerate(w.local):
                w.params[0].grad = torch.tensor([sample, sample**2],dtype=torch.float32)
                if i+1 < len(w.local):
                    w.collect(i)
            w.reduce()
            if not w.rank:
                grad = w.params[0].grad
                torch.testing.assert_close(grad, torch.tensor([2.5,7.5] if w.count == 4 else [1.,1.]), rtol=0, atol=0)
                w.params[0].detach().sub_(grad)
            else:
                self.assertIsNone(w.params[0].grad)
            w.finish()
            w.step += 1

        with ThreadPoolExecutor(2) as pool:
            for _ in range(2):
                list(pool.map(update,workers))
            for worker in workers:
                worker.count = 1
                worker.ids = [1]
            list(pool.map(update,workers))
        for w in workers:
            self.assertEqual(w.params[0].tolist(), [-5.,-15.])
            self.assertEqual(json.loads(w.log.getvalue().splitlines()[0])['loss'],[1,2,3,4])

    def test_chunked_pair(self):
        from unittest.mock import Mock, patch
        with patch.object(Fusion, 'parts', None):
            setup = Fusion.reduce
            def chunked(worker):
                worker.parts = worker.host.split(1)
                worker.ready = [Mock() for _ in worker.parts]
                setup(worker)
            with patch.object(Fusion, 'reduce', chunked):
                self.test_pair()

    def test_cpu_partition(self):
        from contextlib import ExitStack
        for size, second, length in [(s, k, n) for s, k in ((4,1),(7,2)) for n in range(1,s+1)]:
            dataset = list(range(length))
            ids = []
            for rank in (0, 1):
                worker = object.__new__(Fusion)
                worker.dual, worker.rank = True, rank
                worker.batch_size, worker.secondary = size, second
                with ExitStack() as worker.stack:
                    worker.group_loader(dataset)
                    batch = next(iter(torch.utils.data.DataLoader(
                        dataset, collate_fn=lambda x: {'latents': torch.tensor(x)})))
                ids.append(batch['rs_ids'])
                actual = [int(b['latents'].item()) for b in batch['rs_group']]
                k = split_size(length,size,second)
                self.assertEqual(actual, dataset[-k:] if rank else dataset[:-k] or dataset)
            self.assertEqual(ids[0], ids[1])
            self.assertEqual(len(ids[0]), length)

    def test_pull_queue(self):
        from contextlib import ExitStack
        import tempfile
        from fusion import WorkQueue
        with ExitStack() as stack:
            path = stack.enter_context(tempfile.TemporaryDirectory()) + '/work'
            queues = [WorkQueue(path,stack) for _ in range(2)]
            def drain(q):
                return [(s,i) for s in range(1,245)
                        for i in iter(lambda: q.take(s, 7 if s < 244 else 1), None)]
            with ThreadPoolExecutor(2) as pool:
                a,b = pool.map(drain, queues)
            self.assertEqual(sorted(a+b), [(s,i) for s in range(1,245)
                                           for i in range(7 if s < 244 else 1)])
            for q in reversed(queues):
                self.assertEqual([q.take(245,7) for _ in range(7)],
                                 list(range(7)) if q is queues[1] else [None]*7)

    def test_pull_backward(self):
        from contextlib import ExitStack
        from types import SimpleNamespace
        from unittest.mock import patch
        import tempfile
        from fusion import WorkQueue
        with ExitStack() as stack:
            path = stack.enter_context(tempfile.TemporaryDirectory()) + '/work'
            dataset = list(range(1,8))
            workers = []
            for rank in range(2):
                w = object.__new__(Fusion)
                w.stack, w.rank, w.step, w.seed = stack, rank, 1, 42
                w.finished = w.dual = w.asynchronous = True
                w.batch_size = 7
                w.queue = WorkQueue(path, stack)
                w.buf = torch.empty(1)
                w.views = [w.buf]
                w.params = [torch.nn.Parameter(torch.ones(1))]
                workers.append(w)
            workers[0].group_loader(dataset)
            loader = torch.utils.data.DataLoader(dataset, collate_fn=lambda x: {'latents': torch.tensor(x)})
            for w in workers:
                w.begin(next(iter(loader)),None)
            for w in reversed(workers):
                def forward(b,*args):
                    return (b['latents'] * w.params[0]).sum()
                mock = SimpleNamespace(backward=lambda loss:loss.backward(), cycle=lambda:None)
                with patch('torch.random.fork_rng',lambda **kw: ExitStack()):
                    loss = w.process(mock,forward,None,*([None]*7+[mock]))
                loss.backward()
                w.collect(len(w.local)-1)
                self.assertEqual(w.buf.item(),sum(i+1 for i in w.local))
            self.assertEqual(workers[1].local,list(range(1,7)))
            self.assertEqual(workers[0].local,[0])
