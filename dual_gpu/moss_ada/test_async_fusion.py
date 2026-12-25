import unittest
from concurrent.futures import ThreadPoolExecutor
import torch
from async_fusion import Master


class AsyncTest(unittest.TestCase):
    def test_bound_and_final(self):
        master = Master(torch.ones(2), .001, 1.)
        def run(rank):
            version = 0
            rows = []
            for i in range(1,11):
                count = 2 if rank else 5
                buf = torch.tensor([.1, -.1])*count
                row = master.apply(rank, [i,count,[i],version,i in (5,10)],buf)
                version = row['snapshot']
                rows.append(row)
                if i in (5,10):
                    self.assertEqual(version,2*i)
            return rows,buf
        with ThreadPoolExecutor(2) as pool:
            (a,x),(b,y) = pool.map(run,[0,1])
        self.assertEqual(sorted(r['commit'] for r in a+b), list(range(1,21)))
        self.assertEqual(max(r['age'] for r in a+b),1)
        self.assertTrue(torch.equal(x,y))
        self.assertFalse(master.pending)
        ref = torch.nn.Parameter(torch.ones(2))
        opt = torch.optim.AdamW([ref],lr=.001)
        for _ in range(20):
            ref.grad = torch.tensor([.1,-.1])
            opt.step()
        torch.testing.assert_close(x,ref)

    def test_order(self):
        master = Master(torch.ones(2), .001, 1.)
        master.apply(0,[1,1,[1],0,False],torch.ones(2))
        with self.assertRaisesRegex(RuntimeError,'order'):
            master.apply(1,[1,1,[2],0,False],torch.ones(2))

    def test_bad_version(self):
        master = Master(torch.ones(2), .001, 1.)
        with self.assertRaisesRegex(RuntimeError,'version'):
            master.apply(0,[1,1,[1],1,False],torch.ones(2))

    def test_singleton_flushes(self):
        master = Master(torch.ones(2), .001, 1.)
        def run(rank):
            version = 0
            rows = []
            for step in range(1, 7):
                count = 1 - rank
                buf = torch.full((2,), .1*count)
                row = master.apply(rank,[step,count,[step],version,True],buf)
                version = row['snapshot']
                rows.append((version,buf.tolist()))
            return rows
        with ThreadPoolExecutor(2) as pool:
            a,b = pool.map(run,[0,1])
        self.assertEqual(a,b)
        self.assertEqual(master.version,6)

    def test_unbounded_consecutive_updates(self):
        for fast in (0, 1):
            master = Master(torch.ones(2), .001, 1., unbounded=True)
            # No partner is even scheduled during these commits.
            for i in range(5):
                r = master.apply(fast, [i,1,[i],i,False],torch.ones(2))
                self.assertEqual((r['commit'],r['age']), (i+1,0))
            version = 0
            for i in range(5):
                r = master.apply(1-fast, [i,1,[i],version,False],torch.ones(2))
                self.assertEqual(r['age'], 0 if i else 5)
                version = r['snapshot']
            def finish(rank):
                buf = torch.ones(2)
                row = master.apply(rank,[5,1,[5],master.base[rank],True],buf)
                return row['snapshot'], buf.tolist()
            with ThreadPoolExecutor(2) as pool:
                a,b = pool.map(finish,[0,1])
            self.assertEqual(a,b)
            self.assertEqual(a[0],12)
            self.assertFalse(master.pending)
            self.assertFalse(master.flushing)
