import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path

import torch
from host_fusion import Mailbox, send


class HostTest(unittest.TestCase):
    def test_independent_ack_and_checkpoint(self):
        with ExitStack() as stack:
            path = stack.enter_context(tempfile.TemporaryDirectory()) + '/grad'
            box = Mailbox(path, 8)
            stack.callback(os.close, box.index)
            box.grads[0].fill_(1)
            box.flip(99)
            pairs = [socket.socketpair() for _ in range(2)]
            for pair in pairs:
                for s in pair:
                    stack.enter_context(s)
                    s.settimeout(25)
            fds = [a.fileno() for a,b in pairs]
            proc = subprocess.Popen([sys.executable, str(Path(__file__).with_name('host_fusion.py')),
                                     path, '-1', *map(str, fds)], pass_fds=fds)
            stack.callback(proc.wait)
            stack.callback(proc.kill)
            clients = [b for a,b in pairs]
            readers = [stack.enter_context(b.makefile('rb')) for b in clients]
            for a,b in pairs:
                a.close()
                send(b, [8, .001, 1., 4])
            for r in readers:
                self.assertTrue(json.loads(r.readline())['ready'])
            self.assertEqual(box.current(), 0)
            ref = torch.nn.Parameter(torch.ones(8))
            opt = torch.optim.AdamW([ref], lr=.001, fused=True)
            version = 0
            for rank,step in [(0,1),(0,2),(1,1),(1,2),(1,3),(0,3),(1,4),(0,4)]:
                count = 0 if rank and step == 4 else (2 if rank else 5)
                flush = step % 2 == 0
                g = torch.arange(8).float() - step - rank
                box.grads[rank].copy_(g*count)
                positions = list(range(5,5+count)) if rank else list(range(count))
                send(clients[rank], [step,count,list(range(5 if step == 4 else 7)),0 if step<=2 else 4,flush,positions])
                if count:
                    ref.grad = g
                    torch.nn.utils.clip_grad_norm_([ref],1.)
                    opt.step()
                    version += 1
                if not flush:
                    self.assertEqual(json.loads(readers[rank].readline()),version)
                    self.assertEqual(box.current(),version)
                    self.assertTrue(torch.equal(box.snap[version%2], ref.bfloat16()))
                elif (rank,step) in [(1,2),(0,4)]:
                    for i,r in enumerate(readers):
                        self.assertEqual(json.loads(r.readline()),version)
                        self.assertTrue(torch.equal(box.grads[i], ref))
            self.assertEqual(proc.wait(25),0)
