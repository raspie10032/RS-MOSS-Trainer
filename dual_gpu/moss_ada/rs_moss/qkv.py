"""Direct lossless checkpointing of frozen Q/K/V GEMMs. One forward/backward pair."""
from dataclasses import dataclass
import torch
from torch.utils._python_dispatch import _disable_current_modes
from .budget import BLOCKS, PAGE, FFN_ROW_BYTES, qkv_destination
from .packets import Chunk, account, raw
from .staging import available


@dataclass
class LocalPacket:
    seq: int
    key: str
    shape: tuple
    stride: tuple
    # Independent main-stream payloads. Never retain an encoder scratch view.
    pieces: tuple


class QKV:
    def __init__(self, mode, row, *, prioritize_qk=False, all_qkv=False):
        self.mode = mode
        self.all_qkv = all_qkv
        if all_qkv:
            row['all_qkv'] = True
        self.prioritize_qk = prioritize_qk
        if prioritize_qk:
            row['prioritize_qk'] = True
        self.host_keys = set()
        self.gpu = mode in ('vram', 'mixed')
        self.host = mode in ('ram', 'mixed')
        self.credit = 0
        self.intent = None
        self.host_layer = -1
        self.row = row
        row.update(qkv_mode=mode, qkv_gpu=0, qkv_host=0, qkv_gpu_bytes=0, qkv_host_bytes=0,
                   x_local=0, x_local_bytes=0, qkv_raw_fallback=0, x_fallback=0,
                   x_hits=0, qkv_items=[])

    def plan(self, store, i, key, t):
        if (key not in ('q','k','v') or not store.reuse or t.nbytes != store.size
                or not t.is_contiguous() or not t.is_cuda or t.dtype != torch.bfloat16
                or t.ndim != 2 or tuple(t.shape) != (self.row['rows'], 3072)):
            return False
        if self.intent is not None:
            raise RuntimeError('previous QKV was not packed')
        dest = self.destination(store, i, key)
        if dest is None:
            return False
        # SAC invokes the pack hook immediately. A recycled CUDA address must
        # never be used as the identity of a previously compressed tensor.
        self.intent = (i, key, dest, t.data_ptr())
        return True

    def destination(self, store, i, key):
        if self.prioritize_qk and key not in ('q','k'):
            return None
        busy = ((i,key) in self.host_keys if self.prioritize_qk or self.all_qkv else self.host_layer == i)
        spare = 0
        if self.host and not busy and self.row['flash'] == i:
            # Pending input bytes must be counted before selling free RAM.
            store.flush()
            cap = min(store.budget, len(store.pages)*PAGE + max(0,available()-store.guard)//PAGE*PAGE)
            required = (max(0,store.host_blocks-i-1) + BLOCKS-i)*store.size
            spare = cap - store.cursor - required
        return qkv_destination(self.mode, key, i, store.size, self.credit, spare, busy,
                               prioritize_qk=self.prioritize_qk, all_qkv=self.all_qkv)

    def take(self, i, t):
        layer,key,dest,ptr = self.intent
        if i != layer or ptr != t.data_ptr():
            raise RuntimeError('unexpected SAC pack order')
        self.intent = None
        self.row[key] += 1
        self.row['proj_bytes'] += t.nbytes
        if dest == 'ram':
            self.host_layer = i
            self.host_keys.add((i,key))
        return key, dest

    def record(self, i, key, n, raw_fallback, dest):
        self.row['qkv_'+dest] += 1
        self.row['qkv_'+dest+'_bytes'] += n
        self.row['qkv_raw_fallback'] += int(raw_fallback)
        self.row['qkv_items'].append((i,key,dest,n))

    def local(self, store, i, key, t, add=None):
        # GPU inputs are compressed first. Only spend actual savings on QKV.
        # Finish any shared encoder write before reusing its scratch on main.
        store.flush()
        with _disable_current_modes(), torch.no_grad():
            if not store.pipeline:
                store.main.wait_stream(store.out)
            src = raw(t)
            pieces = []
            charged = 0
            limit = store.enc.data.numel()
            for off in range(0, t.nbytes, limit):
                part = src[off:off+limit]
                ready = store.enc.start(part, add) if add is not None else store.enc.start(part)
                data, layout = store.enc.finish(part, ready)
                piece = Chunk.capture(off, part.numel(), data, layout)
                pieces.append(piece)
                charged += (piece.stored+511)//512*512
            store.out.wait_stream(store.main)
        fallback = any(c.layout is None for c in pieces)
        n = sum(c.stored for c in pieces)
        account(self.row, key, t.nbytes, n, not fallback)
        if key == 'x':
            self.row['x_local'] += 1
            self.row['x_local_bytes'] += n
            self.row['x_fallback'] += int(fallback)
            self.credit += t.nbytes - charged
        else:
            self.credit -= charged
            self.record(i, key, n, fallback, 'gpu')
        if self.credit < 0:
            raise RuntimeError('exceeded resident checkpoint budget')
        return LocalPacket(i,key,t.shape,t.stride(),tuple(pieces))

    def load(self, store, ticket):
        if (ticket.seq != store.next or torch.cuda.current_stream(store.device) != store.main
                or not ticket.pieces):
            raise RuntimeError('out of order or duplicate local replay')
        with _disable_current_modes(), torch.no_grad():
            flat = torch.empty(store.size//2, device=store.device,dtype=torch.bfloat16)
            dst = raw(flat)
            for c in ticket.pieces:
                c.restore_into(dst[c.offset:c.offset+c.size])
            ticket.pieces = ()
            self.row['x_hits' if ticket.key == 'x' else 'proj_hits'] += 1
            return flat.as_strided(ticket.shape,ticket.stride)

    def check(self, store):
        r = self.row
        qkv = r['qkv_gpu']+r['qkv_host']
        if (self.intent or self.credit < 0 or r['x_local'] != r['x_hits']
                or r['proj_hits'] != qkv+r['ffn_up_gate']
                or r['proj_bytes'] != qkv*store.size+r['ffn_up_gate']*r['rows']*FFN_ROW_BYTES
                or r['qkv_gpu_bytes']+r['x_local_bytes']+self.credit > r['x_local']*store.size
                or r['used'] > store.budget or r['qkv_host_bytes'] > r['a_sent']):
            raise RuntimeError('inconsistent QKV packet accounting')
