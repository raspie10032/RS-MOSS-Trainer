"""Incremental log relay for the unified dual-GPU launcher."""
import csv
import json
import math
import re
from collections import deque


class FusionProgress:
    def __init__(self, root, total, output):
        self.root, self.total = root, total
        self.csv = csv.writer(output)
        self.csv.writerow(('group', 'images', 'ada', 'blackwell', 'loss', 'mean_loss',
                           'elapsed_s', 'images_per_hour', 'ada_compute_s', 'blackwell_compute_s'))
        self.offset = [0, 0]
        self.pending = [deque(), deque()]
        self.step = self.images = self.loss_sum = 0
        self.dual_offset = 0
        self.completed = {}
        self.cache_offset = 0
        self.partial = b''
        self.phase = None
        self.last_cache = None

    def cache(self):
        shared = self.root / 'cache.jsonl'
        if shared.exists():
            with shared.open('rb') as f:
                f.seek(self.dual_offset)
                for line in f:
                    if not line.endswith(b'\n'):
                        break
                    slot, phase, total, rank, count, hits = json.loads(line)
                    self.dual_offset += len(line)
                    counts = self.completed.setdefault(slot, [0, 0])
                    counts[rank] = count
                    item = phase, sum(counts), total
                    if total and item != self.last_cache:
                        print('FUSION_CACHE', *item, flush=True)
                        self.last_cache = item
            return
        path = self.root / 'ada/train.log'
        if not path.exists():
            return
        with path.open('rb') as f:
            f.seek(self.cache_offset)
            lines = re.split(rb'[\r\n]', self.partial + f.read())
            self.cache_offset = f.tell()
        self.partial = lines.pop()
        # tqdm rewrites the current line without a trailing newline.
        for line in [*lines, self.partial]:
            if b'caching latents...' in line:
                self.phase = 'VAE'
            elif b'caching Text Encoder outputs...' in line:
                self.phase = 'TE'
            elif b'checking cache validity' in line or b'steps:' in line:
                self.phase = None
            elif self.phase:
                match = re.search(rb'%\|.*?\|\s*(\d+)/(\d+)\s+\[', line)
                if match:
                    done, total = map(int, match.groups())
                    item = self.phase, done, total
                    if total and item != self.last_cache:
                        print('FUSION_CACHE', *item, flush=True)
                        self.last_cache = item
                    if done == total:
                        self.phase = None

    def poll(self):
        if not self.step:
            self.cache()
        for i, name in enumerate(('ada', 'blackwell')):
            path = self.root / name / 'fusion.jsonl'
            if path.exists():
                with path.open('rb') as f:
                    f.seek(self.offset[i])
                    for line in f:
                        if not line.endswith(b'\n'):
                            break
                        self.pending[i].append(json.loads(line))
                        self.offset[i] += len(line)
        while all(self.pending):
            a, b = (q.popleft() for q in self.pending)
            if a['step'] != self.step + 1 or b['step'] != a['step']:
                raise ValueError('Fusion log group mismatch')
            if not self.step:
                self.start = min(r['end'] - r['seconds'] for r in (a, b))
            self.step += 1
            elapsed = max(a['end'], b['end']) - self.start
            na, nb = len(a['loss']), len(b['loss'])
            loss = math.fsum(a['loss'] + b['loss'])
            self.images += na + nb
            self.loss_sum += loss
            rate = self.images * 3600 / elapsed
            avg = loss / (na + nb)
            mean = self.loss_sum / self.images
            self.csv.writerow((self.step, self.images, na, nb, avg, mean, elapsed,
                               rate, a['compute'], b['compute']))
            print('FUSION_PROGRESS', self.step, self.total, flush=True)
            print(f'Group {self.step}/{self.total} · {self.images} images · Ada {na} + Blackwell {nb}'
                  f' · loss {avg:.6f} · mean {mean:.6f} · {rate:.0f} img/h · {elapsed:.1f}s', flush=True)
