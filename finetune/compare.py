"""Compare complete full-model audit logs. First step has no previous master transfer."""
import json
from pathlib import Path
import statistics
import struct
import sys


def read(path):
    records = [json.loads(line) for line in (Path(path) / 'steps.jsonl').read_text().splitlines()]
    cfg = records[0].copy()
    if not cfg['audit_only']:
        raise ValueError('Only fresh audit runs are comparable')
    for flag in ('boost', 'fused', 'depth', 'parallel', 'split', 'overlap', 'deferred',
                 'master_route', 'routing', 'limit_mib', 'pipeline', 'fused_vectors'):
        cfg.pop(flag, None)
    model, = [r for r in records if 'parameters' in r]
    cfg.update(model)
    steps = [r for r in records if 'step' in r]
    if records[0].get('fused_vectors'):
        vectors = [s['vector_total'] for s in steps]
        if not vectors or not vectors[0] or any(n != i * vectors[0] for i, n in enumerate(vectors, 1)):
            raise ValueError(f'{path}: missing or inconsistent vector updates')
    if records[0].get('fused'):
        counts = [s['fused_total'] for s in steps]
        if not counts or not counts[0] or any(n != i * counts[0] for i, n in enumerate(counts, 1)):
            raise ValueError(f'{path}: missing or inconsistent matrix updates')
        if records[0].get('pipeline') and records[0]['split']:
            if any(s['direct_total'] != i * counts[0] for i, s in enumerate(steps)):
                raise ValueError(f'{path}: missing direct split updates')
    if len(steps) < 2 or [r['step'] for r in steps] != list(range(1, len(steps) + 1)):
        raise ValueError(f'{path}: missing steps')
    samples = [(r['epoch'], r['sample'], r['hw'], struct.pack('>d', r['loss'])) for r in steps]
    if not all(k in records[-1] for k in ('bf16_sha256', 'state_sha256')):
        raise ValueError(f'{path}: missing final model or optimizer digest')
    hashes = tuple(records[-1][k] for k in ('bf16_sha256', 'state_sha256'))
    times = [r['seconds'] for r in steps]
    return (cfg, samples, hashes), (times[0], statistics.mean(times[1:]), sum(times), max(r['peak_mib'] for r in steps))


if __name__ == '__main__':
    if len(sys.argv) < 3:
        raise SystemExit('Usage: python compare.py reference_dir candidate_dir ...')
    expected, baseline = read(sys.argv[1])
    print('run,steps,first_s,warm_mean_s,total_s,peak_MiB,warm_saving_pct,total_saving_pct')
    for path in sys.argv[1:]:
        observed, metrics = read(path)
        for k, a, b in zip(('setup', 'inputs/loss', 'model/state'), expected, observed, strict=True):
            if a != b:
                raise SystemExit(f'{path}: {k} mismatch')
        print(path, len(observed[1]), *(round(x, 4) for x in metrics),
              *(round(100 * (1 - metrics[i] / baseline[i]), 2) for i in (1, 2)), sep=',')
