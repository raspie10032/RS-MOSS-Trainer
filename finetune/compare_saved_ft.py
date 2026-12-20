"""Compare two single-epoch MOSS runs, including state.

Usage: python compare_saved_ft.py CONTROL BOOST
Directories must contain verified exports, not audit hashes. No model loading.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import struct
import subprocess


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def snapshot(path):
    """Hash each safetensors tensor in file order with bounded host memory."""
    tensors = {}
    with path.open('rb') as f:
        if hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_NOREUSE'):
            try:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_NOREUSE)
            except OSError:
                pass  # An optional cache hint, unsupported by some mounted filesystems.
        n, = struct.unpack('<Q', f.read(8))
        check(0 < n < 100_000_000, path)
        header = json.loads(f.read(n))
        meta = header.pop('__metadata__')
        for name, entry in sorted(header.items(), key=lambda p: p[1]['data_offsets']):
            start, end = entry['data_offsets']
            size = math.prod(entry['shape']) * {'F32':4, 'BF16':2, 'U8':1}[entry['dtype']]
            check(f.tell() == 8+n+start and end-start == size, name)
            digest = hashlib.sha256()
            while size:
                block = f.read(min(size, 4*1024*1024))
                check(block, f'truncated {path}')
                size -= len(block)
                digest.update(block)
            tensors[name] = (entry['dtype'], entry['shape'], digest.hexdigest())
        check(not f.read(1), path)
    return meta, tensors


def log_window(path):
    # train.py creates the log at the first record and appends the final
    # record after readback verification. Filesystem birth time is optional.
    try:
        birth = subprocess.check_output(['stat', '-c', '%w', '--', str(path)],
                                        text=True).strip()
        if birth == '-':
            return None
        from datetime import datetime
        return path.stat().st_mtime - datetime.fromisoformat(birth).timestamp()
    except (OSError, ValueError, subprocess.CalledProcessError):
        return None


def summarize(control, boost):
    def load(run):
        log = [json.loads(line) for line in (run/'steps.jsonl').read_text().splitlines()]
        cfg = log[0]
        check(log[-1].get('verified') and not cfg['audit_only'], run)
        check(Path(log[-1]['saved']).samefile(run/'moss-e001.safetensors'), 'checkpoint/log mismatch')
        model, = [r for r in log if 'parameters' in r]
        steps = [r for r in log if 'step' in r]
        check(model['initial_epoch'] == 0 and len(steps) == cfg['samples'] > 1, run)
        check(sorted(s['sample'] for s in steps) == list(range(len(steps))), run)
        for i, s in enumerate(steps, 1):
            check(s['step'] == i and s['epoch'] == 1 and math.isfinite(s['loss'])
                  and math.isfinite(s['seconds']) and s['seconds'] > 0, s)
        return cfg, model, steps
    a, m, x = load(control)
    b, n, y = load(boost)
    check(not (control/'moss-e001.safetensors').samefile(boost/'moss-e001.safetensors'), 'same model file')
    check(not (control/'moss-e001.state.safetensors').samefile(boost/'moss-e001.state.safetensors'), 'same state file')
    switches = ('boost','fused','parallel','overlap','pipeline','fused_vectors','split')
    check(a['deferred'] and not b['deferred'] and all(not a[k] and b[k] for k in switches),
          'expected deferred raw vs split pipeline')
    check(a['routing']['mode'] == 'raw' and b['routing']['mode'] == 'split', 'unexpected master mode')
    keys = set(a) | set(b)
    shared = keys.difference(switches, ('routing','deferred','depth','master_route'))
    check(m == n and all(a[k] == b[k] for k in shared), 'different training settings')
    for i, (p, q) in enumerate(zip(x, y, strict=True)):
        check((p['sample'],p['hw']) == (q['sample'],q['hw']), 'sample or resolution mismatch')
        check(p['direct_total'] == p['fused_total'] == p['vector_total'] == 0, 'control used fusion')
        check(q['fused_total'] == (i+1)*y[0]['fused_total'] and q['direct_total'] == i*y[0]['fused_total']
              and q['fused_total'] + q['vector_total'] == (i+1)*n['tensors'], 'boost coverage')
    def metric(rows):
        t = [s['seconds'] for s in rows]
        return dict(total_s=sum(t), mean_s=statistics.mean(t), median_s=statistics.median(t),
                    excluding_first_s=statistics.mean(t[1:]), peak_allocated_mib=max(s['peak_mib'] for s in rows),
                    mean_loss=statistics.mean(s['loss'] for s in rows), final_loss=rows[-1]['loss'],
                    master_bytes=rows[-1]['master_bytes'])
    u,v = metric(x),metric(y)
    for folder, metrics in ((control, u), (boost, v)):
        window = log_window(folder / 'steps.jsonl')
        if window is not None and window >= metrics['total_s']:
            metrics['log_to_verified_s'] = window
    return dict(common={k:a[k] for k in sorted(shared)}, model=m, control=u, boost=v,
                resolutions_wh=sorted({tuple(s['hw'][::-1]) for s in x}),
                step_seconds={'control':[r['seconds'] for r in x], 'boost':[r['seconds'] for r in y]},
                losses={'control':[r['loss'] for r in x], 'boost':[r['loss'] for r in y]},
                order=[r['sample'] for r in x],
                speedup=u['total_s']/v['total_s'], saved_s=u['total_s']-v['total_s'],
                saved_pct=100*(1-v['total_s']/u['total_s']),
                loss_mismatches=[p['step'] for p,q in zip(x,y)
                                 if struct.pack('>d',p['loss']) != struct.pack('>d',q['loss'])])


def compare_tensors(control, boost, steps, read_snapshot=snapshot):
    results = {}
    for suffix in ('.safetensors', '.state.safetensors'):
        name = 'moss-e001'+suffix
        am, a = read_snapshot(control/name)
        bm, b = read_snapshot(boost/name)
        for m, folder in ((am, control), (bm, boost)):
            check(int(m['step']) == steps and m['epoch'] == '1', m)
            if suffix == '.state.safetensors':
                cfg = json.loads((folder / 'steps.jsonl').read_text().splitlines()[0])
                saved = json.loads(m['config'])
                check({'boost', 'dataset', 'seed', 'lr', 'dit', 'vae'} <= saved.keys()
                      and all(cfg[k] == v for k, v in saved.items()), 'state metadata mismatch')
        check(a.keys() == b.keys() and a, f'different key sets {name}')
        groups = {'model':list(a)} if suffix == '.safetensors' else {
            'masters':[k for k in a if k.startswith('master.')],
            'optimizer':[k for k in a if not k.startswith('master.') and k != 'rng'],
            'rng':['rng']}
        if suffix == '.state.safetensors':
            check('rng' in a, 'missing RNG')
        for group, names in groups.items():
            check(names, group)
            def signature(snap):
                data = json.dumps({k:snap[k] for k in names}, sort_keys=True).encode()
                return hashlib.sha256(data).hexdigest()
            results[group] = dict(count=len(names), mismatches=[k for k in names if a[k]!=b[k]],
                                  control_sha256=signature(a), boost_sha256=signature(b))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('control', type=Path)
    parser.add_argument('boost', type=Path)
    args = parser.parse_args()
    result = summarize(args.control, args.boost)
    result['tensors'] = compare_tensors(args.control, args.boost, result['common']['samples'])
    print(json.dumps(result, indent=2))
    if result['loss_mismatches'] or any(g['mismatches'] for g in result['tensors'].values()):
        raise SystemExit(1)
