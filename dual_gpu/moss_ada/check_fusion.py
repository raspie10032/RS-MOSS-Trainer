"""Check logs and both LoRA exports of a paired run. Run with trainer Python."""
import json
import math
from pathlib import Path
import statistics
import sys
import torch
from safetensors.torch import load_file


def check(root):
    runs = [root / 'ada']
    if (root/'blackwell').exists():
        runs.append(root/'blackwell')
    logs = [[json.loads(line) for line in (d/'fusion.jsonl').read_text().splitlines()] for d in runs]
    main = logs[0]
    for pair in zip(*logs, strict=True):
        pair[0]['pair_end'] = max(row['end'] for row in pair)
    assert main and all(len(log) == len(main) for log in logs)
    for i,row in enumerate(main):
        assert row['step'] == i+1
        if 'positions' in row.get('update', {}):
            positions = []
            for log in logs:
                part = log[i]
                u = part['update']
                assert part['step'] == i+1 and part['ids'] == row['ids']
                assert len(u['positions']) == u['samples'] == len(part['loss'])
                assert all(map(math.isfinite, part['loss']))
                assert math.isfinite(part['local_norm'])
                if not u['samples']:
                    assert part['local_norm'] == 0
                positions.extend(u['positions'])
            assert sorted(positions) == list(range(len(row['ids'])))
            continue
        assert row['mean_norm'] > 0
        assert len(row['ids']) == len(row['loss'])
        for log in logs:
            assert all(math.isfinite(x) for x in log[i]['loss'])
            assert math.isfinite(log[i]['local_norm'])
            if len(row['ids']) > 1 or log is main:
                assert log[i]['local_norm'] > 0
            assert all(log[i][key] == row[key] for key in ('step','ids','loss'))
    if len(runs) == 2:
        a,b = [load_file(str(max((d/'weights').glob('*.safetensors'),key=lambda p:p.stat().st_mtime_ns))) for d in runs]
        assert a.keys() == b.keys() and a
        for k,v in a.items():
            assert torch.isfinite(v).all() and v.dtype == b[k].dtype and v.shape == b[k].shape
            assert torch.equal(v.contiguous().reshape(-1).view(torch.uint8),b[k].contiguous().reshape(-1).view(torch.uint8)), k
        print('identical exported tensors',len(a))
    if len(main)>1:
        samples = sum(len(r['ids']) for r in main[1:])
        seconds = (main[-1]['pair_end']-main[0]['pair_end']) / samples
        print('updates',len(main),'after first update s/image',seconds,'images/h',3600/seconds)
        for d,log in zip(runs,logs):
            print(d.name,'mean compute',statistics.mean(r['compute'] for r in log[1:]))
    return main


if __name__ == '__main__':
    if not __debug__ or len(sys.argv)<2:
        raise SystemExit('Run without -O: check_fusion.py PAIR [CONTROL]')
    exact = sys.argv[1] == '--same-run'
    if exact:
        del sys.argv[1]
        if len(sys.argv) != 3:
            raise SystemExit('Usage: check_fusion.py --same-run BASE CANDIDATE')
    torch.set_num_threads(2)
    rows = [check(Path(path)) for path in sys.argv[1:]]
    assert all([r['ids'] for r in other]==[r['ids'] for r in rows[0]] for other in rows)

    if exact:
        for device in ('ada', 'blackwell'):
            paths = [Path(root)/device for root in sys.argv[1:]]
            logs = [list(map(json.loads,(path/'fusion.jsonl').read_text().splitlines())) for path in paths]
            for a,b in zip(*logs, strict=True):
                for key in ('step','ids','loss','local_norm','mean_norm'):
                    assert a[key] == b[key], (device,a['step'],key)
            exports = [load_file(str(max((path/'weights').glob('*.safetensors'), key=lambda p:p.stat().st_mtime_ns))) for path in paths]
            a,b = exports
            assert a.keys() == b.keys() and a
            for k,v in a.items():
                assert v.dtype == b[k].dtype and v.shape == b[k].shape
                assert torch.equal(v.flatten().view(torch.uint8), b[k].flatten().view(torch.uint8)), k
            print(device, 'matching losses, norms and exported tensors',len(a))

    if len(rows) == 2 and len(rows[0]) > 1:
        paired, single = [r[-1]['pair_end']-r[0]['pair_end'] for r in rows]
        if exact:  # BASE CANDIDATE; ordinary mode takes PAIR CONTROL
            single, paired = paired, single
        print('speedup',single/paired,'time saved',1-paired/single)
