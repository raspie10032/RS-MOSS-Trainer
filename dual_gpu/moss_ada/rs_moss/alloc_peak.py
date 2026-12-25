"""Attribute PyTorch allocated memory to the live requests in a single audit step."""
from pathlib import Path


def summarize(initial, events, measured):
    if len(events) >= 150000:
        raise ValueError("allocation history may be incomplete")
    current = initial
    live = {}
    peak, largest = initial, []
    local = {}
    for event in events:
        kind = event["action"]
        if kind == "free_requested":
            current -= event["size"]
            live.pop(event["addr"], None)
        elif kind == "alloc":
            size = event["size"]
            current += size
            frames = [f"{Path(f['filename']).name}:{f['line']}:{f['name']}"
                      for f in event.get("frames", ()) if "site-packages" not in f["filename"]][:7]
            live[event["addr"]] = dict(size=size, frames=frames)
            if current > peak:
                peak = current
                largest = [x for x in live.values() if x["size"] >= 40*2**20]
            if size >= 96*2**20:
                key = " ".join(frames[:2])
                local[key] = max(current, local.get(key, 0))
    return dict(initial=initial, peak=peak, measured=measured, large_live=largest,
                by_site=dict(sorted(local.items(), key=lambda t: -t[1])[:28]))
