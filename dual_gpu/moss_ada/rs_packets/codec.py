"""Layout of internal BF16 transfer buffers."""
GROUP = 256

def _layout(codec, nwords, nescapes):
    if codec != "planes-flat":
        raise ValueError(f"Unknown codec: {codec}")
    if type(nwords) is not int or not 0 < nwords < 1 << 31 or nwords % GROUP:
        raise ValueError("Expected a positive multiple of 256 words below 2**31")
    groups = nwords // GROUP
    lengths = (4*groups, 8*groups, 96*groups, nwords, nescapes)
    if not 0 < nescapes <= lengths[3]:
        raise ValueError("Invalid packed escape section length")
    end = 0
    layout = []
    for i, length in enumerate(lengths):
        start = (end + 15) // 16 * 16
        end = start + length
        layout.append((start, end, "torch.int32" if i in (0, 2) else "torch.uint8"))
    return layout
