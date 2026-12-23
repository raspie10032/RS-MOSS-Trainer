"""Pure byte-budget decisions for one complete MOSS optimizer update."""

from ..budget import BLOCKS, MiB, PAGE

# Six BF16 activations and the up/gate pair. Layout matches Graph.pack.
WIDTHS = (3072,) * 6 + (16384,)


def activation(shape, n):
    # In particular, a rank-32 adapter can have shape (32, 3072).
    # It must not be mistaken for a 32-token block input.
    return shape in ((1, n, 3072), (1, n, 24, 128), (1, 24, n, 128), (n, 16384))


def streamable(n, splits):
    # Avoid a zero divisor in the partition pipeline, signed index overflow
    # and a quadratic scratch larger than the linear dQ workspace.
    nr = (n + 127) // 128 * 128
    return (splits > 0 and (n + 63) // 64 >= splits
            and nr * nr < 2**31 and nr * 2 <= splits * 3072 * 4)


def head_group(n, splits, sms):
    """Pack independent heads into idle SMs, keeping the dQ split order intact."""
    if sms < 1 or not streamable(n, splits):
        raise ValueError("unsupported dS launch")
    tiles = (n + 63) // 64
    nr = (n + 127) // 128 * 128
    # One 96 KiB producer CTA per SM. Avoid costly under-filled final
    # waves, but favor single-head cache reuse near a complete wave.
    cap = min(192 * MiB, nr * splits * 3072 * 4)
    best, cost = 1, (tiles + sms - 1) // sms
    for heads in (2, 3, 4, 6):
        if heads * nr * nr * 2 > cap:
            break
        waves = (tiles * heads + sms - 1) // sms
        if waves * 100 < cost * heads * (90 if best == 1 else 95):
            best, cost = heads, waves / heads
    return best


def layout(n, free, host):
    """Return (local slots, blocks with one extra slot), or None for replay."""
    sizes = [2 * n * width for width in WIDTHS]
    # The fused FFN computes row offsets in signed int32. Outside that
    # address range only the checkpointed path can be considered.
    if n < 16 or n * max(WIDTHS) > 2**31 or host < 0:
        return None
    # Reserve gradients, AdamW state, flash scratch, in-flight copies and
    # transient GEMMs. The last block stays local for the first backward.
    budget = free - 352 * MiB - 192 * 1024 * n
    room = host // PAGE * PAGE
    for local in range(len(sizes), -1, -1):
        used = sum(sizes) + (BLOCKS - 1) * sum(sizes[:local])
        if used > budget:
            continue
        if local == len(sizes):
            return local, 0
        # Reserve partial columns only when necessary to fit pinned RAM.
        # Spending every free byte here leaves too little allocator slack
        # on the next shape change. Fill consecutive host pages without gaps.
        needed = (BLOCKS - 1) * sum(sizes[local:])
        if needed <= room:
            return local, 0
        extra = (needed - room + sizes[local] - 1) // sizes[local]
        if extra < BLOCKS and used + extra * sizes[local] <= budget:
            return local, extra
        return None
    return None


def fill_spare(n, free, local, extra):
    """Spend incomplete columns on activations within the original guard."""
    if local >= len(WIDTHS):
        return extra
    unit = 2 * n * WIDTHS[local]
    used = 2 * n * (sum(WIDTHS) + (BLOCKS - 1) * sum(WIDTHS[:local]))
    room = free - 352 * MiB - 192 * 1024 * n - used
    return max(extra, min(BLOCKS - 1, room // unit))
