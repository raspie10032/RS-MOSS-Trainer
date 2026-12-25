"""Byte budgets for MOSS Base, independent of image dimensions and GPU model."""

MiB = 1 << 20
PAGE = 256 * MiB
BLOCKS = 42
ROW_BYTES = 3072 * 2
FFN_ROW_BYTES = 16384 * 2


def can_split(layer, size, room):
    """Keep one raw input per remaining block and one FFN boundary now."""
    if not 0 <= layer < BLOCKS or size <= 0:
        raise ValueError("invalid checkpoint boundary")
    return room >= (BLOCKS - layer + 1) * size


def split_flash_reserve(layer, size):
    """At attention output X has been sent. Midpoint is still outstanding."""
    if not 0 <= layer < BLOCKS or size <= 0:
        raise ValueError("invalid checkpoint boundary")
    return (2 * (BLOCKS - layer - 1) + 1) * size


def spare_ffn(rows, layer, host_blocks, remaining):
    """Only borrow capacity left after all future X, attention and QKV, even raw."""
    if not (rows > 0 and 0 <= layer < BLOCKS and 0 <= host_blocks <= BLOCKS):
        raise ValueError("invalid FFN placement")
    future = BLOCKS - layer - 1
    inputs = max(0, host_blocks - layer - 1)
    return remaining >= rows * (FFN_ROW_BYTES + (4 * future + inputs) * ROW_BYTES)


def spare_input(mode, inputs, flash, i, size, used, host_bytes, cap):
    """Only trade a GPU checkpoint after all future priority data fit raw."""
    return (mode != "off" and i >= inputs and flash == i and cap == BLOCKS
            and used + (BLOCKS - i + 1) * size <= host_bytes)


def projection_fits(mode, key, credit, size, rows, last, has_group=False, started=False):
    if key == "ffn_up_gate":
        return mode in ("ffn", "both") and size == rows * 16384 * 2 and credit >= size
    if key not in ("q", "k", "v") or size != rows * ROW_BYTES:
        return False
    # q, k and v run in this order. A group only starts when all three fit.
    if mode == "group" or (mode == "both" and not has_group):
        return (key == "q" or started) and credit >= {"q": 3, "k": 2, "v": 1}[key] * size
    # In mixed runs, after the first group prefer FFN and spend the tail on Q/K/V.
    return (mode == "qkv" or mode == "both" and last) and credit >= size


def allowance(rows, free, host, resident_max, host_max, *, workspace):
    if rows <= 0 or workspace < 22:
        raise ValueError("Invalid MOSS checkpoint workspace")
    size = rows * ROW_BYTES
    # Empirical reserve for the maximum of the split FA and gated FFN live sets,
    # including two activation prefetches. This is not a guarantee against OOM.
    reserve = 2100 * MiB + workspace * size
    space = max(0, min(resident_max, free - reserve))
    gpu = min(BLOCKS, space // size)
    pool = max(0, min(host_max, host) // PAGE) * PAGE
    # All mandatory inputs must fit even if every packet falls back to raw.
    if (BLOCKS - gpu) * size > pool:
        raise MemoryError("Insufficient RAM and VRAM for checkpoint inputs")
    return gpu, pool


def activate_codec(route, gpu, budget, size, flash):
    if route == "auto":
        # Re-evaluate at the beginning of every forward, including bucket changes.
        return (BLOCKS - gpu + flash) * size > budget
    if route not in ("r", "w", "a", "b"):
        raise ValueError(route)
    return route in ("a", "b")


def need_packet_codec(route, remaining, used, budget, size):
    """Compress only while the uncompressed worst case would miss the target."""
    if remaining < 1 or size <= 0 or used < 0 or budget < used:
        raise ValueError("Invalid checkpoint packet accounting")
    if route == "auto":
        return used + remaining * size > budget
    if route not in {"a", "w", "r", "b"}:
        raise ValueError(route)
    return route in {"a", "b"}


def qkv_destination(mode, key, i, size, credit, spare_host, host_busy, *,
                    prioritize_qk=False, all_qkv=False):
    """Use only realized savings. Reserve the full raw fallback for a new packet.

    A rotating priority avoids always keeping Q when only a single tensor fits.
    By default use one host QKV per block. With QK priority allow both
    projections and reserve two additional prefetch tensors in Pages.begin.
    """
    if (key not in ('q', 'k', 'v') or size <= 0 or mode not in ('vram','ram','mixed')):
        return None
    if prioritize_qk and key == 'v':
        return None
    if mode in ('vram', 'mixed') and credit >= size:
        return 'vram'
    if (mode in ('ram', 'mixed') and not host_busy and spare_host >= size
            and (all_qkv or prioritize_qk or key == ('q','k','v')[i % 3])):
        return 'ram'
    return None
