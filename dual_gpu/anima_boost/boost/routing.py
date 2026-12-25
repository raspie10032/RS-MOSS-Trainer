"""Plan per-forward storage in MiB. All decisions are local to one graph."""
from typing import NamedTuple


class Plan(NamedTuple):
    direct: int   # keep a compact tape
    cached: int   # checkpoint, retain the self-attention result
    replay: int   # checkpoint, no additional storage


def budget_bytes(free, limit, reserved, allocated, inactive_split=0):
    """Account for both CUDA-wide pressure and the local allocator limit."""
    # Fragmented segments may not satisfy the next bucket's larger requests.
    # They still count against the process limit. Deduct only idle bytes.
    stranded = min(max(0, reserved - allocated), max(0, inactive_split))
    extra_live = max(0, allocated - (5200 << 20))
    return max(0, min(limit, free + reserved) - stranded - extra_live)


def plan(budget, n, nk, blocks=28, *, self_split=True, cross_split=True, splits=5):
    if min(n, nk, blocks, splits) <= 0:
        raise ValueError("invalid shape")
    # One BF16 activation (B=1, D=2048) and a FP32 log-sum-exp per head.
    image, text = n / 256, nk / 256
    flash = image * (1 + 1 / 64)
    # Resident weights + optimizer, allocator margin, extra long captions.
    available = budget - 5600 - max(0, text - 2) * (blocks * 4 + 12)
    # Workspace estimates include the five FP32 dQ partials of the reference
    # device. Budget larger trees explicitly, rounded to full query tiles.
    available -= max(0, splits - 5) * ((n + 127) // 128)
    # Native attention retains normalized Q/K in addition to the pre-norm
    # operands. Recompute only when the corresponding kernel was approved.
    extra = (0 if self_split else 2 * image) + (0 if cross_split else image + text)
    # Full compact tapes avoid the checkpoint replay workspace.
    if available >= image * (16.5 * blocks + 16) + blocks * extra:
        return Plan(blocks, 0, 0)
    # Checkpoint inputs and one transient backward workspace are unavoidable.
    spare = max(0, available - image * (blocks + 47))
    retained = min(blocks, int(spare // flash))
    # Only after retaining all self-attention outputs, spend any remaining
    # space on compact tapes (including the attention result).
    per_tape = 15 * image + 4 * text + extra
    direct = min(retained, int((spare - retained * flash) // per_tape))
    return Plan(direct, retained - direct, blocks - retained)
