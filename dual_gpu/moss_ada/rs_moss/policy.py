"""Selection for batch 1, 24 heads and head dimension 128, noncausal FA2."""
import math
from statistics import median


# (head group, dKV key tile, query tile, warps, stages, dQ tile, warps, stages, transpose)
SHARED = (4, 32, 32, 4, 2, 64, 4, 3, False)


class Unsupported(ValueError):
    pass


def shared_width(n, splits):
    """Width in queries, constrained by the baseline scratch and signed strides."""
    if n < 1 or splits < 1:
        return 0
    nr = (n + 127) // 128 * 128
    scratch_rows = 2 * 128 * (24 * splits - 2)
    return min(nr, 11264, scratch_rows, ((1 << 31) - 1) // nr) // 64 * 64


def fastest(samples):
    """Prefer the linear workspace path when speed differences are small."""
    times = {key: median(values) for key, values in samples.items()
             if len(values) >= 2 and all(math.isfinite(x) and x > 0 for x in values)}
    if not times:
        raise Unsupported("no verified backward candidates")
    best = min(times, key=times.get)
    for name in ("base", "wide"):
        if name in times and times[best] >= 0.98 * times[name]:
            return name
    return best


def partitions(major, sm_count, shared_optin):
    # flash_bwd_launch_template.h uses 64x128 tiles on high-SMEM devices.
    # Our dQ schedule and dKV traits reproduce only its 64x64 branch.
    if major < 8 or not 80*1024 <= shared_optin < 144*1024:
        raise Unsupported("requires the 64x64 reference tile and at least 80 KiB shared memory")
    count = (sm_count + 23) // 24
    if not 1 <= count <= 8:
        raise Unsupported("unsupported dQ partition count")
    return count


def choose(samples):
    times = []
    for key in ('native', 'portable'):
        values = samples[key]
        if len(values) < 6 or not all(math.isfinite(t) and t > 0 for t in values):
            raise Unsupported("invalid timing data")
        times.append(median(values))
    # The probe is intentionally conservative. A small win at kernel level
    # can easily be lost to dispatch when the native path is already fast.
    if times[1] >= 0.98*times[0]:
        raise Unsupported("portable backward did not save at least 2%")
    return times
