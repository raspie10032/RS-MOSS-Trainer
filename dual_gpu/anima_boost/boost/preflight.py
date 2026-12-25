"""Check the loaded runtime against its own deterministic ATen on the current device."""

import torch
from .det import Waves, scale
from .policy import Unsupported
from statistics import median


@torch.no_grad()
def probe(kernel, n, nk, *, alternatives=None):
    """Share reference tensors and the native benchmark across candidates for this bucket."""
    from triton.errors import TritonError
    device = kernel.device
    rng = torch.Generator(device=device).manual_seed(47130 + n)
    q, k, v, dy = [
        torch.randn(
            (1, length, kernel.heads, 128), device=device, dtype=torch.bfloat16, generator=rng
        ).transpose(1, 2)
        for length in (n, nk, nk, n)
    ]
    if torch._fused_sdp_choice(q, k, v) != torch.nn.attention.SDPBackend.FLASH_ATTENTION.value:
        raise Unsupported("the current device did not choose FlashAttention")
    aten = torch.ops.aten
    out, lse, cq, ck, mq, mk, rng_seed, offset, _ = aten._scaled_dot_product_flash_attention.default(
        q, k, v, scale=scale
    )

    def native():
        return aten._scaled_dot_product_flash_attention_backward.default(
            dy, q, k, v, out, lse, cq, ck, mq, mk, 0.0, False, rng_seed, offset, scale=scale
        )

    if not kernel.compatible(q, k, v, dy, out, lse):
        raise Unsupported("unknown flash metadata layout")
    ref = native()
    stats = {"n": n, "checks": 2}
    runners = [("native", native)]

    def verify(candidate):
        def run():
            return candidate(q, k, v, dy, out, lse)

        for _ in range(stats["checks"]):
            actual = run()
            for name, a, b in zip(("dQ", "dK", "dV"), actual, ref, strict=True):
                if not torch.equal(a.view(torch.int16), b.view(torch.int16)):
                    raise Unsupported(f"bit mismatch in {name} at {n} tokens")
            del actual, a, b
        return run

    runners.append(("portable", verify(kernel)))
    for key, fn in (alternatives or {}).items():
        try:
            runners.append((key, verify(fn)))
        except (Unsupported, TritonError, torch.cuda.OutOfMemoryError) as exc:
            stats[key + "_reject"] = str(exc)
    del ref
    # The reference and the two correctness passes above already warmed the kernels.
    # Reverse the order every pass to balance clock drift. Long runs cost much more
    # at 2K, so cap the number of repeats while keeping multiple observations.
    timings = {key: [] for key, _ in runners}
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for i in range(4):
        for key, fn in runners if i % 2 == 0 else reversed(runners):
            begin.record()
            value = fn()
            end.record()
            end.synchronize()
            del value
            timings[key].append(begin.elapsed_time(end))
    for key, times in timings.items():
        stats[key + "_ms"] = median(times)
    return stats


def select(hits, heads):
    try:
        if not torch.are_deterministic_algorithms_enabled() or not torch.cuda.is_available():
            raise Unsupported("deterministic CUDA required")
        import triton

        if torch.__version__ != "2.14.0+cu130" or triton.__version__ != "3.8.0":
            raise Unsupported("unknown flash backward ABI or compiler")
        kernel = Waves(heads)
        hits["splits"] = kernel.splits
        return kernel
    except (Unsupported, ImportError, OSError) as exc:
        hits["disabled"] = str(exc)
        return None
