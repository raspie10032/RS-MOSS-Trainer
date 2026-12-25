"""Check the loaded runtime against its own deterministic ATen on the current device."""
from time import perf_counter

import torch

from .compat import BOOST_REQUIREMENT, supports_boost
from .det import Waves, scale
from .policy import Unsupported, choose


@torch.no_grad()
def probe(kernel, n, measure, *, compare_variants=None):
    device = kernel.device
    rng = torch.Generator(device=device).manual_seed(47130+n)
    q,k,v,dy = [torch.randn((1,n,24,128), device=device, dtype=torch.bfloat16,
                            generator=rng).transpose(1,2) for _ in range(4)]
    if torch._fused_sdp_choice(q,k,v) != torch.nn.attention.SDPBackend.FLASH_ATTENTION.value:
        raise Unsupported("the current device did not choose FlashAttention")
    aten = torch.ops.aten
    out,lse,cq,ck,mq,mk,rng_seed,offset,_ = aten._scaled_dot_product_flash_attention.default(
        q,k,v,scale=scale)

    def native():
        return aten._scaled_dot_product_flash_attention_backward.default(
            dy,q,k,v,out,lse,cq,ck,mq,mk,0.,False,rng_seed,offset,scale=scale)

    def candidate():
        return kernel(q,k,v,dy,out,lse)

    if not kernel.compatible(q,k,v,dy,out,lse):
        raise Unsupported("unknown flash metadata layout")
    ref = native()
    if compare_variants is not None:
        # All candidates share one deterministic reference and the exact same inputs.
        return compare_variants((q,k,v,dy,out,lse), ref)
    for _ in range(2):
        actual = candidate()
        check_gradients(actual,ref,n)
        del actual
    del ref
    stats = {"n":n, "checks":2}
    if measure:
        runners = (("native",native),("portable",candidate))
        if kernel.config is not None:
            from copy import copy
            prior = copy(kernel)
            prior.config = None
            def previous():
                return prior(q,k,v,dy,out,lse)
            runners += (("previous",previous),)
        timings = {key:[] for key,_ in runners}
        begin,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        for i in range(-2,6):
            for key, fn in (runners if i%2==0 else reversed(runners)):
                begin.record()
                value=fn()
                end.record()
                end.synchronize()
                del value
                if i>=0:
                    timings[key].append(begin.elapsed_time(end))
        stats["native_ms"],stats["portable_ms"] = choose(timings)
        if "previous" in timings:
            stats["previous_ms"],_ = choose({"native":timings["previous"],"portable":timings["portable"]})
    return stats


def check_gradients(actual, ref, n):
    for name, a, b in zip(("dQ","dK","dV"),actual,ref,strict=True):
        if not torch.equal(a.view(torch.int16),b.view(torch.int16)):
            raise Unsupported(f"bit mismatch in {name} at {n} tokens")


def _qualify(kernel):
    """Keep probe timings local until the same path passes both shapes."""
    measurements = {}
    with torch.autocast('cuda',enabled=False):
        for n in (4096,4228):
            result = probe(kernel,n,True)
            for key in result.keys() - {"n","checks"}:
                measurements[f"probe_{n}_{key}"]=result[key]
    return measurements


def select(hits):
    """Try shared dS, portable6, then native. Do not suppress CUDA stream faults."""
    began=perf_counter()
    try:
        if not torch.are_deterministic_algorithms_enabled() or not torch.cuda.is_available():
            raise Unsupported("deterministic CUDA required")
        import triton
        if not supports_boost(torch, triton):
            raise Unsupported(f"Boost requires {BOOST_REQUIREMENT}")
        if torch.cuda.is_current_stream_capturing():
            raise Unsupported("run preflight before graph capture")
        from triton.errors import TritonError
        try:
            kernel = Waves()
            if kernel.config is not None:
                try:
                    measurements = _qualify(kernel)
                except (Unsupported, TritonError, torch.cuda.OutOfMemoryError) as exc:
                    # Leave the exception handler before retrying to release
                    # references to the failed probe's tensors and traceback.
                    hits["shared_rejected"] = str(exc)
                    kernel.config = None
            if kernel.config is None:
                measurements = _qualify(kernel)
            hits.update(measurements)
        except TritonError as exc:
            # A compilation/resource rejection can be handled before training.
            # CUDA faults (RuntimeError) still propagate to the caller.
            raise Unsupported(f"Triton preflight: {exc}") from exc
        if kernel.config is not None:
            hits["shared_heads"]=kernel.config[0]
            hits["inline_splits"]=int(kernel.inline)
        hits['dq_splits']=kernel.splits
        hits['shared_optin']=kernel.shared
        return kernel
    except (Unsupported, ImportError, OSError, AttributeError, torch.cuda.OutOfMemoryError) as exc:
        hits["preflight_fallback"]+=1
        hits["fallback_reason"]=str(exc)
        return None
    finally:
        hits["probe_seconds"]=perf_counter()-began


def main():
    """Inspect one visible GPU in a fresh process without loading a model."""
    import json
    from collections import Counter
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    if torch.cuda.device_count() > 1:
        raise SystemExit("Select one GPU with CUDA_VISIBLE_DEVICES")
    device = {}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        device = dict(gpu=props.name, sm=props.multi_processor_count, cc=[props.major, props.minor])
    hits = Counter()
    kernel = select(hits)
    result = dict(**device, torch=torch.__version__, torch_cuda=torch.version.cuda,
                  selected=("native" if kernel is None else
                            "tuned" if kernel.config is not None else "portable"), **hits)
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
