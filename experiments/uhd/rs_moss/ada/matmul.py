"""Qualify each local cuBLASLt plan against the first native BF16 product."""

from contextlib import contextmanager

import torch

_plans = None


@contextmanager
def tuned(hits):
    global _plans
    if _plans is not None:
        raise RuntimeError("nested plan")
    table = {
        "4111_8192_3072_1": [21, 24, 9, 1, 0],
        "4046_16384_3072_0": [6, 24, 9, 1, 0],
        "4046_3072_8192_0": [21, 23, 9, 1, 0],
        "4110_8192_3072_1": [6, 24, 9, 1, 0],
    }
    # The tuned cuBLASLt IDs only apply to Ada.
    if torch.cuda.get_device_capability() != (8, 9):
        table = {}
    _plans = ({}, table, hits)
    try:
        yield
    finally:
        for plan in _plans[0].values():
            if plan:
                plan.close()
        _plans = None


def mm(a, b):
    if _plans is None or not a.is_cuda:
        return a @ b
    cache, table, hits = _plans
    m, k = a.shape
    n = b.size(1)
    key = f"{m}_{k}_{n}_{int(not b.is_contiguous())}"
    if (
        a.dtype != torch.bfloat16
        or a.dtype != b.dtype
        or a.device != b.device
        or not a.is_contiguous()
        or not (b.is_contiguous() or b.T.is_contiguous())
        or a.data_ptr() % 16
        or b.data_ptr() % 16
        or a.is_neg()
        or b.is_neg()
        or b.size(0) != k
    ):
        return a @ b
    if key not in cache:
        config_id = table.get(key)
        cache[key] = None
        if config_id:
            from .cublaslt import Plan, config

            plan = Plan(a, b)
            option = config(plan, config_id)
            if option is not None:
                plan.opts = [option]
                gold = a @ b
                if torch.equal(
                    gold.view(torch.int16), plan.apply(a, b, torch.empty_like(gold), 0).view(torch.int16)
                ):
                    cache[key] = plan
                    hits["lt_checked"] += 1
                else:
                    hits["lt_rejected"] += 1
                if not cache[key]:
                    plan.close()
                return gold
            plan.close()
    plan = cache[key]
    if not plan:
        return a @ b
    hits["lt_used"] += 1
    return plan.apply(a, b, a.new_empty((m, n)), 0)
