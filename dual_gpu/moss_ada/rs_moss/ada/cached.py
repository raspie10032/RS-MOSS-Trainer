"""Run-local read cache for immutable, already-validated MOSS npz files."""

import copy
from functools import lru_cache


def attach(stack):
    from library.strategy_moss_image import MossImageLatentsCachingStrategy as L
    from library.strategy_moss_image import (
        MossImageTextEncoderOutputsCachingStrategy as T,
    )

    for cls, name in [(L, "load_latents_from_disk"), (T, "load_outputs_npz")]:
        old = getattr(cls, name)
        cached = lru_cache(maxsize=16)(old)

        def read(self, path, *args, _fn=cached, **kw):
            args = tuple(tuple(a) if isinstance(a, list) else a for a in args)
            return copy.deepcopy(_fn(self, path, *args, **kw))

        stack.callback(cached.cache_clear)
        stack.callback(setattr, cls, name, old)
        setattr(cls, name, read)
