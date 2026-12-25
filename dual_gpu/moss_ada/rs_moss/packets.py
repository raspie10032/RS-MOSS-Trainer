"""MOSS policy for the shared lossless packet kernels."""
import os
from rs_packets import Chunk, account, encoder, raw, restore

__all__ = ["Chunk", "account", "encoder", "raw", "restore", "codec_name"]


def codec_name():
    name = os.getenv("MOSS_CODEC", "planes")
    if name not in ("planes", "tile128"):
        raise ValueError("expected MOSS_CODEC=planes or tile128")
    return name
