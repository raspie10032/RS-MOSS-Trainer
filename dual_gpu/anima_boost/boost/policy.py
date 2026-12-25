"""Match the device-local deterministic FA2 reduction tree."""


class Unsupported(ValueError):
    pass


def partitions(major, sm_count, shared_optin, heads):
    if major < 8 or not 80 * 1024 <= shared_optin < 144 * 1024:
        raise Unsupported("requires the 64x64 reference tile and at least 80 KiB shared memory")
    count = (sm_count + heads - 1) // heads
    if not 1 <= count <= 8:
        raise Unsupported("unsupported dQ partition count")
    return count
