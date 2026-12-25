"""Host headroom for the active page and weight stores."""
from pathlib import Path


def available():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    raise RuntimeError("unable to check host headroom")
