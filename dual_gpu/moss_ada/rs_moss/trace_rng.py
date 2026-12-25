"""Optional diagnostics on a fresh benchmark process. No state values are exported."""
from contextlib import contextmanager
import random
import traceback
from pathlib import Path
import numpy as np

@contextmanager
def trace():
    state = []
    saved = {}
    def wrap(name, original):
        def record(*args,**kw):
            r = original(*args,**kw)
            if len(state)<140:
                st = traceback.extract_stack(limit=5)
                site = " ".join(Path(s.filename).name+":"+str(s.lineno) for s in st[-4:-1])
                info = (name,site,random.getstate()[1][-1],np.random.get_state()[2])
                if not state or state[-1][0:2]!=info[0:2]:
                    print("RND", *info,flush=True)
                state.append(info)
            return r
        return record
    for name in ('seed','randint','shuffle','random','getrandbits','choices','choice','sample','uniform','randrange'):
        saved[name]=getattr(random,name)
        setattr(random,name,wrap(name,saved[name]))
    try:
        yield
    finally:
        for name,orig in saved.items():
            setattr(random,name,orig)
