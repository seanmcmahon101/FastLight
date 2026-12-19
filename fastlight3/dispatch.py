from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from engine import ROOT, cp
from probe import TOOLKIT


@lru_cache(None)
def module():
    src = [ROOT / p for p in ("transport.cu", "connections.cuh", "probe.cu")]
    src.extend(Path(__file__).with_name(name) for name in ("visibility.cuh","compact.cuh","surface.cuh"))
    return cp.RawModule(code="\n".join(p.read_text() for p in src),
                        options=("-std=c++17", "-I" + TOOLKIT + "/include"))


@lru_cache(None)
def get(name):
    return module().get_function(name)


def run(name, n, *args):
    def cast(a):
        if isinstance(a, torch.Tensor):
            if not a.is_cuda or not a.is_contiguous():
                raise ValueError("Non-contiguous device buffer")
            return np.uint64(a.data_ptr())
        if isinstance(a, np.uint64):
            return a
        return np.float32(a) if isinstance(a,float) else np.int32(a)

    get(name)(((n+127)//128,), (128,), tuple(map(cast,(n,*args))),
              stream=cp.cuda.Stream.from_external(torch.cuda.current_stream()))
