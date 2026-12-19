"""Cuda inference, no CPU copies. The raw model remains available for checks."""
from functools import lru_cache
from pathlib import Path
import os
import numpy as np
import torch
import cupy as cp

from .regression import measure
from .v3 import Model


@lru_cache(None)
def kernels():
    code="\n".join(Path(__file__).with_name(n).read_text() for n in ("graph.cu","fused.cuh"))
    return cp.RawModule(code=code,options=('-std=c++17','-I'+os.environ.get('CUDA_PATH','/usr/local/cuda')+'/include'))


def call(name,grid,block,*args):
    params=tuple(np.uint64(x.data_ptr()) if torch.is_tensor(x) else np.int32(x) for x in args)
    kernels().get_function(name)(grid,block,params,stream=cp.cuda.Stream.from_external(torch.cuda.current_stream()))


def prepare(d):
    _,_,h,w=d.shape
    f=torch.empty((1,h,w,40),device=d.device,dtype=torch.float16)
    s=torch.empty((h,w,3),device=d.device,dtype=torch.float32)
    assert d.is_contiguous(memory_format=torch.channels_last)
    call('guide_fast',((w+31)//32,(h+3)//4),(32,4),d,f,s,w,h)
    return f.permute(0,3,1,2),s


def decode(d,s,y):
    y=y.contiguous(memory_format=torch.channels_last)
    n=s.shape[0]*s.shape[1]
    out=torch.empty_like(s)
    call('decode_fast',((n+127)//128,),(128,),d,s,y,out,n,y.shape[1])
    return out


class Fast:
    def __init__(self,path=None,width=32,cls=Model):
        model=cls(width)
        if path is not None:
            model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        self.model=model.eval().half().cuda().to(memory_format=torch.channels_last)
        self.model.requires_grad_(False)

    def __call__(self,a,b):
        d=measure(a,b)
        f,s=prepare(d)
        y=self.model.network(f)
        return decode(d,s,y)
