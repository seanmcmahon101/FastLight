from pathlib import Path
from functools import lru_cache

import cupy as cp
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .model import Graph,box

@lru_cache(None)
def cuda():
    return cp.RawModule(code=Path(__file__).with_name("graph.cu").read_text())

def measure(a,parts,radius=5):
    h,w,c=a.shape
    assert c==3 and 2<=len(parts)<=12 and parts.shape[1:]==a.shape
    assert a.is_cuda and a.device==parts.device and a.dtype==parts.dtype==torch.float32
    a=a.contiguous()
    parts=parts.contiguous()
    n=w*h
    feat=torch.empty((5,n,4),dtype=torch.float32,device=a.device)
    d=torch.empty((h,w,24),dtype=torch.float32,device=a.device)
    pointer=lambda t:np.uint64(t.data_ptr())
    stream=cp.cuda.Stream.from_external(torch.cuda.current_stream())
    cuda().get_function("signature")(((n+127)//128,),(128,),
        (pointer(parts),pointer(feat),np.int32(n),np.int32(len(parts))),stream=stream)
    cuda().get_function("gather")(((w+31)//32,(h+3)//4),(32,4),
        (pointer(a),pointer(feat),pointer(d),np.int32(w),np.int32(h),np.int32(radius)),stream=stream)
    return d.permute(2,0,1)[None]

def pack(a,parts,variant="full"):
    return measure(a[0].permute(1,2,0),parts[0].permute(0,2,3,1))

def feature(data):
    a,b,g,an,bn,aw,gw,meta=data.split(3,dim=1)
    m=(a+b)*.5
    base=box(m,3)
    l=base.mean(1,keepdim=True)
    e=l*.02+1.e-8
    s=(base+e)*.5
    g1=lambda x:(x-base)/(s+x+base)
    f=torch.cat([g1(a),g1(b),g1(g),g1(an),g1(bn),g1(aw),g1(gw),
               (a-b)/(m+e),(b-g)/(b+e),meta[:,:2],
               meta[:,2:3]/(l+meta[:,2:3]+1.e-8),
               l/(l+.1), (a-b).abs().mean(1,keepdim=True)/(l+e)],1)
    return f

def resolve(data,y):
    a,b,g,an,bn,aw,gw,meta=data.split(3,dim=1)
    base=(a+b)*.5
    coefs=y[:,:5].softmax(1)
    x0,x1,x2,x3,x4=coefs.split(1,dim=1)
    u=(a-b)*.5
    sig=box(u.abs(),5)
    v=aw*x0+an*x1+(aw+g-gw)*x2+(an+b-bn)*x3+base*x4
    x5,x6=y[:,5:11].tanh().chunk(2,1)
    p=v+u*x5+sig*x6
    radius=u.abs()+2*sig
    return torch.minimum(torch.maximum(p,base-radius),base+radius).clamp_min_(0)

class Model(nn.Module):
    def __init__(self,width=24):
        super().__init__()
        self.network=Graph(width)
        self.network.last[-1]=nn.Conv2d(width,11,3,padding=1)
    def forward(self,data):
        return resolve(data,self.network(feature(data)).float())
