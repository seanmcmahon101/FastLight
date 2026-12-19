from fastlight3.reconstruct import ROOT,Reconstructor,_call,_prepare,_decode,measure
import torch as t
import torch.nn.functional as F
import cupy as cp
import numpy as np
import os
from time import perf_counter
src="\n".join((ROOT/n).read_text() for n in ('graph.cu','opt2.cuh'))
mod=cp.RawModule(code=src,options=('-std=c++17','-I'+os.environ['CUDA_PATH']+'/include'))

def kernel(name,grid,block,*args):
    a=tuple(np.uint64(x.data_ptr()) if t.is_tensor(x) else np.int32(x) for x in args)
    mod.get_function(name)(grid,block,a,stream=cp.cuda.Stream.from_external(t.cuda.current_stream()))

def prepare(d):
    _,_,h,w=d.shape
    f=t.empty((1,h,w,40),device=d.device,dtype=t.float16)
    s=t.empty((h,w,3),device=d.device,dtype=t.float32)
    kernel("guide_tiled",((w+31)//32,(h+7)//8),(32,8),d,f,s,w,h)
    return f.permute(0,3,1,2),s

def upsample(a,b):
    _,ca,h,w=a.shape
    cb=b.shape[1]
    assert ca%8==0 and cb%8==0 and a.stride(1)==1 and b.stride(1)==1
    out=t.empty((1,h,w,ca+cb),device=a.device,dtype=a.dtype)
    kernel("skip_fast",((out.numel()//8+127)//128,),(128,),a,b,out,w,h,ca//8,cb//8)
    return out.permute(0,3,1,2)

def run(net,f):
    x=net.first(f);y=net.mid(x);z=net.small(y)
    y=net.second(upsample(y,z))
    return net.last(upsample(x,y))

def time_it(name,fn,n=20):
    for i in range(5):fn()
    t.cuda.synchronize()
    t0=perf_counter()
    for _ in range(n):tmp=fn()
    t.cuda.synchronize()
    print(name,round((perf_counter()-t0)*1000/n,3))

@t.no_grad()
def compare():
    t.manual_seed(33)
    for p in ['live','quality']:
        model=Reconstructor(p)
        net=model.model
        for h,w in [(1,1),(1,4),(7,21),(201,101),(127,211),(64,64),(512,512),(720,1280)]:
            a=t.rand(h,w,3,device='cuda')
            b=t.rand(12,h,w,3,device='cuda')
            d=measure(a,b)
            f,s=_prepare(d)
            u,v=prepare(d)
            y=net.network(f)
            z=run(net,u)
            print(p,h,w,'error',float((f-u).abs().max()),float((s-v).abs().max()),float((y-z).abs().max()))
            if h<720: continue
            time_it('measure',lambda:measure(a,b))
            time_it('prepare',lambda:_prepare(d))
            time_it('new',lambda:prepare(d))
            time_it('net',lambda:net.network(f))
            time_it('net2',lambda:run(net,f))
            time_it('decode',lambda:_decode(d,s,y))
            time_it('all',lambda:model(a,b))
            def acc():
                d=measure(a,b)
                f,s=prepare(d)
                return _decode(d,s,run(net,f))
            time_it('all2',acc)

if __name__=="__main__":compare()
