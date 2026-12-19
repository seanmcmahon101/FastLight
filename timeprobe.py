from fastlight3.regression import *
import time
import sys

def timing(tag, fn, runs=10):
    fn()
    for i in range(2):fn()
    torch.cuda.synchronize()
    start=time.perf_counter()
    for _ in range(runs): x=fn()
    torch.cuda.synchronize()
    end=time.perf_counter()
    print(tag, (end-start)*1.e3/runs)

@torch.no_grad()
def bench(w=1280,h=720,width=24):
    a=torch.rand((h,w,3),device='cuda')
    p=torch.rand((12,h,w,3),device='cuda')
    model=Model(width).cuda().to(memory_format=torch.channels_last)
    fmt=torch.channels_last
    d=measure(a,p)
    f=feature(d)
    y=model.network(f)
    print('size',w,h, 'net',width)
    print(d.stride(),f.stride())
    with torch.autocast('cuda',dtype=torch.float16):
        timing('measure',lambda:measure(a,p))
        timing('guide',lambda:feature(d))
        timing('infer',lambda:model.network(f))
        timing('resolve',lambda:resolve(d,y))
        timing('all',lambda:model(measure(a,p)))
if __name__=='__main__':
    bench(*map(int,sys.argv[1:]))
