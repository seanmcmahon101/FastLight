from fastlight3.fast import *
from timeprobe import timing
from fastlight3.v3 import feature,resolve
import sys

@torch.no_grad()
def run(h,w,path=None,width=32,cls=Model):
    a=torch.rand((h,w,3),device='cuda')
    p=torch.rand((12,h,w,3),device='cuda')
    model=Fast(path,width,cls)
    d=measure(a,p)
    f,s=prepare(d)
    y=model.model.network(f)
    print('size',w,h,'net',width,'strides',y.stride())
    print('err', (feature(d)-f).abs().max().item(), (resolve(d,y.float())[0].permute(1,2,0)-decode(d,s,y)).abs().max().item())
    timing('measure',lambda:measure(a,p))
    timing('guide',lambda:prepare(d))
    timing('infer',lambda:model.model.network(f))
    timing('resolve',lambda:decode(d,s,y))
    timing('all',lambda:model(a,p))
    with torch.cuda.stream(torch.cuda.Stream()):
        model(a,p)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out=model(a,p)
        timing('graph',lambda:g.replay(),30)
if __name__=='__main__':run(720,1280,None,int(sys.argv[1]))
