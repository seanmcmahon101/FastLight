from fastlight3.preview import Samples,DEFAULT_PROFILE
from fastlight3.surface import refine,run
from fastlight3.reconstruct import Reconstructor
from fastlight3.bench.room_competitors import Guided,aux
from fastlight3.bench.oidn import OIDN
import torch as t
import numpy as np
from engine import SCENES
from metrics import compare,get_ref
def smooth(x,hits,passes=(1,2,4,8)):
    size=x.shape[0]
    for step in passes:
        dst=t.empty_like(x)
        run("surface_fit",size*size,size,hits,x,x,dst,step,1.e4,.2,0.)
        x=dst
    return x

@t.no_grad()
def main():
    net=Reconstructor("live")
    s=Samples(512,8,profile=DEFAULT_PROFILE)
    for i,scene in enumerate(SCENES):
        r=get_ref(scene,512)
        a,b,n=s.trace(i,56713,8,independent=True)
        x=(a+b.mean(0))*.5
        g=Guided(*aux(s.hits,s.size))
        y=g(x)
        res={"guided":y,"refined":refine(a,b,y,s.hits),"ind":net(a,b),"both":refine(a,b,net(a,b),s.hits)}
        for name,xx in [("x",x),("y",y)]:
            for p in [(1,2,4),(1,2,4,8),(1,2,4,8,12),(1,2,4,8,16)]:
                res[name+str(p[-1])]=smooth(xx,s.hits,p)
        g.close()
        print(scene,[(k,round(compare(z.cpu().numpy(),r,False)["relmse"]*1e6))for k,z in res.items()])
if __name__=="__main__":main()
