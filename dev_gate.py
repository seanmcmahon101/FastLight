import torch as t, numpy as np
from fastlight3.preview import Samples
from fastlight3.surface import fit,gate
from fastlight3.fast import Fast
from fastlight3.v4 import Model
from metrics import get_ref,compare,display
from engine import SCENES
from PIL import Image
import sys
@t.no_grad()
def bench(sm):
    net=Fast('../models/v4/step-14000.pt',16,Model)
    for lab in ('hidden','glossy','diffuse','dynamic'):
        metrics=[]
        ref=get_ref(lab,512)
        for i in range(4):
            a,p,r=sm.trace(SCENES.index(lab),792821,20+i)
            x=net(a,p)
            imgs=[x]
            for step,bw,base in [
                    ((1,2,4),(.55,.28,.16),0.),
                    ((1,2,4,8),(1.,.5,.24,.14),0.),
                    ((1,2,4,8),(1.,.5,.24,.14),.25),
                    ((1,2,4,8),(2.,1.,.42,.22),.5)]:
                y=fit(a,p,x,sm.hits,step,bw,base=base,project=False)
                for lo,hi in [(.15,.7),(.3,.85)]:
                    imgs.append(gate(a,p,x,y,lo,hi))
            vals=[v.cpu().numpy() for v in imgs]
            scores=[compare(v,ref) for v in vals]
            metrics.append([[s['relmse'],s['flip'],s['signed_error']] for s in scores])
            if not i:
                raw=np.concatenate([display(v) for v in (vals[0],vals[3],vals[7])],1)
                Image.fromarray((np.clip(raw,0,1)*255+.5).astype(np.uint8)).save(f"../gate-{lab}.png")
        print(lab,np.array(metrics).mean(0).round(7))
if __name__=='__main__':
    args=list(map(int,sys.argv[1:]))
    bench(Samples(512,8,args[0],tuple(args[1:]) or None))
