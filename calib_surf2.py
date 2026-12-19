import numpy as np
import torch as t
from fastlight3.preview import Samples
from fastlight3.fast import Fast
from fastlight3.v4 import Model
from fastlight3.surface import fit
from engine import SCENES
from metrics import get_ref,compare,display
from PIL import Image
from pathlib import Path
import argparse

def score(variant):
    net=Fast('../models/v4/step-14000.pt',16,Model)
    sm=Samples(512,8,12,None if variant==0 else (2,3,65536))
    with t.no_grad():
        for lab in ['hidden','glossy','diffuse','dynamic']:
            ref=get_ref(lab,512)
            metrics=[]
            for j in range(4):
                a,p,r=sm.trace(SCENES.index(lab),792821,20+j)
                x=net(a,p)
                imgs=[x]
                for kws in [
                    dict(steps=(1,2,4,8),bw=(.75,.5,.25,.16),base=.0),
                    dict(steps=(1,2,4,8),bw=(.75,.5,.25,.16),base=.0,project=False),
                    dict(steps=(1,2,4,8),bw=(2.,1.,.42,.22),base=.5,project=False),
                    dict(steps=(1,2,4,8),bw=(2.,1.,.42,.22),base=.25,project=False),
                    dict(steps=(1,2,4,8),bw=(2.,1.,.42,.22),base=.0,project=False),
                    dict(steps=(1,2,5,10),bw=(2.,1.,.42,.22),base=.0,project=False),
                    dict(steps=(1,3,8),bw=(1.,.42,.22),base=.0,project=False),
                    dict(steps=(1,2,5,10),bw=(2.,1.,.42,.22),base=.0,ridge=.04,project=False)
                ]:
                    imgs.append(fit(a,p,x,sm.hits,**kws))
                vals=[w.cpu().numpy() for w in imgs]
                scores=[compare(v,ref) for v in vals]
                metrics.append([[s['relmse'],s['flip'],s['signed_error']] for s in scores])
                if not j:
                    cols=3
                    rows=[np.concatenate([display(u) for u in vals[i:i+cols]],axis=1) for i in range(0,len(vals),cols)]
                    Image.fromarray((np.clip(np.concatenate(rows,0),0,1)*255+.5).astype(np.uint8)).save(f'../surfaceB-{lab}-{variant}.png')
            print(lab,np.array(metrics).mean(0).round(7))
if __name__=='__main__':
    import sys
    score(int(sys.argv[1]))
