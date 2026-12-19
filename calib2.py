import numpy as np
import torch
from fastlight3.preview import Renderer
from fastlight3.fast import Fast
from fastlight3.v4 import Model
from engine import SCENES
from metrics import get_ref,compare
from time import perf_counter
from study import create
import sys
from speed import run as speed
def bench(fn,variants):
    for lab in ('hidden','glossy','diffuse'):
        ref=get_ref(lab,512)
        for k,c,prof in variants:
            if c==-1:
                m=create('preview',512,k,0)
                m.reset(lab,792821)
            else:
                m=Renderer(lab,512,k,792821,candidates=c,model=fn,profile=prof)
            for j in range(10):m.render()
            ims=[]
            st=[]
            for j in range(16):
                rgb,r=m.render()
                ims.append(rgb)
                st.append([r['total_ms'],r['inference_ms'],r['rpp']])
            scores=[compare(x,ref) for x in ims[1::4]]
            print(lab,k,c,prof,'mean',np.round(np.mean(st,axis=0),3),'p95ms',round(np.percentile(st,95,axis=0)[0],2),
                  'rel,flip,bias',np.round([np.mean([e[n] for e in scores]) for n in ('relmse','flip','signed_error')],6))
            del m

if __name__=='__main__':
    pass
    f=Fast('../models/v4/step-14000.pt',16,Model)
    bench(f,[(8,12,None),(8,12,(100,4,2**17)),(8,12,(100,4,2**16)),(8,12,(4,4,2**16)),(8,8,(100,3,2**16)),(8,8,(100,3,2**16,1)),(8,8,(100,3,2**16,0)),(8,8,(100,3,2**16,-1)),(8,6,(5,3,2**15)),(8,4,(100,4,2**15)),(8,4,(4,2,2**16))])
