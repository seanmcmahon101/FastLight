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
    for lab in SCENES:
        ref=get_ref(lab,512)
        for k,c in variants:
            if c==-1:
                m=create('preview',512,k,0)
                m.reset(lab,792821)
            else:
                m=Renderer(lab,512,k,792821,candidates=c,model=fn)
            for j in range(10):m.render()
            ims=[]
            st=[]
            for j in range(16):
                rgb,r=m.render()
                ims.append(rgb)
                st.append([r['total_ms'],r['inference_ms'],r['rpp']])
            scores=[compare(x,ref) for x in ims[1::4]]
            print(lab,k,c,'mean',np.round(np.mean(st,axis=0),3),'p95ms',round(np.percentile(st,95,axis=0)[0],2),
                  'rel,flip,bias',np.round([np.mean([e[n] for e in scores]) for n in ('relmse','flip','signed_error')],6))
            del m

if __name__=='__main__':
    speed(720,1280,'../models/v4/step-14000.pt',16,Model)
    f=Fast('../models/v4/step-14000.pt',16,Model)
    bench(f,[(8,-1),(8,12),(8,4),(8,0),(16,0)])
