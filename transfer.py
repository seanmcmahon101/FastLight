from fastlight3.preview import Samples
from fastlight3.fast import Fast,torch
from fastlight3.v4 import Model
from metrics import get_ref,compare,display
from study import create
import numpy as np
import sys
from engine import SCENES
from PIL import Image
def inspect(modelpath,width=16,size=128,spp=8,candidates=12,m=8,cls=Model):
    model=Fast(modelpath,width,cls)
    sampler=Samples(size,spp,candidates)
    for state,scene in enumerate(SCENES):
        target=get_ref(scene,size)
        r=[]
        for i in range(m):
            a,b,rays=sampler.trace(state,2391412+i,16)
            raw=(a+b.mean(0))*.5
            image=model(a,b)
            imgs=[raw.cpu().numpy(),image.cpu().numpy()]
            if i==0:
                rgb=np.concatenate([display(x) for x in imgs+[target]],axis=1)
                Image.fromarray(np.rint(rgb*255).astype(np.uint8)).save('../transfer-'+scene+'.png')
            r.append([[z['relmse'],z['flip'],z['signed_error']] for z in [compare(x,target) for x in imgs]])
        print(scene,np.mean(r,0).round(6).tolist(), 'rpp',int(rays)/size**2)
if __name__=="__main__":inspect(sys.argv[1],*map(int,sys.argv[2:]))
