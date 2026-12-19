from fastlight3.preview import Renderer
from fastlight3.reconstruct import Reconstructor
from metrics import get_ref,compare,save
import numpy as np
import torch as t
from time import perf_counter

@t.no_grad()
def bench():
    model=Reconstructor('live')
    for lab in ('hidden','glossy','dynamic','diffuse'):
        ref=get_ref(lab,512)
        for k,c,profile,geo in [
            (8,12,None,False),(8,12,None,True),
            (8,12,(7,4,65536,2),True),
            (8,12,(100,4,65536,2,1),True),
            (8,12,(6,4,65536,2,1),True),
            (8,12,(5,4,32768,2,1),True),
            (8,10,(4,4,32768,2,1),True),
            (8,8,(4,2,32768,2,1),True),
            (8,12,(6,4,65536,0,1),True),
            (12,8,(5,3,32768,2,1),True),
        ]:
            r=Renderer(lab,512,k,927121,0,c,model,profile=profile,geometry=geo)
            records=[]
            for i in range(6):
                x,stats=r.render()
                q=compare(x,ref)
                if not i:save(f'../calib3/{lab}-{k}-{c}-{profile}-{geo}',x)
                records.append([q['relmse'],q['flip'],q['signed_error'],stats['rpp']])
            print(lab,k,c,profile,geo,' MSE,FLIP,signed,rpp ',np.round(np.mean(records,0),7))
if __name__=='__main__':bench()
