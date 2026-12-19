from fastlight3.reconstruct import Reconstructor
from fastlight3.preview import Renderer
from study import create
import numpy as np,torch
@torch.no_grad()
def run():
    x=Reconstructor("live")
    warm=Renderer('glossy',512,8,910301,model=x)
    for i in range(96):warm.render()
    for lab in ['glossy','hidden','dynamic','diffuse']:
        for c,profile in [(12,(100,4,65536,2,1)),(12,(6,4,65536,2,1)),(12,(5,4,32768,2,1)),(10,(4,4,32768,2,1)),(8,(4,2,32768,2,1)),(12,None)]:
            m=Renderer(lab,512,8,529336,model=x,candidates=c,profile=profile)
            for i in range(16):m.render()
            vals=[]
            for i in range(24):
                _,s=m.render()
                vals.append([s['total_ms'],s['inference_ms']])
            print(lab,c,profile,np.mean(vals,0).round(3),np.percentile(vals,95,0).round(3))
            del m
if __name__=='__main__':run()
