import sys,time
from fastlight3.bench.train2 import *
from fastlight3.bench.data import scores, text_scores
from fastlight_rt.oidn import Denoiser
from fastlight3.bench.iicv import IICV
from metrics import compare,display
import cupy as cp
from PIL import Image

def calc(model, label, count=4, data='../data/tune/',save=False,variant="full"):
 a,b,r=read(data+label,0)
 h,w,_=a.shape
 f=cp.empty((h,w,3),cp.float32)
 out=cp.empty_like(f)
 dn=Denoiser(f,None,None,out, clean_aux=False)
 res=[]
 with IICV(h,w) as base, t.no_grad():
    for j in range(count):
        a,b,r=read(data+label,j)
        xx=base.run(*base.prepare(a,b))
        a2=read(data+label,(j+1)%12)[0]
        pt=(a+a2)*.5
        cp.copyto(f,cp.from_dlpack(pt))
        dn.run()
        oid=t.from_dlpack(out).clone()
        z=pack(a.permute(2,0,1)[None],b.permute(0,3,1,2)[None],variant).contiguous(memory_format=FMT)
        with t.autocast('cuda',dtype=t.float16):
            y=model(z)[0].permute(1,2,0)
        res.append(t.stack([scores(a0,r) for a0 in [xx,oid,y]]))
        if save and j==0:
            stack=[pt,xx,oid,y,r]
            scale=r.quantile(.85)
            rgb=np.concatenate([display((t0/scale).cpu().numpy()) for t0 in stack],axis=1)
            arr=np.concatenate([((t0-r).abs()/(r+.07)).cpu().numpy() for t0 in stack],axis=1)
            chart=np.concatenate([rgb,np.minimum(arr**.65,1)],axis=0)
            Image.fromarray((255*chart).astype(np.uint8)).save('../v2-'+label+'.png')
 dn.close()
 print(label,'IICV/OIDN/ours')
 for v in t.stack(res).mean(0):print(text_scores(v))

if __name__=='__main__':
 net=Model(int(sys.argv[2])).cuda().to(memory_format=FMT)
 net.load_state_dict(t.load(sys.argv[1], map_location='cuda',weights_only=True))
 for lab in VAL+TRAIN:calc(net,lab,4,save=True)
