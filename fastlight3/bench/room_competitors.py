"""Third-party denoisers on the same bidirectional room integrator."""
from pathlib import Path
import argparse
import cupy as cp
import torch
import numpy as np
from engine import SCENES
from metrics import compare,get_ref,save
from fastlight_rt.oidn import Denoiser
from .optix import Optix
from .oidn import OIDN
from .evaluate import write_csv,write_json
from .rooms import SEEDS
from ..preview import Samples, DEFAULT_PROFILE
from ..reconstruct import Reconstructor
from ..surface import refine


def aux(hits,size):
    h=hits.view(size,size,14)
    kind=h[...,13].view(torch.int32)[...,None]
    albedo=torch.where(kind==2,1.,h[...,6:9])
    normal=h[...,3:6].contiguous()
    return albedo.contiguous(),normal


class Guided:
    def __init__(self,albedo,normal):
        self.a=cp.from_dlpack(albedo)
        self.n=cp.from_dlpack(normal)
        self.x=cp.empty_like(self.a)
        self.y=cp.empty_like(self.a)
        self.d=Denoiser(self.x,self.a,self.n,self.y,quality="high",clean_aux=True)
    def __call__(self,x):
        cp.copyto(self.x,cp.from_dlpack(x.contiguous()))
        self.d.run()
        return torch.from_dlpack(self.y).clone()
    def close(self):
        self.d.close()


@torch.no_grad()
def run(args):
    sampler=Samples(args.size,args.spp,profile=DEFAULT_PROFILE)
    model=Reconstructor("live")
    optix=Optix(args.size,args.size)
    oidn=OIDN()
    rows=[]
    args.out.mkdir(exist_ok=True,parents=True)
    try:
        for state,scene in enumerate(SCENES):
            ref=get_ref(scene,args.size)
            g=None
            try:
                for seed in args.seeds:
                    for frame in range(16,16+args.frames):
                        a,b,n=sampler.trace(state,seed,frame)
                        x,z,m=sampler.trace(state,seed,frame,independent=True)
                        if not torch.equal(a,x):raise AssertionError("First half changed")
                        if g is None:g=Guided(*aux(sampler.hits,args.size))
                        raw=(a+b.mean(0))*.5
                        full=(x+z.mean(0))*.5
                        results={
                            "live":refine(a,b,model(a,b),sampler.hits),
                            "oidn_mixed":oidn(raw),"oidn_guided_mixed":g(raw),
                            "oidn_a":oidn(a),"oidn_guided_a":g(a),
                            "oidn_independent":oidn(full),"oidn_guided_independent":g(full),
                            "optix_independent":optix(full)
                        }
                        for k,r in results.items():
                            y=r.cpu().numpy()
                            nr=m if k.endswith("independent") else n
                            if frame==16 and seed==args.seeds[0]:
                                save(args.out/"images"/scene/k,y)
                            rows.append(dict(scene=scene,seed=seed,frame=frame+1,method=k,
                                    rays_traced=int(nr),spp=args.spp,**compare(y,ref,flip=not args.quick)))
                    print("complete",scene,seed,flush=True)
                    write_csv(args.out/"frames.csv",rows)
            finally:
                if g is not None:g.close()
            for k in results:
                vals=[r for r in rows if r["scene"]==scene and r["method"]==k]
                print(k,*[round(float(np.mean([r[s]for r in vals])),7) for s in (["relmse"] if args.quick else ["relmse","flip"])])
    finally:oidn.close()
    metrics=["relmse","mse","signed_error","rays_traced"]
    if not args.quick:metrics.append("flip")
    summary={scene:{
        k:{s:float(np.mean([r[s]for r in rows if r["method"]==k and r["scene"]==scene]))for s in metrics}
        for k in results}for scene in SCENES}
    write_json(args.out/"summary.json",summary)
    for k in results:
        print("live /",k,*[round(float(np.exp(np.mean([np.log(v["live"][s]/v[k][s])for v in summary.values()]))),4)
                           for s in metrics if s!="signed_error"])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--size",type=int,default=512)
    ap.add_argument("--spp",type=int,default=8)
    ap.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    ap.add_argument("--frames",type=int,default=8)
    ap.add_argument("--quick",action="store_true")
    ap.add_argument("--out",type=Path,default=Path("outputs/fastlight3/room-competitors"))
    run(ap.parse_args())
