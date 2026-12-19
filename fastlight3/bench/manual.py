"""Explicit edits to the stored tensors. No gradient steps or online adaptation.

The independent validation views are evaluated before choosing a preset.
The source weights are never overwritten.
"""
import argparse
import csv
from pathlib import Path
from statistics import mean, geometric_mean

import numpy as np
import torch as t

from ..reconstruct import ROOT, Reconstructor, measure, _prepare, _decode, _up
from .data import read
from .fit_live import VAL
from .evaluate import write_csv, write_json, digest

# (softmax logit multiplier, shifts to the eight logits,
#  scales on signed difference, noise, and spatial residuals,
#  amount of tied RGB residual coefficients, change in perceived variance)
Z=(0.,)*8
RECIPES={
    "original":(1.,Z,(1.,1.,1.),0.,1.),
    "smooth":(1.,(.32,.18,-.16,-.20,-.12,-.20,-.20,0.),(1.,.95,.85),0.,1.),
    "detail":(1.,(-.15,-.08,.24,.26,.04,0.,0.,0.),(1.,1.,1.1),0.,1.),
    "soft":(.90,Z,(1.,1.,1.),0.,1.),
    "hard":(1.12,Z,(1.,1.,1.),0.,1.),
    "neutral":(1.,Z,(1.,1.,1.),1.,1.),
    "texture":(1.,Z,(1.,1.,.72),0.,1.),
    "dampen":(1.,Z,(.97,.9,.9),0.,1.),
    "variance":(1.,Z,(1.,1.,1.),0.,1.18),
    "wide":(1.,(.18,0.,0.,0.,0.,0.,0.,0.),(1.,1.,1.),0.,1.),
    "conservative":(1.06,(.07,.04,-.02,-.03,-.03,-.03,-.03,0.),(1.,.99,.96),.55,1.045),
}


def edit(state,recipe):
    edited={k:w.detach().clone() for k,w in state.items()}
    scale,shift,triple,tie,uncertainty=RECIPES[recipe]
    # Last convolution. The first eight output planes are the mixture logits.
    for key in ("last.2.weight","last.2.bias"):
        w=edited[key]
        w[:8].mul_(scale)
        for i,f in zip((8,11,14),triple):
            chunk=w[i:i+3]
            if tie:
                chunk.lerp_(chunk.mean(0,keepdim=True),tie)
            chunk.mul_(f)
    edited["last.2.bias"][:8].add_(t.tensor(shift))
    # Input feature 38 is normalized standard deviation. Do not change the
    # absolute intensity channel (39) or the two support weights (36, 37).
    edited["first.0.0.weight"][:,38].mul_(uncertainty)
    return edited


def stage(profile,out,recipes):
    source=ROOT/(profile+".pt")
    state=t.load(source,map_location="cpu",weights_only=True)
    out.mkdir(parents=True,exist_ok=True)
    report={}
    for name in recipes:
        file=out/f"{profile}-{name}.pt"
        if file.resolve()==source.resolve():raise ValueError("Refusing to edit source")
        new=edit(state,name)
        changed={k:int((w!=state[k]).sum()) for k,w in new.items() if not t.equal(w,state[k])}
        if name=="original":
            assert not changed
            file=source
        else:
            if not changed:raise AssertionError("No weight changes")
            t.save(new,file)
        report[name]={"sha256":digest(file),"changed":changed,"recipe":RECIPES[name]}
    write_json(out/f"{profile}.json",report)


@t.no_grad()
def validate(args):
    results=[]
    for profile in args.profiles:
        stage(profile,args.out,args.recipes)
        nets={name:Reconstructor(profile,None if name=="original" else args.out/f"{profile}-{name}.pt")
                for name in args.recipes}
        for scene in VAL:
            for stream,spp in (("split",192),("split48",48),("low",8)):
                for i in range(args.count):
                    a,b,r=read(args.data/stream/scene,i,args.data/"tune",4 if spp==8 else 12)
                    data=measure(a,b)
                    f,s=_prepare(data)
                    for name,model in nets.items():
                        x=_decode(data,s,model.model.network(f,up=_up))
                        diff=x.double()-r
                        tone=((x/(1+x)).sqrt()-(r/(1+r)).sqrt()).abs().mean()
                        q=t.stack([(diff.square()/(r.square()+.01)).mean(),diff.abs().mean(),
                                   diff.square().mean(),diff.mean(),tone])
                        if not t.isfinite(q).all():raise FloatingPointError(name)
                        relma,mae,mse,bias,tm=q.tolist()
                        results.append(dict(profile=profile,scene=scene,spp=spp,trial=i,recipe=name,
                                  relmse=relma,mae=mae,mse=mse,bias=bias,tone=tm))
        write_csv(args.out/"validation.csv",results)
        for name in args.recipes:
            values=[]
            for metric in ("relmse","tone","mae"):
                for spp in (192,48,8):
                    def err(scene,recipe):
                        return mean(x[metric]for x in results if x["profile"]==profile and x["spp"]==spp
                                    and x["scene"]==scene and x["recipe"]==recipe)
                    values.append(round(geometric_mean(err(k,name)/err(k,"original")for k in VAL),5))
            print(profile,name,"relative MSE",*values[:3],"tone",*values[3:6],"MAE",*values[6:],flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=Path("../models/manual"))
    ap.add_argument("--data",type=Path,default=Path("../data"))
    ap.add_argument("--profiles",nargs="+",default=["live","quality"])
    ap.add_argument("--recipes",nargs="+",default=list(RECIPES),choices=list(RECIPES))
    ap.add_argument("--count",type=int,default=6)
    validate(ap.parse_args())
