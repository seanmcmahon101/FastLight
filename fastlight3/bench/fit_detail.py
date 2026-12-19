"""Train a two-stream contrast model using RGB only, no hold-out scenes."""
import argparse, random, time, math, itertools
from pathlib import Path
import torch as t
from torch.nn import functional as F
import numpy as np
from .evaluate import inputs, load_tensor
from .fit_live import TRAIN, VAL
from .oidn import OIDN
from ..reconstruct import Reconstructor
from ..detail import Detail,pack,as_nchw

FMT=t.channels_last

def examples(args):
    base=Path(args.data)
    oidn=OIDN()
    live=Reconstructor("live")
    val={}
    sets=[]
    try:
        for scene in VAL+TRAIN:
            d=base/"tune"/scene
            ref=as_nchw(((load_tensor(d/"ref0.npy")+load_tensor(d/"ref1.npy"))*.5)[None])
            for folder in args.budgets:
                root=base/folder/scene
                count=4 if scene in VAL else min(args.count,6 if folder=="split48" else 10)
                for i in range(count):
                    a,b,c,split=inputs(root,i)
                    prior=oidn(a) if args.prior=="oidn" else live(a,b)
                    x=pack(split,b,prior)
                    item=t.cat([x,ref],1).contiguous(memory_format=FMT)
                    if scene in VAL:
                        def score(y):
                            return float(((as_nchw(y[None])-ref).square()/(ref.square()+.01)).mean())
                        tag=scene+"_"+folder
                        val.setdefault(tag,[]).append(item)
                        if i==0:
                            print(tag,"first",*[round(score(y),7)for y in (prior,live(a,b),oidn((a+c)*.5))])
                    else:
                        sets.append(item)
    finally:
        oidn.close()
    return sets,val


def objective(out,r,step):
    # Robust, with a growing penalty for isolated high relative errors.
    diff=(out-r)*t.rsqrt(r.square()+.01)
    q=diff.square()
    v=(t.sqrt(q+.00004)+.29*t.log1p(24*q)).mean()
    ramp=min(1., step/3000.)
    v=v+(1.9*ramp+.1)*(q/(1+.35*q)).mean()
    def tone(x):return (x/(1+x)+.001).sqrt()
    z=tone(out)-tone(r)
    for k,w in ((1,.75),(3,1.5),(7,1.35)):
        v=v+w*t.sqrt(1e-6+F.avg_pool2d(z,k,stride=max(1,k//2)).square()).mean()
    return v


def fit(args):
    start=time.perf_counter()
    random.seed(args.seed)
    t.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out.mkdir(parents=True,exist_ok=True)
    net=Detail(args.width).cuda().to(memory_format=FMT)
    if args.resume:
        net.load_state_dict(t.load(args.resume,weights_only=True,map_location="cpu"))
    opt=t.optim.AdamW(net.parameters(),lr=args.lr,betas=(.9,.995),weight_decay=.002,fused=True)
    print(args,sum(p.numel()for p in net.parameters()))
    sets,val=examples(args)
    print("loaded",len(sets),round(time.perf_counter()-start,1),t.cuda.memory_allocated()//10**6)

    @t.no_grad()
    def validate():
        scores={}
        for k,tests in val.items():
            res=[]
            for z in tests:
                with t.autocast("cuda",dtype=t.float16):
                    x=net(z[:,:-3])
                y=z[:,-3:]
                res.append(t.stack([((x-y).square()/(y.square()+.01)).mean(),(x-y).abs().mean(),(x-y).mean()]))
            scores[k]=[round(float(v),7) for v in t.stack(res).mean(0)]
        return scores
    perms=[t.tensor([3*i+(j if i==7 else order[j]) for i in range(18) for j in range(3)],device="cuda")
           for order in itertools.permutations(range(3))]
    gains=t.tensor([1.]*21+[0.]*2+[1.]*16+[0.]*12+[1.]*3,device="cuda")[None,:,None,None]
    size=args.tile
    losses=[]
    for step in range(1,args.steps+1):
        crops=[]
        for i in range(args.batch):
            x=random.choice(sets)
            h,w=x.shape[-2:]
            iy=random.randrange(h-size+1)
            ix=random.randrange(w-size+1)
            crops.append(x[:,:,iy:iy+size,ix:ix+size])
        z=t.cat(crops,0)
        aug=random.randrange(8)
        if aug&1:z=z.flip(-1)
        if aug&2:z=z.transpose(-1,-2)
        if aug&4:z=z.flip(-2)
        z=t.index_select(z,1,random.choice(perms))
        z=z*(1+(t.empty(args.batch,1,1,1,device="cuda").uniform_(-1.1,1.1).exp()-1)*gains)
        z=z.contiguous(memory_format=FMT)
        opt.param_groups[0]["lr"]=args.lr*min(1.,step/80.)*(.065+.935*(1+math.cos(math.pi*step/args.steps))*.5)
        opt.zero_grad(set_to_none=True)
        with t.autocast("cuda",dtype=t.bfloat16):
            pred=net(z[:,:-3])
        loss=objective(pred[:,:,6:-6,6:-6],z[:,-3:,6:-6,6:-6],step)
        loss.backward()
        t.nn.utils.clip_grad_norm_(net.parameters(),.2)
        opt.step()
        losses.append(loss.detach())
        if step in (1,50) or step%args.interval==0 or step==args.steps:
            cost=t.stack(losses).mean().item()
            if not math.isfinite(cost):raise FloatingPointError(step)
            losses.clear()
            print(step,round(time.perf_counter()-start,1),round(cost,6),validate(),flush=True)
            if step>=args.interval or step==args.steps:t.save(net.state_dict(),args.out/f"step-{step}.pt")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("../data"))
    p.add_argument("--out",type=Path,default=Path("../models/detail"))
    p.add_argument("--resume",type=Path)
    p.add_argument("--budgets",nargs="+",default=["split","split48"])
    p.add_argument("--prior",choices=["oidn","live"],default="oidn")
    p.add_argument("--count",type=int,default=8)
    p.add_argument("--width",type=int,default=32)
    p.add_argument("--steps",type=int,default=15000)
    p.add_argument("--interval",type=int,default=1000)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--tile",type=int,default=64)
    p.add_argument("--seed",type=int,default=4301)
    p.add_argument("--lr",type=float,default=.0014)
    fit(p.parse_args())
