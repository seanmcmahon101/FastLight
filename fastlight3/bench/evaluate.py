"""Score one fixed gallery capture. See PROTOCOL.md before running."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from metrics import compare, save

from ..reconstruct import ROOT, Reconstructor
from .iduw import IDUW
from .iicv import IICV
from .oidn import OIDN

SCENES=("veach-bidir","veach-ajar","bathroom2","bedroom","dining-room",
        "kitchen","living-room","living-room-2","staircase")
METHODS=("quality","iicv","iduw","oidn_pt","oidn_mix","live","means","moments","pt","mix")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_tensor(path):
    v=np.load(path,allow_pickle=False)
    if v.ndim!=3 or v.shape[-1]!=3 or v.dtype!=np.float32 or not np.isfinite(v).all() or v.min()<0:
        raise ValueError(f"Invalid RGB input {path}")
    return torch.from_numpy(v).cuda()


def inputs(root,trial):
    prefix=f"{trial:03d}-"
    def read(k):
        return load_tensor(root/(prefix+k+".npy"))
    a,c=read("a"),read("c")
    split=torch.stack([read(f"a{i}") for i in range(4)])
    torch.testing.assert_close(split.mean(0),a,atol=1.e-6,rtol=1.e-6)
    b=torch.stack([read(f"b{i:02d}") for i in range(12)])
    if a.shape!=c.shape or b.shape[1:]!=a.shape:
        raise ValueError(f"Incompatible inputs {root}")
    return a,b,c,split


def methods(weights,primary=False):
    nets={}
    for name in ("quality","live","means","moments"):
        if primary and name in ("means","moments"):
            continue
        profile="live" if name=="live" else "quality"
        variant="full" if name in ("quality","live") else name
        nets[name]=Reconstructor(profile,Path(weights)/f"{name}.pt",variant=variant)
    return nets


def comparison(ref,img,halves):
    metrics=compare(img,ref)
    x=img.astype(np.float64)
    metrics["mae"]=float(np.abs(x-ref).mean())
    for i,y in enumerate(halves):
        metrics[f"half{i}"]=float(np.mean(np.square(x-y)/(.01+y.astype(np.float64)**2)))
    return metrics


def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def write_csv(path,rows):
    with path.open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def record(root):
    file=root/"nonfinite.jsonl"
    return [json.loads(x) for x in file.read_text().splitlines()] if file.exists() else []


@torch.no_grad()
def score_scene(args,scene,nets):
    folder=args.capture/scene
    refroot=args.references/scene
    meta=json.loads((folder/"config.json").read_text())
    config=json.loads((refroot/"config.json").read_text())
    spp=meta["groups"]*2*meta["group_spp"]
    h,w=meta["height"],meta["width"]
    if not args.pilot:
        for k in ("height","width","limit","name","mitsuba","block"):
            if meta[k]!=config[k]:
                raise ValueError(f"Capture and reference disagree on {k} for {scene}")
        if (spp,args.count,meta["seed"]) not in ((192,12,20261219),(48,6,20261220)):
            raise ValueError(f"Unexpected sampling protocol, {scene}")
        if config["ref_spp"]!=32768 or config["seed"]!=20261219 or max(h,w)!=512 or meta["groups"]!=12 or meta["block"]!=8 or config.get("ref_namespace")!=1:
            raise ValueError(f"Unexpected reference protocol, {scene}")
    if args.count<=1:
        raise ValueError("Need multiple trials to estimate variance")
    ref0,ref1=(load_tensor(refroot/f"ref{i}.npy").cpu().numpy() for i in range(2))
    ref=(ref0+ref1)*.5
    if ref.shape!=(h,w,3):
        raise ValueError("Reference shape")
    out=args.out/"images"/scene
    save(out/"reference",ref)
    denom=.01+ref.astype(np.float64)**2
    noise=((ref0.astype(np.float64)-ref1)**2)*.25
    info=dict(capture=meta,reference=config,nonfinite=record(folder),
              reference_nonfinite=record(refroot) if refroot!=folder else [],
              ref_floor=float((noise/denom).mean()),ref_mse=float(noise.mean()))
    stats=[]
    running_mean={}
    sum_sq={}
    den=OIDN()
    iduw=IDUW(spp)
    try:
        with IICV(h,w) as iicv:
            for i in range(args.count):
                a,b,c,split=inputs(folder,i)
                if a.shape!=(h,w,3):
                    raise ValueError("Image shape")
                pt=(a+c)*.5
                mix=(a+b.mean(0))*.5
                iv=iicv.prepare(a,b)
                uv=iduw.prepare(split,b)
                imgs={"pt":pt,"mix":mix,
                      "iicv":iicv.run(*iv),
                      "iduw":iduw.run(*uv),
                      "oidn_pt":den(pt),"oidn_mix":den(mix)}
                if i==0:
                    # Stronger than comparing on synthetic buffers alone.
                    for name,bridge,ins in (("iicv",iicv,iv),("iduw",iduw,uv)):
                        host=bridge.original(*ins)
                        discrepancy=float((host-imgs[name]).abs().max())
                        info[name+"_max_abs"]=discrepancy
                        torch.testing.assert_close(host,imgs[name],atol=1e-6,rtol=1e-6)
                for name,net in nets.items():
                    imgs[name]=net(a,b)
                for name in METHODS:
                    if args.primary and name in ("means","moments"):continue
                    x=imgs[name].cpu().numpy()
                    if not np.isfinite(x).all():
                        raise FloatingPointError(f"Nonfinite {scene} {i} {name}")
                    if i==0:
                        save(out/name,x)
                        running_mean[name]=np.zeros_like(x,dtype=np.float64)
                        sum_sq[name]=np.zeros_like(x,dtype=np.float64)
                    delta=x-running_mean[name]
                    running_mean[name]+=delta/(i+1)
                    sum_sq[name]+=delta*(x-running_mean[name])
                    s=comparison(ref,x,(ref0,ref1))
                    stats.append(dict(scene=scene,trial=i,spp=spp,method=name,**s))
                print(f"{scene} {i+1:02}/{args.count}",flush=True)
    finally:
        den.close()
    bias=[]
    for name in running_mean:
        mean=running_mean[name]
        var=sum_sq[name]/(args.count-1)
        error=(mean-ref)**2
        # This is an empirical decomposition using an estimated denominator.
        # A corrected estimate can be negative, so deliberately do not clip.
        bias.append(dict(scene=scene,method=name,spp=spp,
             variance=float((var/denom).mean()),mean_relmse=float((error/denom).mean()),
             corrected_bias_sq=float(((error-var/args.count-noise)/denom).mean()),
             signed_error=float((mean-ref).mean()),
             luminance=float(mean.mean()),ref_luminance=float(ref.mean())))
    return stats,info,bias


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture",type=Path,default=Path("../data/hold"))
    ap.add_argument("--references",type=Path,default=Path("../data/hold"))
    ap.add_argument("--out",type=Path,default=Path("outputs/fastlight3/192"))
    ap.add_argument("--weights",type=Path,default=ROOT)
    ap.add_argument("--count",type=int,default=12)
    ap.add_argument("--pilot",nargs="+",help="Use a separate pair of development captures for a smoke test.")
    ap.add_argument("--primary",action="store_true",help="Skip the two retrained controls for a replication of the main study")
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    nets=methods(args.weights,args.primary)
    rows=[]
    bias=[]
    report=dict(primary_only=args.primary,pilot=bool(args.pilot),gpu=torch.cuda.get_device_name(),torch=torch.__version__,
                cuda=torch.version.cuda,weights={k:digest(args.weights/(k+".pt")) for k in nets},
                scenes={})
    for scene in (args.pilot or SCENES):
        scores,info,parts=score_scene(args,scene,nets)
        report["scenes"][scene]=info
        rows.extend(scores)
        bias.extend(parts)
        write_json(args.out/"environment.json",report)
        write_csv(args.out/"trials.csv",rows)
        write_csv(args.out/"components.csv",bias)
    from .analyze import summarize
    summarize(args.out)


if __name__=="__main__":
    main()
