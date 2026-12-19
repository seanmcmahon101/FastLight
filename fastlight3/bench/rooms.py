"""Sustained RTX timings and independent post-hoc scoring of four rooms."""
import argparse
import csv
from pathlib import Path
import random

import numpy as np
import torch

from engine import SCENES
from metrics import get_ref, save, compare
from study import create, restart

from ..preview import Renderer
from ..reconstruct import Reconstructor
from .evaluate import write_csv, write_json

METHODS=("live","v2","matched","rgb","pt")
SEEDS=(3181711,3181712,3181713,3181714,3181715)


def frame_name(cache,d):
    return cache/f"{d['scene']}-{d['method']}-{d['seed']}-{d['frame']}.npy"


def collect(args):
    rng=random.Random(813579)
    net=Reconstructor("live")
    rows=[]
    order=[]
    args.cache.mkdir(parents=True,exist_ok=True)
    # The dynamic scene changes after frame 12, matching time_study.py.
    for label in SCENES:
        get_ref(label,512)
    for scene in SCENES:
        def make(k,seed):
            if k in ("v2","pt"):
                x=create("preview" if k=="v2" else "pt",512,8,12)
                return restart(x,scene,seed)
            return Renderer(scene,512,8,seed,switch=12,model=net,
                            matched=k in ("matched","rgb"),geometry=k!="rgb")
        # Warm the GPU and each implementation before interleaving full runs.
        for k in METHODS:
            run=make(k,62110)
            for _ in range(24):
                run.render()
            del run
        active=[]
        for seed in SEEDS:
            methods=list(METHODS)
            rng.shuffle(methods)
            for k in methods:
                run=make(k,seed)
                order.append((scene,seed,k))
                for frame in range(24):
                    image,stats=run.render()
                    if frame>=16:
                        row=dict(scene=scene,method=k,seed=seed,frame=frame+1,
                                 state=stats["state"],spp=stats["spp"],rpp=stats["rpp"],
                                 rays=stats["render_rays"],ms=stats["total_ms"],
                                 inference_ms=stats["inference_ms"],training_ms=stats["training_ms"])
                        if row["state"]!=scene:raise ValueError(row)
                        rows.append(row)
                        active.append((frame_name(args.cache,row),image))
                del run
        for file,image in active:
            np.save(file,image)
        del active
        print(scene,"timing complete",flush=True)
        write_csv(args.cache/"timing.csv",rows)
    write_json(args.out/"runs.json",dict(order=order,gpu=torch.cuda.get_device_name(),torch=torch.__version__,
              warmup=24,warmup_seed=62110,budget_ms=33.33,seeds=SEEDS))


def score(args):
    with (args.cache/"timing.csv").open(newline="") as f:
        rows=list(csv.DictReader(f))
    refs={scene:get_ref(scene,512) for scene in SCENES}
    if len(rows)!=len(METHODS)*len(SCENES)*len(SEEDS)*8:
        raise ValueError("Incomplete set of frames")
    counts={}
    for r in rows:
        x=np.load(frame_name(args.cache,r))
        r.update(compare(x,refs[r["scene"]]))
        if int(r["seed"])==SEEDS[0] and int(r["frame"])==17:
            save(args.out/"images"/r["scene"]/r["method"],x)
        if r["method"] in ("v2","matched","rgb"):
            key=r["scene"],r["seed"],r["frame"]
            history=counts.setdefault(key,r["rays"])
            if r["rays"]!=history:raise AssertionError(f"Paired ray counts differ at {key}")
    write_csv(args.out/"frames.csv",rows)
    result={}
    for scene in SCENES:
        save(args.out/"images"/scene/"reference",refs[scene])
        result[scene]={}
        for method in METHODS:
            subset=[r for r in rows if r["scene"]==scene and r["method"]==method]
            if len(subset)!=len(SEEDS)*8:raise AssertionError(scene)
            table={k:float(np.mean([float(r[k]) for r in subset])) for k in
                    ("ms","rpp","relmse","flip","signed_error","mse","inference_ms","training_ms")}
            table["p95"]=float(np.percentile([float(r["ms"]) for r in subset],95))
            table["pass"]=bool(table["ms"]<=33.33 and table["relmse"]<=.02 and table["flip"]<=.10)
            result[scene][method]=table
            print(scene,method,"mean,p95,rpp,rel,FLIP",*(round(table[k],6) for k in
                   ("ms","p95","rpp","relmse","flip")),table["pass"],flush=True)
    write_json(args.out/"summary.json",result)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=Path("outputs/fastlight3/rooms"))
    ap.add_argument("--cache",type=Path,default=Path("../rooms-frames"))
    ap.add_argument("--action",choices=("time","score","both"),default="both")
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if args.action!="score":collect(args)
    if args.action!="time":score(args)
