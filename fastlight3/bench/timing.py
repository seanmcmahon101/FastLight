"""Post-process timing on supplied 1280 x 720 inputs. No reference scoring."""
import argparse
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from .evaluate import write_csv, write_json
from .iicv import IICV
from .oidn import OIDN
from ..reconstruct import Reconstructor


def read_case(folder,name):
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    root=Path(folder,"scenes",name+"_192spp")
    def read(key):
        file=root/f"{name}_96spp_{key}.exr"
        data=np.array(mi.Bitmap(str(file)),copy=True)
        return torch.tensor(data,device="cuda")
    return read("randImg"),read("corrImg"),torch.stack([read(f"corrImg{i}") for i in range(12)])


@torch.no_grad()
def bench(args):
    rows=[]
    rng=random.Random(args.seed)
    nets={k:Reconstructor(k) for k in ("quality","live")}
    for scene in ("bathroom","classroom"):
        a,b,parts=read_case(args.source,scene)
        h,w,_=a.shape
        if (h,w)!=(720,1280):raise ValueError("Expected 720p")
        mixed=.5*(a+b)
        oidn=OIDN()
        try:
            with IICV(h,w) as baseline:
                # IICV receives its prepared mean and float4 packing for free.
                # OIDN is supplied the mixed color, already averaged.
                # FastLight 3 starts from A and twelve shared groups.
                inp=baseline.prepare(a,parts,b)
                jobs={"iicv":lambda:baseline.run(*inp),
                      "quality":lambda:nets["quality"](a,parts),
                      "live":lambda:nets["live"](a,parts),
                      "oidn_mix":lambda:oidn(mixed)}
                for i in range(args.warmup+args.samples):
                    keys=list(jobs)
                    rng.shuffle(keys)
                    for order,key in enumerate(keys):
                        torch.cuda.synchronize()
                        t0=perf_counter()
                        img=jobs[key]()
                        torch.cuda.synchronize()
                        ms=(perf_counter()-t0)*1000
                        if i==0 and not torch.isfinite(img).all():
                            raise FloatingPointError(key)
                        del img
                        if i>=args.warmup:
                            rows.append(dict(scene=scene,method=key,trial=i-args.warmup,
                                             order=order,width=w,height=h,ms=ms))
        finally:
            oidn.close()
    args.out.mkdir(parents=True,exist_ok=True)
    write_csv(args.out/"timings.csv",rows)
    summary={"gpu":torch.cuda.get_device_name(),"warmup":args.warmup,"trials_per_scene":args.samples,
             "seed":args.seed,"unit":"ms","cases":{}}
    for case in ["bathroom","classroom","pooled"]:
        table={}
        for method in jobs:
            values=[r["ms"] for r in rows if r["method"]==method and (case=="pooled" or r["scene"]==case)]
            table[method]=dict(mean=float(np.mean(values)),median=float(np.median(values)),p95=float(np.percentile(values,95)))
        summary["cases"][case]=table
        print(case,table,flush=True)
    write_json(args.out/"timing-summary.json",summary)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,default=Path("../imperfect-cv"))
    ap.add_argument("--out",type=Path,default=Path("outputs/fastlight3"))
    ap.add_argument("--seed",type=int,default=12057)
    ap.add_argument("--warmup",type=int,default=16)
    ap.add_argument("--samples",type=int,default=40)
    bench(ap.parse_args())
