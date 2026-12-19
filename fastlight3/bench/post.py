"""Exploratory tests of later methods. The original benchmark stays intact."""
import argparse
import csv
from pathlib import Path
import torch
from .evaluate import SCENES, inputs, load_tensor, comparison, write_csv, write_json, digest, save
from .analyze import analyze
from ..reconstruct import Reconstructor
from ..detail import Detail,pack
from .oidn import OIDN


def gather(path):
    with path.open() as f:return list(csv.DictReader(f))


@torch.no_grad()
def post(args,spp):
    denoiser=OIDN()
    source=args.root/str(spp)
    out=args.root/"extension"/str(spp)
    out.mkdir(exist_ok=True,parents=True)
    base=gather(source/"trials.csv")+gather(args.root/"additional"/str(spp)/"trials.csv")
    capture=args.capture/("hold" if spp==192 else "hold48")
    paths={"quality_edit":args.manual/"quality-dampen.pt","live_edit":args.manual/"live-dampen.pt",
           "detail":args.detail}
    edits={k:Reconstructor(k.split("_")[0],p) for k,p in paths.items() if k.endswith("_edit")}
    network=Detail().eval()
    network.load_state_dict(torch.load(args.detail,map_location="cpu",weights_only=True))
    network=network.cuda().to(memory_format=torch.channels_last)
    write_json(out/"weights.json",{k:digest(p)for k,p in paths.items()})
    rows=[]
    try:
        for scene in SCENES:
            folder=capture/scene
            refroot=args.capture/"hold"/scene
            refs=tuple(load_tensor(refroot/f"ref{i}.npy").cpu().numpy()for i in range(2))
            ref=(refs[0]+refs[1])*.5
            for trial in range(12 if spp==192 else 6):
                a,b,c,split=inputs(folder,trial)
                outputs={k:net(a,b)for k,net in edits.items()}
                x=pack(split,b,denoiser(a))
                with torch.autocast("cuda",dtype=torch.float16):
                    outputs["detail"]=network(x)[0].permute(1,2,0)
                for k,image in outputs.items():
                    im=image.contiguous().cpu().numpy()
                    if trial==0:save(out/"images"/scene/k,im)
                    rows.append(dict(scene=scene,trial=trial,spp=str(spp),method=k,**comparison(ref,im,refs)))
            write_csv(out/"trials.csv",rows)
            print(scene,"complete",flush=True)
    finally:denoiser.close()
    report=analyze(base+rows,candidates=tuple(paths))
    write_json(out/"summary.json",report)
    for k in paths:
        for m in ("iicv","quality","live","oidn_pt","optix_pt"):
            d=report["ratios"][k][m]
            print(spp,k,m,*(f"{s} {d[s]['ratio']:.6f} ({d[s]['wins']})" for s in ("relmse","flip","mse")),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("outputs/fastlight3"))
    p.add_argument("--capture",type=Path,default=Path("../data"))
    p.add_argument("--manual",type=Path,default=Path("../models/manual"))
    p.add_argument("--detail",type=Path,default=Path("../models/detail/step-15000.pt"))
    args=p.parse_args()
    for spp in (192,48):post(args,spp)
