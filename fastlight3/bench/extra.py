"""Additional single-frame denoisers. Results kept separate from PROTOCOL."""
from pathlib import Path
import argparse
import csv
import json
import torch
from .evaluate import SCENES, comparison, inputs, load_tensor, write_csv, write_json, save
from .analyze import analyze
from .optix import Optix
from .oidn import OIDN


@torch.no_grad()
def collect(args):
    root=args.root/str(args.spp)
    meta=json.loads((root/"summary.json").read_text())
    out=args.root/"additional"/str(args.spp)
    out.mkdir(parents=True,exist_ok=True)
    with (root/"trials.csv").open() as f:
        orig=list(csv.DictReader(f))
    rows=[]
    for scene in SCENES:
        folder=args.capture/scene
        refroot=args.references/scene
        ref0,ref1=(load_tensor(refroot/f"ref{i}.npy").cpu().numpy() for i in range(2))
        ref=(ref0+ref1)*.5
        optix=Optix(*ref.shape[:2])
        oidn=OIDN()
        try:
            for i in range(meta["trials"]):
                a,b,c,_=inputs(folder,i)
                methods={"optix_pt":optix((a+c)*.5),"optix_mix":optix((a+b.mean(0))*.5),
                         "optix_a":optix(a),"oidn_a":oidn(a)}
                for name,y in methods.items():
                    x=y.cpu().numpy()
                    if i==0:
                        save(out/"images"/scene/name,x)
                    scores=comparison(ref,x,(ref0,ref1))
                    rows.append(dict(scene=scene,trial=i,spp=str(args.spp),method=name,**scores))
        finally:
            oidn.close()
        print(scene,"done",flush=True)
        write_csv(out/"trials.csv",rows)
    report=analyze(orig+rows)
    write_json(out/"summary.json",report)
    for k in ("quality","live"):
        for name in methods:
            ratio=report["ratios"][k][name]
            print(k,name,*(f"{m} {ratio[m]['ratio']:.4f} ({ratio[m]['wins']}/9)" for m in ("relmse","flip","mse")))

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path("outputs/fastlight3"))
    ap.add_argument('--references',type=Path,default=Path("../data/hold"))
    ap.add_argument('--capture',type=Path,default=Path("../data/hold"))
    ap.add_argument('--spp',type=int,choices=(192,48),default=192)
    collect(ap.parse_args())
