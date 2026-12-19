"""Paired statistics. The scene, not the pixel, is the unit of resampling."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

SCORES=("relmse","flip","mse","mae","signed_error","half0","half1")


def paired(x,y,draws):
    x,y=np.array(x,dtype=np.float64),np.array(y,dtype=np.float64)
    if (x<=0).any() or (y<=0).any():
        raise ValueError("Ratios require positive scores")
    z=np.log(x/y)
    lower,upper=np.exp(np.quantile(z[draws].mean(1),(.025,.975)))
    return dict(ratio=float(np.exp(z.mean())),lo=float(lower),hi=float(upper),
                wins=int(np.sum(x<y)),ties=int(np.sum(x==y)),n=len(z),
                per_scene=np.exp(z).tolist())


def analyze(rows,seed=93071,candidates=("quality","live")):
    scenes=list(dict.fromkeys(r["scene"] for r in rows))
    methods=list(dict.fromkeys(r["method"] for r in rows))
    all_trials={int(r["trial"]) for r in rows}
    if len({r["spp"] for r in rows})!=1:
        raise ValueError("Do not pool budgets")
    results={}
    for name in scenes:
        table={}
        results[name]=table
        for k in methods:
            subset=[r for r in rows if r["scene"]==name and r["method"]==k]
            if {int(r["trial"]) for r in subset}!=all_trials or len(subset)!=len(all_trials):
                raise ValueError(f"Incomplete or duplicated pairs for {name}, {k}")
            table[k]={s:float(np.mean([float(r[s]) for r in subset])) for s in SCORES}
    scores=lambda k,s:[results[n][k][s] for n in scenes]
    draws=np.random.default_rng(seed).integers(0,len(scenes),size=(20000,len(scenes)))
    ratios={}
    for k in candidates:
        if k not in methods: continue
        ratios[k]={}
        for other in methods:
            if k==other: continue
            ratios[k][other]={s:paired(scores(k,s),scores(other,s),draws) for s in SCORES if s!="signed_error"}
    return dict(spp=int(rows[0]["spp"]),trials=len(all_trials),scenes=scenes,methods=methods,
                means=results,ratios=ratios)


def summarize(folder):
    folder=Path(folder)
    with (folder/"trials.csv").open(encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    report=analyze(rows)
    (folder/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    with (folder/"scene-means.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=["scene","method","spp",*SCORES])
        writer.writeheader()
        for n,methods in report["means"].items():
            for m,d in methods.items():
                writer.writerow(dict(scene=n,method=m,spp=report["spp"],**d))
    for k,summary in report["ratios"]["quality"].items():
        for s in ("relmse","flip"):
            t=summary[s]
            print(f"Quality / {k:9} {s:8} {t['ratio']:.5f} [{t['lo']:.5f}, {t['hi']:.5f}] wins {t['wins']}/{t['n']}")


if __name__=="__main__":
    summarize(sys.argv[1])
