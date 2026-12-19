"""Float buffers and benchmark metrics. Scores are computed on linear RGB."""
from pathlib import Path
import numpy as np
import torch

def read(d, i=0, reference_root=None, groups=12):
    def load(tag):
        return np.load(Path(d,tag+".npy"))
    a = load(f"{i:03d}-a")
    parts = np.stack([load(f"{i:03d}-b{g:02d}") for g in range(groups)])
    ref_path=Path(reference_root, Path(d).name) if reference_root else Path(d)
    ref=(np.load(ref_path/"ref0.npy")+np.load(ref_path/"ref1.npy"))*.5
    return tuple(torch.from_numpy(x).cuda() for x in (a,parts,ref))


@torch.no_grad()
def scores(image,ref):
    diff = image - ref
    mse = diff.square()
    return torch.stack(((mse / (.01 + ref.square())).mean(),
                        diff.abs().mean(),mse.mean(),diff.mean()))


def text_scores(x):
    return ' '.join(f'{float(t):.5g}' for t in x)


def baselines(root, count):
    from .iicv import IICV
    for d in sorted(Path(root).iterdir()):
        if not (d / "ref1.npy").exists():
            continue
        a,b,r = read(d)
        res = []
        with IICV(*a.shape[:2]) as base:
            for i in range(count):
                a,b,r = read(d, i)
                x = base.run(*base.prepare(a,b))
                pt = (a + read(d, (i+1)%count)[0])*.5
                res.append(torch.stack([scores(t, r) for t in (a,b.mean(0),(a+b.mean(0))*.5,pt,x)]))
        v = torch.stack(res).mean(0)
        print(d.name, "relMSE,MAE,MSE,mean error")
        for k,y in zip(('A','B','mix','pt','IICV'),v):
            print(' ',k,text_scores(y))


if __name__=="__main__":
    import sys
    baselines(sys.argv[1],int(sys.argv[2]))
