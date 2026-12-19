from fastlight3.bench.evaluate import SCENES,inputs,methods
from fastlight3.reconstruct import ROOT
from pathlib import Path
import torch, numpy as np, csv, json
from metrics import compare
@torch.no_grad()
def check():
    nets=methods(ROOT)
    for folder,spp,count in [('hold',192,12),('hold48',48,6)]:
        repo=Path('outputs/fastlight3',str(spp))
        exact=0
        linears={}
        with (repo/'trials.csv').open() as f:
            for row in csv.DictReader(f):
                linears[row['scene'],int(row['trial']),row['method']]=[float(row[k])for k in ('relmse','mse','signed_error')]
        for scene in SCENES:
            ref=np.load(repo/'images'/scene/'reference.npy')
            for i in range(count):
                a,b,_,_=inputs(Path('../data',folder,scene),i)
                for name,net in nets.items():
                    x=net(a,b).cpu().numpy()
                    got=list(compare(x,ref,flip=False).values())
                    if i==0:np.testing.assert_array_equal(x,np.load(repo/'images'/scene/(name+'.npy')))
                    if got!=linears[scene,i,name]:raise AssertionError((scene,i,name,got,linears[scene,i,name]))
                    exact+=1
            print(spp,scene,exact,'exact',flush=True)
check()
