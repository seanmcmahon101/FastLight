import argparse
from fastlight3.fast import *
import importlib
from fastlight3.bench.data import read,scores
from fastlight_rt.oidn import Denoiser
from fastlight3.bench.iicv import IICV
from metrics import compare
import torch as t
from fastlight3.bench.train4 import VAL
from contextlib import nullcontext
def evaluate(fn,stream,labels=VAL,n=5,flip=True):
    groups=4 if stream=='low' else 12
    res=[]
    for label in labels:
        path=Path('../data',stream,label)
        def load(i):
            return read(path,i,'../data/tune',groups)
        a,b,r=load(0)
        h,w,_=a.shape
        f=cp.empty((h,w,3),cp.float32)
        out=cp.empty_like(f)
        dn=Denoiser(f,None,None,out, clean_aux=False)
        def oid(x):
            cp.copyto(f,cp.from_dlpack(x.contiguous()))
            dn.run()
            return t.from_dlpack(out).clone()
        with IICV(h,w) if groups==12 else nullcontext() as base,t.no_grad():
            scoreset=[]
            for j in range(n):
                a,b,r=load(j)
                a2=load((j+1)%12)[0] if stream=='tune' else t.from_numpy(np.load(path/f'{j:03d}-c.npy')).cuda()
                pt=(a+a2)*.5
                imgs={}
                if base:
                    imgs['iicv']=base.run(*base.prepare(a,b))
                imgs['oidn']=oid(pt)
                imgs['oidnAB']=oid((a+b.mean(0))*.5)
                for k,model in fn.items():
                    imgs[k]=model(a,b)
                s=[]
                for x in imgs.values():
                    v=scores(x,r).cpu().numpy()
                    s.append([v[0],v[1],v[2],v[3],compare(x.cpu().numpy(),r.cpu().numpy())['flip'] if flip else 0])
                scoreset.append(s)
        dn.close()
        mat=np.mean(scoreset,0)
        print(stream,label,' '.join([f'{k} {row[0]:.6f}/{row[4]:.5f}' for k,row in zip(imgs,mat)]),flush=True)
        res.append(mat)
    return np.stack(res)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument('model',nargs='+')
    ap.add_argument('--labels',nargs='+',default=VAL)
    ap.add_argument('--streams',nargs='+',default=['tune','mid','low'])
    ap.add_argument('--n',type=int,default=5)
    ap.add_argument('--no-flip',action='store_true')
    args=ap.parse_args()
    models={}
    for entry in args.model:
        v,width,epoch=entry.split(':')
        models[v]=Fast(f"../models/{v}/step-{epoch}.pt",int(width),importlib.import_module('fastlight3.'+v).Model)
    for stream in args.streams:
        evaluate(models,stream,args.labels,args.n,not args.no_flip)
