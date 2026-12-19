from fastlight3.bench.data import read, scores, text_scores
import torch as t
import numpy as np
from PIL import Image
import sys
from fastlight3.bench.iicv import IICV
from trial import Pair
from metrics import display
def look(label,a,p,r,y,gen=False):
 with IICV(*a.shape[:2]) as base:
  x=base.run(*base.prepare(a,p))
 z=p.mean(0)
 if gen:
  stack=[a,z,x,y,r]
  vmax=r.quantile(.8)
  rgb=np.concatenate([display((t0/vmax).cpu().numpy()) for t0 in stack],axis=1)
  arr=np.concatenate([((t0-r).abs()/(r+.07)).cpu().numpy() for t0 in stack],axis=1)
  out=np.concatenate([rgb,np.minimum(arr**.65,1)],axis=0)
  Image.fromarray((255*out).astype(np.uint8)).save('../'+label+'.png')
 print(label,'means',*(round(x0.mean().item(),4) for x0 in [a,z,x,y,r]))
 for k,img in zip(('A','B','IICV','ours'),(a,z,x,y)):
  er=((img-r)**2/(r*r+.01)).mean(2).flatten().sort().values
  print(k,text_scores(scores(img,r)), 'err from top 1/.1/.01%', [round((er[-int(len(er)*f):].sum()/er.sum()).item(),3) for f in [.01,.001,.0001]])
if __name__=='__main__':
 for name in ('veach-mis','bathroom','classroom'):
  a,p,r=read('../data/tune/'+name,0)
  y=Pair(a,p).run(6,.14,20.,2.,.05,1.,-.5,1.)
  look(name,a,p,r,y,True)
