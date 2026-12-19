import sys,itertools,torch as t,cupy as cp
from fastlight3.bench.data import read,scores
from pathlib import Path
from proto import launch as launch0
import proto
proto.module=cp.RawModule(code=Path('trial.cu').read_text())
class Pair:
 def __init__(self,a,p):
  self.a=a
  self.h,self.w,_=a.shape
  self.n=self.w*self.h
  self.d=t.empty(4,self.n,4,device='cuda')
  launch0('pilot',self.n,p,self.d,self.n,12)
 def run(self,rad=4,v=.25,m=3.,shrink=1.,sp=.06,mix=1.,bias=-.5,sym=.0,mode=0.,cscale=0.):
  o=t.empty_like(self.a)
  launch0('patch',self.n,self.a,self.d,o,self.w,self.h,rad,*map(float,(v,m,shrink,sp,mix,bias,sym,mode,cscale)))
  return o
def sweep(grid,count=3,names=['veach-mis','bathroom','classroom'],root='../data/tune/',first=0):
 results=[]
 for label in names:
  res=[]
  for i in range(first,first+count):
   a,p,r=read(root+label,i)
   pair=Pair(a,p)
   res.append(t.stack([scores(pair.run(*args),r) for args in grid]))
  mat=t.stack(res).mean(0).cpu()
  results.append(mat)
  order=mat[:,0].argsort()
  print(label,'top2')
  for i in order[:2]: print(grid[int(i)], [round(v,7) for v in mat[i].tolist()])
 mat=t.stack(results)
 order=(mat[:,:,0]/mat[:,:,0].min(1).values[:,None]).mean(0).argsort()
 for i in order[:4]:print(grid[int(i)],[round(v,7) for v in mat[:,i,0].tolist()])
 return mat
if __name__=='__main__':
 grid=list(itertools.product([3,6],[.04,.12,.35,.7],[0.,10.,50.],[0.,1.,2.,10.],[.05],[1.],[-.5],[0.,.15,1.]))
 sweep(grid,4)
