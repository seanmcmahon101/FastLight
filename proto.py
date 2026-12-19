import sys,itertools,torch as t,cupy as cp
from fastlight3.bench.data import read,scores
from pathlib import Path

src=r"""
__device__ float sq(float x){return x*x;}
__device__ float ss(float3 a){return a.x*a.x+a.y*a.y+a.z*a.z;}
__device__ float3 operator+(float3 a,float3 b){return make_float3(a.x+b.x,a.y+b.y,a.z+b.z);}
__device__ float3 operator-(float3 a,float3 b){return make_float3(a.x-b.x,a.y-b.y,a.z-b.z);}
__device__ float3 operator*(float3 a,float f){return make_float3(a.x*f,a.y*f,a.z*f);}

extern "C" __global__ void pilot(const float3 *parts,float4 *desc,float3 *means,int n,int k){
 int p=blockIdx.x*blockDim.x+threadIdx.x;
 if(p>=n) return;
 float3 m=make_float3(0,0,0);
 float l[12];
 float e=0;
 for(int j=0;j<k;j++) {
  float3 v=parts[j*n+p];
  l[j]=(v.x+v.y+v.z)*(1.f/3.f);
  m=m+v;
  e+=ss(v);
 }
 m=m*(1.f/k);means[p]=m;
 float mu=(m.x+m.y+m.z)/3.f;
 float var=fmaxf(1e-7f,e/k-ss(m));
 desc[0*n+p]=make_float4(m.x,m.y,m.z,var);
 for(int j=0;j<3;j++) {
   float4 acc=make_float4(0,0,0,0);
   if(j*4<k) acc.x=l[4*j]-mu;
   if(j*4+1<k) acc.y=l[4*j+1]-mu;
   if(j*4+2<k) acc.z=l[4*j+2]-mu;
   if(j*4+3<k) acc.w=l[4*j+3]-mu;
   desc[(1+j)*n+p]=acc;
 }
}
extern "C" __global__ void patch(const float3 *a,const float3 *b,const float4 *attrs,float3 *out,
 int w,int h,int k,int rad,float vscale,float mscale,float shrink,float sp,float mix,int both){
 int p=blockIdx.x*blockDim.x+threadIdx.x;
 int n=w*h;
 if(p>=n)return;
 int x=p%w,y=p/w;
 float4 f=attrs[p];
 float3 mu=make_float3(f.x,f.y,f.z);
 float4 feats[3];
 for(int c=0;c<(k+3)/4;c++)feats[c]=attrs[(c+1)*n+p];
 float3 sum=make_float3(0,0,0);float wt=0,dmin=1000;
 float3 self=a[p]-b[p];
 for(int j=-rad;j<=rad;j++){
   if(y+j<0||y+j>=h) continue;
   for(int i=-rad;i<=rad;i++){
    if(x+i<0||x+i>=w)continue;
    int q=p+j*w+i;
    float4 fq=attrs[q]; float3 u=make_float3(fq.x,fq.y,fq.z);
    float vm=1.e-7f+.5f*(f.w+fq.w);
    float mm=1.e-6f+.5f*(ss(u)+ss(mu));
    float d=ss(mu-u);
    float v=0;
    if(vscale>0){
     for(int c=0;c<(k+3)/4;c++){
       float4 g=attrs[(c+1)*n+q],t=feats[c];
       v+=sq(t.x-g.x)+sq(t.y-g.y)+sq(t.z-g.z)+sq(t.w-g.w);
     }
     v*=3.f/k;
    }
    float dist=vscale*v/vm+mscale*d/mm;
    float penalty=sp*(i*i+j*j);
    float fx=__expf(-dist-penalty);
    if(p!=q)dmin=fminf(dmin,dist);
    float scale=1.f+mix*(sqrtf((ss(mu)+.0001f)/(ss(u)+.0001f))-1.f);
    sum=sum+(a[q]-b[q])*(scale*fx);
    wt+=fx;
   }
 }
 float s=shrink<0?(-shrink)*(1-__expf(-dmin)):shrink;
 s=fminf(s,.5f*(wt-1)/fmaxf(1.f,wt));
 float3 corr=(sum-self)*(1.f/fmaxf(1.e-7f,wt-1.f));
 float diag=fminf(.5f,1.f/wt+s);
 if(wt<1.0001f)out[p]=b[p]+self*.5f;
 else out[p]=b[p]+self*diag+corr*(1.f-diag);
}
"""
module=cp.RawModule(code=src)
def launch(ker,n,*args):
 import numpy as np
 args=tuple(np.uint64(x.data_ptr()) if t.is_tensor(x) else (np.int32(x) if isinstance(x,int) else np.float32(x)) for x in args)
 module.get_function(ker)(((n+127)//128,),(128,),args,stream=cp.cuda.Stream.from_external(t.cuda.current_stream()))
class Pair:
 def __init__(self,a,parts,folds=2):
  self.a=a
  self.h,self.w,_=a.shape
  self.n=self.h*self.w
  self.pairs=[]
  for i,q in enumerate(parts.chunk(folds)):
   p=t.cat([x for j,x in enumerate(parts.chunk(folds)) if j!=i]) if folds>1 else parts
   attr=t.empty(4,self.n,4,device='cuda')
   mu=t.empty_like(a)
   launch('pilot',self.n,p,attr,mu,self.n,len(p))
   self.pairs.append((attr,q.mean(0),len(p)))
 def run(self,rad=3,v=2.,m=10.,shrink=0.,sp=.1,mix=0.):
  res=[]
  for attr,b,k in self.pairs:
   o=t.empty_like(self.a)
   launch('patch',self.n,self.a,b,attr,o,self.w,self.h,k,rad,float(v),float(m),float(shrink),float(sp),float(mix),0)
   res.append(o)
  return t.stack(res).mean(0)
if __name__=='__main__':
 names=sys.argv[1:]
 grid=list(itertools.product([2,4,6],[0.,.5,1.,2.,4.],[2.,20.,100.],[0.,.1,.22,-.5],[.04],[0.,1.]))
 results=[]
 for label in names:
  res=[]
  for i in range(3):
   a,p,r=read('../data/tune/'+label,i)
   pair=Pair(a,p)
   res.append(t.stack([scores(pair.run(*args),r) for args in grid]))
  mat=t.stack(res).mean(0).cpu()
  results.append(mat)
  order=mat[:,0].argsort()
  print(label,'top3')
  for i in order[:3]: print(grid[int(i)],mat[i].tolist())
 mat=t.stack(results)
 order=(mat[:,:,0]/mat[:,:,0].min(1).values[:,None]).mean(0).argsort()
 for i in order[:6]:print(grid[int(i)],mat[:,i,0].tolist())
