"""Two-stream, illumination-relative correction with CRN texture transfer."""
import torch
from torch import nn
from torch.nn import functional as F
from .model import box,Layer
from .regression import measure,pack
from .v3 import feature as raw_feature

def feature(data):
    a,b,g,an,bn,aw,gw,meta=data.split(3,dim=1)
    lx=box(aw,7)
    floor=.025*lx+1.e-10
    def orient(u,v):
        return (u-v)/(u+v+floor)
    return torch.cat([raw_feature(data),orient(aw,lx),orient(g,aw),
                      (b.sum(1,keepdim=True)-bn.sum(1,keepdim=True))/(b.sum(1,keepdim=True)+bn.sum(1,keepdim=True)+1.e-9),
                      (a.sum(1,keepdim=True)-an.sum(1,keepdim=True))/(a.sum(1,keepdim=True)+an.sum(1,keepdim=True)+1.e-9)],1)

def resolve(data,y):
    a,b,g,an,bn,aw,gw,meta=data.split(3,dim=1)
    base=(a+b)*.5
    u=(a-b)*.5
    sig=box(u.abs(),5)
    floor=.01*aw+1.e-10
    mix=y[:,:10].softmax(1).split(1,dim=1)
    comps=[aw,an,aw+g-gw,an+b-bn,base,a,b,(an+bn)*.5,
           an*((b+floor)/(bn+floor)).clamp_max(6),aw*((g+floor)/(gw+floor)).clamp_max(6)]
    v=sum(x*k for x,k in zip(comps,mix))
    k0,k1,k2,k3=y[:,10:22].tanh().chunk(4,1)
    p=v+u*k0+sig*k1+(an-aw)*k2+(b-g)*k3
    radius=u.abs()+3*sig
    return torch.minimum(torch.maximum(p,base-radius),base+radius).clamp_min(0)


class Model(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        d=width
        self.first=nn.Sequential(Layer(48,d),Layer(d,d))
        self.mid=nn.Sequential(Layer(d,2*d,2),Layer(d*2,d*2))
        self.small=nn.Sequential(Layer(d*2,d*3,2),Layer(d*3,d*3))
        self.tiny=nn.Sequential(Layer(d*3,d*3,2),Layer(d*3,d*3),Layer(d*3,d*3))
        self.low=nn.Sequential(Layer(d*6,d*3),Layer(d*3,d*2))
        self.second=nn.Sequential(Layer(d*4,d*2),Layer(d*2,d))
        self.last=nn.Sequential(Layer(d*2,d),Layer(d,d),nn.Conv2d(d,24,3,padding=1))
    def network(self,f):
        def up(u,v):return torch.cat([u,F.interpolate(v,size=u.shape[2:],mode='nearest')],1)
        x=self.first(f)
        y=self.mid(x)
        z=self.small(y)
        z=self.low(up(z,self.tiny(z)))
        y=self.second(up(y,z))
        return self.last(up(x,y))
    def forward(self,data):
        return resolve(data,self.network(feature(data)).float())
