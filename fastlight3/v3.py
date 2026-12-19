import torch
from torch import nn
from torch.nn import functional as F
from .regression import measure,pack
from .model import box,Layer

def feature(data):
    a,b,g,an,bn,aw,gw,meta=data.split(3,dim=1)
    inv_w1,inv_w2,sdev=meta.chunk(3,1)
    m=(a+b)*.5
    avg=box(m,3)
    scale=m.mean(1,keepdim=True)
    floor=.025*avg+.003*scale+1.e-10
    diff=lambda x,y:(x-y)/(x+y+floor)
    return torch.cat([
        diff(a,b),diff(a,an),diff(b,bn),diff(g,gw),diff(an,aw),
        diff(an,bn),diff(b,g),diff(aw,gw),diff(m,avg),
        diff(m,scale),diff(an,avg),diff(gw,avg),
        inv_w1,inv_w2,sdev/(scale+sdev+1.e-9),
        scale/(scale+.1)],1)

def resolve(data,y):
    a,b,g,an,bn,aw,gw,meta=data.split(3,dim=1)
    base=(a+b)*.5
    u=(a-b)*.5
    sig=box(u.abs(),5)
    # Compare at two radii and adjust the amount of detail independently.
    x0,x1,x2,x3,x4,x5,x6,x7=y[:,:8].softmax(1).split(1,dim=1)
    v=aw*x0+an*x1+(aw+g-gw)*x2+(an+b-bn)*x3+base*x4+a*x5+b*x6+((an+bn)*.5)*x7
    k0,k1,k2=y[:,8:17].tanh().chunk(3,1)
    p=v+u*k0+sig*k1+(an-aw)*k2
    radius=u.abs()+2*sig
    return torch.minimum(torch.maximum(p,base-radius),base+radius).clamp_min(0)

class Model(nn.Module):
    def __init__(self,width=24):
        super().__init__()
        d=width
        self.first=nn.Sequential(Layer(40,d),Layer(d,d))
        self.mid=nn.Sequential(Layer(d,2*d,2),Layer(d*2,d*2))
        self.small=nn.Sequential(Layer(d*2,d*2,2),Layer(d*2,d*2),Layer(d*2,d*2))
        self.second=nn.Sequential(Layer(4*d,d*2),Layer(d*2,d))
        self.last=nn.Sequential(Layer(d*2,d),Layer(d,d),nn.Conv2d(d,17,3,padding=1))
    def network(self,f):
        x=self.first(f)
        y=self.mid(x)
        z=self.small(y)
        y=self.second(torch.cat([y,F.interpolate(z,size=y.shape[2:],mode='nearest')],1))
        return self.last(torch.cat([x,F.interpolate(y,size=x.shape[2:],mode='nearest')],1))
    def forward(self,data):
        return resolve(data,self.network(feature(data)).float())
