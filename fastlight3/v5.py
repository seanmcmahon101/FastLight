import torch
from torch import nn
from torch.nn import functional as F
from .model import box,Layer
from .v3 import feature as first
from .regression import measure

def feature(data):
    a,b,g,an,bn,aw,gw,meta,prior=data.split(3,dim=1)
    floor=.025*box(prior,3)+1.e-9
    def ratio(x):return (x-prior)/(x+prior+floor)
    return torch.cat([first(data[:,:24]),ratio(a),ratio(b),ratio(an),ratio(aw),
                      ratio(box(prior,3)),ratio(box(prior,9)),
                      ((prior-a)/(prior+a+floor)).abs().mean(1,keepdim=True),
                      ((prior-b)/(prior+b+floor)).abs().mean(1,keepdim=True)],1)


def resolve(data,y):
    a,b,g,an,bn,aw,gw,meta,prior=data.split(3,dim=1)
    base=(a+b)*.5
    u=(a-b)*.5
    sig=box(u.abs(),5)
    w=y[:,:8].softmax(1).split(1,dim=1)
    v=prior*w[0]+(prior+b-bn)*w[1]+(prior+g-gw)*w[2]+(an+b-bn)*w[3]+base*w[4]+aw*w[5]+an*w[6]+(aw+g-gw)*w[7]
    k0,k1,k2=y[:,8:17].tanh().chunk(3,1)
    p=v+u*k0+sig*k1+(prior-aw)*k2
    radius=u.abs()+3*sig
    return torch.minimum(torch.maximum(p,base-radius),base+radius).clamp_min(0)


class Model(nn.Module):
    def __init__(self,width=24):
        super().__init__()
        d=width
        self.first=nn.Sequential(Layer(60,d),Layer(d,d))
        self.mid=nn.Sequential(Layer(d,2*d,2),Layer(d*2,d*2))
        self.small=nn.Sequential(Layer(d*2,d*2,2),Layer(d*2,d*2),Layer(d*2,d*2))
        self.second=nn.Sequential(Layer(4*d,d*2),Layer(d*2,d))
        self.last=nn.Sequential(Layer(d*2,d),Layer(d,d),nn.Conv2d(d,24,3,padding=1))
    def network(self,f):
        x=self.first(f)
        y=self.mid(x)
        z=self.small(y)
        y=self.second(torch.cat([y,F.interpolate(z,size=y.shape[2:],mode='nearest')],1))
        return self.last(torch.cat([x,F.interpolate(y,size=x.shape[2:],mode='nearest')],1))
    def forward(self,data):
        return resolve(data,self.network(feature(data)).float())
