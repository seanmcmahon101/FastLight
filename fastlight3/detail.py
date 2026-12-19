"""Predict detail from the agreement of *local contrasts* across random groups."""
import torch
import torch.nn as nn
from .reconstruct import measure
from .network import Layer, feature, box, combine


def as_nchw(x):
    return x.permute(0,3,1,2)


def robust(x,extra):
    # Independent pixel- and channel-wise thresholds, based on the OTHER groups.
    # Use a spatial floor so that a lone bright sample on a dark surface
    # can still contribute. Keep a raw anchor for consistency.
    z=x.sort(0).values
    low=(z[:-1].mean(0,keepdim=True))
    budget=box(low,5)*2+low*extra+0.00001
    clipped=torch.minimum(x,budget)
    return clipped,z[len(z)//2-1:len(z)//2+1].mean(0,keepdim=True)


def contrast(b,k):
    # The common paths provide repeated observations of a local contrast.
    # Symmetric contrast is capped at one even on silhouettes.
    m=box(b,k)
    denom=m+b
    weight=denom/(denom+.08*denom.mean(0,keepdim=True)+1e-7)
    v=(b-m)/(denom+1e-7)
    norm=weight.sum(0,keepdim=True)+1.e-6
    center=(v*weight).sum(0,keepdim=True)/norm
    # One robust reweighting step and dispersion about the fitted value.
    w=weight/(.12+(v-center).abs())
    center=(v*w).sum(0,keepdim=True)/(w.sum(0,keepdim=True)+1.e-6)
    spread=((v-center).abs()*weight).sum(0,keepdim=True)/norm
    return center,spread


@torch.no_grad()
def pack(split,parts,prior):
    a,b=as_nchw(split),as_nchw(parts)
    u,meda=robust(a,6)
    v,medb=robust(b,10)
    x=measure(u.mean(0).permute(1,2,0),v.permute(0,2,3,1))
    # 8 guide triples, 5 radiance triples, 4 dimensionless triples.
    return torch.cat([x,a.mean(0,keepdim=True),b.mean(0,keepdim=True),meda,medb,
                      as_nchw(prior[None]),*contrast(v,3),*contrast(v,9)],1)


def encode(data):
    a,b,g,an,bn,aw,gw,meta,a0,b0,ca,cb,prior,c,s,d,t=data.split(3,1)
    eps=.025*box((a+b)*.5,3)+1.e-7
    def diff(u,v):return (u-v)/(u+v+eps)
    return torch.cat([feature(data[:,:24]),diff(a,a0),diff(b,b0),diff(ca,a),
                      diff(cb,b),diff(prior,a),diff(prior,b),diff(prior,an),diff(prior,aw),
                      diff(prior,box(prior,3)),diff(prior,box(prior,9)),
                      c,s,d,t,s.mean(1,keepdim=True),t.mean(1,keepdim=True),
                      diff(ca,cb),diff(g,cb)],1)


def decode(data,y):
    a,b,g,an,bn,aw,gw,meta,a0,b0,ca,cb,prior,c,s,d,t=data.split(3,1)
    # Recover texture gain from the symmetric contrasts.
    def transfer(value,z,k):
        z=z.clamp(-.96,.8)
        return box(value,k)*((1+z)/(1-z))
    mean=(a+b)*.5
    base=(a0+b0)*.5
    half=(a0-b0)*.5
    change=(a-b)*.5
    sig=box(change.abs(),5)
    estimates=[prior,transfer(prior,c,3),transfer(prior,d,9),
               an,aw,aw+g-gw,an+b-bn,mean,a,b,(an+bn)*.5,base]
    weights=y[:,:12].softmax(1).split(1,dim=1)
    v=sum(x*w for x,w in zip(estimates,weights))
    k0,k1,k2,k3=y[:,12:24].tanh().chunk(4,1)
    v=v+change*k0+sig*k1+(an-aw)*k2+(prior-an)*k3
    radius=half.abs()+box(half.abs(),5)*3
    return torch.minimum(torch.maximum(v,base-radius),base+radius).clamp_min(0)


class Detail(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        d=width
        e=2*d
        self.first=nn.Sequential(Layer(90,d),Layer(d,d))
        self.mid=nn.Sequential(Layer(d,e,2),Layer(e,e))
        self.small=nn.Sequential(Layer(e,e,2),Layer(e,e),Layer(e,e))
        self.second=nn.Sequential(Layer(e*2,e),Layer(e,d))
        self.last=nn.Sequential(Layer(d*2,d),Layer(d,d),nn.Conv2d(d,24,3,padding=1))
    def network(self,f,up=combine):
        x=self.first(f)
        y=self.mid(x)
        y=self.second(up(y,self.small(y)))
        return self.last(up(x,y))
    def forward(self,data):
        return decode(data,self.network(encode(data)).float())
