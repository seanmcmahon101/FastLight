"""Learn bounded corrections in the discrepancy between two path ensembles."""
import torch
from torch import nn
from torch.nn import functional as F


def box(x, size):
    return F.avg_pool2d(x,size,stride=1,padding=size//2,count_include_pad=False)


def pack(a, parts, variant="full"):
    # NCHW and N,12,C,H,W in linear radiance.
    b = parts.mean(1)
    root = parts.clamp_min(0).sqrt()
    stable = root.mean(1).square()
    se = parts.var(1).div(parts.shape[1]).clamp_min(0).sqrt()
    clipped = (parts.sum(1)-parts.amax(1))/(parts.shape[1]-1)
    z = root.mean(2)
    centered = z-z.mean(1,keepdim=True)
    normalized = F.normalize(centered,p=2,dim=1,eps=1.e-8)
    directions=[]
    for dy,dx in ((0,1),(0,-1),(1,0),(-1,0)):
        ref = torch.roll(normalized, (dy,dx), (-2,-1))
        rho = (ref*normalized).sum(1,keepdim=True)
        directions.append(rho)
    if variant=="rgb":
        stable,clipped = b,b
        se = b*0
        directions = [d*0 for d in directions]
    return torch.cat([a,b,stable,se,clipped,*directions],dim=1)


def guide(data):
    a,b,stable,se,clipped = data[:,:15].split(3,dim=1)
    rho=data[:,15:]
    center=(a+b)*.5
    dc=box(center,5)
    k=dc.mean(1,keepdim=True)
    eps=k*.02+1.e-8
    ref=dc+eps
    # Colour and exposure invariant local signals.
    rel=lambda x: x/(x+ref)
    f0=torch.cat([rel(a),rel(b),rel(stable),rel(clipped),
                  se/(se+b+eps),(b-stable)/(b+eps),
                  (a-b)/(a+b+eps),torch.log(dc+eps).clamp(-16.,16.)*.1,
                  rho, (center/(center+k+eps)),k/(k+.1)],1)
    return f0


class Layer(nn.Sequential):
    def __init__(self, c, d, stride=1):
        super().__init__(nn.Conv2d(c,d,3,padding=1,stride=stride), nn.SiLU())


class Graph(nn.Module):
    def __init__(self,width=24):
        super().__init__()
        d=width
        self.first=nn.Sequential(Layer(32,d),Layer(d,d))
        self.mid=nn.Sequential(Layer(d,d*2,2),Layer(d*2,d*2))
        self.small=nn.Sequential(Layer(d*2,d*2,2),Layer(d*2,d*2),Layer(d*2,d*2))
        self.second=nn.Sequential(Layer(4*d,d*2),Layer(d*2,d))
        self.last=nn.Sequential(Layer(d*2,d),Layer(d,d),nn.Conv2d(d,9,3,padding=1))

    def forward(self,f):
        x=self.first(f)
        y=self.mid(x)
        z=self.small(y)
        y=self.second(torch.cat([y,F.interpolate(z, size=y.shape[2:],mode='nearest')],1))
        return self.last(torch.cat([x,F.interpolate(y,size=x.shape[2:],mode='nearest')],1))


def resolve(data,raw):
    a,b=data[:,:6].split(3,dim=1)
    k0,k1,k2=torch.tanh(raw).chunk(3,1)
    delta=(a-b)*.5
    err=delta.abs()
    return ((a+b)*.5 + k0*delta + k1*box(err,3)+k2*box(err,11)).clamp_min(0)


class Model(nn.Module):
    def __init__(self,width=24):
        super().__init__()
        self.network=Graph(width)
    def forward(self,data):
        return resolve(data,self.network(guide(data)).float())
