"""A compact inference branch, trained with mixed sampling budgets."""
import torch
from torch import nn
from torch.nn import functional as F
from .v3 import feature, resolve
from .regression import measure
from .model import Layer

class Model(nn.Module):
    def __init__(self,width=16):
        super().__init__()
        d=width
        self.first=nn.Sequential(Layer(40,d),Layer(d,d))
        self.mid=nn.Sequential(Layer(d,2*d,2),Layer(d*2,d*2))
        self.small=nn.Sequential(Layer(d*2,d*3,2),Layer(d*3,d*3),Layer(d*3,d*3))
        self.second=nn.Sequential(Layer(d*5,d*2),Layer(d*2,d))
        self.last=nn.Sequential(Layer(d*2,d),Layer(d,d),nn.Conv2d(d,24,3,padding=1))

    def network(self,f):
        x=self.first(f)
        y=self.mid(x)
        z=self.small(y)
        y=self.second(torch.cat([y,F.interpolate(z,size=y.shape[2:],mode='nearest')],1))
        return self.last(torch.cat([x,F.interpolate(y,size=x.shape[2:],mode='nearest')],1))

    def forward(self,data):
        return resolve(data,self.network(feature(data)).float())
