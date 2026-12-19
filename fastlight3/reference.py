"""Transparent PyTorch reference for small inputs and implementation checks.

This follows the equations directly. It does not import CuPy or run a raw
kernel. The fast path in reconstruct.py is the evaluated implementation.
"""
from pathlib import Path

import torch
from .network import Model


def measure_reference(a,parts):
    if a.ndim!=3 or a.shape[-1]!=3 or a.shape[0]<1 or a.shape[1]<1:
        raise ValueError("Expected an H x W x 3 mean")
    if parts.ndim!=4 or parts.shape[1:]!=a.shape or not 2<=len(parts)<=12:
        raise ValueError("Expected K x H x W x 3 shared samples with 2..12 groups")
    h,w=a.shape[:2]
    k=len(parts)
    b=parts.mean(0)
    roots=parts.sqrt()
    g=roots.mean(0)
    sg=g.square().sum(-1)
    # Trace of the estimated covariance of each 3-channel sample mean.
    var_g=(b.sum(-1)-sg).clamp_min(0)/(k-1)
    var_b=(parts.square().mean(0)-b.square()).sum(-1).clamp_min(0)/(k-1)
    z=roots.mean(-1)-g.mean(-1)[None]
    z=z/z.square().sum(0).clamp_min(1.e-12).sqrt()
    weights=torch.zeros_like(a[...,:2])
    close_a,close_b,wide_a,wide_g=[torch.zeros_like(a) for _ in range(4)]
    for dy in range(-min(5,h-1),min(5,h-1)+1):
        for dx in range(-min(5,w-1),min(5,w-1)+1):
            y0,y1=max(0,-dy),min(h,h-dy)
            x0,x1=max(0,-dx),min(w,w-dx)
            c=(slice(y0,y1),slice(x0,x1))
            q=(slice(y0+dy,y1+dy),slice(x0+dx,x1+dx))
            if dx==0 and dy==0:
                near=wide=torch.ones_like(sg[c])
            else:
                dist=(g[c]-g[q]).square().sum(-1)/(var_g[c]+var_g[q]+.00005*(sg[c]+sg[q])+1.e-12)
                align=(z[(slice(None),)+c]*z[(slice(None),)+q]).sum(0)
                edge=(1-align).clamp_min(0)
                spatial=dx*dx+dy*dy
                near=torch.exp(-.94*dist-.082*spatial-1.65*edge)
                wide=torch.exp(-.20*dist-.037*spatial-.58*edge)
            weights[c]+=torch.stack([near,wide],-1)
            close_a[c]+=a[q]*near[...,None]
            close_b[c]+=b[q]*near[...,None]
            wide_a[c]+=a[q]*wide[...,None]
            wide_g[c]+=g[q].square()*wide[...,None]
    near,wide=weights.chunk(2,-1)
    data=torch.cat([a,b,g.square(),close_a/near,close_b/near,wide_a/wide,wide_g/wide,
                    1/weights,var_b.sqrt()[...,None]],-1)
    return data.permute(2,0,1).unsqueeze(0)


@torch.no_grad()
def reference(a,parts,profile="quality"):
    """Unfused FP32. Intended for small crops and correctness checks."""
    if a.dtype!=torch.float32 or parts.dtype!=torch.float32 or a.device!=parts.device:
        raise ValueError("Pass float32 tensors on a common device")
    for x in (a,parts):
        if not ((x>=0)&(x<=1.e15)).all():
            raise ValueError("Expected finite radiance in [0, 1e15]")
    net=Model(profile)
    path=Path(__file__).with_name(profile+".pt")
    net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    data=measure_reference(a,parts)
    return net.eval().to(a.device)(data)[0].permute(1,2,0).contiguous()
