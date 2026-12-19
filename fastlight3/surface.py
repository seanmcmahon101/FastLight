"""Geometry-aware refinement for the analytic room preview only."""
import torch
from .dispatch import run

def refine(a,parts,x,hits):
    """Four spatial strides, then fade the fit according to stream disagreement."""
    size=a.shape[0]
    if x.shape!=a.shape or x.dtype!=a.dtype or x.device!=a.device or not x.is_contiguous():
        raise ValueError("The preview model must return contiguous HWC float32")
    src=x
    for step,bw in ((1,1.),(2,.5),(4,.24),(8,.14)):
        buf=torch.empty_like(a)
        run('surface_fit',size*size,size,hits,a,src,buf,step,bw,.2,.25 if step==1 else 0.)
        src=buf
    avg=parts.mean(0)
    out=torch.empty_like(a)
    run('gate_fit',size*size,size,a,avg,x,src,out,.15,.70)
    return out
