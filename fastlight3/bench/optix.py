"""Color-only NVIDIA OptiX through Mitsuba's CUDA bindings, no history."""
import mitsuba as mi
import numpy as np
import torch

class Optix:
    def __init__(self,h,w):
        mi.set_variant("cuda_ad_rgb")
        self.model=mi.OptixDenoiser(input_size=[w,h],albedo=False,normals=False,temporal=False)
        self.shape=(h,w,3)
    @torch.no_grad()
    def __call__(self,x):
        if tuple(x.shape)!=self.shape or x.dtype!=torch.float32:
            raise ValueError("Supply float32 RGB at the initialized shape")
        # Synchronize the libraries through host memory for accuracy checks.
        y=self.model(mi.TensorXf(x.detach().cpu().numpy())).numpy()
        if y.shape!=self.shape or not np.isfinite(y).all():
            raise FloatingPointError("Invalid result from OptiX")
        return torch.from_numpy(y.copy()).to(x.device)

if __name__=="__main__":
    from .data import read,scores
    a,b,r=read("../data/tune/staircase2")
    d=Optix(*a.shape[:2])
    print(d.model)
    for x in (a,(a+b.mean(0))*.5,r):
        print(scores(x,r),scores(d(x),r))
