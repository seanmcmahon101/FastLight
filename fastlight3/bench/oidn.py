import cupy as cp
from fastlight_rt.oidn import Denoiser
import torch

class OIDN:
    def __init__(self):
        self.denoiser=None
    def __call__(self,signal):
        shape=tuple(signal.shape)
        if self.denoiser is None or self.x.shape!=shape:
            self.close()
            self.x=cp.empty(shape,cp.float32)
            self.y=cp.empty_like(self.x)
            self.denoiser=Denoiser(self.x,None,None,self.y,clean_aux=False)
        cp.copyto(self.x,cp.from_dlpack(signal.contiguous()))
        self.denoiser.run()
        return torch.from_dlpack(self.y).clone()
    def close(self):
        if self.denoiser:
            self.denoiser.close()
            self.denoiser=None
