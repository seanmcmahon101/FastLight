"""GPU adapter for the official Back et al. IDUW CRN implementation."""
import ctypes as ct
from pathlib import Path

import numpy as np
import torch


class IDUW:
    def __init__(self, spp=192, path=".cuda/iduw.dll"):
        if spp <= 0 or spp%8:
            raise ValueError("IDUW needs four independent and four shared groups.")
        self.spp=spp
        self.lib=ct.CDLL(str(Path(path).resolve()))
        self.lib.iduw_gpu.argtypes = [ct.c_void_p]*4 + [ct.c_int]*3
        self.lib.iduw_host.argtypes = [ct.c_void_p]*3 + [ct.c_int]*3

    def prepare(self, y, parts):
        if y.ndim!=4 or y.shape[0]!=4 or y.shape[-1]!=3 or y.shape[1:]!=parts.shape[1:] or len(parts)%4 or len(parts)==0:
            raise ValueError("Expected four RGB subimages in stream A and four or twelve in B.")
        if y.dtype!=torch.float32 or y.dtype!=parts.dtype or y.device!=parts.device or not y.is_cuda:
            raise ValueError("Expected matching CUDA float32 buffers.")
        return y.contiguous(),parts.reshape(4,-1,*y.shape[1:]).mean(1).contiguous()

    def run(self,y,z):
        if y.shape!=z.shape or y.ndim!=4 or y.shape[0]!=4 or y.shape[-1]!=3:
            raise ValueError("Shape mismatch in IDUW")
        if any(t.device!=torch.device("cuda",0) or not t.is_contiguous() or t.dtype!=torch.float32 for t in (y,z)):
            raise ValueError("IDUW comparison expects contiguous HWC CUDA float32 buffers on device zero.")
        if torch.cuda.current_device()!=0 or torch.cuda.current_stream().cuda_stream!=0:
            raise ValueError("Use device 0, default stream with upstream IDUW.")
        h,w=y.shape[1:3]
        out=torch.empty_like(y[0])
        work=torch.empty(h,w,device=y.device,dtype=y.dtype)
        if self.lib.iduw_gpu(out.data_ptr(),work.data_ptr(),y.data_ptr(),z.data_ptr(),w,h,self.spp):
            raise RuntimeError("IDUW execution failed")
        return out

    def original(self,y,z):
        a,b = (t.cpu().contiguous().numpy() for t in (y,z))
        out = np.empty_like(a[0])
        h,w = a.shape[1:3]
        if self.lib.iduw_host(out.ctypes.data,a.ctypes.data,b.ctypes.data,w,h,self.spp):
            raise RuntimeError("IDUW host execution failed")
        return torch.from_numpy(out).cuda()


if __name__=="__main__":
    torch.manual_seed(18177)
    for h,w,spp in [(206,328,192),(79,91,48)]:
        impl=IDUW(spp)
        a=torch.rand(4,h,w,3,device='cuda')
        b=torch.rand(12,h,w,3,device='cuda')
        inp=impl.prepare(a,b)
        ref=impl.original(*inp)
        gpu=impl.run(*inp)
        print("IDUW", w,h,spp,"host vs device max absolute",float((ref-gpu).abs().max()))
        torch.testing.assert_close(gpu,ref,atol=1.e-6,rtol=1.e-6)
