"""Run the upstream CUDA code via a small device/host adapter."""
import ctypes as ct
from pathlib import Path
import numpy as np
import torch


def padded(x):
    if x.dtype != torch.float32 or not x.is_cuda or x.shape[-1] != 3:
        raise ValueError("expected CUDA float32 RGB")
    return torch.nn.functional.pad(x, (0, 1)).contiguous()


def check(err):
    if err:
        raise RuntimeError(f"IICV execution failed ({err})")


class IICV:
    def __init__(self, h, w, path=".cuda/iicv.dll"):
        self.d = ct.CDLL(str(Path(path).resolve()))
        self.h, self.w = h, w
        self.d.run_gpu.argtypes = [ct.c_void_p] * 5
        self.d.run_host.argtypes = [ct.c_void_p] * 4
        check(self.d.init_buffers(w, h))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        torch.cuda.synchronize()
        check(self.d.release_buffers())

    def prepare(self, a, parts, b=None):
        if parts.shape != (12,self.h,self.w,3) or a.shape != (self.h,self.w,3):
            raise ValueError("IICV requires 12 CRN buffers and a matching RGB image")
        x = padded(a)
        z = padded(parts)
        y = z.mean(0) if b is None else padded(b)
        assert x.shape == y.shape
        assert x.device == y.device == z.device == torch.device('cuda', torch.cuda.current_device())
        return (x, y, z)

    def run(self, x, y, z):
        result = torch.empty_like(x)
        check(self.d.run_gpu(result.data_ptr(), x.data_ptr(), y.data_ptr(), z.data_ptr(),
                             torch.cuda.current_stream().cuda_stream))
        return result[..., :3]

    def original(self, x, y, z):
        host = [t.cpu().numpy() for t in (x,y,z)]
        output = np.empty_like(host[0])
        check(self.d.run_host(output.ctypes.data, *[t.ctypes.data for t in host]))
        return torch.from_numpy(output[..., :3]).cuda()


def fidelity(folder):
    import mitsuba as mi
    mi.set_variant('cuda_ad_rgb')
    for name in ("classroom", "bathroom"):
        root = Path(folder, "scenes", name+"_192spp")
        def read(key):
            file = root / f"{name}_96spp_{key}.exr"
            return torch.tensor(np.array(mi.Bitmap(str(file)), copy=True), device="cuda")

        a, b = read("randImg"), read("corrImg")
        parts = torch.stack([read(f"corrImg{i}") for i in range(12)])
        h,w,_ = a.shape
        with IICV(h,w) as base:
            inp = base.prepare(a, parts, b)
            host = base.original(*inp)
            gpu = base.run(*inp)
            print(name,w,h,"data mean absolute discrepancy", (parts.mean(0)-b).abs().mean().item(),
                  "host vs device max absolute", (host-gpu).abs().max().item(),
                  "mean", gpu.mean().item(), flush=True)
            torch.testing.assert_close(gpu,host,atol=1e-6,rtol=1e-6)

if __name__ == "__main__":
    import sys
    fidelity(sys.argv[1] if len(sys.argv)>1 else "../imperfect-cv")
