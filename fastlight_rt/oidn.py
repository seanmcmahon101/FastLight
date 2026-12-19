"""Minimal ctypes binding to Intel Open Image Denoise 2.x (Apache-2.0) for FastLight's still-camera mode.

The library is found from FL_OIDN_LIB (path to OpenImageDenoise.dll / libOpenImageDenoise.so) or, on Windows, from
Blender 5.3's bundled copy. Images are shared with OIDN without copies: CuPy device arrays on the CUDA device, NumPy
arrays on the CPU device. All images are float32 HxWx3, C-contiguous.
"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

_BLENDER_DIR = Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.shared")
OIDN_DEVICE_CPU, OIDN_DEVICE_CUDA = 1, 3
OIDN_FORMAT_FLOAT3 = 3
OIDN_QUALITY = {"default": 0, "fast": 4, "balanced": 5, "high": 6}
_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    p = os.environ.get("FL_OIDN_LIB")
    if not p and sys.platform == "win32":
        p = str(_BLENDER_DIR / "OpenImageDenoise.dll")
    if not p or not Path(p).exists():
        raise RuntimeError("OpenImageDenoise library not found; set FL_OIDN_LIB")
    if sys.platform == "win32":
        os.add_dll_directory(str(Path(p).parent))
    lib = ctypes.CDLL(p)
    vp, cp_, i, sz, f = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_float
    sig = {
        "oidnNewDevice": (vp, [i]),
        "oidnNewCUDADevice": (vp, [ctypes.POINTER(i), ctypes.POINTER(vp), i]),
        "oidnCommitDevice": (None, [vp]),
        "oidnGetDeviceError": (i, [vp, ctypes.POINTER(cp_)]),
        "oidnSetDeviceInt": (None, [vp, cp_, i]),
        "oidnSyncDevice": (None, [vp]),
        "oidnReleaseDevice": (None, [vp]),
        "oidnNewSharedBuffer": (vp, [vp, vp, sz]),
        "oidnReleaseBuffer": (None, [vp]),
        "oidnNewFilter": (vp, [vp, cp_]),
        "oidnSetFilterImage": (None, [vp, cp_, vp, i, sz, sz, sz, sz, sz]),
        "oidnSetFilterBool": (None, [vp, cp_, ctypes.c_bool]),
        "oidnSetFilterInt": (None, [vp, cp_, i]),
        "oidnSetFilterFloat": (None, [vp, cp_, f]),
        "oidnCommitFilter": (None, [vp]),
        "oidnExecuteFilter": (None, [vp]),
        "oidnExecuteFilterAsync": (None, [vp]),
        "oidnReleaseFilter": (None, [vp]),
    }
    for name, (res, args) in sig.items():
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = res, args
    _lib = lib
    return lib


class Denoiser:
    """One OIDN "RT" filter bound to fixed colour/albedo/normal/output buffers (re-used every frame).

    device="cuda": arrays are CuPy (the filter runs on the current CuPy device and stream).
    device="cpu":  arrays are NumPy.
    """

    def __init__(self, color, albedo, normal, output, device: str = "cuda", quality: str = "high",
                 hdr: bool = True, clean_aux: bool = True):
        lib = _load()
        self.lib = lib
        self.device_kind = device
        if device == "cuda":
            import cupy as cp
            dev_id = ctypes.c_int(cp.cuda.Device().id)
            stream = ctypes.c_void_p(cp.cuda.get_current_stream().ptr)
            self.dev = lib.oidnNewCUDADevice(ctypes.byref(dev_id), ctypes.byref(stream), 1)
        else:
            self.dev = lib.oidnNewDevice(OIDN_DEVICE_CPU)
        lib.oidnCommitDevice(self.dev)
        self._check("device")
        self.arrays = [color, albedo, normal, output]  # kept alive while the filter uses them
        self.bufs = []
        h, w = color.shape[:2]
        self.filter = lib.oidnNewFilter(self.dev, b"RT")
        for name, a in ((b"color", color), (b"albedo", albedo), (b"normal", normal), (b"output", output)):
            if a is None:
                continue
            ptr = a.data.ptr if device == "cuda" else a.ctypes.data
            buf = lib.oidnNewSharedBuffer(self.dev, ctypes.c_void_p(ptr), a.nbytes)
            self.bufs.append(buf)
            lib.oidnSetFilterImage(self.filter, name, buf, OIDN_FORMAT_FLOAT3, w, h, 0, 12, 12 * w)
        lib.oidnSetFilterBool(self.filter, b"hdr", hdr)
        lib.oidnSetFilterBool(self.filter, b"cleanAux", clean_aux)
        lib.oidnSetFilterInt(self.filter, b"quality", OIDN_QUALITY[quality])
        lib.oidnCommitFilter(self.filter)
        self._check("filter")

    def _check(self, what):
        msg = ctypes.c_char_p()
        err = self.lib.oidnGetDeviceError(self.dev, ctypes.byref(msg))
        if err != 0:
            raise RuntimeError(f"OIDN {what} error {err}: {msg.value.decode() if msg.value else ''}")

    def run(self, sync: bool = True):
        if self.device_kind == "cuda" and not sync:
            self.lib.oidnExecuteFilterAsync(self.filter)
        else:
            self.lib.oidnExecuteFilter(self.filter)
        self._check("execute")

    def close(self):
        if self.filter:
            self.lib.oidnReleaseFilter(self.filter)
            self.filter = None
        for b in self.bufs:
            self.lib.oidnReleaseBuffer(b)
        self.bufs = []
        if self.dev:
            self.lib.oidnReleaseDevice(self.dev)
            self.dev = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
