"""Learned, consistent reconstruction from independent and shared samples.

Inputs are nonnegative, finite float32 CUDA tensors, HWC and KHWC, in linear
RGB. All K groups carry equal weight. The finite sample estimate is biased.
Only the convolutional network uses half precision.
"""

import os
from pathlib import Path
from functools import lru_cache

import torch
import numpy as np
import cupy as cp

from .network import Model, box, combine

ROOT = Path(__file__).resolve().parent


@lru_cache(None)
def kernels(device):
    src = "\n".join((ROOT / n).read_text() for n in ("graph.cu", "fused.cuh"))
    return cp.RawModule(
        code=src,
        options=(
            "-std=c++17",
            "-I" + os.environ.get("CUDA_PATH", "/usr/local/cuda") + "/include",
        ),
    )


def _call(name, grid, block, *args):
    params = tuple(
        np.uint64(x.data_ptr()) if torch.is_tensor(x) else np.int32(x) for x in args
    )
    stream = torch.cuda.current_stream()
    with cp.cuda.Device(stream.device.index):
        kernels(stream.device.index).get_function(name)(
            grid, block, params, stream=cp.cuda.Stream.from_external(stream)
        )


def _validate(a, parts):
    if a.ndim != 3 or a.shape[-1] != 3 or a.shape[0] < 1 or a.shape[1] < 1:
        raise ValueError("Expected a nonempty H x W x 3 independent mean.")
    if parts.ndim != 4 or not 2 <= len(parts) <= 12 or parts.shape[1:] != a.shape:
        raise ValueError(
            "Expected a matching K x H x W x 3 stack of 2..12 shared group means."
        )
    if (
        not a.is_cuda
        or a.device != parts.device
        or a.dtype != torch.float32
        or parts.dtype != torch.float32
    ):
        raise ValueError("Use float32 tensors on the same CUDA device.")
    if a.shape[0] * a.shape[1] >= 2**26:
        raise ValueError("Too many pixels. Process this image in smaller blocks.")


def measure(a, parts, variant="full"):
    """24 FP32 planes. 'moments' and 'means' are retrained bench ablations."""
    _validate(a, parts)
    if variant not in ("full", "moments", "means"):
        raise ValueError(variant)
    a = a.contiguous()
    parts = parts.contiguous()
    h, w, _ = a.shape
    n = w * h
    with torch.cuda.device(a.device):
        if variant == "means":
            # Only the two RGB averages. Keep the same feature and coefficient
            # counts. Replace both adaptive kernels by cropped uniform boxes.
            b = parts.mean(0)
            aa = a.permute(2, 0, 1)[None]
            bb = b.permute(2, 0, 1)[None]
            d = torch.cat(
                [
                    aa,
                    bb,
                    bb,
                    box(aa, 5),
                    box(bb, 5),
                    box(aa, 11),
                    box(bb, 11),
                    torch.zeros_like(aa),
                ],
                1,
            )
            return d.contiguous(memory_format=torch.channels_last)
        feat = torch.empty((5, n, 4), dtype=torch.float32, device=a.device)
        d = torch.empty((h, w, 24), dtype=torch.float32, device=a.device)
        _call("signature", ((n + 127) // 128,), (128,), parts, feat, n, len(parts))
        if variant == "moments":
            # Retain all pixel marginals, remove cross-pixel dot products.
            feat[2:].zero_()
        _call("gather", ((w + 31) // 32, (h + 3) // 4), (32, 4), a, feat, d, w, h, 5)
        return d.permute(2, 0, 1)[None]


def _prepare(d):
    _, _, h, w = d.shape
    f = torch.empty((1, h, w, 40), device=d.device, dtype=torch.float16)
    s = torch.empty((h, w, 3), device=d.device, dtype=torch.float32)
    _call("guide_tiled", ((w + 31) // 32, (h + 7) // 8), (32, 8), d, f, s, w, h)
    return f.permute(0, 3, 1, 2), s


def _up(a, b):
    """One read and one write per output. Preserve nearest interpolation."""
    _, ca, h, w = a.shape
    cb = b.shape[1]
    if b.shape[2:] != ((h + 1) // 2, (w + 1) // 2) or any(
        not x.is_cuda or x.device != a.device or x.shape[0] != 1
        or x.shape[1] % 8 or x.dtype != torch.float16 or x.data_ptr() % 16
        or not x.is_contiguous(memory_format=torch.channels_last) for x in (a, b)
    ):
        return combine(a, b)
    out = torch.empty((1,h,w,ca+cb),device=a.device,dtype=a.dtype)
    _call("skip_fast", ((out.numel()//8+127)//128,), (128,),
          a, b, out, w, h, ca//8, cb//8)
    return out.permute(0, 3, 1, 2)


def _decode(d, s, y):
    y = y.contiguous(memory_format=torch.channels_last)
    n = s.shape[0] * s.shape[1]
    out = torch.empty_like(s)
    _call("decode_fast", ((n + 127) // 128,), (128,), d, s, y, out, n, y.shape[1])
    return out


class Reconstructor:
    """Inference on one NVIDIA device. No frame history and no CPU copies.

    Inputs must be finite, nonnegative linear RGB. Set check=True to check
    this precondition (synchronizes the device). Tiles include a halo for
    graph filtering, convolutions and resampling. The stride is four.
    """

    def __init__(
        self, profile="quality", path=None, *, device=None, variant="full", check=False
    ):
        if variant != "full" and path is None:
            raise ValueError("Provide matching retrained weights for an ablation.")
        model = Model(profile)
        weights = path or ROOT / (profile + ".pt")
        model.load_state_dict(
            torch.load(weights, weights_only=True, map_location="cpu")
        )
        device = torch.device(device or "cuda")
        if device.type != "cuda":
            raise ValueError("CUDA is required.")
        self.model = (
            model.eval()
            .requires_grad_(False)
            .half()
            .to(device=device, memory_format=torch.channels_last)
        )
        self.device = next(self.model.parameters()).device
        self.profile = profile
        self.variant = variant
        self.check = check

    def _run(self, a, parts):
        d = measure(a, parts, self.variant)
        f, s = _prepare(d)
        y = self.model.network(f, up=_up)
        return _decode(d, s, y)

    @torch.no_grad()
    def __call__(self, a, parts, *, tile=None):
        _validate(a, parts)
        if a.device != self.device:
            raise ValueError("Model and inputs must share a device.")
        if self.check:
            for x in (a, parts):
                if not ((x >= 0) & (x <= 1.0e15)).all():
                    raise ValueError("Expected finite radiance in [0, 1e15].")
        with torch.cuda.device(a.device), torch.autocast("cuda", enabled=False):
            if tile is None:
                return self._run(a, parts)
            if not isinstance(tile, int) or tile < 32 or tile % 4:
                raise ValueError("Tile size must be a multiple of 4 and at least 32.")
            out = torch.empty_like(a, memory_format=torch.contiguous_format)
            h, w = a.shape[:2]
            halo = 48
            for y in range(0, h, tile):
                for x in range(0, w, tile):
                    i, j = max(0, y - halo), max(0, x - halo)
                    crop = (slice(i, y + tile + halo), slice(j, x + tile + halo))
                    block = self._run(a[crop], parts[(slice(None),) + crop])
                    out[y : y + tile, x : x + tile] = block[
                        y - i : y - i + tile, x - j : x - j + tile
                    ]
            return out
