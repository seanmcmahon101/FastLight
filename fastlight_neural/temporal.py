"""Temporal reprojection, variance clamping, À-Trous denoiser & AgX re-modulation."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.environ.setdefault("CUPY_CACHE_DIR", str(Path(__file__).resolve().parent.parent / ".cuda"))

_RT_KERNELS_DIR = Path(__file__).resolve().parent.parent / "fastlight_rt" / "kernels"
_NEURAL_KERNELS_DIR = Path(__file__).resolve().parent / "kernels"

_TEMPORAL_MODULE: Any = None


def get_temporal_module() -> Any:
    global _TEMPORAL_MODULE
    if _TEMPORAL_MODULE is None:
        import cupy as cp

        h = hashlib.sha256()
        for p in (
            _RT_KERNELS_DIR / "bvh_kernels.cuh",
            _RT_KERNELS_DIR / "bsdf_kernels.cuh",
            _RT_KERNELS_DIR / "ggx_ms_table.cuh",
            _RT_KERNELS_DIR / "sky_kernels.cuh",
            _NEURAL_KERNELS_DIR / "temporal_kernels.cuh",
        ):
            h.update(p.read_bytes())
        src = f"// temporal_sha256: {h.hexdigest()[:16]}\n#include \"temporal_kernels.cuh\"\n"
        _TEMPORAL_MODULE = cp.RawModule(
            code=src,
            options=("-std=c++17", "--use_fast_math", f"-I{_RT_KERNELS_DIR}", f"-I{_NEURAL_KERNELS_DIR}"),
        )
    return _TEMPORAL_MODULE


class TemporalBuffers:
    """Owns temporal accumulation, variance, À-Trous ping-pong, and output buffers."""

    def __init__(self, width: int, height: int, device: str | torch.device = "cuda") -> None:
        self.width = 0
        self.height = 0
        self.device = torch.device(device)
        self.ping = 0
        self.resize(width, height)

    def resize(self, width: int, height: int) -> None:
        if self.width == width and self.height == height:
            return
        self.width = int(width)
        self.height = int(height)
        n = self.width * self.height
        dev = self.device

        self.di_diff_hist_a = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.di_diff_hist_b = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.diff_hist_a = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.diff_hist_b = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.spec_hist_a = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.spec_hist_b = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.moments_a = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.moments_b = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.hist_len_a = torch.zeros((n,), device=dev, dtype=torch.float32)
        self.hist_len_b = torch.zeros((n,), device=dev, dtype=torch.float32)

        self.variance = torch.zeros((n, 2), device=dev, dtype=torch.float32)
        self.atrous_diff_a = torch.empty((n, 4), device=dev, dtype=torch.float32)
        self.atrous_diff_b = torch.empty((n, 4), device=dev, dtype=torch.float32)
        self.atrous_spec_a = torch.empty((n, 4), device=dev, dtype=torch.float32)
        self.atrous_spec_b = torch.empty((n, 4), device=dev, dtype=torch.float32)

        self.out_linear = torch.empty((self.height, self.width, 3), device=dev, dtype=torch.float32)
        self.out_agx_f32 = torch.empty((self.height, self.width, 3), device=dev, dtype=torch.float32)
        self.taa_a = torch.zeros((self.height, self.width, 3), device=dev, dtype=torch.float32)
        self.taa_b = torch.zeros((self.height, self.width, 3), device=dev, dtype=torch.float32)
        self.ping = 0

    def reset(self) -> None:
        self.di_diff_hist_a.zero_()
        self.di_diff_hist_b.zero_()
        self.diff_hist_a.zero_()
        self.diff_hist_b.zero_()
        self.spec_hist_a.zero_()
        self.spec_hist_b.zero_()
        self.moments_a.zero_()
        self.moments_b.zero_()
        self.hist_len_a.zero_()
        self.hist_len_b.zero_()
        self.taa_a.zero_()
        self.taa_b.zero_()
        self.ping = 0

    def prev_buffers(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.ping == 0:
            return self.diff_hist_b, self.spec_hist_b, self.moments_b, self.hist_len_b
        return self.diff_hist_a, self.spec_hist_a, self.moments_a, self.hist_len_a

    def curr_buffers(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.ping == 0:
            return self.diff_hist_a, self.spec_hist_a, self.moments_a, self.hist_len_a
        return self.diff_hist_b, self.spec_hist_b, self.moments_b, self.hist_len_b

    def prev_di_buffer(self) -> torch.Tensor:
        return self.di_diff_hist_b if self.ping == 0 else self.di_diff_hist_a

    def curr_di_buffer(self) -> torch.Tensor:
        return self.di_diff_hist_a if self.ping == 0 else self.di_diff_hist_b

    def prev_taa_buffer(self) -> torch.Tensor:
        return self.taa_b if self.ping == 0 else self.taa_a

    def curr_taa_buffer(self) -> torch.Tensor:
        return self.taa_a if self.ping == 0 else self.taa_b

    def swap(self) -> None:
        self.ping ^= 1
