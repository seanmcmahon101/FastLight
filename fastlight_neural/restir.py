"""Spatiotemporal ReSTIR DI & ReSTIR GI GPU state & kernel dispatcher."""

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

_RESTIR_MODULE: Any = None


def get_restir_module() -> Any:
    global _RESTIR_MODULE
    if _RESTIR_MODULE is None:
        import cupy as cp

        h = hashlib.sha256()
        for p in (
            _RT_KERNELS_DIR / "bvh_kernels.cuh",
            _RT_KERNELS_DIR / "bsdf_kernels.cuh",
            _RT_KERNELS_DIR / "ggx_ms_table.cuh",
            _RT_KERNELS_DIR / "sky_kernels.cuh",
            _NEURAL_KERNELS_DIR / "sky_v2.cuh",
            _NEURAL_KERNELS_DIR / "nirc_kernels.cuh",
            _NEURAL_KERNELS_DIR / "restir_kernels.cuh",
        ):
            h.update(p.read_bytes())
        src = f"// restir_sha256: {h.hexdigest()[:16]}\n#include \"restir_kernels.cuh\"\n"
        _RESTIR_MODULE = cp.RawModule(
            code=src,
            options=("-std=c++17", "--use_fast_math", f"-I{_RT_KERNELS_DIR}", f"-I{_NEURAL_KERNELS_DIR}"),
        )
    return _RESTIR_MODULE


class ReSTIRBuffers:
    """Owns G-buffer and ping-pong ReSTIR DI/GI reservoir GPU buffers."""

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
        n_pad = (n + 15) & ~15
        dev = self.device

        # Primary G-buffer (ping-ponged with prev_* after each frame)
        self.pos_depth = torch.empty((n, 4), device=dev, dtype=torch.float32)
        self.gnorm_obj = torch.empty((n, 4), device=dev, dtype=torch.float32)
        self.snorm_rough = torch.empty((n, 4), device=dev, dtype=torch.float32)
        self.prev_pos_depth = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.prev_gnorm_obj = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.prev_snorm_rough = torch.zeros((n, 4), device=dev, dtype=torch.float32)

        self.kd_metal = torch.empty((n, 4), device=dev, dtype=torch.float16)
        self.f0_trans = torch.empty((n, 4), device=dev, dtype=torch.float16)
        self.emit_hit = torch.empty((n, 4), device=dev, dtype=torch.float32)
        self.motion_uv = torch.zeros((n, 2), device=dev, dtype=torch.float32)

        # ReSTIR DI reservoirs (48 B each) + sun buffers
        self.di_res_init = torch.zeros((n, 48), device=dev, dtype=torch.uint8)
        self.di_res_a = torch.zeros((n, 48), device=dev, dtype=torch.uint8)
        self.di_res_b = torch.zeros((n, 48), device=dev, dtype=torch.uint8)
        self.sun_diff = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.lamp_diff = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.sun_spec = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.diff_di = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.spec_di = torch.zeros((n, 4), device=dev, dtype=torch.float32)

        # GI + secondary hit x1 buffers
        self.gi_res_a = torch.zeros((n, 64), device=dev, dtype=torch.uint8)
        self.gi_res_b = torch.zeros((n, 64), device=dev, dtype=torch.uint8)
        self.x1_pos_depth = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.x1_snorm_rough = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.x1_wo = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.x1_direct = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.x1_kd_f0_pack = torch.zeros((n, 8), device=dev, dtype=torch.float16)
        self.x2_pos_depth = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.x2_snorm_rough = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.x2_wo = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.x2_kd_f0_pack = torch.zeros((n, 8), device=dev, dtype=torch.float16)
        self.x1_beta = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.gi_wi_pdf = torch.empty((n, 4), device=dev, dtype=torch.float32)
        self.gi_w_diff = torch.empty((n, 4), device=dev, dtype=torch.float32)
        self.gi_w_spec = torch.empty((n, 4), device=dev, dtype=torch.float32)
        self.lo_x1 = torch.zeros((n, 4), device=dev, dtype=torch.float32)

        self.diff_gi = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.spec_gi = torch.zeros((n, 4), device=dev, dtype=torch.float32)

        # Primary NIRC cells (padded to multiple of 16) and the secondary query's
        # fused output: outgoing multi-bounce radiance at the GI hit x1.
        self.nirc_q0_cells = torch.zeros((n_pad, 64), device=dev, dtype=torch.float16)
        self.nirc_q1_bounce = torch.zeros((n, 4), device=dev, dtype=torch.float32)

        # Multi-spp accumulation scratch
        self.diff_di_acc = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.spec_di_acc = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.diff_gi_acc = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.spec_gi_acc = torch.zeros((n, 4), device=dev, dtype=torch.float32)

        self.ping = 0

    def reset_temporal(self) -> None:
        self.prev_pos_depth.zero_()
        self.prev_gnorm_obj.zero_()
        self.prev_snorm_rough.zero_()
        self.di_res_a.zero_()
        self.di_res_b.zero_()
        self.gi_res_a.zero_()
        self.gi_res_b.zero_()
        self.ping = 0

    def curr_di_res(self) -> torch.Tensor:
        return self.di_res_a if self.ping == 0 else self.di_res_b

    def prev_di_res(self) -> torch.Tensor:
        return self.di_res_b if self.ping == 0 else self.di_res_a

    def curr_gi_res(self) -> torch.Tensor:
        return self.gi_res_a if self.ping == 0 else self.gi_res_b

    def prev_gi_res(self) -> torch.Tensor:
        return self.gi_res_b if self.ping == 0 else self.gi_res_a

    def swap_and_save_gbuf(self) -> None:
        self.prev_pos_depth, self.pos_depth = self.pos_depth, self.prev_pos_depth
        self.prev_gnorm_obj, self.gnorm_obj = self.gnorm_obj, self.prev_gnorm_obj
        self.prev_snorm_rough, self.snorm_rough = self.snorm_rough, self.prev_snorm_rough
        self.ping ^= 1
