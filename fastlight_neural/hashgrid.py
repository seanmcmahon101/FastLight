"""Multi-resolution FP16 hash-grid + SH directional NIRC with nvcuda::wmma Tensor Core MLP."""

from __future__ import annotations

import hashlib
import math
import os
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("CUPY_CACHE_DIR", str(Path(__file__).resolve().parent.parent / ".cuda"))

NIRC_LEVELS = 8
NIRC_FEATURES = 2
NIRC_TABLE_SIZE = 65536
NIRC_TABLE_MASK = 65535
NIRC_MIN_RES = 16
NIRC_MAX_RES = 2048
NIRC_IN_DIM = 32
NIRC_HIDDEN_DIM = 64
NIRC_OUT_DIM = 64
NIRC_NUM_CELLS = 16

_PRIMES = (1, 2654435761, 805459861)

_RT_KERNELS_DIR = Path(__file__).resolve().parent.parent / "fastlight_rt" / "kernels"
_NEURAL_KERNELS_DIR = Path(__file__).resolve().parent / "kernels"

_NIRC_MODULE: Any = None


# Fused inference launch: warps per block share one shared-memory copy of the
# weights (84 KB at 16 warps, one block per SM on sm_89). Sizes must match
# FL_NIRC_INFER_WEIGHT_BYTES / FL_NIRC_INFER_WARP_BYTES in nirc_kernels.cuh.
INFER_WARPS = 16
INFER_WEIGHT_BYTES = (64 * 32 + 64 * 64 + 64 * 64) * 2
INFER_WARP_BYTES = 2048 * 2


_INFER_GEOMETRY: tuple[int, int] | None = None


def _infer_launch_geometry(kernel: Any) -> tuple[int, int]:
    """(dynamic shared bytes, resident block count) for the fused inference kernel."""
    global _INFER_GEOMETRY
    if _INFER_GEOMETRY is None:
        import cupy as cp

        smem = INFER_WEIGHT_BYTES + INFER_WARPS * INFER_WARP_BYTES
        attrs = cp.cuda.Device().attributes
        # The driver reserves 1 KB of shared memory per resident block.
        per_sm = max(1, attrs["MaxSharedMemoryPerMultiprocessor"] // (smem + 1024))
        _INFER_GEOMETRY = (smem, attrs["MultiProcessorCount"] * per_sm)
    smem = _INFER_GEOMETRY[0]
    if kernel.max_dynamic_shared_size_bytes < smem:  # Opt in past 48 KB (per function handle).
        kernel.max_dynamic_shared_size_bytes = smem
    return _INFER_GEOMETRY


def _get_nirc_module() -> Any:
    global _NIRC_MODULE
    if _NIRC_MODULE is None:
        import cupy as cp

        src_path = _NEURAL_KERNELS_DIR / "nirc_kernels.cuh"
        raw = src_path.read_text(encoding="utf-8")
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        _NIRC_MODULE = cp.RawModule(
            code=f"// nirc_sha256: {digest}\n" + raw,
            options=("-std=c++17", "--use_fast_math", f"-I{_RT_KERNELS_DIR}", f"-I{_NEURAL_KERNELS_DIR}"),
        )
    return _NIRC_MODULE


def log1p_signed(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def expm1_signed(x: torch.Tensor) -> torch.Tensor:
    ax = torch.clamp(torch.abs(x), 0.0, 10.5)
    return torch.sign(x) * torch.expm1(ax)


class _CudaHashEncode(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hash_table: torch.Tensor,
        pos: torch.Tensor,
        wo: torch.Tensor,
        ns: torch.Tensor,
        roughness: torch.Tensor,
        bounds_bytes: bytes,
    ) -> torch.Tensor:
        import cupy as cp

        n = int(pos.shape[0])
        pos_c = pos.contiguous().float()
        wo_c = wo.contiguous().float()
        ns_c = ns.contiguous().float()
        r_c = roughness.contiguous().float()
        tbl_c = hash_table.contiguous().float()
        out = torch.empty((n, NIRC_IN_DIM), device=pos.device, dtype=torch.float32)

        mod = _get_nirc_module()
        k_fwd = mod.get_function("fl_nirc_encode_fwd_f32_kernel")
        block = 128
        grid = (n + block - 1) // block
        stream = cp.cuda.Stream.from_external(torch.cuda.current_stream())
        k_fwd(
            (grid,),
            (block,),
            (
                np.int32(n),
                np.uint64(pos_c.data_ptr()),
                np.uint64(wo_c.data_ptr()),
                np.uint64(ns_c.data_ptr()),
                np.uint64(r_c.data_ptr()),
                np.void(bounds_bytes),
                np.uint64(tbl_c.data_ptr()),
                np.uint64(out.data_ptr()),
            ),
            stream=stream,
        )
        ctx.save_for_backward(pos_c)
        ctx.bounds_bytes = bounds_bytes
        ctx.table_shape = hash_table.shape
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None, None]:
        import cupy as cp

        (pos_c,) = ctx.saved_tensors
        n = int(pos_c.shape[0])
        grad_out_c = grad_out.contiguous().float()
        grad_tbl = torch.zeros(ctx.table_shape, device=pos_c.device, dtype=torch.float32)

        mod = _get_nirc_module()
        k_bwd = mod.get_function("fl_nirc_encode_bwd_f32_kernel")
        block = 128
        grid = (n + block - 1) // block
        stream = cp.cuda.Stream.from_external(torch.cuda.current_stream())
        k_bwd(
            (grid,),
            (block,),
            (
                np.int32(n),
                np.uint64(pos_c.data_ptr()),
                np.void(ctx.bounds_bytes),
                np.uint64(grad_out_c.data_ptr()),
                np.uint64(grad_tbl.data_ptr()),
            ),
            stream=stream,
        )
        return grad_tbl, None, None, None, None, None


def pack_inferencing_optimal_fp16(w_row_major: torch.Tensor) -> torch.Tensor:
    """Pack [Out, In] FP16 matrix into [Out//16, In//16, 16, 16] tiles for WMMA col_major loads.

    Each 16x16 tile is stored row-major with respect to w_row_major's [Out, In] slice
    (so columns of the tile correspond to outputs and have stride 16, matching wmma::col_major).
    """
    assert w_row_major.ndim == 2
    out_dim, in_dim = w_row_major.shape
    assert out_dim % 16 == 0 and in_dim % 16 == 0
    w_half = w_row_major.to(dtype=torch.float16).contiguous()
    tiles = w_half.view(out_dim // 16, 16, in_dim // 16, 16).permute(0, 2, 1, 3).contiguous()
    return tiles


@dataclass(frozen=True)
class HashGridConfig:
    levels: int = NIRC_LEVELS
    features_per_level: int = NIRC_FEATURES
    table_size: int = NIRC_TABLE_SIZE
    min_res: int = NIRC_MIN_RES
    max_res: int = NIRC_MAX_RES
    in_dim: int = NIRC_IN_DIM
    hidden_dim: int = NIRC_HIDDEN_DIM
    out_dim: int = NIRC_OUT_DIM
    num_cells: int = NIRC_NUM_CELLS
    primes: tuple[int, int, int] = _PRIMES

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["primes"] = list(self.primes)
        return d


def pack_nirc_bounds(aabb_min: np.ndarray | torch.Tensor, aabb_max: np.ndarray | torch.Tensor) -> bytes:
    bmin = np.asarray(aabb_min.detach().cpu().numpy() if isinstance(aabb_min, torch.Tensor) else aabb_min, dtype=np.float32)
    bmax = np.asarray(aabb_max.detach().cpu().numpy() if isinstance(aabb_max, torch.Tensor) else aabb_max, dtype=np.float32)
    ext = np.maximum(bmax - bmin, 1e-4)
    inv = 1.0 / ext
    return struct.pack(
        "<8f",
        float(bmin[0]), float(bmin[1]), float(bmin[2]), float(inv[0]),
        float(inv[1]), float(inv[2]), 0.0, 0.0,
    )


class FastLightHashGridNIRC(nn.Module):
    """Multi-resolution hash-grid + SH directional encoder + 32->64->64->64 bias-free MLP."""

    def __init__(self, config: HashGridConfig | None = None, seed: int = 42) -> None:
        super().__init__()
        self.cfg = config or HashGridConfig()
        assert self.cfg.levels == NIRC_LEVELS
        assert self.cfg.features_per_level == NIRC_FEATURES
        assert self.cfg.table_size == NIRC_TABLE_SIZE
        assert self.cfg.in_dim == NIRC_IN_DIM
        assert self.cfg.hidden_dim == NIRC_HIDDEN_DIM
        assert self.cfg.out_dim == NIRC_OUT_DIM

        g = torch.Generator()
        g.manual_seed(seed)

        # Master FP32 parameters for accurate Adam updates
        self.hash_table = nn.Parameter(
            torch.empty(NIRC_LEVELS, NIRC_TABLE_SIZE, NIRC_FEATURES, dtype=torch.float32).uniform_(-1e-3, 1e-3, generator=g)
        )
        self.w1 = nn.Parameter(self._kaiming_init((64, 32), g))
        self.w2 = nn.Parameter(self._kaiming_init((64, 64), g))
        self.w3 = nn.Parameter(torch.empty(64, 64, dtype=torch.float32).uniform_(-1e-3, 1e-3, generator=g))

        # FP16 device mirrors for Tensor Core WMMA inference (row-major & InferencingOptimal)
        self.register_buffer("hash_table_fp16", torch.zeros_like(self.hash_table, dtype=torch.float16), persistent=False)
        self.register_buffer("w1_fp16", torch.zeros_like(self.w1, dtype=torch.float16), persistent=False)
        self.register_buffer("w2_fp16", torch.zeros_like(self.w2, dtype=torch.float16), persistent=False)
        self.register_buffer("w3_fp16", torch.zeros_like(self.w3, dtype=torch.float16), persistent=False)
        self.register_buffer("w1_opt", pack_inferencing_optimal_fp16(self.w1.detach()), persistent=False)
        self.register_buffer("w2_opt", pack_inferencing_optimal_fp16(self.w2.detach()), persistent=False)
        self.register_buffer("w3_opt", pack_inferencing_optimal_fp16(self.w3.detach()), persistent=False)
        self._fp16_dirty = True

    @staticmethod
    def _kaiming_init(shape: tuple[int, int], gen: torch.Generator) -> torch.Tensor:
        out_f, in_f = shape
        bound = math.sqrt(6.0 / float(in_f))
        return torch.empty(out_f, in_f, dtype=torch.float32).uniform_(-bound, bound, generator=gen)

    @torch.no_grad()
    def sync_fp16_mirrors(self) -> None:
        self.hash_table_fp16.copy_(self.hash_table.detach().to(torch.float16))
        self.w1_fp16.copy_(self.w1.detach().to(torch.float16))
        self.w2_fp16.copy_(self.w2.detach().to(torch.float16))
        self.w3_fp16.copy_(self.w3.detach().to(torch.float16))
        self.w1_opt.copy_(pack_inferencing_optimal_fp16(self.w1_fp16))
        self.w2_opt.copy_(pack_inferencing_optimal_fp16(self.w2_fp16))
        self.w3_opt.copy_(pack_inferencing_optimal_fp16(self.w3_fp16))
        self._fp16_dirty = False

    def encode_torch(
        self,
        pos: torch.Tensor,
        wo: torch.Tensor,
        ns: torch.Tensor,
        roughness: torch.Tensor,
        aabb_min: torch.Tensor,
        aabb_max: torch.Tensor,
    ) -> torch.Tensor:
        """Pure-PyTorch differentiable hash-grid + SH/normal/roughness encoding -> float32[N, 32]."""
        n = pos.shape[0]
        device = pos.device
        ext = torch.clamp(aabb_max - aabb_min, min=1e-4)
        p_norm = torch.clamp((pos - aabb_min) / ext, 0.0, 1.0)

        hash_feats = []
        p0, p1, p2 = _PRIMES
        for lvl in range(NIRC_LEVELS):
            res = float(NIRC_MIN_RES << lvl)
            scale = res - 1.0
            gp = p_norm * scale
            i0 = torch.clamp(torch.floor(gp).to(torch.int64), 0, int(res) - 2)
            i1 = i0 + 1
            f = gp - i0.to(torch.float32)

            ix0, iy0, iz0 = i0[:, 0], i0[:, 1], i0[:, 2]
            ix1, iy1, iz1 = i1[:, 0], i1[:, 1], i1[:, 2]
            wx1, wy1, wz1 = f[:, 0:1], f[:, 1:2], f[:, 2:3]
            wx0, wy0, wz0 = 1.0 - wx1, 1.0 - wy1, 1.0 - wz1

            tbl = self.hash_table[lvl]  # [65536, 2]

            def corner(cx: torch.Tensor, cy: torch.Tensor, cz: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
                idx = ((cx * p0) ^ (cy * p1) ^ (cz * p2)) & NIRC_TABLE_MASK
                return tbl[idx] * w

            val = (
                corner(ix0, iy0, iz0, wx0 * wy0 * wz0)
                + corner(ix1, iy0, iz0, wx1 * wy0 * wz0)
                + corner(ix0, iy1, iz0, wx0 * wy1 * wz0)
                + corner(ix1, iy1, iz0, wx1 * wy1 * wz0)
                + corner(ix0, iy0, iz1, wx0 * wy0 * wz1)
                + corner(ix1, iy0, iz1, wx1 * wy0 * wz1)
                + corner(ix0, iy1, iz1, wx0 * wy1 * wz1)
                + corner(ix1, iy1, iz1, wx1 * wy1 * wz1)
            )
            hash_feats.append(val)

        # Real SH l=0,1,2 for wo (9 dims)
        wx, wy, wz = wo[:, 0:1], wo[:, 1:2], wo[:, 2:3]
        sh = torch.cat(
            [
                torch.full((n, 1), 0.28209479, device=device, dtype=torch.float32),
                0.48860251 * wy,
                0.48860251 * wz,
                0.48860251 * wx,
                1.09254843 * wx * wy,
                1.09254843 * wy * wz,
                0.31539157 * (3.0 * wz * wz - 1.0),
                1.09254843 * wx * wz,
                0.54627422 * (wx * wx - wy * wy),
            ],
            dim=1,
        )
        r_col = roughness.view(n, 1).to(torch.float32)
        pad = torch.zeros((n, 3), device=device, dtype=torch.float32)
        return torch.cat([*hash_feats, sh, ns.to(torch.float32), r_col, pad], dim=1)

    def mlp_forward_torch(self, x: torch.Tensor) -> torch.Tensor:
        """Pure-PyTorch bias-free MLP forward: 32 -> 64 -> 64 -> 64."""
        x_f = x.to(self.w1.dtype)
        h1 = F.relu(F.linear(x_f, self.w1))
        h2 = F.relu(F.linear(h1, self.w2))
        return F.linear(h2, self.w3)

    def forward(
        self,
        pos: torch.Tensor,
        wo: torch.Tensor,
        ns: torch.Tensor,
        roughness: torch.Tensor,
        aabb_min: torch.Tensor,
        aabb_max: torch.Tensor,
        bounds_bytes: bytes | None = None,
    ) -> torch.Tensor:
        if pos.is_cuda and bounds_bytes is not None:
            x = _CudaHashEncode.apply(self.hash_table, pos, wo, ns, roughness, bounds_bytes)
        else:
            x = self.encode_torch(pos, wo, ns, roughness, aabb_min, aabb_max)
        return self.mlp_forward_torch(x)

    @torch.no_grad()
    def wmma_mlp_forward_cuda(self, x_fp16: torch.Tensor, layout_mode: int = 0) -> torch.Tensor:
        """Evaluate 32 -> 64 -> 64 -> 64 MLP using nvcuda::wmma FP16 Tensor Cores."""
        import cupy as cp

        if self._fp16_dirty:
            self.sync_fp16_mirrors()

        assert x_fp16.is_cuda and x_fp16.ndim == 2 and x_fp16.shape[1] == NIRC_IN_DIM
        n_valid = int(x_fp16.shape[0])
        if n_valid == 0:
            return torch.empty((0, NIRC_OUT_DIM), device=x_fp16.device, dtype=torch.float16)

        n_pad = (n_valid + 15) & ~15
        if n_pad != n_valid:
            x_in = torch.zeros((n_pad, NIRC_IN_DIM), device=x_fp16.device, dtype=torch.float16)
            x_in[:n_valid] = x_fp16.to(torch.float16)
        else:
            x_in = x_fp16.to(torch.float16).contiguous()

        y_out = torch.empty((n_pad, NIRC_OUT_DIM), device=x_fp16.device, dtype=torch.float16)
        w1 = pack_inferencing_optimal_fp16(self.w1_fp16) if layout_mode == 1 else self.w1_fp16
        w2 = pack_inferencing_optimal_fp16(self.w2_fp16) if layout_mode == 1 else self.w2_fp16
        w3 = pack_inferencing_optimal_fp16(self.w3_fp16) if layout_mode == 1 else self.w3_fp16

        mod = _get_nirc_module()
        k_mlp = mod.get_function("fl_nirc_wmma_mlp_kernel")
        block = 128  # 4 warps = 64 queries/block
        grid = (n_pad + 63) // 64
        stream = cp.cuda.Stream.from_external(torch.cuda.current_stream())
        k_mlp(
            (grid,),
            (block,),
            (
                np.int32(n_valid),
                np.uint64(x_in.data_ptr()),
                np.uint64(w1.data_ptr()),
                np.uint64(w2.data_ptr()),
                np.uint64(w3.data_ptr()),
                np.uint64(y_out.data_ptr()),
                np.int32(layout_mode),
            ),
            stream=stream,
        )
        return y_out[:n_valid]

    @torch.no_grad()
    def fused_infer_gbuffer_cuda(
        self,
        n_valid: int,
        pos_depth: torch.Tensor,
        snorm_rough: torch.Tensor,
        wo_or_null: torch.Tensor | None,
        cam_pos: tuple[float, float, float],
        use_cam_wo: bool,
        bounds_bytes: bytes,
        out_cells: torch.Tensor,
        layout_mode: int = 0,
    ) -> None:
        """Fused hash-grid + SH encode + WMMA Tensor Core MLP inference directly into out_cells."""
        import cupy as cp

        if self._fp16_dirty:
            self.sync_fp16_mirrors()

        mod = _get_nirc_module()
        k_fused = mod.get_function("fl_nirc_fused_infer_kernel")
        smem, resident = _infer_launch_geometry(k_fused)
        block = 32 * INFER_WARPS
        grid = max(1, min(resident, (n_valid + 16 * INFER_WARPS - 1) // (16 * INFER_WARPS)))
        stream = cp.cuda.Stream.from_external(torch.cuda.current_stream())
        w1 = (self.w1_opt if layout_mode == 1 else self.w1_fp16)
        w2 = (self.w2_opt if layout_mode == 1 else self.w2_fp16)
        w3 = (self.w3_opt if layout_mode == 1 else self.w3_fp16)
        k_fused(
            (grid,),
            (block,),
            (
                np.int32(n_valid),
                np.uint64(pos_depth.data_ptr()),
                np.uint64(snorm_rough.data_ptr()),
                np.uint64(wo_or_null.data_ptr() if wo_or_null is not None else 0),
                np.void(struct.pack("<3f", float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))),
                np.int32(1 if use_cam_wo else 0),
                np.uint64(0),
                np.void(bounds_bytes),
                np.uint64(self.hash_table_fp16.data_ptr()),
                np.uint64(w1.data_ptr()),
                np.uint64(w2.data_ptr()),
                np.uint64(w3.data_ptr()),
                np.uint64(out_cells.data_ptr()),
                np.int32(layout_mode),
            ),
            stream=stream,
            shared_mem=smem,
        )

    def fused_infer_bounce_cuda(
        self,
        kernel: Any,
        n_valid: int,
        x1_pos_depth: torch.Tensor,
        x1_snorm_rough: torch.Tensor,
        x1_wo: torch.Tensor,
        x1_kd_f0_pack: torch.Tensor,
        bounds_bytes: bytes,
        out_bounce: torch.Tensor,
        layout_mode: int = 1,
    ) -> None:
        """Q1 inference fused with the BSDF integration at the GI hit: one float4
        of outgoing multi-bounce radiance per pixel instead of 16 raw cells.

        `kernel` is fl_nirc_fused_infer_bounce_kernel from the ReSTIR module,
        which has the BSDF code this epilogue needs.
        """
        import cupy as cp

        if self._fp16_dirty:
            self.sync_fp16_mirrors()
        smem, resident = _infer_launch_geometry(kernel)
        grid = max(1, min(resident, (n_valid + 16 * INFER_WARPS - 1) // (16 * INFER_WARPS)))
        w1 = (self.w1_opt if layout_mode == 1 else self.w1_fp16)
        w2 = (self.w2_opt if layout_mode == 1 else self.w2_fp16)
        w3 = (self.w3_opt if layout_mode == 1 else self.w3_fp16)
        kernel(
            (grid,),
            (32 * INFER_WARPS,),
            (
                np.int32(n_valid),
                np.uint64(x1_pos_depth.data_ptr()),
                np.uint64(x1_snorm_rough.data_ptr()),
                np.uint64(x1_wo.data_ptr()),
                np.void(bounds_bytes),
                np.uint64(self.hash_table_fp16.data_ptr()),
                np.uint64(w1.data_ptr()),
                np.uint64(w2.data_ptr()),
                np.uint64(w3.data_ptr()),
                np.int32(layout_mode),
                np.uint64(x1_kd_f0_pack.data_ptr()),
                np.uint64(out_bounce.data_ptr()),
            ),
            stream=cp.cuda.Stream.from_external(torch.cuda.current_stream()),
            shared_mem=smem,
        )

    def compute_loss(
        self,
        pos: torch.Tensor,
        wo: torch.Tensor,
        ns: torch.Tensor,
        roughness: torch.Tensor,
        aabb_min: torch.Tensor,
        aabb_max: torch.Tensor,
        target_bin: torch.Tensor,
        target_rad: torch.Tensor,
        next_pos: torch.Tensor | None = None,
        next_wo: torch.Tensor | None = None,
        next_ns: torch.Tensor | None = None,
        next_roughness: torch.Tensor | None = None,
        next_valid: torch.Tensor | None = None,
        immediate_rad: torch.Tensor | None = None,
        beta_weight: torch.Tensor | None = None,
        bounds_bytes: bytes | None = None,
        sample_weight: torch.Tensor | None = None,
        huber_beta: float = 8.0,
        td_weight: float = 0.35,
    ) -> torch.Tensor:
        """Compute unbiased relative-L2 linear-space loss over log1p-compressed NIRC predictions + 1-step Bellman residual.

        sample_weight (N,) of 0/1 averages over the weighted samples only, so a
        fixed-size batch with invalid entries (zero weight) trains exactly like
        the compacted batch of its valid entries.
        """

        def reduce(x: torch.Tensor) -> torch.Tensor:
            if sample_weight is None:
                return x.mean()
            per_sample = x.mean(dim=1) if x.ndim == 2 else x
            return (per_sample * sample_weight).sum() / sample_weight.sum().clamp_min(1.0)

        raw_out = self.forward(pos, wo, ns, roughness, aabb_min, aabb_max, bounds_bytes=bounds_bytes)
        cells = raw_out.view(-1, NIRC_NUM_CELLS, 4)
        idx = torch.arange(cells.shape[0], device=cells.device)
        pred_log = cells[idx, target_bin, :3].clamp(-4.0, 9.0)
        pred_logit = cells[idx, target_bin, 3]

        # Invert log1p compression into linear radiance; Huber (beta=8) preserves
        # unbiased relative-L2 across lamp bounces while damping extreme MC fireflies.
        pred_lin = torch.sign(pred_log) * torch.expm1(torch.abs(pred_log))
        tgt_c = target_rad.clamp(0.0, 1e3)
        scale = pred_lin.detach().clamp_min(0.0) + 0.15
        loss_path = 8.0 * reduce(F.smooth_l1_loss(pred_lin / scale, tgt_c / scale, beta=huber_beta, reduction="none"))

        # Train guiding logit to approximate log1p luminance of incoming radiance
        tgt_lum = 0.2126 * tgt_c[:, 0] + 0.7152 * tgt_c[:, 1] + 0.0722 * tgt_c[:, 2]
        tgt_logit = torch.log1p(tgt_lum)
        loss_logit = 0.1 * reduce((pred_logit - tgt_logit).square())

        loss = loss_path + loss_logit

        # 1-step rendering-equation semi-gradient residual in bounded linear relative-L2 space
        if (
            next_pos is not None
            and next_wo is not None
            and next_ns is not None
            and next_roughness is not None
            and next_valid is not None
            and immediate_rad is not None
            and beta_weight is not None
            and td_weight > 0.0
        ):
            with torch.no_grad():
                n_out = self.forward(next_pos, next_wo, next_ns, next_roughness, aabb_min, aabb_max, bounds_bytes=bounds_bytes)
                n_cells = n_out.view(-1, NIRC_NUM_CELLS, 4)[..., :3]
                n_irrad = expm1_signed(n_cells).clamp_min(0.0).mean(dim=1)
                rhs_rad = (immediate_rad + beta_weight * n_irrad * next_valid.unsqueeze(-1).to(torch.float32)).clamp(0.0, 1e3)
            loss = loss + td_weight * 8.0 * reduce(F.smooth_l1_loss(pred_lin / scale, rhs_rad / scale, beta=huber_beta, reduction="none"))

        return loss

    def save_checkpoint(self, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.sync_fp16_mirrors()
        payload = {
            "format": "FastLightNIRC",
            "version": 1,
            "config": self.cfg.to_dict(),
            "state_dict": {
                "hash_table": self.hash_table.detach().cpu().to(torch.float16),
                "w1": self.w1.detach().cpu().to(torch.float32),
                "w2": self.w2.detach().cpu().to(torch.float32),
                "w3": self.w3.detach().cpu().to(torch.float32),
            },
            "metadata": metadata or {},
        }
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        device: str | torch.device = "cuda",
        load_hash_table: bool = True,
    ) -> tuple["FastLightHashGridNIRC", dict[str, Any]]:
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
        model = cls()
        sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
        with torch.no_grad():
            if load_hash_table and "hash_table" in sd:
                model.hash_table.copy_(sd["hash_table"].to(torch.float32))
            model.w1.copy_(sd["w1"].to(torch.float32))
            model.w2.copy_(sd["w2"].to(torch.float32))
            model.w3.copy_(sd["w3"].to(torch.float32))
        model = model.to(device)
        model.sync_fp16_mirrors()
        return model, ckpt.get("metadata", {})
