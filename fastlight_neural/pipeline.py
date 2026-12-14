"""End-to-end Stage 2 FastLight Neural Lighting Pipeline."""

from __future__ import annotations

import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("CUPY_CACHE_DIR", str(Path(__file__).resolve().parent.parent / ".cuda"))
import cupy as cp  # noqa: E402

from fastlight_rt.renderer import (  # noqa: E402
    FastLightRayTracer,
    _pack_camera,
)
from fastlight_rt.agx import agx_lut_float4  # noqa: E402
from fastlight_rt.schema import CameraDesc, FastLightScene, LightDesc  # noqa: E402

from .hashgrid import FastLightHashGridNIRC, pack_nirc_bounds  # noqa: E402
from .restir import ReSTIRBuffers, get_restir_module  # noqa: E402
from .temporal import TemporalBuffers, get_temporal_module  # noqa: E402


@dataclass
class NeuralConfig:
    spp: int = 1
    restir_di_candidates: int = 8
    enable_nirc: bool = True
    enable_restir_di: bool = True
    enable_restir_gi: bool = True
    enable_two_stream: bool = True
    enable_temporal: bool = True
    enable_atrous: bool = True
    atrous_passes: int = 5
    phi_lum_diff: float = 9.0
    phi_lum_spec: float = 3.0
    max_hist_diff: float = 16.0
    max_hist_spec: float = 16.0
    guide_strength: float = 0.50
    sample_clamp_indirect: float = 20.0
    online_train: bool = True
    online_batch_size: int = 1024
    online_steps_per_frame: int = 1
    # Replay each training step as one captured CUDA graph: the step is ~0.8 ms of
    # GPU work but ~5 ms of kernel launches when issued op by op.
    online_train_cuda_graph: bool = True
    online_train_interval: int = 4
    online_replay_bounces: int = 6
    nirc_lr: float = 4.0e-3
    look: str = "Medium High Contrast"
    use_jitter: bool = True
    seed: int = 12345


@dataclass
class FrameResult:
    linear_rgb: np.ndarray | None
    agx_srgb: np.ndarray | None
    frame_index: int
    gpu_ms: float
    trace_ms: float
    nirc_infer_ms: float
    nirc_train_ms: float
    temporal_ms: float
    total_ms: float
    peak_vram_mb: float
    loss: float


class FastLightNeuralPipeline:
    """Real-time neural lighting pipeline: G-buffer + NIRC + ReSTIR DI/GI + Temporal/À-Trous + AgX."""

    def __init__(
        self,
        scene: FastLightScene,
        config: NeuralConfig | None = None,
        init_weights: str | Path | None = None,
        device: str | torch.device = "cuda",
    ) -> None:
        self.scene = scene
        self.cfg = config or NeuralConfig()
        self.device = torch.device(device)
        self._agx_luts: dict[str, tuple[torch.Tensor, int, float, float]] = {}
        self.frame_idx = 0

        # Reuse M1's exact scene upload & LBVH
        self.rt = FastLightRayTracer(scene)
        cp.cuda.Stream.null.synchronize()

        bmin, bmax = scene.scene_bounds
        # Expand bounds slightly to avoid clamping boundary geometry
        pad = np.maximum((bmax - bmin) * 0.02, 1e-2).astype(np.float32)
        self.aabb_min_np = (bmin - pad).astype(np.float32)
        self.aabb_max_np = (bmax + pad).astype(np.float32)
        self.aabb_min_t = torch.tensor(self.aabb_min_np, device=self.device, dtype=torch.float32)
        self.aabb_max_t = torch.tensor(self.aabb_max_np, device=self.device, dtype=torch.float32)
        self.bounds_bytes = pack_nirc_bounds(self.aabb_min_np, self.aabb_max_np)

        # NIRC model
        if init_weights is not None:
            self.nirc, self.init_meta = FastLightHashGridNIRC.load_checkpoint(
                init_weights, device=self.device, load_hash_table=True
            )
        else:
            self.nirc = FastLightHashGridNIRC(seed=self.cfg.seed).to(self.device)
            self.nirc.sync_fp16_mirrors()
            self.init_meta = {}

        # Learning rates live on the GPU so a captured training step can read them:
        # _lr_base is set from the host before each step, and the step copies it
        # (gated on the batch having enough valid samples) into each group's lr.
        self._lr_scale = (0.15, 1.0)
        self._lr_base = [torch.tensor(self.cfg.nirc_lr * f, device=self.device) for f in self._lr_scale]
        self.opt = torch.optim.AdamW(
            [
                {"params": [self.nirc.hash_table], "lr": self._lr_base[0].clone(), "weight_decay": 1e-3},
                {"params": [self.nirc.w1, self.nirc.w2, self.nirc.w3], "lr": self._lr_base[1].clone(), "weight_decay": 1e-5},
            ],
            lr=self.cfg.nirc_lr,
            fused=True,
            capturable=True,
        )
        self._train_graph: torch.cuda.CUDAGraph | None = None
        self._train_graph_key: tuple | None = None
        self._graph_loss: torch.Tensor | None = None

        # Compile CUDA modules
        self.restir_mod = get_restir_module()
        self.temporal_mod = get_temporal_module()

        self._k_gbuf = self.restir_mod.get_function("fl_primary_gbuffer_kernel")
        self._k_di_init = self.restir_mod.get_function("fl_restir_di_initial_kernel")
        self._k_di_reuse = self.restir_mod.get_function("fl_restir_di_reuse_shade_kernel")
        self._k_gi_trace = self.restir_mod.get_function("fl_gi_trace_and_nee_kernel")
        self._k_gi_comb = self.restir_mod.get_function("fl_gi_combine_and_reuse_kernel")
        self._k_q1_bounce = self.restir_mod.get_function("fl_nirc_fused_infer_bounce_kernel")
        self._k_replay = self.restir_mod.get_function("fl_nirc_trace_multibounce_replay_kernel")

        self._k_temp = self.temporal_mod.get_function("fl_temporal_reproject_kernel")
        self._k_atrous = self.temporal_mod.get_function("fl_atrous_denoise_kernel")
        self._k_remod = self.temporal_mod.get_function("fl_remodulate_and_tonemap_kernel")
        self._k_taa = self.temporal_mod.get_function("fl_taa_resolve_kernel")

        # Pre-allocated online multi-bounce replay tensors (512 paths x 3 vertices = 1536 samples)
        rb_b = max(self.cfg.online_batch_size, 512) * 3
        self._rp_pos = torch.empty((rb_b, 3), device=self.device, dtype=torch.float32)
        self._rp_wo = torch.empty((rb_b, 3), device=self.device, dtype=torch.float32)
        self._rp_ns = torch.empty((rb_b, 3), device=self.device, dtype=torch.float32)
        self._rp_rough = torch.empty((rb_b,), device=self.device, dtype=torch.float32)
        self._rp_bin = torch.empty((rb_b,), device=self.device, dtype=torch.int32)
        self._rp_tgt = torch.empty((rb_b, 3), device=self.device, dtype=torch.float32)
        self._rp_npos = torch.empty((rb_b, 3), device=self.device, dtype=torch.float32)
        self._rp_nwo = torch.empty((rb_b, 3), device=self.device, dtype=torch.float32)
        self._rp_nns = torch.empty((rb_b, 3), device=self.device, dtype=torch.float32)
        self._rp_nrough = torch.empty((rb_b,), device=self.device, dtype=torch.float32)
        self._rp_imm = torch.empty((rb_b, 3), device=self.device, dtype=torch.float32)
        self._rp_beta = torch.empty((rb_b, 3), device=self.device, dtype=torch.float32)
        self._rp_nvalid = torch.empty((rb_b,), device=self.device, dtype=torch.int32)
        self._rp_valid = torch.empty((rb_b,), device=self.device, dtype=torch.int32)
        self._last_loss: torch.Tensor | float = 0.0
        self._train_steps = 0
        self._aabb_center = (0.5 * (self.aabb_min_t + self.aabb_max_t)).reshape(1, 3)
        self._unit_z = torch.tensor([[0.0, 0.0, 1.0]], device=self.device)

        w, h = int(scene.camera.width), int(scene.camera.height)
        self.restir_buf = ReSTIRBuffers(w, h, device=self.device)
        self.temporal_buf = TemporalBuffers(w, h, device=self.device)

        vp = scene.camera.view_proj if len(scene.camera.view_proj) == 16 else scene.camera.compute_view_proj()
        self.prev_vp_gpu = torch.tensor(vp, device=self.device, dtype=torch.float32)
        self.curr_vp_list = list(vp)

        self._env_bytes = self.rt.pack_env()

    def reset_temporal(self) -> None:
        self.frame_idx = 0
        self.restir_buf.reset_temporal()
        self.temporal_buf.reset()

    def update_camera(self, camera: CameraDesc) -> None:
        """Update active camera and carry previous frame's view-projection matrix for motion vectors."""
        prev_vp = list(self.curr_vp_list)
        camera.prev_view_proj = prev_vp
        curr_vp = camera.compute_view_proj()
        camera.view_proj = curr_vp
        self.curr_vp_list = list(curr_vp)
        self.prev_vp_gpu.copy_(torch.tensor(prev_vp, device=self.device, dtype=torch.float32))
        self.rt.update_camera(camera)
        self.scene.camera = camera

    def update_lights(self, lights: list[LightDesc], env: Any = None) -> None:
        """Update analytic lights (and optional environment) with zero BVH rebuild."""
        self.rt.update_lights(lights)
        self.scene.lights = lights
        if env is not None:
            self.scene.env = env
            self.update_env()
        # Restart the LR decay so NIRC re-adapts quickly after lighting edits
        self._train_steps = 0
        cp.cuda.Stream.null.synchronize()

    def update_env(self) -> None:
        self._env_bytes = self.rt.pack_env()

    def _ptr_hdri(self) -> tuple[np.uint64, np.uint64, np.uint64]:
        if self.scene.env.mode == "hdri" and self.scene.env.env_map is not None:
            return (
                np.uint64(self.rt.env_map_gpu.data.ptr),
                np.uint64(self.rt.env_marg_gpu.data.ptr),
                np.uint64(self.rt.env_cond_gpu.data.ptr),
            )
        return np.uint64(0), np.uint64(0), np.uint64(0)

    def _agx_lut(self, look: str) -> tuple[torch.Tensor, int, float, float]:
        """Blender-baked AgX table for `look` on the GPU (cached per look)."""
        cached = self._agx_luts.get(look)
        if cached is None:
            packed, n, log_min, log_max = agx_lut_float4(look)
            cached = (torch.from_numpy(packed).to(self.device), n, log_min, log_max)
            self._agx_luts[look] = cached
        return cached

    def _online_train_step(self, w: int, h: int, frame_seed: int, cam_arg: np.void, env_arg: np.void) -> float:
        if not (self.cfg.enable_nirc and self.cfg.online_train):
            return 0.0
        if self.cfg.online_train_interval > 1 and (self.frame_idx % self.cfg.online_train_interval) != 0:
            return self._last_loss

        rb = self.restir_buf
        batch_paths = int(self.cfg.online_batch_size)
        batch_samples = batch_paths * 3
        env_map_ptr, env_marg_ptr, env_cond_ptr = self._ptr_hdri()
        cp_stream = cp.cuda.Stream.from_external(torch.cuda.current_stream())
        block = 128
        grid = (batch_paths + block - 1) // block

        self._k_replay(
            (grid,),
            (block,),
            (
                np.int32(batch_paths),
                np.int32(w),
                np.int32(h),
                np.int32(self.cfg.online_replay_bounces),
                np.float32(self.cfg.sample_clamp_indirect),
                np.uint64((frame_seed ^ 0xBB67AE8584CAA73B) & 0xFFFFFFFFFFFFFFFF),
                np.int32(self.scene.num_triangles),
                np.uint64(self.rt.bvh.nodes.data.ptr),
                np.uint64(self.rt.positions_gpu.data.ptr),
                np.uint64(self.rt.normals_gpu.data.ptr),
                np.uint64(self.rt.tangents_gpu.data.ptr),
                np.uint64(self.rt.uvs_gpu.data.ptr),
                np.uint64(self.rt.indices_gpu.data.ptr),
                np.uint64(self.rt.tri_mat_ids_gpu.data.ptr),
                np.uint64(self.rt.tri_obj_ids_gpu.data.ptr),
                np.uint64(self.rt.materials_gpu.data.ptr),
                np.uint64(self.rt.tex_data_gpu.data.ptr),
                np.uint64(self.rt.tex_info_gpu.data.ptr),
                np.int32(self.rt.num_lights),
                np.uint64(self.rt.lights_gpu.data.ptr),
                np.int32(self.rt.num_emissive),
                np.uint64(self.rt.em_tri_indices_gpu.data.ptr),
                np.uint64(self.rt.em_tri_cdf_gpu.data.ptr),
                np.uint64(self.rt.tri_em_pmf_area_gpu.data.ptr),
                env_arg,
                env_map_ptr,
                env_marg_ptr,
                env_cond_ptr,
                cam_arg,
                np.uint64(rb.pos_depth.data_ptr()),
                np.uint64(rb.gnorm_obj.data_ptr()),
                np.uint64(rb.snorm_rough.data_ptr()),
                np.uint64(self._rp_pos.data_ptr()),
                np.uint64(self._rp_wo.data_ptr()),
                np.uint64(self._rp_ns.data_ptr()),
                np.uint64(self._rp_rough.data_ptr()),
                np.uint64(self._rp_bin.data_ptr()),
                np.uint64(self._rp_tgt.data_ptr()),
                np.uint64(self._rp_npos.data_ptr()),
                np.uint64(self._rp_nwo.data_ptr()),
                np.uint64(self._rp_nns.data_ptr()),
                np.uint64(self._rp_nrough.data_ptr()),
                np.uint64(self._rp_imm.data_ptr()),
                np.uint64(self._rp_beta.data_ptr()),
                np.uint64(self._rp_nvalid.data_ptr()),
                np.uint64(self._rp_valid.data_ptr()),
            ),
            stream=cp_stream,
        )

        use_graph = self.cfg.online_train_cuda_graph
        key = (batch_samples, self.bounds_bytes, id(self.nirc))
        if use_graph and self._train_graph_key != key:
            self._capture_train_graph(batch_samples)
            self._train_graph_key = key
        for _ in range(max(1, self.cfg.online_steps_per_frame)):
            decay = max(0.97 ** self._train_steps, 0.20)
            for base, f in zip(self._lr_base, self._lr_scale):
                base.fill_(self.cfg.nirc_lr * f * decay)
            if use_graph:
                self._train_graph.replay()
                self._last_loss = self._graph_loss
            else:
                self.opt.zero_grad(set_to_none=True)
                self._last_loss = self._train_step_body(batch_samples)
            self._train_steps += 1
        return self._last_loss

    def _train_batch(self, n: int) -> dict[str, torch.Tensor]:
        """The first n replay samples as a fixed-size batch. Invalid samples get
        benign inputs and zero weight, so the step has static shapes and needs no
        host sync, and trains exactly like the compacted batch of valid samples."""
        valid = self._rp_valid[:n] > 0
        nvalid = (self._rp_nvalid[:n] > 0) & valid
        v, nv = valid.unsqueeze(-1), nvalid.unsqueeze(-1)
        c, z = self._aabb_center, self._unit_z

        def radiance(x: torch.Tensor, posinf: float, hi: float) -> torch.Tensor:
            return torch.where(v, torch.nan_to_num(x, nan=0.0, posinf=posinf, neginf=0.0).clamp(0.0, hi), 0.0)

        return {
            "pos": torch.where(v, self._rp_pos[:n], c),
            "wo": torch.where(v, self._rp_wo[:n], z),
            "ns": torch.where(v, self._rp_ns[:n], z),
            "rough": torch.where(valid, self._rp_rough[:n], 0.5),
            "bin": torch.where(valid, self._rp_bin[:n], 0).long().clamp(0, 15),
            "tgt": radiance(self._rp_tgt[:n], 20.0, 1e3),
            "next_pos": torch.where(nv, self._rp_npos[:n], c),
            "next_wo": torch.where(nv, self._rp_nwo[:n], z),
            "next_ns": torch.where(nv, self._rp_nns[:n], z),
            "next_rough": torch.where(nvalid, self._rp_nrough[:n], 0.5),
            "next_valid": nvalid,
            "imm": radiance(self._rp_imm[:n], 20.0, 1e3),
            "beta": radiance(self._rp_beta[:n], 1.0, 1.0),
            "weight": valid.to(torch.float32),
        }

    def _train_step_body(self, n: int) -> torch.Tensor:
        """One optimizer step on the replay buffers; no host sync, so it can be captured."""
        b = self._train_batch(n)
        loss = self.nirc.compute_loss(
            b["pos"], b["wo"], b["ns"], b["rough"],
            self.aabb_min_t, self.aabb_max_t,
            b["bin"], b["tgt"],
            next_pos=b["next_pos"],
            next_wo=b["next_wo"],
            next_ns=b["next_ns"],
            next_roughness=b["next_rough"],
            next_valid=b["next_valid"],
            immediate_rad=b["imm"],
            beta_weight=b["beta"],
            bounds_bytes=self.bounds_bytes,
            sample_weight=b["weight"],
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.nirc.parameters(), 1.0)
        # Too few valid samples (e.g. a view of open sky): leave the weights alone.
        gate = (b["weight"].sum() >= 32.0).to(torch.float32)
        for group, base in zip(self.opt.param_groups, self._lr_base):
            group["lr"].copy_(base * gate)
        self.opt.step()
        self.nirc.sync_fp16_mirrors()
        return loss.detach()

    def _capture_train_graph(self, n: int) -> None:
        """Capture _train_step_body as a CUDA graph. Capture needs a few eager warm-up
        steps first; the weights and optimizer state they change are restored."""
        params = list(self.nirc.parameters())
        saved = [p.detach().clone() for p in params]
        saved_state = {p: {k: v.clone() for k, v in self.opt.state[p].items()} for p in params if self.opt.state.get(p)}
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self.opt.zero_grad(set_to_none=True)
                self._train_step_body(n)
        torch.cuda.current_stream().wait_stream(side)
        with torch.no_grad():
            for p, sp in zip(params, saved):
                p.copy_(sp)
            for p in params:
                for k, v in self.opt.state.get(p, {}).items():
                    v.copy_(saved_state[p][k]) if p in saved_state else v.zero_()
        self.opt.zero_grad(set_to_none=True)
        self._train_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._train_graph):
            self._graph_loss = self._train_step_body(n)
        self.nirc.sync_fp16_mirrors()

    def render_frame(
        self,
        spp: int | None = None,
        width: int | None = None,
        height: int | None = None,
        return_agx: bool = True,
        return_linear: bool = True,
        sync_timing: bool = True,
    ) -> FrameResult:
        """Render one interactive frame with synchronized CUDA-event timing and VRAM tracking."""
        t_wall0 = time.perf_counter()
        eff_spp = int(spp or self.cfg.spp)
        w = int(width or self.scene.camera.width)
        h = int(height or self.scene.camera.height)
        num_pixels = w * h

        if self.restir_buf.width != w or self.restir_buf.height != h:
            self.restir_buf.resize(w, h)
            self.temporal_buf.resize(w, h)
            self.frame_idx = 0

        rb = self.restir_buf
        tb = self.temporal_buf
        cam = self.scene.camera
        cam_bytes = _pack_camera(cam, width=w, height=h)
        cam_arg = np.void(cam_bytes)
        env_arg = np.void(self._env_bytes)
        env_map_ptr, env_marg_ptr, env_cond_ptr = self._ptr_hdri()

        stream_pt = torch.cuda.current_stream()
        cp_stream = cp.cuda.Stream.from_external(stream_pt)

        ev_start = torch.cuda.Event(enable_timing=True)
        ev_gbuf = torch.cuda.Event(enable_timing=True)
        ev_q0 = torch.cuda.Event(enable_timing=True)
        ev_trace = torch.cuda.Event(enable_timing=True)
        ev_q1 = torch.cuda.Event(enable_timing=True)
        ev_gi_comb = torch.cuda.Event(enable_timing=True)
        ev_temp = torch.cuda.Event(enable_timing=True)
        ev_train = torch.cuda.Event(enable_timing=True)

        block = 128
        grid = (num_pixels + block - 1) // block
        frame_seed = (self.cfg.seed ^ (self.frame_idx * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF

        ev_start.record(stream_pt)

        # 1. Primary G-Buffer
        self._k_gbuf(
            (grid,),
            (block,),
            (
                np.int32(w), np.int32(h),
                np.int32(1 if self.cfg.use_jitter else 0),
                np.uint64(frame_seed),
                np.int32(self.scene.num_triangles),
                np.uint64(self.rt.bvh.nodes.data.ptr),
                np.uint64(self.rt.positions_gpu.data.ptr),
                np.uint64(self.rt.normals_gpu.data.ptr),
                np.uint64(self.rt.tangents_gpu.data.ptr),
                np.uint64(self.rt.uvs_gpu.data.ptr),
                np.uint64(self.rt.indices_gpu.data.ptr),
                np.uint64(self.rt.tri_mat_ids_gpu.data.ptr),
                np.uint64(self.rt.tri_obj_ids_gpu.data.ptr),
                np.uint64(self.rt.materials_gpu.data.ptr),
                np.uint64(self.rt.tex_data_gpu.data.ptr),
                np.uint64(self.rt.tex_info_gpu.data.ptr),
                env_arg,
                env_map_ptr,
                cam_arg,
                np.uint64(self.prev_vp_gpu.data_ptr()),
                np.uint64(rb.pos_depth.data_ptr()),
                np.uint64(rb.gnorm_obj.data_ptr()),
                np.uint64(rb.snorm_rough.data_ptr()),
                np.uint64(rb.kd_metal.data_ptr()),
                np.uint64(rb.f0_trans.data_ptr()),
                np.uint64(rb.emit_hit.data_ptr()),
                np.uint64(rb.motion_uv.data_ptr()),
            ),
            stream=cp_stream,
        )
        ev_gbuf.record(stream_pt)

        # 2. Primary NIRC Tensor Core inference (Q0) — skipped at > 1.2M px when Q1 handles multi-bounce for 30+ FPS 1080p
        use_q0 = self.cfg.enable_nirc and (num_pixels <= 1_200_000)
        if use_q0:
            self.nirc.fused_infer_gbuffer_cuda(
                num_pixels,
                rb.pos_depth,
                rb.snorm_rough,
                None,
                (cam.position[0], cam.position[1], cam.position[2]),
                True,
                self.bounds_bytes,
                rb.nirc_q0_cells,
                layout_mode=1,
            )
        ev_q0.record(stream_pt)

        # 3. Multi-SPP DI + GI loop
        if eff_spp > 1:
            rb.diff_di_acc.zero_()
            rb.spec_di_acc.zero_()
            rb.diff_gi_acc.zero_()
            rb.spec_gi_acc.zero_()

        eff_di_cands = self.cfg.restir_di_candidates
        if num_pixels > 1_200_000:
            eff_di_cands = min(eff_di_cands, 5)
        eff_atrous = self.cfg.atrous_passes
        if num_pixels > 1_200_000:
            eff_atrous = min(eff_atrous, 3)

        nirc_q1_ms = 0.0
        for s_idx in range(eff_spp):
            s_seed = (frame_seed ^ ((s_idx + 1) * 0xD1B54A32D192ED03)) & 0xFFFFFFFFFFFFFFFF
            use_prev = 1 if (self.frame_idx > 0 and s_idx == 0) else 0

            # ReSTIR DI Initial
            self._k_di_init(
                (grid,),
                (block,),
                (
                    np.int32(w), np.int32(h),
                    np.int32(eff_di_cands if self.cfg.enable_restir_di else 1),
                    np.uint64(s_seed),
                    np.int32(self.scene.num_triangles),
                    np.uint64(self.rt.bvh.nodes.data.ptr),
                    np.uint64(self.rt.positions_gpu.data.ptr),
                    np.uint64(self.rt.indices_gpu.data.ptr),
                    np.uint64(self.rt.tri_mat_ids_gpu.data.ptr),
                    np.uint64(self.rt.materials_gpu.data.ptr),
                    np.uint64(self.rt.uvs_gpu.data.ptr),
                    np.uint64(self.rt.tex_data_gpu.data.ptr),
                    np.uint64(self.rt.tex_info_gpu.data.ptr),
                    np.int32(self.rt.num_lights),
                    np.uint64(self.rt.lights_gpu.data.ptr),
                    np.int32(self.rt.num_emissive),
                    np.uint64(self.rt.em_tri_indices_gpu.data.ptr),
                    np.uint64(self.rt.em_tri_cdf_gpu.data.ptr),
                    env_arg,
                    env_map_ptr,
                    env_marg_ptr,
                    env_cond_ptr,
                    cam_arg,
                    np.uint64(rb.pos_depth.data_ptr()),
                    np.uint64(rb.gnorm_obj.data_ptr()),
                    np.uint64(rb.snorm_rough.data_ptr()),
                    np.uint64(rb.kd_metal.data_ptr()),
                    np.uint64(rb.f0_trans.data_ptr()),
                    np.uint64(rb.di_res_init.data_ptr()),
                    np.uint64(rb.sun_diff.data_ptr()),
                    np.uint64(rb.sun_spec.data_ptr()),
                ),
                stream=cp_stream,
            )

            # ReSTIR DI Temporal + Spatial Reuse + Shade
            self._k_di_reuse(
                (grid,),
                (block,),
                (
                    np.int32(w), np.int32(h),
                    np.int32(1 if (self.cfg.enable_restir_di and use_prev) else 0),
                    np.int32(1 if self.cfg.enable_restir_di else 0),
                    np.uint64(s_seed ^ 0x4F1BBCDC),
                    np.int32(self.scene.num_triangles),
                    np.uint64(self.rt.bvh.nodes.data.ptr),
                    np.uint64(self.rt.positions_gpu.data.ptr),
                    np.uint64(self.rt.indices_gpu.data.ptr),
                    cam_arg,
                    np.uint64(rb.pos_depth.data_ptr()),
                    np.uint64(rb.gnorm_obj.data_ptr()),
                    np.uint64(rb.snorm_rough.data_ptr()),
                    np.uint64(rb.kd_metal.data_ptr()),
                    np.uint64(rb.f0_trans.data_ptr()),
                    np.uint64(rb.motion_uv.data_ptr()),
                    np.uint64(rb.prev_pos_depth.data_ptr()),
                    np.uint64(rb.prev_gnorm_obj.data_ptr()),
                    np.uint64(rb.prev_snorm_rough.data_ptr()),
                    np.uint64(rb.di_res_init.data_ptr()),
                    np.uint64(rb.prev_di_res().data_ptr() if use_prev else 0),
                    np.uint64(rb.sun_diff.data_ptr()),
                    np.uint64(rb.sun_spec.data_ptr()),
                    np.uint64(rb.curr_di_res().data_ptr()),
                    np.uint64(rb.diff_di.data_ptr()),
                    np.uint64(rb.spec_di.data_ptr()),
                ),
                stream=cp_stream,
            )

            # GI 1st-Bounce Trace + Secondary NEE
            self._k_gi_trace(
                (grid,),
                (block,),
                (
                    np.int32(w), np.int32(h),
                    np.int32(1 if use_q0 else 0),
                    np.float32(self.cfg.guide_strength),
                    np.float32(self.cfg.sample_clamp_indirect),
                    np.uint64(s_seed),
                    np.int32(self.scene.num_triangles),
                    np.uint64(self.rt.bvh.nodes.data.ptr),
                    np.uint64(self.rt.positions_gpu.data.ptr),
                    np.uint64(self.rt.normals_gpu.data.ptr),
                    np.uint64(self.rt.tangents_gpu.data.ptr),
                    np.uint64(self.rt.uvs_gpu.data.ptr),
                    np.uint64(self.rt.indices_gpu.data.ptr),
                    np.uint64(self.rt.tri_mat_ids_gpu.data.ptr),
                    np.uint64(self.rt.tri_obj_ids_gpu.data.ptr),
                    np.uint64(self.rt.materials_gpu.data.ptr),
                    np.uint64(self.rt.tex_data_gpu.data.ptr),
                    np.uint64(self.rt.tex_info_gpu.data.ptr),
                    np.int32(self.rt.num_lights),
                    np.uint64(self.rt.lights_gpu.data.ptr),
                    np.int32(self.rt.num_emissive),
                    np.uint64(self.rt.em_tri_indices_gpu.data.ptr),
                    np.uint64(self.rt.em_tri_cdf_gpu.data.ptr),
                    np.uint64(self.rt.tri_em_pmf_area_gpu.data.ptr),
                    env_arg,
                    env_map_ptr,
                    env_marg_ptr,
                    env_cond_ptr,
                    cam_arg,
                    np.uint64(rb.pos_depth.data_ptr()),
                    np.uint64(rb.gnorm_obj.data_ptr()),
                    np.uint64(rb.snorm_rough.data_ptr()),
                    np.uint64(rb.kd_metal.data_ptr()),
                    np.uint64(rb.f0_trans.data_ptr()),
                    np.uint64(rb.nirc_q0_cells.data_ptr() if use_q0 else 0),
                    np.uint64(rb.x1_pos_depth.data_ptr()),
                    np.uint64(rb.x1_snorm_rough.data_ptr()),
                    np.uint64(rb.x1_wo.data_ptr()),
                    np.uint64(rb.x1_direct.data_ptr()),
                    np.uint64(rb.x1_kd_f0_pack.data_ptr()),
                    np.uint64(rb.gi_wi_pdf.data_ptr()),
                    np.uint64(rb.gi_w_diff.data_ptr()),
                    np.uint64(rb.gi_w_spec.data_ptr()),
                ),
                stream=cp_stream,
            )
            ev_trace.record(stream_pt)

            # Secondary NIRC Tensor Core inference (Q1)
            if self.cfg.enable_nirc:
                self.nirc.fused_infer_bounce_cuda(
                    self._k_q1_bounce,
                    num_pixels,
                    rb.x1_pos_depth,
                    rb.x1_snorm_rough,
                    rb.x1_wo,
                    rb.x1_kd_f0_pack,
                    self.bounds_bytes,
                    rb.nirc_q1_bounce,
                    layout_mode=1,
                )
            ev_q1.record(stream_pt)

            # Combine GI + ReSTIR GI Reuse + NIRC Control Variate + Two-Stream Spatial Control
            self._k_gi_comb(
                (grid,),
                (block,),
                (
                    np.int32(w), np.int32(h),
                    np.int32(1 if self.cfg.enable_nirc else 0),
                    np.int32(1 if (self.cfg.enable_restir_gi and use_prev) else 0),
                    np.int32(1 if (self.cfg.enable_nirc and use_q0 and self.cfg.enable_two_stream) else 0),
                    np.float32(self.cfg.sample_clamp_indirect),
                    np.uint64(s_seed ^ 0x6A09E667),
                    cam_arg,
                    np.uint64(rb.pos_depth.data_ptr()),
                    np.uint64(rb.gnorm_obj.data_ptr()),
                    np.uint64(rb.snorm_rough.data_ptr()),
                    np.uint64(rb.kd_metal.data_ptr()),
                    np.uint64(rb.f0_trans.data_ptr()),
                    np.uint64(rb.motion_uv.data_ptr()),
                    np.uint64(rb.prev_pos_depth.data_ptr()),
                    np.uint64(rb.prev_gnorm_obj.data_ptr()),
                    np.uint64(rb.prev_snorm_rough.data_ptr()),
                    np.uint64(rb.x1_pos_depth.data_ptr()),
                    np.uint64(rb.x1_snorm_rough.data_ptr()),
                    np.uint64(rb.x1_wo.data_ptr()),
                    np.uint64(rb.x1_direct.data_ptr()),
                    np.uint64(rb.gi_wi_pdf.data_ptr()),
                    np.uint64(rb.gi_w_diff.data_ptr()),
                    np.uint64(rb.gi_w_spec.data_ptr()),
                    np.uint64(rb.nirc_q0_cells.data_ptr() if use_q0 else 0),
                    np.uint64(rb.nirc_q1_bounce.data_ptr() if self.cfg.enable_nirc else 0),
                    np.uint64(rb.prev_gi_res().data_ptr() if use_prev else 0),
                    np.uint64(rb.curr_gi_res().data_ptr()),
                    np.uint64(rb.diff_gi.data_ptr()),
                    np.uint64(rb.spec_gi.data_ptr()),
                    np.uint64(rb.lo_x1.data_ptr()),
                ),
                stream=cp_stream,
            )

            if eff_spp > 1:
                rb.diff_di_acc += rb.diff_di
                rb.spec_di_acc += rb.spec_di
                rb.diff_gi_acc += rb.diff_gi
                rb.spec_gi_acc += rb.spec_gi

        ev_gi_comb.record(stream_pt)

        if eff_spp > 1:
            inv_spp = 1.0 / float(eff_spp)
            diff_di_in = rb.diff_di_acc * inv_spp
            spec_di_in = rb.spec_di_acc * inv_spp
            diff_gi_in = rb.diff_gi_acc * inv_spp
            spec_gi_in = rb.spec_gi_acc * inv_spp
        else:
            diff_di_in = rb.diff_di
            spec_di_in = rb.spec_di
            diff_gi_in = rb.diff_gi
            spec_gi_in = rb.spec_gi

        # 4. Temporal Reprojection + Variance Clamping + Firefly Suppression
        prev_di = tb.prev_di_buffer()
        curr_di = tb.curr_di_buffer()
        prev_d, prev_s, prev_m, prev_hl = tb.prev_buffers()
        curr_d, curr_s, curr_m, curr_hl = tb.curr_buffers()

        self._k_temp(
            (grid,),
            (block,),
            (
                np.int32(w), np.int32(h),
                np.int32(1 if self.cfg.enable_temporal else 0),
                np.int32(self.frame_idx),
                np.float32(self.cfg.max_hist_diff),
                np.float32(self.cfg.max_hist_spec),
                np.uint64(rb.pos_depth.data_ptr()),
                np.uint64(rb.gnorm_obj.data_ptr()),
                np.uint64(rb.snorm_rough.data_ptr()),
                np.uint64(rb.emit_hit.data_ptr()),
                np.uint64(rb.motion_uv.data_ptr()),
                np.uint64(rb.prev_pos_depth.data_ptr()),
                np.uint64(rb.prev_gnorm_obj.data_ptr()),
                np.uint64(rb.prev_snorm_rough.data_ptr()),
                np.uint64(rb.sun_diff.data_ptr()),
                np.uint64(diff_di_in.data_ptr()),
                np.uint64(spec_di_in.data_ptr()),
                np.uint64(diff_gi_in.data_ptr()),
                np.uint64(spec_gi_in.data_ptr()),
                np.uint64(prev_di.data_ptr()),
                np.uint64(prev_d.data_ptr()),
                np.uint64(prev_s.data_ptr()),
                np.uint64(prev_m.data_ptr()),
                np.uint64(prev_hl.data_ptr()),
                np.uint64(curr_di.data_ptr()),
                np.uint64(curr_d.data_ptr()),
                np.uint64(curr_s.data_ptr()),
                np.uint64(curr_m.data_ptr()),
                np.uint64(curr_hl.data_ptr()),
                np.uint64(tb.variance.data_ptr()),
            ),
            stream=cp_stream,
        )

        # 5. Edge-Stopping À-Trous Wavelet Denoiser (Over Demodulated Buffers)
        in_d, in_s = curr_d, curr_s
        if self.cfg.enable_atrous and eff_atrous > 0:
            for p_idx in range(eff_atrous):
                step_size = 1 << p_idx
                out_d = tb.atrous_diff_a if (p_idx % 2 == 0) else tb.atrous_diff_b
                out_s = tb.atrous_spec_a if (p_idx % 2 == 0) else tb.atrous_spec_b
                self._k_atrous(
                    (grid,),
                    (block,),
                    (
                        np.int32(w), np.int32(h),
                        np.int32(step_size),
                        np.float32(self.cfg.phi_lum_diff),
                        np.float32(self.cfg.phi_lum_spec),
                        np.uint64(rb.pos_depth.data_ptr()),
                        np.uint64(rb.gnorm_obj.data_ptr()),
                        np.uint64(rb.snorm_rough.data_ptr()),
                        np.uint64(rb.emit_hit.data_ptr()),
                        np.uint64(tb.variance.data_ptr()),
                        np.uint64(in_d.data_ptr()),
                        np.uint64(in_s.data_ptr()),
                        np.uint64(out_d.data_ptr()),
                        np.uint64(out_s.data_ptr()),
                    ),
                    stream=cp_stream,
                )
                in_d, in_s = out_d, out_s

        # 6. Crisp Re-modulation + AgX Tonemap + Subpixel TAA Resolve
        look_mode = 1 if "medium high contrast" in self.cfg.look.lower() else 0
        need_agx_buf = bool(return_agx or self.cfg.enable_temporal)
        agx_lut, agx_n, agx_log_min, agx_log_max = self._agx_lut(self.cfg.look)
        self._k_remod(
            (grid,),
            (block,),
            (
                np.int32(w), np.int32(h),
                np.float32(cam.exposure),
                np.int32(look_mode),
                cam_arg,
                np.uint64(rb.pos_depth.data_ptr()),
                np.uint64(rb.snorm_rough.data_ptr()),
                np.uint64(rb.kd_metal.data_ptr()),
                np.uint64(rb.f0_trans.data_ptr()),
                np.uint64(rb.emit_hit.data_ptr()),
                np.uint64(curr_di.data_ptr()),
                np.uint64(in_d.data_ptr()),
                np.uint64(in_s.data_ptr()),
                np.uint64(tb.out_linear.data_ptr() if return_linear else 0),
                np.uint64(tb.out_agx_f32.data_ptr() if need_agx_buf else 0),
                np.uint64(0),
                np.uint64(agx_lut.data_ptr()),
                np.int32(agx_n),
                np.float32(agx_log_min),
                np.float32(agx_log_max),
            ),
            stream=cp_stream,
        )
        curr_taa = tb.curr_taa_buffer()
        if need_agx_buf:
            prev_taa = tb.prev_taa_buffer()
            self._k_taa(
                (grid,),
                (block,),
                (
                    np.int32(w), np.int32(h),
                    np.int32(1 if (self.cfg.enable_temporal and self.cfg.use_jitter) else 0),
                    np.int32(self.frame_idx),
                    np.uint64(rb.motion_uv.data_ptr()),
                    np.uint64(rb.pos_depth.data_ptr()),
                    np.uint64(rb.prev_pos_depth.data_ptr()),
                    np.uint64(tb.out_agx_f32.data_ptr()),
                    np.uint64(prev_taa.data_ptr()),
                    np.uint64(curr_taa.data_ptr()),
                ),
                stream=cp_stream,
            )
        ev_temp.record(stream_pt)

        # 7. Online NIRC training step from multi-bounce replay paths
        loss_val = self._online_train_step(w, h, frame_seed, cam_arg, env_arg)
        ev_train.record(stream_pt)

        # Swap ping-pong buffers & record camera view_proj
        rb.swap_and_save_gbuf()
        tb.swap()
        self.prev_vp_gpu.copy_(torch.tensor(self.curr_vp_list, device=self.device, dtype=torch.float32))
        self.frame_idx += 1

        if sync_timing:
            torch.cuda.synchronize()
            gpu_ms = float(ev_start.elapsed_time(ev_train))
            nirc_infer_ms = (float(ev_gbuf.elapsed_time(ev_q0)) if use_q0 else 0.0) + (float(ev_trace.elapsed_time(ev_q1)) if self.cfg.enable_nirc else 0.0)
            trace_ms = float(ev_start.elapsed_time(ev_gbuf)) + float(ev_q0.elapsed_time(ev_trace))
            temporal_ms = float(ev_gi_comb.elapsed_time(ev_temp))
            nirc_train_ms = float(ev_temp.elapsed_time(ev_train))
        else:
            gpu_ms = nirc_infer_ms = trace_ms = temporal_ms = nirc_train_ms = 0.0

        lin_np = tb.out_linear.detach().cpu().numpy() if return_linear else None
        agx_np = curr_taa.detach().cpu().numpy() if return_agx else None
        total_ms = (time.perf_counter() - t_wall0) * 1000.0
        peak_vram_mb = float(torch.cuda.max_memory_allocated(self.device)) / (1024.0 * 1024.0)

        return FrameResult(
            linear_rgb=lin_np,
            agx_srgb=agx_np,
            frame_index=self.frame_idx - 1,
            gpu_ms=gpu_ms,
            trace_ms=trace_ms,
            nirc_infer_ms=nirc_infer_ms,
            nirc_train_ms=nirc_train_ms,
            temporal_ms=temporal_ms,
            total_ms=total_ms,
            peak_vram_mb=peak_vram_mb,
            loss=float(loss_val),
        )
