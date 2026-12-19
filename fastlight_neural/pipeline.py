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
    cache_terminal_le: bool = False   # cache_depth targets also get the next vertex's emission (Cycles' terminal bounce)
    cache_depth_frac: float = 0.0     # > 0: blend cache targets of depth cache_depth and cache_depth + 1
    match_guide_mis: bool = False     # GI-ray MIS weights use the unguided BSDF pdf, like DI (weights then sum to one)
    di_deferred_visibility: bool = False  # ReSTIR DI: reservoirs stay unshadowed; only the final winner is shadow-tested
    match_sky_mis: bool = False       # sky misses of GI rays get full weight where sky DI is skipped (rough < 0.14)
    cache_depth: int = 0              # > 0: cache targets cover exactly this many further path vertices (reference bounce limit)
    nirc_lr: float = 4.0e-3
    look: str = "Medium High Contrast"
    use_jitter: bool = True
    # Head-to-head additions (off by default; the shipping configuration is unchanged):
    mv_at_sample: bool = False        # motion vectors at the jittered sample (static camera -> zero motion)
    jitter_filter: str = "box"        # "box" or "bh" (Blackman-Harris 1.5 px, Cycles' film filter)
    static_accum: bool = False        # experimental: no-clamp running mean in the temporal pass (worse on validation)
    static_max_hist: float = 256.0
    still_camera: bool = False        # camera unchanged since the last frame: exact-pixel history + progressive TAA
    still_taa_window: float = 32.0    # TAA blend weight floor = 1 / window while the camera is still
    still_taa_clamp: bool = True      # keep a wide (4 sigma) clamp in the still-camera TAA
    still_noclamp: bool = False       # still camera: no neighbourhood clamp on temporal history
    still_taa: bool = True            # still camera: progressive TAA (False keeps the normal TAA)
    still_max_hist: float = 16.0      # still camera + still_noclamp: temporal history length (frames)
    firefly_clamp: bool = True        # temporal pass: clamp single-pixel outliers against the 3x3 neighbourhood
    nirc_huber_beta: float = 8.0      # NIRC loss: Huber threshold in relative units (large = relative L2, unbiased)
    nirc_td_weight: float = 0.35      # NIRC loss: weight of the 1-step bootstrapped (TD) target
    gi_extra_bounce: bool = False     # trace one more bounce (x1 -> x2) and query the cache at x2
    render_scale: float = 1.0         # internal resolution scale; the final image is upscaled (bicubic) to the output size
    atrous_sym: bool = False          # A-trous: pair-symmetric luminance tolerance (less energy loss)
    atrous_flat: bool = False         # A-trous coarse passes: relax normal-map weight on flat coplanar surfaces (contrast-gated)
    atrous_flat_still_only: bool = False  # ... only while the camera is still (still_camera mode)
    clamp_indirect_px: float = 0.0    # > 0: also clamp GI like Cycles' sample_clamp_indirect (RGB sum of the pixel contribution)
    gi_reuse_fair_m: int = 0          # ReSTIR GI reuse: rejected neighbour samples add no M (1: normal/direction tests, 3: also Jacobian)
    tclamp_diff_motion: float = 1.75  # temporal history clamp half-width in sigmas: diffuse while moving
    tclamp_diff_static: float = 2.85  # ... diffuse at low motion
    tclamp_spec: float = 2.40         # ... specular
    spec_vmv_rough: float = 0.0       # > 0: smooth specular below this roughness reprojects with virtual (reflection) motion
    motion_temporal_flags: int = 0    # camera moving: 1 no shift resets, 2 weight floor 1/max_hist, 4 motion clamp width everywhere
    gi_cap_t_motion: int = 0          # camera moving: cap ReSTIR GI temporal M (0 = default 12)
    gi_cap_s_motion: int = 0          # camera moving: cap ReSTIR GI spatial neighbour M (0 = default 4)
    gi_caps_always: bool = False      # apply gi_cap_t_motion / gi_cap_s_motion with a still camera too
    gi_cap_t_still: int = 0           # camera still (and not gi_caps_always): cap ReSTIR GI temporal M (0 = default 12)
    gi_cap_s_still: int = 0           # camera still (and not gi_caps_always): cap ReSTIR GI spatial neighbour M (0 = default 4)
    filter_lamps: bool = False        # point/spot/area lamps' diffuse goes through the spatial filter (only the sun stays unfiltered)
    spec_vmv_mode: int = 0            # virtual motion: 1 jitter-consistent position, 2 moments from the virtual taps, 4 no history clamp
    spec_hist_motion: float = 5.0     # ... and keeps this many frames of history while the camera moves
    taa_v2: bool = False              # TAA: Catmull-Rom history + YCoCg variance clipping
    taa_alpha_motion: float = 0.1     # taa_v2: blend weight of the current frame while moving
    taa_alpha_still: float = 0.08     # taa_v2: blend weight at low motion
    taa_gamma: float = 1.0            # taa_v2: clip box half-size in neighbourhood sigmas
    seed: int = 12345
    ms_ggx: bool = False              # GGX multiple-scattering energy compensation (Cycles' multiscatter GGX); off = single-scatter
    diel_diffuse: bool = False        # diffuse attenuated by the dielectric layer's Fresnel only (Principled); off = metallic-mixed F
    replay_sun: bool = False          # cache-training paths also sample the physical sky's sun disc (off: they omit it)
    taa_hist_conf: bool = False       # taa_v2 while moving: blend toward the current frame where the denoiser's history is short
    nirc_lr_decay: float = 0.97       # online cache training: per-step learning-rate decay factor
    nirc_lr_floor: float = 0.20       # online cache training: learning-rate decay floor (fraction of nirc_lr)
    taa_upsample: bool = False        # render_scale < 1: temporal upsampling to the output size instead of TAA + bicubic
    taau_sigma: float = 0.42          # taa_upsample: Gaussian gather radius (std, output pixels)
    taau_alpha_still: float = 0.0     # taa_upsample: blend alpha with a still camera (0: taa_alpha_still)
    taau_alpha_motion: float = 0.0    # taa_upsample: blend alpha while moving (0: taa_alpha_motion)
    taau_motion_only: bool = False    # taa_upsample: output it only while the camera moves (TAA + bicubic when still; both always run)
    soft_falloff: bool = False        # point lamps as Cycles' default "Soft Falloff" (disk facing the shading point); off = sphere
    di_jacobian: bool = False         # ReSTIR DI reuse of point/area-lamp samples: distance Jacobian d_src^2/d_dst^2 (off: none)
    filter_glossy: bool = False       # Cycles' default Filter Glossy 1.0 at GI vertices x1, x2 and cache-training vertices (off: none)
    clamp_px_sample_only: bool = False  # clamp_indirect_px: clamp the traced GI samples only, not the reused ReSTIR GI output
    # Glossy / specular (round 4). Defaults reproduce the round-3 pipeline exactly.
    smooth_diff_frac: float = 0.0     # > 0: smooth dark dielectrics (rough < 0.14, diffuse lum < 0.12) sample the diffuse lobe with
                                      # this probability in the GI trace (mixture pdf), so the cache-only diffuse gets a sampled residual
    atrous_spec_lo: float = 0.04      # A-trous: specular spatial weight ramps (smoothstep) from 0 at this roughness ...
    atrous_spec_hi: float = 0.18      # ... to 1 at this roughness
    atrous_spec_still_only: bool = False  # the two values above apply only while the camera is still (else 0.04 / 0.18)
    diel_layer: bool = False          # diffuse under the dielectric layer scaled by 1 - E_spec(view) (Principled layering), not 1 - F(v.h)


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
        self._cam_moved = True   # still-camera mode: set when the view changes
        self._still_frames = 0   # frames rendered since the camera last moved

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
        # Module-wide switches in __constant__ memory (bsdf_kernels.cuh). Set on every construction so a
        # later pipeline in the same process never inherits an earlier pipeline's setting.
        for _name, _on, _mods in (
            ("fl_ms_enable", self.cfg.ms_ggx, (self.restir_mod, self.temporal_mod)),
            ("fl_diel_diff_enable", self.cfg.diel_diffuse, (self.restir_mod, self.temporal_mod)),
            ("fl_diel_layer_enable", self.cfg.diel_layer, (self.restir_mod, self.temporal_mod)),
            ("fl_replay_sun_enable", self.cfg.replay_sun, (self.restir_mod,)),
            ("fl_taa_conf_enable", self.cfg.taa_hist_conf, (self.temporal_mod,)),
            ("fl_soft_falloff_enable", self.cfg.soft_falloff, (self.restir_mod, self.temporal_mod)),
            ("fl_filter_glossy_enable", self.cfg.filter_glossy, (self.restir_mod, self.temporal_mod)),
            ("fl_clamp_px_sample_only", self.cfg.clamp_px_sample_only, (self.restir_mod,)),
        ):
            _flag = np.array([1 if _on else 0], np.int32)  # kept alive until the copy has completed
            for _mod in _mods:
                _mod.get_global(_name).copy_from_host(_flag.ctypes.data, 4)
        _fval = np.array([self.cfg.smooth_diff_frac], np.float32)  # kept alive until the copy has completed
        self.restir_mod.get_global("fl_smooth_diff_frac").copy_from_host(_fval.ctypes.data, 4)
        self._spec_ss_custom = (self.cfg.atrous_spec_lo, self.cfg.atrous_spec_hi) != (0.04, 0.18)
        _fss = np.array([self.cfg.atrous_spec_lo, self.cfg.atrous_spec_hi], np.float32)
        self.temporal_mod.get_global("fl_spec_ss_range").copy_from_host(_fss.ctypes.data, 8)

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
        self._k_taau = self.temporal_mod.get_function("fl_taau_kernel")
        self._taau_bufs = None   # (history a, history b, rgb) at the output resolution, allocated on first use
        self._taau_ping = 0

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
        if [float(v) for v in curr_vp] != [float(v) for v in self.curr_vp_list]:
            self._cam_moved = True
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
                np.int32(self.cfg.cache_depth),
                np.int32(1 if self.cfg.cache_terminal_le else 0),
                np.float32(self.cfg.cache_depth_frac),
            ),
            stream=cp_stream,
        )

        use_graph = self.cfg.online_train_cuda_graph
        key = (batch_samples, self.bounds_bytes, id(self.nirc))
        if use_graph and self._train_graph_key != key:
            self._capture_train_graph(batch_samples)
            self._train_graph_key = key
        for _ in range(max(1, self.cfg.online_steps_per_frame)):
            decay = max(self.cfg.nirc_lr_decay ** self._train_steps, self.cfg.nirc_lr_floor)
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
            huber_beta=self.cfg.nirc_huber_beta,
            td_weight=self.cfg.nirc_td_weight,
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
        out_w, out_h = w, h
        if self.cfg.render_scale < 1.0:
            # Render internally at a lower resolution and upscale the final image (bicubic, on the GPU,
            # inside the timed frame), like a game's render-scale setting.
            w = max(16, int(round(w * self.cfg.render_scale)))
            h = max(16, int(round(h * self.cfg.render_scale)))
        num_pixels = w * h

        if self.restir_buf.width != w or self.restir_buf.height != h:
            self.restir_buf.resize(w, h)
            self.temporal_buf.resize(w, h)
            self.frame_idx = 0

        rb = self.restir_buf
        tb = self.temporal_buf
        extra = bool(self.cfg.gi_extra_bounce and self.cfg.enable_nirc)
        still = bool(self.cfg.still_camera and self.frame_idx > 0 and not self._cam_moved)
        self._still_frames = self._still_frames + 1 if still else 0
        cam_moving_now = bool(self._cam_moved and self.frame_idx > 0)
        self._cam_moved = False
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
                np.int32((1 if self.cfg.use_jitter else 0) | (2 if self.cfg.mv_at_sample else 0) | (4 if self.cfg.jitter_filter == "bh" else 0)),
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
                    np.uint64(rb.lamp_diff.data_ptr() if self.cfg.filter_lamps else 0),
                    np.int32(1 if self.cfg.di_deferred_visibility else 0),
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
                    np.int32(1 if self.cfg.di_deferred_visibility else 0),
                    np.int32(1 if self.cfg.match_sky_mis else 0),
                    np.int32(1 if self.cfg.di_jacobian else 0),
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
                    np.int32(1 if extra else 0),
                    np.uint64(rb.x2_pos_depth.data_ptr()),
                    np.uint64(rb.x2_snorm_rough.data_ptr()),
                    np.uint64(rb.x2_wo.data_ptr()),
                    np.uint64(rb.x2_kd_f0_pack.data_ptr()),
                    np.uint64(rb.x1_beta.data_ptr()),
                    np.float32(self.cfg.clamp_indirect_px),
                    np.int32(1 if self.cfg.match_sky_mis else 0),
                    np.int32(1 if self.cfg.match_guide_mis else 0),
                ),
                stream=cp_stream,
            )
            ev_trace.record(stream_pt)

            # Secondary NIRC Tensor Core inference (Q1)
            if self.cfg.enable_nirc:
                self.nirc.fused_infer_bounce_cuda(
                    self._k_q1_bounce,
                    num_pixels,
                    rb.x2_pos_depth if extra else rb.x1_pos_depth,
                    rb.x2_snorm_rough if extra else rb.x1_snorm_rough,
                    rb.x2_wo if extra else rb.x1_wo,
                    rb.x2_kd_f0_pack if extra else rb.x1_kd_f0_pack,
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
                    np.uint64(rb.x1_beta.data_ptr() if extra else 0),
                    np.int32(self.cfg.gi_reuse_fair_m),
                    np.float32(self.cfg.clamp_indirect_px),
                    np.int32(self.cfg.gi_cap_t_motion if (cam_moving_now or self.cfg.gi_caps_always) else self.cfg.gi_cap_t_still),
                    np.int32(self.cfg.gi_cap_s_motion if (cam_moving_now or self.cfg.gi_caps_always) else self.cfg.gi_cap_s_still),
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
                np.int32((1 if still else 0) | (2 if self.cfg.static_accum else 0) | (0 if self.cfg.firefly_clamp else 8) | (16 if self.cfg.still_noclamp else 0)),
                np.float32(self.cfg.static_max_hist if self.cfg.static_accum else self.cfg.still_max_hist),
                np.float32(self.cfg.tclamp_diff_motion),
                np.float32(self.cfg.tclamp_diff_static),
                np.float32(self.cfg.tclamp_spec),
                np.uint64(self.prev_vp_gpu.data_ptr()),
                np.uint64(rb.x1_pos_depth.data_ptr()),
                np.float32(cam.position[0]), np.float32(cam.position[1]), np.float32(cam.position[2]),
                np.float32(self.cfg.spec_vmv_rough),
                np.float32(self.cfg.spec_hist_motion),
                np.int32(self.cfg.spec_vmv_mode),
                np.uint64(rb.lamp_diff.data_ptr() if self.cfg.filter_lamps else 0),
                np.int32(0 if (still or self.frame_idx == 0 or not cam_moving_now) else self.cfg.motion_temporal_flags),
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
                        np.int32((1 if self.cfg.atrous_sym else 0) | (2 if (self.cfg.atrous_flat and (still or not self.cfg.atrous_flat_still_only)) else 0)
                                 | (4 if (self._spec_ss_custom and (still or not self.cfg.atrous_spec_still_only)) else 0)),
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
        taau = bool(self.cfg.taa_upsample and need_agx_buf and (out_w, out_h) != (w, h) and self.cfg.enable_temporal)
        if taau:
            if self.cfg.jitter_filter != "box":
                raise ValueError("taa_upsample recomputes the box-filter jitter; jitter_filter must be 'box'")
            if self.cfg.use_jitter and not self.cfg.mv_at_sample:
                raise ValueError("taa_upsample needs motion vectors measured at the jittered sample (mv_at_sample=True)")
            if self.cfg.taau_sigma <= 0.0:
                raise ValueError("taa_upsample needs a positive taau_sigma")
            if self._taau_bufs is None or self._taau_bufs[2].shape[:2] != (out_h, out_w):
                self._taau_bufs = (
                    torch.zeros((out_h, out_w, 4), device=self.device, dtype=torch.float32),
                    torch.zeros((out_h, out_w, 4), device=self.device, dtype=torch.float32),
                    torch.empty((out_h, out_w, 3), device=self.device, dtype=torch.float32),
                )
            h_prev = self._taau_bufs[1 - self._taau_ping]
            h_curr = self._taau_bufs[self._taau_ping]
            self._taau_ping ^= 1
            # Expected per-frame weight of the Gaussian gather: internal sample density x 2*pi*sigma^2 (output px).
            w_avg = (w * h) / float(out_w * out_h) * 2.0 * np.pi * self.cfg.taau_sigma ** 2
            a_still = self.cfg.taau_alpha_still or self.cfg.taa_alpha_still
            a_motion = self.cfg.taau_alpha_motion or self.cfg.taa_alpha_motion
            n_out = out_w * out_h
            self._k_taau(
                ((n_out + block - 1) // block,),
                (block,),
                (
                    np.int32(w), np.int32(h), np.int32(out_w), np.int32(out_h),
                    np.int32(1 if self.cfg.use_jitter else 0),
                    np.uint64(frame_seed),
                    np.int32(self.frame_idx),
                    np.int32(1 if still else 0),
                    np.uint64(rb.motion_uv.data_ptr()),
                    np.uint64(rb.pos_depth.data_ptr()),
                    np.uint64(rb.prev_pos_depth.data_ptr()),
                    np.uint64(tb.out_agx_f32.data_ptr()),
                    np.uint64(h_prev.data_ptr()),
                    np.uint64(h_curr.data_ptr()),
                    np.uint64(self._taau_bufs[2].data_ptr()),
                    np.float32(w_avg / a_motion),
                    np.float32(w_avg / a_still),
                    np.float32(self.cfg.taa_gamma),
                    np.float32(self.cfg.taau_sigma),
                ),
                stream=cp_stream,
            )
        if need_agx_buf and (not taau or self.cfg.taau_motion_only):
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
                    np.uint64(curr_hl.data_ptr()),
                    np.int32((1 if (still and self.cfg.still_taa) else 0) | (4 if self.cfg.still_taa_clamp else 0)),
                    np.float32(max(1.0 / (self._still_frames + 1), 1.0 / self.cfg.still_taa_window)),
                    np.int32(1 if self.cfg.taa_v2 else 0),
                    np.float32(self.cfg.taa_alpha_motion),
                    np.float32(self.cfg.taa_alpha_still),
                    np.float32(self.cfg.taa_gamma),
                ),
                stream=cp_stream,
            )
        ev_temp.record(stream_pt)

        # 7. Online NIRC training step from multi-bounce replay paths
        loss_val = self._online_train_step(w, h, frame_seed, cam_arg, env_arg)
        out_agx_t = curr_taa
        out_lin_t = tb.out_linear
        if (out_w, out_h) != (w, h):
            def _up(x: torch.Tensor) -> torch.Tensor:
                y = torch.nn.functional.interpolate(x.permute(2, 0, 1)[None], size=(out_h, out_w), mode="bicubic", align_corners=False)
                return y[0].permute(1, 2, 0)
            use_taau_out = taau and not (self.cfg.taau_motion_only and still)
            out_agx_t = self._taau_bufs[2] if use_taau_out else _up(curr_taa).clamp_(0.0, 1.0)
            if return_linear:
                out_lin_t = _up(tb.out_linear).clamp_min_(0.0)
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

        lin_np = out_lin_t.detach().cpu().numpy() if return_linear else None
        agx_np = out_agx_t.detach().cpu().numpy() if return_agx else None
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
