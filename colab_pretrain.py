"""Multi-scene NIRC pretraining script (Colab-portable + local RTX 4060 + --dry-run).

Trains FastLightHashGridNIRC across exported Blender scenes + synthetic geometric,
camera viewpoint, light position/color-temperature, sky elevation, and material
roughness/albedo augmentations, saving `models/pretrained_nirc.pt`.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import random
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("CUPY_CACHE_DIR", str(REPO_ROOT / ".cuda"))

from fastlight_neural.hashgrid import (  # noqa: E402
    FastLightHashGridNIRC,
    pack_nirc_bounds,
)


def _kelvin_to_rgb(kelvin: float) -> list[float]:
    t = max(min(kelvin, 12000.0), 1500.0) / 100.0
    if t <= 66.0:
        r = 1.0
        g = max(0.0, min(1.0, (99.4708025861 * math.log(t) - 161.1195681661) / 255.0))
        b = 0.0 if t <= 19.0 else max(0.0, min(1.0, (138.5177312231 * math.log(t - 10.0) - 305.0447927307) / 255.0))
    else:
        r = max(0.0, min(1.0, (329.698727446 * ((t - 60.0) ** -0.1332047592)) / 255.0))
        g = max(0.0, min(1.0, (288.1221695283 * ((t - 60.0) ** -0.0755148492)) / 255.0))
        b = 1.0
    return [float(r), float(g), float(b)]


def _augment_camera(base_cam: Any, bmin: np.ndarray, bmax: np.ndarray, rng: random.Random) -> Any:
    from fastlight_rt.schema import CameraDesc

    center = 0.5 * (bmin + bmax)
    extent = np.maximum(bmax - bmin, 1.0)
    # Sample interior/orbital camera viewpoint looking across rooms/ceilings/walls
    pos = np.array(
        [
            rng.uniform(float(bmin[0] + 0.15 * extent[0]), float(bmax[0] - 0.15 * extent[0])),
            rng.uniform(float(bmin[1] + 0.15 * extent[1]), float(bmax[1] - 0.15 * extent[1])),
            rng.uniform(float(bmin[2] + 0.20 * extent[2]), float(bmin[2] + 0.75 * extent[2])),
        ],
        dtype=np.float32,
    )
    tgt = np.array(
        [
            rng.uniform(float(bmin[0] + 0.1 * extent[0]), float(bmax[0] - 0.1 * extent[0])),
            rng.uniform(float(bmin[1] + 0.1 * extent[1]), float(bmax[1] - 0.1 * extent[1])),
            rng.uniform(float(bmin[2] + 0.05 * extent[2]), float(bmax[2] - 0.1 * extent[2])),
        ],
        dtype=np.float32,
    )
    if float(np.linalg.norm(tgt - pos)) < 0.5:
        tgt = center + np.array([0.0, 1.0, 0.2], dtype=np.float32)
    fov = rng.uniform(38.0, 68.0)
    return CameraDesc.from_look_at(
        position=(float(pos[0]), float(pos[1]), float(pos[2])),
        target=(float(tgt[0]), float(tgt[1]), float(tgt[2])),
        fov_y_deg=fov,
        width=256,
        height=256,
        exposure=base_cam.exposure,
    )


def _augment_lighting_and_materials(scene: Any, rng: random.Random) -> tuple[list[Any], Any, list[Any]]:
    from fastlight_rt.sky import sun_direction_from_blender

    lights = copy.deepcopy(scene.lights)
    for lt in lights:
        if lt.light_type in ("POINT", "AREA"):
            lt.position[0] += rng.uniform(-0.35, 0.35)
            lt.position[1] += rng.uniform(-0.35, 0.35)
            lt.position[2] += rng.uniform(-0.20, 0.20)
            lt.power *= rng.uniform(0.65, 1.45)
            tint = _kelvin_to_rgb(rng.uniform(2600.0, 6500.0))
            lt.color = [0.5 * lt.color[c] + 0.5 * tint[c] for c in range(3)]
        elif lt.light_type == "SUN":
            lt.irradiance *= rng.uniform(0.70, 1.35)

    env = copy.deepcopy(scene.env)
    if env.mode == "physical_sky":
        elev = max(math.radians(1.0), min(math.radians(65.0), env.sun_elevation_rad + math.radians(rng.uniform(-8.0, 12.0))))
        azim = env.sun_azimuth_rad + math.radians(rng.uniform(-25.0, 25.0))
        sdir = sun_direction_from_blender(elev, azim)
        env.sun_elevation_rad = elev
        env.sun_azimuth_rad = azim
        env.sun_dir = [float(sdir[0]), float(sdir[1]), float(sdir[2])]
        env.turbidity = float(np.clip(env.turbidity + rng.uniform(-0.4, 0.8), 1.5, 5.0))

    mats = copy.deepcopy(scene.materials)
    for m in mats:
        if m.emission_strength <= 0.0:
            m.roughness = float(np.clip(m.roughness * rng.uniform(0.75, 1.25), 0.04, 0.98))
            scale = rng.uniform(0.80, 1.20)
            m.base_color = [float(np.clip(c * scale, 0.01, 0.95)) for c in m.base_color]
    return lights, env, mats


def run_dry_run(out_path: Path, device: torch.device, seed: int = 42) -> Path:
    """Minimal synthetic multi-scene dry-run completing in < 30s on CPU or CUDA."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    model = FastLightHashGridNIRC(seed=seed).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=4e-3)

    aabb_min = torch.tensor([-5.0, -5.0, -1.0], device=device, dtype=torch.float32)
    aabb_max = torch.tensor([5.0, 5.0, 4.0], device=device, dtype=torch.float32)

    losses = []
    for step in range(12):
        n = 512
        pos = torch.rand((n, 3), device=device) * (aabb_max - aabb_min) + aabb_min
        wo = torch.randn((n, 3), device=device)
        wo = wo / torch.norm(wo, dim=-1, keepdim=True).clamp_min(1e-6)
        ns = torch.randn((n, 3), device=device)
        ns = ns / torch.norm(ns, dim=-1, keepdim=True).clamp_min(1e-6)
        rough = torch.rand((n,), device=device) * 0.9 + 0.05
        bins = torch.randint(0, 16, (n,), device=device)

        # Synthetic physical room radiance target (warm floor bounce + cool zenith fill)
        sun_mask = ((pos[:, 0] > 0.0) & (pos[:, 2] < 1.2)).float().unsqueeze(-1)
        warm = torch.tensor([[0.65, 0.42, 0.22]], device=device) * sun_mask
        cool = torch.tensor([[0.08, 0.11, 0.16]], device=device) * (0.5 + 0.5 * ns[:, 2:3])
        tgt = warm + cool + 0.05

        opt.zero_grad(set_to_none=True)
        loss = model.compute_loss(pos, wo, ns, rough, aabb_min, aabb_max, bins, tgt)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().item()))

    model.sync_fp16_mirrors()
    elapsed = time.perf_counter() - t0
    meta = {
        "mode": "dry_run",
        "device": str(device),
        "steps": len(losses),
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "elapsed_s": round(elapsed, 3),
    }
    model.save_checkpoint(out_path, metadata=meta)
    print(f"[colab_pretrain --dry-run] done in {elapsed:.2f}s | loss {losses[0]:.4f} -> {losses[-1]:.4f} | saved {out_path}")
    return out_path


def run_pretrain(
    scenes_dir: Path,
    out_path: Path,
    epochs: int = 8,
    steps_per_scene: int = 40,
    batch_paths: int = 1024,
    augment_prob: float = 0.45,
    seed: int = 42,
) -> Path:
    import cupy as cp
    from fastlight_rt.renderer import FastLightRayTracer, _pack_camera, _pack_env, _pack_lights, _pack_materials
    from fastlight_rt.schema import FastLightScene
    from fastlight_neural.restir import get_restir_module

    if not torch.cuda.is_available():
        print("CUDA unavailable; falling back to pure-PyTorch synthetic dry-run pretraining.")
        return run_dry_run(out_path, torch.device("cpu"), seed=seed)

    device = torch.device("cuda")
    t0 = time.perf_counter()
    rng = random.Random(seed)
    torch.manual_seed(seed)

    scene_dirs = sorted([d for d in scenes_dir.iterdir() if d.is_dir() and (d / "scene.json").exists()])
    if not scene_dirs:
        raise FileNotFoundError(f"No exported FastLightScene directories found in {scenes_dir}")

    print(f"[colab_pretrain] Loading {len(scene_dirs)} scenes from {scenes_dir}: {[d.name for d in scene_dirs]}")
    loaded: list[tuple[str, FastLightScene, FastLightRayTracer]] = []
    for sd in scene_dirs:
        sc = FastLightScene.load(sd)
        rt = FastLightRayTracer(sc)
        loaded.append((sd.name, sc, rt))
    cp.cuda.Stream.null.synchronize()

    mod = get_restir_module()
    k_gbuf = mod.get_function("fl_primary_gbuffer_kernel")
    k_replay = mod.get_function("fl_nirc_trace_multibounce_replay_kernel")

    model = FastLightHashGridNIRC(seed=seed).to(device)
    total_steps = epochs * len(loaded) * steps_per_scene
    opt = torch.optim.Adam(model.parameters(), lr=4e-3, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=5e-4)

    # Scratch GPU buffers for 256x256 G-buffer + replay samples (3 vertices/path)
    gw, gh = 256, 256
    gn_px = gw * gh
    pos_depth = torch.empty((gn_px, 4), device=device, dtype=torch.float32)
    gnorm_obj = torch.empty((gn_px, 4), device=device, dtype=torch.float32)
    snorm_rough = torch.empty((gn_px, 4), device=device, dtype=torch.float32)
    kd_metal = torch.empty((gn_px, 4), device=device, dtype=torch.float16)
    f0_trans = torch.empty((gn_px, 4), device=device, dtype=torch.float16)
    emit_hit = torch.empty((gn_px, 4), device=device, dtype=torch.float32)
    motion_uv = torch.empty((gn_px, 2), device=device, dtype=torch.float32)
    prev_vp = torch.eye(4, device=device, dtype=torch.float32).flatten()

    n_samp = batch_paths * 3
    rp_pos = torch.empty((n_samp, 3), device=device, dtype=torch.float32)
    rp_wo = torch.empty((n_samp, 3), device=device, dtype=torch.float32)
    rp_ns = torch.empty((n_samp, 3), device=device, dtype=torch.float32)
    rp_rough = torch.empty((n_samp,), device=device, dtype=torch.float32)
    rp_bin = torch.empty((n_samp,), device=device, dtype=torch.int32)
    rp_tgt = torch.empty((n_samp, 3), device=device, dtype=torch.float32)
    rp_npos = torch.empty((n_samp, 3), device=device, dtype=torch.float32)
    rp_nwo = torch.empty((n_samp, 3), device=device, dtype=torch.float32)
    rp_nns = torch.empty((n_samp, 3), device=device, dtype=torch.float32)
    rp_nrough = torch.empty((n_samp,), device=device, dtype=torch.float32)
    rp_imm = torch.empty((n_samp, 3), device=device, dtype=torch.float32)
    rp_beta = torch.empty((n_samp, 3), device=device, dtype=torch.float32)
    rp_nvalid = torch.empty((n_samp,), device=device, dtype=torch.int32)
    rp_valid = torch.empty((n_samp,), device=device, dtype=torch.int32)

    cp_stream = cp.cuda.Stream.from_external(torch.cuda.current_stream())
    loss_history: list[float] = []
    step_idx = 0

    for ep in range(epochs):
        order = list(range(len(loaded)))
        rng.shuffle(order)
        ep_losses: list[float] = []
        for s_idx in order:
            sname, sc, rt = loaded[s_idx]
            bmin, bmax = sc.scene_bounds
            pad = np.maximum((bmax - bmin) * 0.02, 1e-2).astype(np.float32)
            aabb_min_np = (bmin - pad).astype(np.float32)
            aabb_max_np = (bmax + pad).astype(np.float32)
            aabb_min_t = torch.tensor(aabb_min_np, device=device, dtype=torch.float32)
            aabb_max_t = torch.tensor(aabb_max_np, device=device, dtype=torch.float32)
            bounds_bytes = pack_nirc_bounds(aabb_min_np, aabb_max_np)

            for st in range(steps_per_scene):
                use_aug = (rng.random() < augment_prob)
                if use_aug:
                    cam = _augment_camera(sc.camera, bmin, bmax, rng)
                    aug_lights, aug_env, aug_mats = _augment_lighting_and_materials(sc, rng)
                    sc_tmp = copy.copy(sc)
                    sc_tmp.env = aug_env
                    sc_tmp.materials = aug_mats
                    lights_gpu = _pack_lights(aug_lights)
                    mats_gpu = _pack_materials(sc_tmp)
                    env_bytes = _pack_env(sc_tmp)
                    num_lights = len(aug_lights)
                else:
                    # Mix hero viewpoint with randomized probe viewpoints covering ceiling/walls
                    if st % 2 == 0:
                        cam = copy.copy(sc.camera)
                        cam.width, cam.height = gw, gh
                    else:
                        cam = _augment_camera(sc.camera, bmin, bmax, rng)
                    lights_gpu = rt.lights_gpu
                    mats_gpu = rt.materials_gpu
                    env_bytes = _pack_env(sc)
                    num_lights = rt.num_lights

                cam_arg = np.void(_pack_camera(cam, width=gw, height=gh))
                env_arg = np.void(env_bytes)
                env_map_ptr = np.uint64(rt.env_map_gpu.data.ptr) if sc.env.mode == "hdri" else np.uint64(0)
                env_marg_ptr = np.uint64(rt.env_marg_gpu.data.ptr) if sc.env.mode == "hdri" else np.uint64(0)
                env_cond_ptr = np.uint64(rt.env_cond_gpu.data.ptr) if sc.env.mode == "hdri" else np.uint64(0)

                s_seed = (seed * 6364136223846793005 + step_idx * 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
                k_gbuf(
                    ((gn_px + 127) // 128,),
                    (128,),
                    (
                        np.int32(gw), np.int32(gh), np.int32(1), np.uint64(s_seed),
                        np.int32(sc.num_triangles),
                        np.uint64(rt.bvh.nodes.data.ptr),
                        np.uint64(rt.positions_gpu.data.ptr),
                        np.uint64(rt.normals_gpu.data.ptr),
                        np.uint64(rt.tangents_gpu.data.ptr),
                        np.uint64(rt.uvs_gpu.data.ptr),
                        np.uint64(rt.indices_gpu.data.ptr),
                        np.uint64(rt.tri_mat_ids_gpu.data.ptr),
                        np.uint64(rt.tri_obj_ids_gpu.data.ptr),
                        np.uint64(mats_gpu.data.ptr),
                        np.uint64(rt.tex_data_gpu.data.ptr),
                        np.uint64(rt.tex_info_gpu.data.ptr),
                        env_arg, env_map_ptr, cam_arg,
                        np.uint64(prev_vp.data_ptr()),
                        np.uint64(pos_depth.data_ptr()),
                        np.uint64(gnorm_obj.data_ptr()),
                        np.uint64(snorm_rough.data_ptr()),
                        np.uint64(kd_metal.data_ptr()),
                        np.uint64(f0_trans.data_ptr()),
                        np.uint64(emit_hit.data_ptr()),
                        np.uint64(motion_uv.data_ptr()),
                    ),
                    stream=cp_stream,
                )

                k_replay(
                    ((batch_paths + 127) // 128,),
                    (128,),
                    (
                        np.int32(batch_paths), np.int32(gw), np.int32(gh),
                        np.int32(6), np.float32(20.0),
                        np.uint64((s_seed ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF),
                        np.int32(sc.num_triangles),
                        np.uint64(rt.bvh.nodes.data.ptr),
                        np.uint64(rt.positions_gpu.data.ptr),
                        np.uint64(rt.normals_gpu.data.ptr),
                        np.uint64(rt.tangents_gpu.data.ptr),
                        np.uint64(rt.uvs_gpu.data.ptr),
                        np.uint64(rt.indices_gpu.data.ptr),
                        np.uint64(rt.tri_mat_ids_gpu.data.ptr),
                        np.uint64(rt.tri_obj_ids_gpu.data.ptr),
                        np.uint64(mats_gpu.data.ptr),
                        np.uint64(rt.tex_data_gpu.data.ptr),
                        np.uint64(rt.tex_info_gpu.data.ptr),
                        np.int32(num_lights), np.uint64(lights_gpu.data.ptr),
                        np.int32(rt.num_emissive),
                        np.uint64(rt.em_tri_indices_gpu.data.ptr),
                        np.uint64(rt.em_tri_cdf_gpu.data.ptr),
                        np.uint64(rt.tri_em_pmf_area_gpu.data.ptr),
                        env_arg, env_map_ptr, env_marg_ptr, env_cond_ptr, cam_arg,
                        np.uint64(pos_depth.data_ptr()),
                        np.uint64(gnorm_obj.data_ptr()),
                        np.uint64(snorm_rough.data_ptr()),
                        np.uint64(rp_pos.data_ptr()),
                        np.uint64(rp_wo.data_ptr()),
                        np.uint64(rp_ns.data_ptr()),
                        np.uint64(rp_rough.data_ptr()),
                        np.uint64(rp_bin.data_ptr()),
                        np.uint64(rp_tgt.data_ptr()),
                        np.uint64(rp_npos.data_ptr()),
                        np.uint64(rp_nwo.data_ptr()),
                        np.uint64(rp_nns.data_ptr()),
                        np.uint64(rp_nrough.data_ptr()),
                        np.uint64(rp_imm.data_ptr()),
                        np.uint64(rp_beta.data_ptr()),
                        np.uint64(rp_nvalid.data_ptr()),
                        np.uint64(rp_valid.data_ptr()),
                        np.int32(0), np.int32(0), np.float32(0.0),  # cache_depth, cache_terminal_le, cache_depth_frac: shipping defaults (full-depth targets)
                    ),
                    stream=cp_stream,
                )

                mask = rp_valid > 0
                if mask.sum().item() >= 64:
                    p_b = rp_pos[mask]
                    wo_b = rp_wo[mask]
                    ns_b = rp_ns[mask]
                    r_b = rp_rough[mask]
                    bin_b = rp_bin[mask].long().clamp(0, 15)
                    tgt_b = torch.nan_to_num(rp_tgt[mask], nan=0.0, posinf=20.0, neginf=0.0).clamp(0.0, 1e3)
                    next_pos = rp_npos[mask]
                    next_wo = rp_nwo[mask]
                    next_ns = rp_nns[mask]
                    next_r = rp_nrough[mask]
                    next_valid = rp_nvalid[mask] > 0
                    imm = torch.nan_to_num(rp_imm[mask], nan=0.0, posinf=20.0, neginf=0.0).clamp(0.0, 1e3)
                    beta = torch.nan_to_num(rp_beta[mask], nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)

                    opt.zero_grad(set_to_none=True)
                    loss = model.compute_loss(
                        p_b, wo_b, ns_b, r_b,
                        aabb_min_t, aabb_max_t,
                        bin_b, tgt_b,
                        next_pos=next_pos,
                        next_wo=next_wo,
                        next_ns=next_ns,
                        next_roughness=next_r,
                        next_valid=next_valid,
                        immediate_rad=imm,
                        beta_weight=beta,
                        bounds_bytes=bounds_bytes,
                    )
                    loss.backward()
                    opt.step()
                    lval = float(loss.detach().item())
                    loss_history.append(lval)
                    ep_losses.append(lval)

                sched.step()
                step_idx += 1

        print(f"[epoch {ep+1}/{epochs}] mean_loss={np.mean(ep_losses):.4f} lr={sched.get_last_lr()[0]:.5f}", flush=True)

    torch.cuda.synchronize()
    model.sync_fp16_mirrors()
    elapsed = time.perf_counter() - t0
    meta = {
        "mode": "multi_scene_pretrain",
        "device": torch.cuda.get_device_name(0),
        "scenes": [d.name for d in scene_dirs],
        "epochs": epochs,
        "steps_per_scene": steps_per_scene,
        "total_steps": step_idx,
        "batch_paths": batch_paths,
        "augment_prob": augment_prob,
        "initial_loss": loss_history[0] if loss_history else 0.0,
        "final_loss": float(np.mean(loss_history[-20:])) if loss_history else 0.0,
        "elapsed_s": round(elapsed, 2),
    }
    model.save_checkpoint(out_path, metadata=meta)
    print(f"[colab_pretrain] Saved {out_path} in {elapsed:.2f}s | final_loss={meta['final_loss']:.4f}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-scene NIRC pretraining for FastLight.")
    parser.add_argument("--scenes-dir", type=Path, default=REPO_ROOT / "scenes" / "exported")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "models" / "pretrained_nirc.pt")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--steps-per-scene", type=int, default=40)
    parser.add_argument("--batch-paths", type=int, default=1024)
    parser.add_argument("--augment-prob", type=float, default=0.45)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Run a minimal local batch in < 30s.")
    args = parser.parse_args()

    if args.dry_run:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dry_out = args.out if str(args.out) != str(REPO_ROOT / "models" / "pretrained_nirc.pt") else (REPO_ROOT / "models" / "_dry_run_nirc.pt")
        run_dry_run(dry_out, dev, seed=args.seed)
        if dry_out.name == "_dry_run_nirc.pt" and dry_out.exists():
            dry_out.unlink()
    else:
        run_pretrain(
            scenes_dir=args.scenes_dir,
            out_path=args.out,
            epochs=args.epochs,
            steps_per_scene=args.steps_per_scene,
            batch_paths=args.batch_paths,
            augment_prob=args.augment_prob,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
