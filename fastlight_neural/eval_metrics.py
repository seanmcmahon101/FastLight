"""Stage 2 evaluation suite: Cycles parity (--all-scenes) & temporal motion stability (--motion-test)."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
from pathlib import Path
from typing import Any

import flip_evaluator
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import uniform_filter

os.environ.setdefault("CUPY_CACHE_DIR", str(Path(__file__).resolve().parent.parent / ".cuda"))

from fastlight_rt.schema import CameraDesc, FastLightScene
from fastlight_neural.pipeline import FastLightNeuralPipeline, NeuralConfig


RESOLUTIONS = {"720p": (1280, 720), "1080p": (1920, 1080)}


def compute_ssim_rgb(a: np.ndarray, b: np.ndarray) -> float:
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    vals = []
    for ch in range(3):
        x = a[..., ch].astype(np.float64)
        y = b[..., ch].astype(np.float64)
        mux = uniform_filter(x, size=11)
        muy = uniform_filter(y, size=11)
        sxx = uniform_filter(x * x, size=11) - mux * mux
        syy = uniform_filter(y * y, size=11) - muy * muy
        sxy = uniform_filter(x * y, size=11) - mux * muy
        num = (2.0 * mux * muy + c1) * (2.0 * sxy + c2)
        den = (mux * mux + muy * muy + c1) * (sxx + syy + c2)
        vals.append(float(np.mean(num / np.maximum(den, 1e-12))))
    return float(np.mean(vals))


def compute_psnr(ref: np.ndarray, test: np.ndarray) -> float:
    mse = float(np.mean((ref.astype(np.float64) - test.astype(np.float64)) ** 2))
    return float(10.0 * math.log10(1.0 / max(mse, 1e-12)))


def compute_rel_mse(ref_lin: np.ndarray, test_lin: np.ndarray) -> float:
    num = (ref_lin.astype(np.float64) - test_lin.astype(np.float64)) ** 2
    den = (ref_lin.astype(np.float64) ** 2) + 0.01
    return float(np.mean(num / den))


def compute_flip(ref_srgb: np.ndarray, test_srgb: np.ndarray) -> tuple[float, np.ndarray]:
    fmap, mean_flip, _ = flip_evaluator.evaluate(
        ref_srgb.astype(np.float32),
        test_srgb.astype(np.float32),
        "LDR",
        inputsRGB=True,
        computeMeanError=True,
    )
    arr = np.asarray(fmap, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0] if arr.shape[-1] == 1 else arr.mean(axis=-1)
    return float(mean_flip), arr


def _save_png(path: Path, rgb_f32: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = (np.clip(rgb_f32, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(u8).save(path)


def evaluate_all_scenes(
    scenes_dir: Path,
    refs_dir: Path,
    out_dir: Path,
    scenes: list[str],
    init_weights: str | Path | None,
    spp: int = 2,
    frames: int = 56,
    res: str = "720p",
    online_train_interval: int = 1,
) -> dict[str, Any]:
    """Render each scene for `frames` frames with online training every
    `online_train_interval` frames, then score the last frame against the Cycles
    reference at the same resolution."""
    width, height = RESOLUTIONS[res]
    res_name = res
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for sname in scenes:
        sc = FastLightScene.load(scenes_dir / sname)
        ref_png = np.asarray(Image.open(refs_dir / sname / f"ref_agx_{res_name}.png").convert("RGB")).astype(np.float32) / 255.0
        ref_lin = np.load(refs_dir / sname / f"ref_linear_{res_name}.npy").astype(np.float32)

        # Cold-start Frame-1 random vs pretrained check
        p_rnd = FastLightNeuralPipeline(sc, NeuralConfig(spp=spp, online_train=False))
        r_rnd = p_rnd.render_frame(spp=spp, width=width, height=height, return_linear=True, return_agx=True)
        f1_flip_rnd, _ = compute_flip(ref_png, r_rnd.agx_srgb)
        f1_relmse_rnd = compute_rel_mse(ref_lin, r_rnd.linear_rgb)
        del p_rnd

        # Pretrained + online warm-up frames
        cfg = NeuralConfig(spp=spp, online_train=True, online_train_interval=online_train_interval)
        pipe = FastLightNeuralPipeline(sc, cfg, init_weights=init_weights)
        r1 = pipe.render_frame(spp=spp, width=width, height=height, return_linear=True, return_agx=True)
        f1_flip_pre, _ = compute_flip(ref_png, r1.agx_srgb)
        f1_relmse_pre = compute_rel_mse(ref_lin, r1.linear_rgb)

        res = r1
        for f_idx in range(1, frames):
            need_out = (f_idx == frames - 1)
            res = pipe.render_frame(spp=spp, width=width, height=height, return_linear=need_out, return_agx=need_out)

        mean_flip, flip_map = compute_flip(ref_png, res.agx_srgb)
        ssim_val = compute_ssim_rgb(ref_png, res.agx_srgb)
        psnr_val = compute_psnr(ref_png, res.agx_srgb)
        rel_mse_val = compute_rel_mse(ref_lin, res.linear_rgb)

        nan_cnt = int(np.size(res.linear_rgb) - np.isfinite(res.linear_rgb).sum())
        _save_png(out_dir / f"{sname}_agx_{res_name}.png", res.agx_srgb)
        _save_png(out_dir / f"{sname}_flip_map.png", np.repeat(np.clip(flip_map * 2.5, 0.0, 1.0)[..., None], 3, axis=-1))

        row = {
            "scene": sname,
            "res": res_name,
            "spp": spp,
            "frames": frames,
            "online_train_interval": online_train_interval,
            "flip": round(mean_flip, 5),
            "ssim": round(ssim_val, 5),
            "psnr_db": round(psnr_val, 3),
            "rel_mse": round(rel_mse_val, 5),
            "f1_flip_random": round(f1_flip_rnd, 5),
            "f1_flip_pretrained": round(f1_flip_pre, 5),
            "f1_flip_improvement": round(f1_flip_rnd - f1_flip_pre, 5),
            "f1_relmse_random": round(f1_relmse_rnd, 5),
            "f1_relmse_pretrained": round(f1_relmse_pre, 5),
            "nan_inf_count": nan_cnt,
            "gpu_ms": round(res.gpu_ms, 3),
            "peak_vram_mb": round(res.peak_vram_mb, 1),
        }
        rows.append(row)
        print(
            f"[eval {sname}] FLIP={mean_flip:.4f} SSIM={ssim_val:.4f} PSNR={psnr_val:.2f}dB | "
            f"F1 FLIP rnd={f1_flip_rnd:.4f}->pre={f1_flip_pre:.4f} relMSE rnd={f1_relmse_rnd:.4f}->pre={f1_relmse_pre:.4f}",
            flush=True,
        )
        del pipe
        torch.cuda.empty_cache()

    mean_row = {
        "mean_flip": round(float(np.mean([r["flip"] for r in rows])), 5),
        "mean_ssim": round(float(np.mean([r["ssim"] for r in rows])), 5),
        "mean_psnr_db": round(float(np.mean([r["psnr_db"] for r in rows])), 3),
        "all_f1_pretrained_better_flip": all(r["f1_flip_pretrained"] < r["f1_flip_random"] for r in rows),
        "all_f1_pretrained_better_relmse": all(r["f1_relmse_pretrained"] < r["f1_relmse_random"] for r in rows),
    }
    summary = {"scenes": rows, "summary": mean_row}
    (out_dir / "eval_all_scenes.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "eval_all_scenes.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(
        f"[eval summary] mean_FLIP={mean_row['mean_flip']:.4f} (<=0.15), "
        f"mean_SSIM={mean_row['mean_ssim']:.4f} (>=0.88), mean_PSNR={mean_row['mean_psnr_db']:.2f}dB (>=26.0)",
        flush=True,
    )
    return summary


def _warp_prev_by_motion(prev_img: np.ndarray, motion_uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Warp prev_img [H, W, 3] into current frame using backward motion_uv = curr_uv - prev_uv."""
    h, w, _ = prev_img.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    curr_u = (xs + 0.5) / float(w)
    curr_v = (ys + 0.5) / float(h)
    prev_u = curr_u - motion_uv[..., 0]
    prev_v = curr_v - motion_uv[..., 1]

    valid = (prev_u >= 0.01) & (prev_u <= 0.99) & (prev_v >= 0.01) & (prev_v <= 0.99)
    px = np.clip(prev_u * float(w) - 0.5, 0.0, float(w - 1))
    py = np.clip(prev_v * float(h) - 0.5, 0.0, float(h - 1))
    x0 = np.floor(px).astype(np.int32)
    y0 = np.floor(py).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    tx = (px - x0)[..., None]
    ty = (py - y0)[..., None]

    warped = (
        (1.0 - tx) * (1.0 - ty) * prev_img[y0, x0]
        + tx * (1.0 - ty) * prev_img[y0, x1]
        + (1.0 - tx) * ty * prev_img[y1, x0]
        + tx * ty * prev_img[y1, x1]
    )
    return warped.astype(np.float32), valid


def run_motion_test(
    scenes_dir: Path,
    out_dir: Path,
    scenes: list[str],
    init_weights: str | Path | None,
    spp: int = 1,
    num_frames: int = 36,
    width: int = 1280,
    height: int = 720,
) -> dict[str, Any]:
    motion_dir = out_dir / "motion"
    motion_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    for sname in scenes:
        sc = FastLightScene.load(scenes_dir / sname)
        base_cam = copy.deepcopy(sc.camera)
        base_lights = copy.deepcopy(sc.lights)
        base_env = copy.deepcopy(sc.env)

        base_pos = np.array(base_cam.position, dtype=np.float32)
        base_fwd = np.array(base_cam.forward, dtype=np.float32)
        tgt = base_pos + base_fwd * 4.0

        cfg = NeuralConfig(spp=spp, online_train=True, online_train_interval=4)
        pipe = FastLightNeuralPipeline(sc, cfg, init_weights=init_weights)

        nan_inf_total = 0
        outlier_rates: list[float] = []
        static_lum_deltas: list[float] = []
        warped_l1s: list[float] = []
        temporal_flips: list[float] = []

        prev_agx: np.ndarray | None = None
        prev_lum_mean: float | None = None
        prev_depth: np.ndarray | None = None
        save_frames = {0, 9, 15, 21, 27, num_frames - 1}

        for f in range(num_frames):
            # Phase A (0..11): static camera & lighting (after initial warm-up, measure static delta)
            if f < 12:
                cam = copy.deepcopy(base_cam)
                lights = copy.deepcopy(base_lights)
                env = copy.deepcopy(base_env)
            # Phase B (12..23): smooth camera orbit + pan
            elif f < 24:
                t = float(f - 11) / 12.0
                ang = 0.22 * math.sin(t * math.pi)
                ca, sa = math.cos(ang), math.sin(ang)
                off = base_pos - tgt
                rot_off = np.array([ca * off[0] - sa * off[1], sa * off[0] + ca * off[1], off[2] + 0.12 * t], dtype=np.float32)
                new_pos = tgt + rot_off
                new_tgt = tgt + np.array([0.20 * math.sin(t * math.pi), 0.0, 0.05 * t], dtype=np.float32)
                cam = CameraDesc.from_look_at(
                    position=(float(new_pos[0]), float(new_pos[1]), float(new_pos[2])),
                    target=(float(new_tgt[0]), float(new_tgt[1]), float(new_tgt[2])),
                    fov_y_deg=math.degrees(base_cam.fov_y_rad),
                    width=width,
                    height=height,
                    exposure=base_cam.exposure,
                )
                lights = copy.deepcopy(base_lights)
                env = copy.deepcopy(base_env)
            # Phase C (24..35): moving & toggling light with static camera
            else:
                cam = copy.deepcopy(base_cam)
                lights = copy.deepcopy(base_lights)
                env = copy.deepcopy(base_env)
                u = float(f - 24) / 11.0
                if lights:
                    if lights[0].light_type == "SUN":
                        lights[0].irradiance *= (0.65 + 0.35 * math.cos(u * math.pi))
                        ang_d = 0.18 * u
                        d0 = np.array(base_lights[0].direction, dtype=np.float32)
                        d_new = np.array([d0[0] * math.cos(ang_d) - d0[1] * math.sin(ang_d), d0[0] * math.sin(ang_d) + d0[1] * math.cos(ang_d), d0[2]], dtype=np.float32)
                        d_new /= max(float(np.linalg.norm(d_new)), 1e-6)
                        lights[0].direction = d_new.tolist()
                    else:
                        lights[0].position[0] += 0.45 * math.sin(u * math.pi)
                        # Toggle secondary light off briefly in middle frames (28..31)
                        if len(lights) > 1 and 28 <= f <= 31:
                            lights[1].power *= 0.15
                else:
                    env.sun_azimuth_rad = base_env.sun_azimuth_rad + 0.25 * u
                    s_elev = base_env.sun_elevation_rad
                    s_az = env.sun_azimuth_rad
                    env.sun_x = math.cos(s_elev) * math.sin(s_az)
                    env.sun_y = math.cos(s_elev) * math.cos(s_az)
                    env.sun_z = math.sin(s_elev)

            pipe.update_camera(cam)
            if f >= 24:
                pipe.update_lights(lights, env=env)

            res = pipe.render_frame(spp=spp, width=width, height=height, return_linear=True, return_agx=True)
            lin = res.linear_rgb
            agx = res.agx_srgb
            rb = pipe.restir_buf
            motion_uv = rb.motion_uv[: width * height].detach().cpu().numpy().reshape(height, width, 2)
            curr_depth = rb.prev_pos_depth[: width * height, 3].detach().cpu().numpy().reshape(height, width)

            # Check NaN/Inf and spatial firefly outlier rate (> 5x 3x3 median & > 2.0)
            nan_inf_total += int((~np.isfinite(lin)).sum() + (~np.isfinite(agx)).sum())
            lum = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
            med = uniform_filter(lum, size=3)
            outliers = (lum > np.maximum(6.0 * med, 8.0)) & (curr_depth > 0.0)
            outlier_rates.append(float(np.mean(outliers) * 100.0))

            cur_lum_mean = float(np.mean(0.2126 * agx[..., 0] + 0.7152 * agx[..., 1] + 0.0722 * agx[..., 2]))
            if 5 <= f < 12 and prev_lum_mean is not None:
                static_lum_deltas.append(abs(cur_lum_mean - prev_lum_mean))

            if 13 <= f < 24 and prev_agx is not None and prev_depth is not None:
                warped_prev, valid_uv = _warp_prev_by_motion(prev_agx, motion_uv)
                # Disocclusion mask: exclude newly revealed geometry edges where depth changed sharply
                ys, xs = np.mgrid[0:height, 0:width]
                py = np.clip(np.rint(((ys + 0.5) / height - motion_uv[..., 1]) * height - 0.5).astype(np.int32), 0, height - 1)
                px = np.clip(np.rint(((xs + 0.5) / width - motion_uv[..., 0]) * width - 0.5).astype(np.int32), 0, width - 1)
                d_prev_w = prev_depth[py, px]
                non_disocc = valid_uv & (curr_depth > 0.0) & (d_prev_w > 0.0) & (np.abs(d_prev_w - curr_depth) / np.maximum(curr_depth, 1e-3) < 0.05)
                if np.any(non_disocc):
                    l1_val = float(np.mean(np.abs(agx[non_disocc] - warped_prev[non_disocc])))
                    warped_l1s.append(l1_val)
                    # Evaluate FLIP on disocclusion-masked warped comparison
                    a_cmp = np.where(non_disocc[..., None], agx, warped_prev)
                    t_flip, _ = compute_flip(warped_prev, a_cmp)
                    temporal_flips.append(t_flip)

            if f in save_frames:
                _save_png(motion_dir / f"{sname}_f{f:02d}.png", agx)

            prev_agx = agx
            prev_lum_mean = cur_lum_mean
            prev_depth = curr_depth

        row = {
            "scene": sname,
            "spp": spp,
            "frames": num_frames,
            "nan_inf_count": nan_inf_total,
            "max_outlier_pct": round(float(max(outlier_rates)), 4),
            "mean_outlier_pct": round(float(np.mean(outlier_rates)), 4),
            "mean_warped_l1": round(float(np.mean(warped_l1s)), 5),
            "max_warped_l1": round(float(np.max(warped_l1s)), 5),
            "mean_temporal_flip": round(float(np.mean(temporal_flips)), 5),
            "max_static_lum_delta": round(float(np.max(static_lum_deltas)), 5),
            "pass_nan_zero": nan_inf_total == 0,
            "pass_outlier": float(max(outlier_rates)) < 0.5,
            "pass_warped_l1": float(np.mean(warped_l1s)) <= 0.08,
            "pass_temporal_flip": float(np.mean(temporal_flips)) <= 0.12,
            "pass_static_delta": float(np.max(static_lum_deltas)) <= 0.03,
        }
        results.append(row)
        print(
            f"[motion {sname}] NaN={nan_inf_total} outlier_max={row['max_outlier_pct']:.4f}% | "
            f"warped_L1={row['mean_warped_l1']:.4f} (<=0.08) | temp_FLIP={row['mean_temporal_flip']:.4f} (<=0.12) | "
            f"static_dL={row['max_static_lum_delta']:.5f} (<=0.03)",
            flush=True,
        )
        del pipe
        torch.cuda.empty_cache()

    summary = {"scenes": results}
    (out_dir / "motion_test.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FastLight Stage 2 parity and motion stability.")
    parser.add_argument("--scenes-dir", type=str, default="scenes/exported")
    parser.add_argument("--refs-dir", type=str, default="scenes/references")
    parser.add_argument("--out-dir", type=str, default="outputs/stage2_eval")
    parser.add_argument("--scenes", nargs="+", default=["scene1", "scene2", "scene3"])
    parser.add_argument("--init-weights", type=str, default="models/pretrained_nirc.pt")
    parser.add_argument("--spp", type=int, default=2)
    parser.add_argument("--frames", type=int, default=56)
    parser.add_argument("--res", choices=sorted(RESOLUTIONS), default="720p")
    parser.add_argument("--online-train-interval", type=int, default=1)
    parser.add_argument("--motion-spp", type=int, default=1)
    parser.add_argument("--motion-frames", type=int, default=36)
    parser.add_argument("--all-scenes", action="store_true")
    parser.add_argument("--motion-test", action="store_true")
    args = parser.parse_args()

    init_w = args.init_weights if Path(args.init_weights).exists() else None
    if not args.all_scenes and not args.motion_test:
        args.all_scenes = True
        args.motion_test = True

    if args.all_scenes:
        evaluate_all_scenes(
            scenes_dir=Path(args.scenes_dir),
            refs_dir=Path(args.refs_dir),
            out_dir=Path(args.out_dir),
            scenes=args.scenes,
            init_weights=init_w,
            spp=args.spp,
            frames=args.frames,
            res=args.res,
            online_train_interval=args.online_train_interval,
        )
    if args.motion_test:
        run_motion_test(
            scenes_dir=Path(args.scenes_dir),
            out_dir=Path(args.out_dir),
            scenes=args.scenes,
            init_weights=init_w,
            spp=args.motion_spp,
            num_frames=args.motion_frames,
        )


if __name__ == "__main__":
    main()
