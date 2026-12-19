"""Equal-time Blender baselines for the head-to-head (B1 Cycles + OptiX denoiser, B2 EEVEE).

For each scene and resolution, the per-sample cost (and the denoise cost for Cycles) is
measured by differencing timed renders, so fixed per-render overhead cancels. Samples are
then derived from the per-frame budget as HEADTOHEAD.md specifies:
  static: samples accumulated over 56 frames;  motion: samples per frame, no reuse.

    blender --background --factory-startup --python headtohead/blender_baseline.py -- \
        --engine cycles --scenes scene1 --res 720p --out C:/FastLightRef/h2h/out
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import blender_common as bc  # noqa: E402
import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

CP = bc.camera_path


def _set(obj, attr: str, value, log: dict) -> None:
    try:
        setattr(obj, attr, value)
        log[attr] = value
    except Exception as exc:  # noqa: BLE001 - attribute names differ between Blender versions
        log[attr] = f"unavailable: {exc}"


def configure_eevee(scene: bpy.types.Scene, samples: int, log: dict) -> None:
    for eng in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        try:
            scene.render.engine = eng
            log["engine"] = eng
            break
        except TypeError:
            continue
    ee = scene.eevee
    _set(ee, "taa_render_samples", int(samples), log)
    _set(ee, "use_raytracing", True, log)
    _set(ee, "ray_tracing_method", "SCREEN", log)
    _set(ee, "use_shadows", True, log)
    _set(ee, "fast_gi_method", "GLOBAL_ILLUMINATION", log)
    opts = getattr(ee, "ray_tracing_options", None)
    if opts is not None:
        _set(opts, "resolution_scale", "1", log)
        _set(opts, "use_denoise", True, log)
    scene.render.use_persistent_data = True


def add_and_bake_volume_probe(scene: bpy.types.Scene, log: dict) -> None:
    """Fit an irradiance volume to the scene's mesh bounds and bake it (one-time precompute)."""
    lo = Vector((1e9, 1e9, 1e9))
    hi = Vector((-1e9, -1e9, -1e9))
    for ob in scene.objects:
        if ob.type != "MESH":
            continue
        for c in ob.bound_box:
            w = ob.matrix_world @ Vector(c)
            lo = Vector(map(min, lo, w))
            hi = Vector(map(max, hi, w))
    # Keep the volume to the region around the camera (large ground planes would waste resolution).
    cam = scene.camera.matrix_world.translation
    half = Vector((12.0, 12.0, 6.0))
    lo = Vector(map(max, lo, cam - half))
    hi = Vector(map(min, hi, cam + half))
    center = (lo + hi) * 0.5
    size = hi - lo
    bpy.ops.object.lightprobe_add(type="VOLUME", location=center)
    probe = bpy.context.active_object
    probe.scale = size * 0.5
    data = probe.data
    for axis, extent in zip(("x", "y", "z"), size, strict=True):
        setattr(data, f"resolution_{axis}", max(4, min(32, int(math.ceil(extent / 0.35)))))
    log["volume_probe"] = {"center": list(center), "size": list(size)}
    try:
        with bpy.context.temp_override(object=probe, active_object=probe, selected_objects=[probe]):
            bpy.ops.object.lightprobe_cache_bake(subset="ALL")
        log["volume_bake"] = "ok"
    except Exception as exc:  # noqa: BLE001
        log["volume_bake"] = f"failed: {exc}"


def calibrate(scene, engine: str, tmp: Path, n_hi: int, log: dict) -> dict:
    """Return per-sample seconds and (Cycles) denoise seconds from differenced renders."""

    def set_samples(n: int, denoise: bool) -> None:
        if engine == "cycles":
            bc.configure_cycles(scene, n, "OPTIX" if denoise else None)
        else:
            scene.eevee.taa_render_samples = n

    def t(n: int, denoise: bool = False, reps: int = 3) -> float:
        set_samples(n, denoise)
        for _ in range(2):  # warm-up (kernels, BVH, shader compilation, denoiser model)
            bc.timed_render(scene, tmp)
        return bc.median([bc.timed_render(scene, tmp) for _ in range(reps)])

    t1 = t(1)
    thi = t(n_hi)
    per_sample = max((thi - t1) / (n_hi - 1), 1e-5)
    out = {"t1_s": t1, f"t{n_hi}_s": thi, "per_sample_ms": per_sample * 1e3}
    if engine == "cycles":
        t1d = t(1, denoise=True)
        out["t1_denoise_s"] = t1d
        out["denoise_ms"] = max(t1d - t1, 0.0) * 1e3
    else:
        out["denoise_ms"] = 0.0
    log["calibration"] = out
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["cycles", "eevee"], required=True)
    ap.add_argument("--variant", default=None, help="output folder name (default: engine name)")
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--res", nargs="+", default=["720p", "1080p"])
    ap.add_argument("--budget-ms", type=float, default=33.33)
    ap.add_argument("--regimes", nargs="+", default=["static", "motion"])
    ap.add_argument("--bake-volume", action="store_true", help="EEVEE: add and bake an irradiance volume")
    ap.add_argument("--max-bounces", type=int, default=None, help="Cycles: override total bounces")
    ap.add_argument("--max-samples", type=int, default=4096)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(bc.script_args())
    variant = args.variant or ("cycles_optix" if args.engine == "cycles" else "eevee")
    out_root = Path(args.out) / variant
    budget = args.budget_ms / 1e3

    for key in args.scenes:
        for res in args.res:
            log: dict = {"scene": key, "res": res, "engine": args.engine, "budget_ms": args.budget_ms}
            scene = bc.open_scene(key)
            base = bc.base_camera(scene)
            bc.set_resolution(scene, res)
            if args.engine == "cycles":
                bc.configure_cycles(scene, 1, None)
                if args.max_bounces is not None:
                    scene.cycles.max_bounces = args.max_bounces
                    log["max_bounces"] = args.max_bounces
            else:
                configure_eevee(scene, 1, log)
                if args.bake_volume:
                    add_and_bake_volume_probe(scene, log)
            tmp = out_root / key / "_tmp.exr"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            bc.set_camera_frame(scene, base, 0)
            cal = calibrate(scene, args.engine, tmp, 33 if args.engine == "cycles" else 65, log)
            per_s = cal["per_sample_ms"] / 1e3
            den = cal["denoise_ms"] / 1e3
            avail = budget - den
            static_n = int(math.floor(CP.STATIC_NUM_FRAMES * max(avail, 0.0) / per_s))
            motion_n = int(math.floor(max(avail, 0.0) / per_s))
            log["static_samples"] = max(1, min(static_n, args.max_samples))
            log["motion_samples_per_frame"] = max(1, min(motion_n, args.max_samples))
            log["static_over_budget"] = static_n < CP.STATIC_NUM_FRAMES
            log["motion_over_budget"] = motion_n < 1
            log["motion_frame_ms"] = (log["motion_samples_per_frame"] * per_s + den) * 1e3
            print(f"[{variant} {key} {res}] {log['calibration']} -> static {log['static_samples']} "
                  f"motion {log['motion_samples_per_frame']}/frame", flush=True)

            def render(n: int, seed: int, stem: Path) -> None:
                if args.engine == "cycles":
                    bc.configure_cycles(scene, n, "OPTIX")
                    if args.max_bounces is not None:
                        scene.cycles.max_bounces = args.max_bounces
                    scene.cycles.seed = seed
                else:
                    scene.eevee.taa_render_samples = n
                px, dt = bc.render_linear(scene, tmp)
                bc.save_output(scene, px, stem)
                log.setdefault("render_wall_s", {})[stem.name] = dt

            if "static" in args.regimes:
                bc.set_camera_frame(scene, base, 0)
                render(log["static_samples"], 1, out_root / key / f"static_{res}")
            if "motion" in args.regimes:
                for f in CP.SCORED_MOTION_FRAMES:
                    bc.set_camera_frame(scene, base, f)
                    render(log["motion_samples_per_frame"], 100 + f, out_root / key / f"motion_f{f:02d}_{res}")
            bc.write_json(out_root / key / f"log_{res}.json", log)


if __name__ == "__main__":
    main()
