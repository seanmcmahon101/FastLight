"""Render FastLight for the head-to-head regimes (see HEADTOHEAD.md).

Static: 56 frames at the scene camera, keep frame 56. Motion: the 36-frame camera
sequence from camera_path.py, keep frames 19, 27 and 35. Linear RGB is saved as .npy
(tone-mapped later with Blender's AgX, like every other method), and FastLight's own
AgX output is saved as *_native.png.

    .venv/Scripts/python.exe headtohead/run_fastlight.py --scenes scene1 --res 720p \
        --out C:/FastLightRef/h2h/out --variant fastlight
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
from dataclasses import fields
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
os.environ.setdefault("CUPY_CACHE_DIR", str(REPO / ".cuda"))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import camera_path as CP  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from fastlight_neural.pipeline import FastLightNeuralPipeline, NeuralConfig  # noqa: E402
from fastlight_rt.schema import CameraDesc, FastLightScene  # noqa: E402

RESOLUTIONS = {"720p": (1280, 720), "1080p": (1920, 1080)}
SCENE_DIRS = {
    "scene1": REPO / "scenes" / "exported" / "scene1",
    "scene2": REPO / "scenes" / "exported" / "scene2",
    "scene3": REPO / "scenes" / "exported" / "scene3",
    "t05": REPO / "scenes" / "training" / "t05_galley_kitchen",
    "t08": REPO / "scenes" / "training" / "t08_desert_ruins",
    "t09": REPO / "scenes" / "training" / "t09_rooftop_twilight",
    # Round 2 test scenes (see HEADTOHEAD.md, round 2)
    "t01": REPO / "scenes" / "training" / "t01_noon_courtyard",
    "t02": REPO / "scenes" / "training" / "t02_overcast_alley",
    "t03": REPO / "scenes" / "training" / "t03_office_night",
    "t04": REPO / "scenes" / "training" / "t04_gallery_skylight",
    "t06": REPO / "scenes" / "training" / "t06_warehouse_night",
    "t07": REPO / "scenes" / "training" / "t07_bathroom",
    "t10": REPO / "scenes" / "training" / "t10_library_evening",
    "r01": REPO / "scenes" / "round3" / "r01",
    "r02": REPO / "scenes" / "round3" / "r02",
    "r03": REPO / "scenes" / "round3" / "r03",
    "r04": REPO / "scenes" / "round3" / "r04",
    "r05": REPO / "scenes" / "round3" / "r05",
    "r06": REPO / "scenes" / "round3" / "r06",
    "r07": REPO / "scenes" / "round3" / "r07",
    "u01": REPO / "scenes" / "round4" / "u01",
    "u02": REPO / "scenes" / "round4" / "u02",
    "u03": REPO / "scenes" / "round4" / "u03",
    "u04": REPO / "scenes" / "round4" / "u04",
    "u05": REPO / "scenes" / "round4" / "u05",
    "u06": REPO / "scenes" / "round4" / "u06",
    "u07": REPO / "scenes" / "round4" / "u07",
    "v01": REPO / "scenes" / "round5" / "v01",
    "v02": REPO / "scenes" / "round5" / "v02",
    "v03": REPO / "scenes" / "round5" / "v03",
    "v04": REPO / "scenes" / "round5" / "v04",
    "v05": REPO / "scenes" / "round5" / "v05",
    "v06": REPO / "scenes" / "round5" / "v06",
    "v07": REPO / "scenes" / "round5" / "v07",
}


def parse_overrides(items: list[str]) -> dict:
    types = {f.name: f.type for f in fields(NeuralConfig)}
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        if k not in types:
            raise SystemExit(f"unknown NeuralConfig field {k}")
        t = str(types[k])
        if "bool" in t:
            out[k] = v.lower() in ("1", "true", "yes")
        elif "int" in t:
            out[k] = int(v)
        elif "float" in t:
            out[k] = float(v)
        else:
            out[k] = v
    return out


def camera_for(base: CameraDesc, frame: int, w: int, h: int) -> CameraDesc:
    p = CP.pose(base.position, base.forward, frame)
    if p is None:
        cam = copy.deepcopy(base)
        cam.width, cam.height = w, h
        return cam
    pos, tgt = p
    return CameraDesc.from_look_at(
        position=tuple(pos),
        target=tuple(tgt),
        fov_y_deg=math.degrees(base.fov_y_rad),
        width=w,
        height=h,
        exposure=base.exposure,
    )


def save(stem: Path, res) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    np.save(stem.with_suffix(".npy"), res.linear_rgb.astype(np.float32))
    u8 = (np.clip(res.agx_srgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(u8).save(stem.parent / f"{stem.name}_native.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--res", nargs="+", default=["720p", "1080p"])
    ap.add_argument("--regimes", nargs="+", default=["static", "motion"])
    ap.add_argument("--variant", default="fastlight")
    ap.add_argument("--init-weights", default="none")
    ap.add_argument("--cfg", nargs="*", default=[], help="NeuralConfig overrides, key=value")
    ap.add_argument("--out", required=True)
    ap.add_argument("--static-frames", type=int, default=CP.STATIC_NUM_FRAMES, help="diagnostics only; the protocol uses the default")
    args = ap.parse_args()
    overrides = parse_overrides(args.cfg)
    init = None if args.init_weights.lower() == "none" else args.init_weights
    out_root = Path(args.out) / args.variant

    for key in args.scenes:
        for res in args.res:
            w, h = RESOLUTIONS[res]
            log = {"scene": key, "res": res, "cfg": overrides, "init_weights": init}
            for regime in args.regimes:
                sc = FastLightScene.load(SCENE_DIRS[key])
                base = copy.deepcopy(sc.camera)
                sc.camera = camera_for(base, 0, w, h)
                cfg = NeuralConfig(**overrides)
                pipe = FastLightNeuralPipeline(sc, cfg, init_weights=init)
                times = []
                if regime == "static":
                    n = args.static_frames
                    for f in range(n):
                        last = f == n - 1
                        r = pipe.render_frame(width=w, height=h, return_linear=last, return_agx=last)
                        times.append(r.gpu_ms)
                    save(out_root / key / f"static_{res}", r)
                else:
                    for f in range(CP.NUM_FRAMES):
                        if f > 0:
                            pipe.update_camera(camera_for(base, f, w, h))
                        keep = f in CP.SCORED_MOTION_FRAMES
                        r = pipe.render_frame(width=w, height=h, return_linear=keep, return_agx=keep)
                        times.append(r.gpu_ms)
                        if keep:
                            save(out_root / key / f"motion_f{f:02d}_{res}", r)
                log[f"{regime}_gpu_ms_mean"] = float(np.mean(times[8:]))
                print(f"[fastlight {args.variant} {key} {res} {regime}] mean gpu {log[f'{regime}_gpu_ms_mean']:.2f} ms", flush=True)
                del pipe
                torch.cuda.empty_cache()
            (out_root / key).mkdir(parents=True, exist_ok=True)
            (out_root / key / f"log_{res}.json").write_text(json.dumps(log, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
