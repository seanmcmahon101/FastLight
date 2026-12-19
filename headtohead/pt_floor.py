"""Diagnostics: render FastLight's own unbiased path tracer (fastlight_rt) at high spp, to measure
how far FastLight's light transport model is from the Cycles reference (the floor any FastLight
estimator can reach). Not part of the protocol's scored runs."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastlight_rt.renderer import FastLightRayTracer  # noqa: E402
from fastlight_rt.schema import FastLightScene  # noqa: E402
from run_fastlight import RESOLUTIONS, SCENE_DIRS, camera_for  # noqa: E402

import copy  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--res", default="720p")
    ap.add_argument("--spp", type=int, default=1024)
    ap.add_argument("--bounces", type=int, default=8)
    ap.add_argument("--variant", default="pt_floor")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    w, h = RESOLUTIONS[args.res]
    for key in args.scenes:
        sc = FastLightScene.load(SCENE_DIRS[key])
        sc.camera = camera_for(copy.deepcopy(sc.camera), 0, w, h)
        rt = FastLightRayTracer(sc)
        rt.render(spp=1, max_bounces=args.bounces, width=w, height=h)
        import cupy as cp

        cp.cuda.Device().synchronize()
        t0 = time.perf_counter()
        rt.render(spp=4, max_bounces=args.bounces, width=w, height=h, seed=7)
        cp.cuda.Device().synchronize()
        ms = (time.perf_counter() - t0) * 1e3 / 4
        img = rt.render(spp=args.spp, max_bounces=args.bounces, width=w, height=h)
        d = Path(args.out) / args.variant / key
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / f"static_{args.res}.npy", np.asarray(img, np.float32))
        print(f"[pt_floor {key} {args.res}] {ms:.2f} ms/spp (shared GPU)", flush=True)


if __name__ == "__main__":
    main()
