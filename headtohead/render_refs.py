"""Render Cycles references at the motion-regime camera poses (and copy static ones).

Same settings as scenes/render_cycles_refs.py: OptiX GPU, 512 spp, OIDN, AgX
Medium High Contrast.

    blender --background --factory-startup --python headtohead/render_refs.py -- \
        --scenes scene1 scene2 scene3 --res 720p 1080p --out C:/FastLightRef/h2h/refs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import blender_common as bc  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--res", nargs="+", default=["720p", "1080p"])
    ap.add_argument("--frames", nargs="+", type=int, default=list(bc.camera_path.SCORED_MOTION_FRAMES))
    ap.add_argument("--spp", type=int, default=512)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(bc.script_args())
    out = Path(args.out)

    for key in args.scenes:
        scene = bc.open_scene(key)
        base = bc.base_camera(scene)
        bc.configure_cycles(scene, args.spp, "OPENIMAGEDENOISE")
        scene.render.use_persistent_data = False
        for res in args.res:
            bc.set_resolution(scene, res)
            for f in args.frames:
                stem = out / key / f"ref_f{f:02d}_{res}"
                if stem.with_suffix(".png").exists():
                    continue
                bc.set_camera_frame(scene, base, f)
                px, dt = bc.render_linear(scene, out / key / "_tmp.exr")
                bc.save_output(scene, px, stem)
                print(f"[ref {key} {res} f{f}] {dt:.1f}s", flush=True)
            bc.set_camera_frame(scene, base, 0)


if __name__ == "__main__":
    main()
