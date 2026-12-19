"""Tone-map every <out>/<method>/<scene>/*.npy that has no .png yet, with Blender's AgX
and the scene's own view settings (exactly how the references were made).

    blender --background --factory-startup --python headtohead/tonemap_dir.py -- --out C:/FastLightRef/h2h/out
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import blender_common as bc  # noqa: E402
import numpy as np  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(bc.script_args())
    todo: dict[str, list[Path]] = {}
    for npy in Path(args.out).glob("*/*/*.npy"):
        key = npy.parent.name
        if key not in bc.SCENE_BLENDS:
            continue
        if args.force or not npy.with_suffix(".png").exists():
            todo.setdefault(key, []).append(npy)
    for key, files in todo.items():
        scene = bc.open_scene(key)
        for npy in files:
            bc.save_agx_png(scene, np.load(npy), npy.with_suffix(".png"))
            print(f"[tonemap] {npy}", flush=True)


if __name__ == "__main__":
    main()
