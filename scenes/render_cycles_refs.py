"""Render Cycles OPTIX GPU reference images (720p & 1080p) for the 3 Blender hero scenes.

Usage:
    "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" --background --python scenes/render_cycles_refs.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import bpy
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SCENES_DIR = REPO_ROOT / "scenes"
REFS_DIR = SCENES_DIR / "references"

HERO_BLENDS = [
    ("scene1", "scene1_sunlit_interior.blend"),
    ("scene2", "scene2_dusk_lamps.blend"),
    ("scene3", "scene3_golden_hour.blend"),
]


def _configure_cycles_optix(scene: bpy.types.Scene, spp: int) -> str:
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    dev_name = "OPTIX"
    for d in prefs.devices:
        use = d.type == "OPTIX"
        d.use = use
        if use:
            dev_name = f"{d.type} ({d.name})"
    scene.cycles.device = "GPU"
    scene.cycles.samples = spp
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.sample_clamp_indirect = 20.0
    return dev_name


def render_scene_refs(scene_key: str, blend_name: str, spp: int = 512) -> None:
    blend_path = SCENES_DIR / blend_name
    out_dir = REFS_DIR / scene_key
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    scene = bpy.context.scene
    dev_name = _configure_cycles_optix(scene, spp)

    # Ensure AgX display settings are pinned
    scene.display_settings.display_device = "sRGB"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"

    res_list = [
        ("720p", 1280, 720),
        ("1080p", 1920, 1080),
    ]
    timings = {}

    for tag, width, height in res_list:
        scene.render.resolution_x = width
        scene.render.resolution_y = height
        scene.render.resolution_percentage = 100

        # 1. Render scene-linear float32 EXR
        exr_path = out_dir / f"_tmp_{tag}.exr"
        scene.render.image_settings.file_format = "OPEN_EXR"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.color_depth = "32"
        scene.render.filepath = str(exr_path)

        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        dt = time.perf_counter() - t0
        timings[tag] = round(dt, 2)

        img = bpy.data.images.load(str(exr_path))
        img.colorspace_settings.name = "Linear Rec.709"
        px = np.array(img.pixels[:], dtype=np.float32).reshape(height, width, 4)[::-1, :, :3].copy()
        npy_path = out_dir / f"ref_linear_{tag}.npy"
        np.save(npy_path, px)

        # 2. Save AgX sRGB PNG from the linear EXR using Blender's OCIO transform
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.color_depth = "8"
        png_path = out_dir / f"ref_agx_{tag}.png"
        img.save_render(str(png_path), scene=scene)
        bpy.data.images.remove(img)
        exr_path.unlink(missing_ok=True)

        if tag == "720p":
            np.save(out_dir / "ref_linear.npy", px)
            (out_dir / "ref_agx.png").write_bytes(png_path.read_bytes())

        print(f"[{scene_key} {tag}] rendered {width}x{height} @ {spp} spp in {dt:.2f}s -> {png_path}")

    cam_obj = scene.camera
    meta = {
        "scene": scene_key,
        "blend_file": blend_name,
        "spp": spp,
        "denoiser": "OPENIMAGEDENOISE",
        "device": dev_name,
        "display_device": scene.display_settings.display_device,
        "view_transform": scene.view_settings.view_transform,
        "look": scene.view_settings.look,
        "exposure": float(scene.view_settings.exposure),
        "camera_name": cam_obj.name if cam_obj else None,
        "camera_location": [float(x) for x in cam_obj.location] if cam_obj else None,
        "render_seconds": timings,
        "outputs": {
            "720p": {"linear": "ref_linear_720p.npy", "agx": "ref_agx_720p.png"},
            "1080p": {"linear": "ref_linear_1080p.npy", "agx": "ref_agx_1080p.png"},
            "default": {"linear": "ref_linear.npy", "agx": "ref_agx.png"},
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main() -> None:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Render Cycles OPTIX references for hero scenes.")
    parser.add_argument("--spp", type=int, default=512)
    parser.add_argument("--scene", choices=["scene1", "scene2", "scene3", "all"], default="all")
    args = parser.parse_args(argv)

    REFS_DIR.mkdir(parents=True, exist_ok=True)
    for key, bname in HERO_BLENDS:
        if args.scene in ("all", key):
            render_scene_refs(key, bname, spp=args.spp)


if __name__ == "__main__":
    main()
