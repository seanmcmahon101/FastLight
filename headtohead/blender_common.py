"""Helpers shared by the head-to-head Blender scripts (run inside Blender 5.3)."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import camera_path  # noqa: E402

RESOLUTIONS = {"720p": (1280, 720), "1080p": (1920, 1080)}

# Scene key -> .blend path. Hero scenes are the test set; t05/t08/t09 are validation.
SCENE_BLENDS = {
    "scene1": REPO_ROOT / "scenes" / "scene1_sunlit_interior.blend",
    "scene2": REPO_ROOT / "scenes" / "scene2_dusk_lamps.blend",
    "scene3": REPO_ROOT / "scenes" / "scene3_golden_hour.blend",
    "t05": REPO_ROOT / "scenes" / "training" / "t05_galley_kitchen.blend",
    "t08": REPO_ROOT / "scenes" / "training" / "t08_desert_ruins.blend",
    "t09": REPO_ROOT / "scenes" / "training" / "t09_rooftop_twilight.blend",
    # Round 2 test scenes (see HEADTOHEAD.md, round 2)
    "t01": REPO_ROOT / "scenes" / "training" / "t01_noon_courtyard.blend",
    "t02": REPO_ROOT / "scenes" / "training" / "t02_overcast_alley.blend",
    "t03": REPO_ROOT / "scenes" / "training" / "t03_office_night.blend",
    "t04": REPO_ROOT / "scenes" / "training" / "t04_gallery_skylight.blend",
    "t06": REPO_ROOT / "scenes" / "training" / "t06_warehouse_night.blend",
    "t07": REPO_ROOT / "scenes" / "training" / "t07_bathroom.blend",
    "t10": REPO_ROOT / "scenes" / "training" / "t10_library_evening.blend",
    # Round 3 test scenes (see HEADTOHEAD.md, round 3)
    "r01": REPO_ROOT / "scenes" / "round3" / "r01.blend",
    "r02": REPO_ROOT / "scenes" / "round3" / "r02.blend",
    "r03": REPO_ROOT / "scenes" / "round3" / "r03.blend",
    "r04": REPO_ROOT / "scenes" / "round3" / "r04.blend",
    "r05": REPO_ROOT / "scenes" / "round3" / "r05.blend",
    "r06": REPO_ROOT / "scenes" / "round3" / "r06.blend",
    "r07": REPO_ROOT / "scenes" / "round3" / "r07.blend",
    # Round 4 test scenes (see HEADTOHEAD.md, round 4)
    "u01": REPO_ROOT / "scenes" / "round4" / "u01.blend",
    "u02": REPO_ROOT / "scenes" / "round4" / "u02.blend",
    "u03": REPO_ROOT / "scenes" / "round4" / "u03.blend",
    "u04": REPO_ROOT / "scenes" / "round4" / "u04.blend",
    "u05": REPO_ROOT / "scenes" / "round4" / "u05.blend",
    "u06": REPO_ROOT / "scenes" / "round4" / "u06.blend",
    "u07": REPO_ROOT / "scenes" / "round4" / "u07.blend",
    "v01": REPO_ROOT / "scenes" / "round5" / "v01.blend",
    "v02": REPO_ROOT / "scenes" / "round5" / "v02.blend",
    "v03": REPO_ROOT / "scenes" / "round5" / "v03.blend",
    "v04": REPO_ROOT / "scenes" / "round5" / "v04.blend",
    "v05": REPO_ROOT / "scenes" / "round5" / "v05.blend",
    "v06": REPO_ROOT / "scenes" / "round5" / "v06.blend",
    "v07": REPO_ROOT / "scenes" / "round5" / "v07.blend",
}


def script_args() -> list[str]:
    argv = sys.argv
    return argv[argv.index("--") + 1 :] if "--" in argv else []


def open_scene(key: str) -> bpy.types.Scene:
    bpy.ops.wm.open_mainfile(filepath=str(SCENE_BLENDS[key]))
    scene = bpy.context.scene
    scene.display_settings.display_device = "sRGB"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    return scene


def set_resolution(scene: bpy.types.Scene, res: str) -> tuple[int, int]:
    w, h = RESOLUTIONS[res]
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100
    return w, h


def base_camera(scene: bpy.types.Scene) -> tuple[list[float], list[float], Matrix]:
    cam = scene.camera
    mw = cam.matrix_world.copy()
    pos = list(mw.translation)
    fwd = list((mw.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized())
    return pos, fwd, mw


def set_camera_frame(scene: bpy.types.Scene, base: tuple[list[float], list[float], Matrix], frame: int) -> None:
    pos0, fwd0, mw0 = base
    p = camera_path.pose(pos0, fwd0, frame)
    cam = scene.camera
    if p is None:
        cam.matrix_world = mw0
        return
    pos, tgt = p
    d = (Vector(tgt) - Vector(pos)).normalized()
    rot = d.to_track_quat("-Z", "Y").to_matrix().to_4x4()
    cam.matrix_world = Matrix.Translation(Vector(pos)) @ rot


def configure_cycles(scene: bpy.types.Scene, spp: int, denoiser: str | None) -> None:
    """Cycles OptiX GPU with the same light-transport settings as scenes/render_cycles_refs.py."""
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "OPTIX"
    scene.cycles.device = "GPU"
    scene.cycles.samples = int(spp)
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.time_limit = 0.0
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.sample_clamp_indirect = 20.0
    if denoiser:
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = denoiser
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    else:
        scene.cycles.use_denoising = False
    scene.render.use_persistent_data = True


def render_linear(scene: bpy.types.Scene, tmp_exr: Path) -> tuple[np.ndarray, float]:
    """Render the current scene to a float EXR and return (linear RGB [H,W,3], wall seconds)."""
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "32"
    scene.render.filepath = str(tmp_exr)
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    dt = time.perf_counter() - t0
    img = bpy.data.images.load(str(tmp_exr))
    img.colorspace_settings.name = "Linear Rec.709"
    w, h = img.size
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    px = buf.reshape(h, w, 4)[::-1, :, :3].copy()
    bpy.data.images.remove(img)
    tmp_exr.unlink(missing_ok=True)
    return px, dt


def timed_render(scene: bpy.types.Scene, tmp_exr: Path) -> float:
    """Render without keeping the image; return wall seconds of the render call only."""
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "16"
    scene.render.filepath = str(tmp_exr)
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=False)
    return time.perf_counter() - t0


def save_agx_png(scene: bpy.types.Scene, px_linear: np.ndarray, png_path: Path) -> None:
    """Tone-map linear Rec.709 pixels with the scene's AgX view settings, exactly as the references were."""
    h, w, _ = px_linear.shape
    img = bpy.data.images.new("h2h_tmp", width=w, height=h, alpha=True, float_buffer=True)
    img.colorspace_settings.name = "Linear Rec.709"
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[..., :3] = px_linear
    img.pixels.foreach_set(rgba[::-1].reshape(-1))
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    png_path.parent.mkdir(parents=True, exist_ok=True)
    img.save_render(str(png_path), scene=scene)
    bpy.data.images.remove(img)


def save_output(scene: bpy.types.Scene, px: np.ndarray, out_stem: Path) -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_stem.with_suffix(".npy"), px.astype(np.float32))
    save_agx_png(scene, px, out_stem.with_suffix(".png"))


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def median(xs: list[float]) -> float:
    s = sorted(xs)
    return s[len(s) // 2]


__all__ = [
    "RESOLUTIONS",
    "SCENE_BLENDS",
    "base_camera",
    "camera_path",
    "configure_cycles",
    "math",
    "median",
    "open_scene",
    "render_linear",
    "save_agx_png",
    "save_output",
    "script_args",
    "set_camera_frame",
    "set_resolution",
    "timed_render",
    "write_json",
]
