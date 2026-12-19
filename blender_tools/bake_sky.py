"""Bake a Blender world's sky into FastLight's equirectangular layout, plus its sun disc.

    blender --background scenes/scene3_golden_hour.blend --python blender_tools/bake_sky.py -- --scene-dir scenes/exported/scene3

Renders the world (sky texture with its sun disc turned off) through a Cycles
equirectangular camera whose pixel (u, v) looks in the direction FastLight's
fl_eval_hdri maps to that pixel: u = 0.5 at +Y, u = 0.75 at +X, row 0 at +Z.
When the sky has a sun disc, also measures the disc's irradiance at normal
incidence by rendering a narrow camera aimed at the sun with the disc on and off.
Both are divided by the Background strength (and the disc by its sun intensity),
matching how FLEnv scales the analytic sky.

--scene-dir stores the bake in an exported FastLightScene (EnvDesc.sky_bake,
sky_bake_sun_dir, sun_bake_irradiance); --out writes an .npz instead.
export_scene.py calls bake_world_sky for every physical sky it exports.
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fastlight_rt.sky import sun_direction_from_blender  # noqa: E402

SKY_WIDTH = 1024
SKY_HEIGHT = 512
SKY_SAMPLES = 16
SUN_RES = 384


def _sky_node(world):
    for node in world.node_tree.nodes:
        if node.bl_idname == "ShaderNodeTexSky":
            return node
    return None


def _render(world, camera_data, rotation, width, height, samples, path: Path) -> np.ndarray:
    import bpy

    scene = bpy.data.scenes.new("fl_sky_bake")
    prefs = bpy.context.preferences.addons["cycles"].preferences
    saved_type = prefs.compute_device_type
    prefs.get_devices()
    saved_use = [(d, d.use) for d in prefs.devices]
    try:
        scene.world = world
        scene.render.engine = "CYCLES"
        # A GPU makes the bake take seconds; the user's own device choice is restored below.
        if any(d.type == "OPTIX" for d in prefs.devices):
            prefs.compute_device_type = "OPTIX"
            for d in prefs.devices:
                d.use = d.type == "OPTIX"
            scene.cycles.device = "GPU"
        else:
            scene.cycles.device = "CPU"
        scene.cycles.samples = samples
        scene.cycles.use_adaptive_sampling = False
        scene.cycles.use_denoising = False
        scene.cycles.pixel_filter_type = "BOX"
        scene.cycles.filter_width = 1.0
        scene.render.resolution_x = width
        scene.render.resolution_y = height
        scene.render.resolution_percentage = 100
        scene.render.film_transparent = False
        scene.view_settings.exposure = 0.0
        scene.render.image_settings.file_format = "OPEN_EXR"
        scene.render.image_settings.color_depth = "32"
        scene.render.image_settings.color_mode = "RGB"
        obj = bpy.data.objects.new("fl_sky_cam", camera_data)
        scene.collection.objects.link(obj)
        obj.location = (0.0, 0.0, 0.0)
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = rotation
        scene.camera = obj
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True, scene=scene.name)
        img = bpy.data.images.load(str(path))
        try:
            px = np.empty(width * height * 4, np.float32)
            img.pixels.foreach_get(px)
        finally:
            bpy.data.images.remove(img)
        bpy.data.objects.remove(obj)
        return px.reshape(height, width, 4)[::-1, :, :3].copy()  # Row 0 = top.
    finally:
        bpy.data.scenes.remove(scene)
        prefs.compute_device_type = saved_type
        for d, use in saved_use:
            d.use = use


def _background_strength(world) -> float:
    for node in world.node_tree.nodes:
        if node.bl_idname == "ShaderNodeOutputWorld" and node.inputs["Surface"].is_linked:
            bg = node.inputs["Surface"].links[0].from_node
            if bg.bl_idname == "ShaderNodeBackground":
                return float(bg.inputs["Strength"].default_value)
    raise ValueError(f"World {world.name!r} is not a Background shader")


def bake_world_sky(world, width: int = SKY_WIDTH, height: int = SKY_HEIGHT) -> dict[str, np.ndarray]:
    """Bake a world whose background is a sky texture, per unit Background strength."""
    import bpy
    from mathutils import Euler, Vector

    src = _sky_node(world)
    if src is None:
        raise ValueError(f"World {world.name!r} has no sky texture")
    strength = _background_strength(world)
    if strength <= 0.0:
        raise ValueError(f"World {world.name!r} has zero strength")
    sun_scale = strength * max(float(getattr(src, "sun_intensity", 1.0)), 1e-8)
    sun_dir = np.asarray(sun_direction_from_blender(float(src.sun_elevation), float(src.sun_rotation)), np.float64)
    sun_size = float(getattr(src, "sun_size", 0.009512))
    has_disc = bool(getattr(src, "sun_disc", False))

    no_disc = world.copy()
    _sky_node(no_disc).sun_disc = False
    tmp = Path(tempfile.mkdtemp(prefix="fl_sky_"))
    try:
        pano = bpy.data.cameras.new("fl_sky_pano")
        pano.type = "PANO"
        pano.panorama_type = "EQUIRECTANGULAR"
        # Looking along +Y with +Z up puts +Y at u = 0.5 and +X at u = 0.75.
        look_y = Euler((math.pi / 2.0, 0.0, 0.0)).to_quaternion()
        sky = _render(no_disc, pano, look_y, width, height, SKY_SAMPLES, tmp / "sky.exr")
        bpy.data.cameras.remove(pano)

        sun_irr = np.zeros(3, np.float64)
        if has_disc:
            fov = 3.0 * sun_size
            persp = bpy.data.cameras.new("fl_sky_sun")
            persp.type = "PERSP"
            persp.lens_unit = "FOV"
            persp.sensor_fit = "HORIZONTAL"
            persp.angle = fov
            persp.clip_start = 1e-3
            aim = Vector(sun_dir.tolist()).to_track_quat("-Z", "Y")
            on = _render(world, persp, aim, SUN_RES, SUN_RES, 64, tmp / "sun_on.exr")
            off = _render(no_disc, persp, aim, SUN_RES, SUN_RES, 64, tmp / "sun_off.exr")
            bpy.data.cameras.remove(persp)
            # Solid angle of each pixel of a pinhole camera with unit focal distance.
            half = math.tan(0.5 * fov)
            c = (np.arange(SUN_RES) + 0.5) / SUN_RES * 2.0 - 1.0
            x, y = np.meshgrid(c * half, c * half)
            pix = (2.0 * half / SUN_RES) ** 2
            d_omega = pix / (1.0 + x * x + y * y) ** 1.5
            sun_irr = ((on - off).astype(np.float64) * d_omega[..., None]).sum(axis=(0, 1))
    finally:
        bpy.data.worlds.remove(no_disc)
        for f in tmp.glob("*"):
            f.unlink()
        tmp.rmdir()

    return {
        "sky": np.ascontiguousarray(sky / strength, np.float32),
        "sun_dir": sun_dir.astype(np.float32),
        "sun_irradiance": (sun_irr / sun_scale).astype(np.float32),
        "sun_angular_diameter_rad": np.float32(sun_size),
    }


def apply_bake(env, bake: dict[str, np.ndarray]) -> None:
    """Attach a bake to an EnvDesc."""
    env.sky_bake = bake["sky"]
    env.sky_bake_sun_dir = [float(c) for c in bake["sun_dir"]]
    irr = bake["sun_irradiance"]
    env.sun_bake_irradiance = [float(c) for c in irr] if float(irr.sum()) > 0.0 else None


def main() -> None:
    import bpy

    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--scene-dir", help="exported FastLightScene to store the bake in")
    dest.add_argument("--out", help=".npz to write")
    parser.add_argument("--width", type=int, default=SKY_WIDTH)
    args = parser.parse_args(argv)
    bake = bake_world_sky(bpy.context.scene.world, args.width, args.width // 2)
    if args.scene_dir:
        from fastlight_rt.schema import FastLightScene

        scene = FastLightScene.load(args.scene_dir)
        if scene.env.mode != "physical_sky" or not np.allclose(scene.env.sun_dir, bake["sun_dir"], atol=1e-4):
            raise SystemExit(f"{args.scene_dir} was not exported from this sky")
        apply_bake(scene.env, bake)
        scene.save(args.scene_dir)
    else:
        np.savez_compressed(args.out, **bake)
    print(
        f"[bake_sky] {args.scene_dir or args.out}: sky {bake['sky'].shape} "
        f"mean {bake['sky'].reshape(-1, 3).mean(0)}, sun_irradiance {bake['sun_irradiance']}"
    )


if __name__ == "__main__":
    main()
