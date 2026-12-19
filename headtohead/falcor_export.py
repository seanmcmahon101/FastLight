"""Export a scene for the Falcor baselines (run inside Blender 5.3).

Writes <out>/<key>/:
  scene.gltf (+ .bin, textures)  meshes and materials, glTF Y-up (Blender (x,y,z) -> (x,z,-y))
  envmap.exr                     the world (sky) as a lat-long map in Falcor's convention
  scene.json                     lights in Falcor units, emissive strengths, camera sequence

Falcor radiometry (Source/Falcor/Rendering/Lights/LightHelpers.slang):
  DistantLight  Li = intensity over a cone of half-angle `angle`   -> intensity = E / (2*pi*(1-cos a))
  Rect/Disc     Li = intensity (radiance)                           -> L = P / (pi * A)      (Cycles area)
  Sphere        Li = intensity (radiance)                           -> L = P / (4 * pi^2 * r^2) (Cycles point)

    blender --background --factory-startup --python headtohead/falcor_export.py -- --scenes scene1 --out C:/FastLightRef/h2h/falcor
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import blender_common as bc  # noqa: E402
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402

CP = bc.camera_path


def to_falcor(v) -> list[float]:
    return [float(v[0]), float(v[2]), float(-v[1])]


def export_lights(scene) -> list[dict]:
    out = []
    for ob in scene.objects:
        if ob.type != "LIGHT" or ob.hide_render:
            continue
        ld = ob.data
        col = [float(c) for c in ld.color]
        mw = ob.matrix_world
        rot = mw.to_3x3().normalized()
        pos = mw.translation
        if ld.type == "SUN":
            to_sun = (rot @ Vector((0.0, 0.0, 1.0))).normalized()
            half = max(float(ld.angle) * 0.5, 1e-4)
            omega = 2.0 * math.pi * (1.0 - math.cos(half))
            e = float(ld.energy)
            # Falcor's analytic light samples are already divided by the pdf: a DistantLight's
            # intensity is the irradiance it delivers (Blender's sun strength), not its radiance.
            out.append({"type": "distant", "name": ob.name, "dir": to_falcor(-to_sun), "half_angle": half,
                        "intensity": [c * e for c in col], "radiance": [c * e / omega for c in col]})
        elif ld.type == "POINT":
            # Falcor PointLight (delta, invisible to the camera like a Cycles lamp): radiant
            # intensity P / (4 pi) W/sr; the 3 cm Cycles radius only softens shadows.
            r = max(float(ld.shadow_soft_size), 1e-3)
            p = float(ld.energy)
            out.append({"type": "point", "name": ob.name, "pos": to_falcor(pos), "radius": r,
                        "intensity": [c * p / (4.0 * math.pi) for c in col]})
        elif ld.type == "AREA":
            s = mw.to_scale()
            sx = float(ld.size) * s.x
            sy = float(ld.size_y if ld.shape in ("RECTANGLE", "ELLIPSE") else ld.size) * s.y
            disc = ld.shape in ("DISK", "ELLIPSE")
            area = math.pi * sx * sy / 4.0 if disc else sx * sy
            p = float(ld.energy)
            n = (rot @ Vector((0.0, 0.0, -1.0))).normalized()
            u = (rot @ Vector((1.0, 0.0, 0.0))).normalized()
            out.append({"type": "disc" if disc else "rect", "name": ob.name, "pos": to_falcor(pos),
                        "normal": to_falcor(n), "u": to_falcor(u), "size": [sx, sy],
                        "radiance": [c * p / (math.pi * area) for c in col]})
        else:
            out.append({"type": "unsupported", "name": ob.name, "blender_type": ld.type})
    return out


def lights_to_emissive_meshes(scene) -> list[str]:
    """Falcor's Python API cannot place area lights, so local lights become emissive meshes
    with Cycles' radiance: area -> one-sided quad/disc facing local -Z (L = P / (pi A)),
    point -> sphere of the light's radius (L = P / (4 pi^2 r^2))."""
    import bmesh

    made = []
    for ob in list(scene.objects):
        if ob.type != "LIGHT" or ob.hide_render or ob.data.type != "AREA":
            continue
        ld = ob.data
        loc, rotq, scl = ob.matrix_world.decompose()
        bm = bmesh.new()
        if ld.type == "AREA":
            sx = float(ld.size) * scl.x
            sy = float(ld.size_y if ld.shape in ("RECTANGLE", "ELLIPSE") else ld.size) * scl.y
            if ld.shape in ("DISK", "ELLIPSE"):
                n = 32
                verts = [bm.verts.new((0.5 * sx * math.cos(-2 * math.pi * k / n), 0.5 * sy * math.sin(-2 * math.pi * k / n), 0.0)) for k in range(n)]
                area = math.pi * sx * sy / 4.0
            else:
                verts = [bm.verts.new(v) for v in ((-sx / 2, -sy / 2, 0), (-sx / 2, sy / 2, 0), (sx / 2, sy / 2, 0), (sx / 2, -sy / 2, 0))]
                area = sx * sy
            bm.faces.new(verts)  # clockwise seen from +Z -> normal along -Z, the emitting side
            radiance = float(ld.energy) / (math.pi * area)
        else:
            r = max(float(ld.shadow_soft_size), 1e-3)
            bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=r)
            radiance = float(ld.energy) / (4.0 * math.pi * math.pi * r * r)
        me = bpy.data.meshes.new(f"FLEmit_{ob.name}")
        bm.to_mesh(me)
        bm.free()
        mat = bpy.data.materials.new(f"FLEmit_{ob.name}")
        mat.use_nodes = True
        bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        bsdf.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        bsdf.inputs["Emission Color"].default_value = (*[float(c) for c in ld.color], 1.0)
        bsdf.inputs["Emission Strength"].default_value = radiance
        mat.use_backface_culling = True
        me.materials.append(mat)
        em = bpy.data.objects.new(f"FLEmit_{ob.name}", me)
        scene.collection.objects.link(em)
        from mathutils import Matrix

        em.matrix_world = Matrix.LocRotScale(loc, rotq, None)
        made.append(em.name)
    return made


def emissive_materials() -> dict:
    """Material name -> emitted radiance (Principled emission color * strength, or Emission node)."""
    out = {}
    for m in bpy.data.materials:
        if not m.use_nodes:
            continue
        for n in m.node_tree.nodes:
            if n.type == "BSDF_PRINCIPLED":
                s = float(n.inputs["Emission Strength"].default_value)
                c = n.inputs["Emission Color"].default_value
                if s > 0 and max(c[0], c[1], c[2]) > 0:
                    out[m.name] = [float(c[i]) * s for i in range(3)]
            elif n.type == "EMISSION":
                s = float(n.inputs["Strength"].default_value)
                c = n.inputs["Color"].default_value
                out[m.name] = [float(c[i]) * s for i in range(3)]
    return out


def render_world_panorama(scene, tmp: Path, w: int, h: int, direction_map: bool) -> np.ndarray:
    """Equirect render of the world only. With direction_map, the world emits its own view direction."""
    world = scene.world
    saved_links = None
    if direction_map:
        nt = world.node_tree
        out_node = next(n for n in nt.nodes if n.type == "OUTPUT_WORLD")
        saved_links = [(lk.from_socket, lk.to_socket) for lk in nt.links if lk.to_node == out_node]
        for lk in [lk for lk in nt.links if lk.to_node == out_node]:
            nt.links.remove(lk)
        tc = nt.nodes.new("ShaderNodeTexCoord")
        bg = nt.nodes.new("ShaderNodeBackground")
        mul = nt.nodes.new("ShaderNodeVectorMath")
        mul.operation = "MULTIPLY_ADD"
        mul.inputs[1].default_value = (0.5, 0.5, 0.5)
        mul.inputs[2].default_value = (0.5, 0.5, 0.5)
        norm = nt.nodes.new("ShaderNodeVectorMath")
        norm.operation = "NORMALIZE"
        nt.links.new(tc.outputs["Generated"], norm.inputs[0])
        nt.links.new(norm.outputs[0], mul.inputs[0])
        nt.links.new(mul.outputs[0], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 1.0
        nt.links.new(bg.outputs[0], out_node.inputs["Surface"])
    cam_data = bpy.data.cameras.new("PanoCam")
    cam_data.type = "PANO"
    try:
        cam_data.panorama_type = "EQUIRECTANGULAR"
    except AttributeError:
        cam_data.cycles.panorama_type = "EQUIRECTANGULAR"
    cam = bpy.data.objects.new("PanoCam", cam_data)
    scene.collection.objects.link(cam)
    cam.location = (0.0, 0.0, 0.0)
    cam.rotation_euler = (0.0, 0.0, 0.0)
    old_cam = scene.camera
    scene.camera = cam
    hidden = []
    for ob in scene.objects:
        if ob.type in ("MESH", "CURVE", "SURFACE", "FONT", "META") and not ob.hide_render:
            ob.hide_render = True
            hidden.append(ob)
    bc.configure_cycles(scene, 4 if direction_map else 64, None)
    scene.cycles.sample_clamp_indirect = 0.0
    scene.cycles.pixel_filter_type = "BOX"
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = w, h, 100
    px, _ = bc.render_linear(scene, tmp)
    for ob in hidden:
        ob.hide_render = False
    scene.camera = old_cam
    bpy.data.objects.remove(cam)
    if direction_map:
        nt = world.node_tree
        out_node = next(n for n in nt.nodes if n.type == "OUTPUT_WORLD")
        for lk in [lk for lk in nt.links if lk.to_node == out_node]:
            nt.links.remove(lk)
        for a, b in saved_links:
            nt.links.new(a, b)
    return px


def falcor_envmap(scene, tmp: Path, W: int = 2048, H: int = 1024) -> np.ndarray:
    """Resample the Blender world into Falcor's lat-long map (uv.x = atan2(x,-z)/2pi+0.5, uv.y = acos(y)/pi)."""
    pw, ph = 2 * W, 2 * H
    dirs = render_world_panorama(scene, tmp, pw, ph, True) * 2.0 - 1.0
    sky = render_world_panorama(scene, tmp, pw, ph, False)
    d = dirs / np.maximum(np.linalg.norm(dirs, axis=-1, keepdims=True), 1e-8)
    fx, fy, fz = d[..., 0], d[..., 2], -d[..., 1]  # Blender -> Falcor (Y-up)
    u = np.arctan2(fx, -fz) / (2 * np.pi) + 0.5
    v = np.arccos(np.clip(fy, -1, 1)) / np.pi
    iu = np.clip((u * W).astype(int), 0, W - 1)
    iv = np.clip((v * H).astype(int), 0, H - 1)
    acc = np.zeros((H, W, 3), np.float64)
    cnt = np.zeros((H, W), np.float64)
    np.add.at(acc, (iv, iu), sky.astype(np.float64))
    np.add.at(cnt, (iv, iu), 1.0)
    env = acc / np.maximum(cnt, 1)[..., None]
    holes = cnt == 0
    if holes.any():  # fill from the nearest filled texel along each row
        for r in np.where(holes.any(axis=1))[0]:
            filled = np.where(~holes[r])[0]
            if filled.size:
                idx = filled[np.abs(np.arange(W)[:, None] - filled[None, :]).argmin(axis=1)]
                env[r] = env[r, idx]
    return env.astype(np.float32), float(holes.mean())


def sky_sun_half_angle(scene) -> float | None:
    w = scene.world
    if w and w.use_nodes:
        for n in w.node_tree.nodes:
            if n.type == "TEX_SKY" and getattr(n, "sun_disc", False):
                return 0.5 * float(n.sun_size)
    return None


def extract_sun(env: np.ndarray, half_angle: float | None) -> tuple[np.ndarray, dict | None]:
    """Move the sky's sun disc out of the lat-long map into a Falcor DistantLight with the same
    irradiance (Falcor stores env maps in half float, which cannot hold the disc's radiance, and
    an analytic sun is how Falcor scenes are meant to carry one)."""
    H, W, _ = env.shape
    lum = env @ np.array([0.2126, 0.7152, 0.0722])
    thr = max(2000.0, 50.0 * float(np.percentile(lum, 99.5)))
    sun = lum > thr
    if not sun.any():
        return env, None
    rows = (np.arange(H) + 0.5) / H * np.pi
    cols = ((np.arange(W) + 0.5) / W - 0.5) * 2 * np.pi
    th, ph = np.meshgrid(rows, cols, indexing="ij")
    domega = (2 * np.pi / W) * (np.pi / H) * np.sin(th)
    # Falcor lat-long: uv.x = atan2(x,-z)/2pi+0.5, uv.y = acos(y)/pi
    dx, dy, dz = np.sin(th) * np.sin(ph), np.cos(th), -np.sin(th) * np.cos(ph)
    wgt = np.where(sun, lum * domega, 0.0)
    to_sun = np.array([(wgt * dx).sum(), (wgt * dy).sum(), (wgt * dz).sum()])
    to_sun /= np.linalg.norm(to_sun)
    e_rgb = (env * np.where(sun, domega, 0.0)[..., None]).reshape(-1, 3).sum(0)
    if half_angle is None:
        half_angle = math.acos(max(1.0 - float(domega[sun].sum()) / (2 * np.pi), -1.0))
    half_angle = max(half_angle, 1e-3)
    omega = 2 * np.pi * (1 - math.cos(half_angle))
    # Fill the disc with the surrounding sky (ring just outside it).
    ring = np.zeros_like(sun)
    ys, xs = np.where(sun)
    pad = 4
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, H)
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, W)
    ring[y0:y1, x0:x1] = True
    ring &= ~sun
    fill = np.median(env[ring], axis=0) if ring.any() else np.zeros(3)
    env = env.copy()
    # Keep the disc visible to camera rays (it saturates to white under AgX, as in Cycles) at a
    # radiance that adds well under 0.1% of the sun's irradiance.
    env[sun] = np.maximum(fill, 200.0)
    light = {"type": "distant", "name": "SkySun", "dir": [float(-c) for c in to_sun], "half_angle": float(half_angle),
             "intensity": [float(c) for c in e_rgb], "radiance": [float(c) / omega for c in e_rgb], "texels": int(sun.sum())}
    return env, light


def save_exr(path: Path, rgb: np.ndarray) -> None:
    h, w, _ = rgb.shape
    img = bpy.data.images.new("envout", width=w, height=h, alpha=True, float_buffer=True)
    img.colorspace_settings.name = "Linear Rec.709"
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = rgb
    img.pixels.foreach_set(rgba[::-1].reshape(-1))
    img.filepath_raw = str(path)
    img.file_format = "OPEN_EXR"
    img.save()
    bpy.data.images.remove(img)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(bc.script_args())
    for key in args.scenes:
        out = Path(args.out) / key
        out.mkdir(parents=True, exist_ok=True)
        scene = bc.open_scene(key)
        base = bc.base_camera(scene)
        cam = scene.camera
        cam_data = cam.data
        fov_y = 2.0 * math.atan(0.5 * cam_data.sensor_width / cam_data.lens * 9.0 / 16.0) if cam_data.sensor_fit != "VERTICAL" else 2.0 * math.atan(0.5 * cam_data.sensor_height / cam_data.lens)
        poses = {}
        for f in range(CP.NUM_FRAMES):
            p = CP.pose(base[0], base[1], f)
            if p is None:
                pos = base[0]
                tgt = [base[0][i] + base[1][i] for i in range(3)]
            else:
                pos, tgt = p
            poses[f] = {"pos": to_falcor(pos), "target": to_falcor(tgt)}
        up_b = (base[2].to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
        lights = [lt for lt in export_lights(scene) if lt["type"] in ("distant", "point", "unsupported")]
        light_meshes = lights_to_emissive_meshes(scene)
        info = {
            "scene": key,
            "lights": lights,
            "light_meshes": light_meshes,
            "emissive": emissive_materials(),
            "camera": {"fov_y_rad": fov_y, "up_static": to_falcor(up_b), "up_motion": [0.0, 1.0, 0.0],
                        "poses": poses, "focal_mm": cam_data.lens, "sensor_mm": cam_data.sensor_width},
            "view_exposure": float(scene.view_settings.exposure),
        }
        env, hole_frac = falcor_envmap(scene, out / "_pano.exr")
        env, sky_sun = extract_sun(env, sky_sun_half_angle(scene))
        if sky_sun is not None:
            info["lights"].append(sky_sun)
        save_exr(out / "envmap.exr", env)
        np.save(out / "envmap_falcor.npy", env.astype(np.float32))  # falcor_run.py writes the .hdr Falcor reads
        info["envmap"] = {"file": "envmap.exr", "hole_fraction": hole_frac, "max": float(env.max())}
        for ob in list(scene.objects):
            if ob.type in ("LIGHT", "CAMERA"):
                bpy.data.objects.remove(ob)
        bpy.ops.export_scene.gltf(
            filepath=str(out / "scene.gltf"),
            export_format="GLTF_SEPARATE",
            export_yup=True,
            export_apply=True,
            export_cameras=False,
            export_lights=False,
            export_tangents=True,
            export_materials="EXPORT",
        )
        (out / "scene.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        print(f"[falcor_export {key}] lights={len(info['lights'])} emissive={len(info['emissive'])} env holes={hole_frac:.4f}", flush=True)


if __name__ == "__main__":
    main()
