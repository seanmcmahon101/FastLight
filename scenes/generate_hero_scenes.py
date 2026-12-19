"""Generate the 3 reproducible Blender 5.3 hero scenes + export FastLightScene packages.

Usage:
    "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" --background --python scenes/generate_hero_scenes.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from blender_tools.export_scene import export_current_scene  # noqa: E402

SCENES_DIR = REPO_ROOT / "scenes"
EXPORTED_DIR = SCENES_DIR / "exported"


# ---------------------------------------------------------------------------
# Procedural PBR texture synthesis (NumPy -> packed Blender images)
# ---------------------------------------------------------------------------

def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-10), 1.0 / 2.4) - 0.055).astype(np.float32)


def _height_to_normal(height: np.ndarray, strength: float = 2.0) -> np.ndarray:
    dx = np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)
    dy = np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)
    nx = -dx * strength
    ny = -dy * strength
    nz = np.ones_like(height)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
    rgb = np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1)
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def _pack_image(name: str, rgb: np.ndarray, colorspace: str = "sRGB") -> bpy.types.Image:
    h, w, _ = rgb.shape
    img = bpy.data.images.new(name, width=w, height=h, alpha=False, float_buffer=False)
    img.colorspace_settings.name = colorspace
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[..., :3] = np.clip(rgb, 0.0, 1.0)
    img.pixels.foreach_set(rgba[::-1].ravel())
    img.pack()
    return img


def _smooth_noise(h: int, w: int, seed: int, octaves: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    tot = 0.0
    for k in range(octaves):
        grid = max(4, 8 * (2**k))
        coarse = rng.random((grid, grid)).astype(np.float32)
        # Bilinear tileable upsample
        yy = (np.arange(h) / h) * grid
        xx = (np.arange(w) / w) * grid
        y0 = np.floor(yy).astype(np.int32) % grid
        x0 = np.floor(xx).astype(np.int32) % grid
        y1 = (y0 + 1) % grid
        x1 = (x0 + 1) % grid
        fy = (yy - np.floor(yy))[:, None]
        fx = (xx - np.floor(xx))[None, :]
        up = (
            coarse[np.ix_(y0, x0)] * (1 - fy) * (1 - fx)
            + coarse[np.ix_(y0, x1)] * (1 - fy) * fx
            + coarse[np.ix_(y1, x0)] * fy * (1 - fx)
            + coarse[np.ix_(y1, x1)] * fy * fx
        )
        out += amp * up
        tot += amp
        amp *= 0.5
    return (out / tot).astype(np.float32)


def make_wood_textures(name: str, base_lin: tuple[float, float, float], rough_base: float, seed: int, planks: int = 8):
    N = 512
    n_low = _smooth_noise(N, N, seed, octaves=5)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32) / N

    plank_id = np.floor(yy * planks).astype(np.int32)
    plank_v = (yy * planks) - plank_id
    # Staggered vertical joints
    joint_x = (xx + (plank_id % 3) * 0.37) % 1.0
    seam_y = np.minimum(plank_v, 1.0 - plank_v)
    seam_x = np.minimum(joint_x, 1.0 - joint_x)
    seam = np.minimum(seam_y * planks, seam_x * 2.0)
    grout = np.clip(1.0 - seam / 0.025, 0.0, 1.0)

    # Fine straight wood grain along X
    grain_phase = yy * 165.0 + 0.65 * n_low + (plank_id * 1.73)
    grain_fine = 0.5 + 0.5 * np.sin(grain_phase * 2.0 * math.pi)
    grain_cathedral = 0.5 + 0.5 * np.sin((yy * 28.0 + 1.1 * n_low + plank_id * 2.1) * math.pi)
    grain = 0.65 * grain_fine + 0.35 * grain_cathedral
    plank_tint = 0.90 + 0.20 * ((plank_id * 37 % 11) / 10.0)

    col_lin = np.zeros((N, N, 3), dtype=np.float32)
    for c in range(3):
        col_lin[..., c] = base_lin[c] * plank_tint * (0.82 + 0.26 * grain + 0.10 * (n_low - 0.5))
    col_lin *= (1.0 - 0.68 * grout[..., None])

    rough = np.clip(rough_base + 0.06 * (1.0 - grain) + 0.05 * (n_low - 0.5) + 0.22 * grout, 0.04, 0.95)
    height = 0.28 * grain + 0.22 * n_low - 0.85 * grout
    norm = _height_to_normal(height, strength=0.55)

    img_col = _pack_image(f"{name}_col", _linear_to_srgb(col_lin), "sRGB")
    img_r = _pack_image(f"{name}_rough", np.repeat(rough[..., None], 3, axis=-1), "Non-Color")
    img_n = _pack_image(f"{name}_norm", norm, "Non-Color")
    return img_col, img_r, img_n


def make_stone_tile_textures(name: str, base_lin: tuple[float, float, float], rough_base: float, seed: int, tiles: int = 4):
    N = 512
    n1 = _smooth_noise(N, N, seed, octaves=5)
    n2 = _smooth_noise(N, N, seed + 17, octaves=4)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32) / N

    tx = (xx * tiles) % 1.0
    ty = (yy * tiles) % 1.0
    dist_edge = np.minimum(np.minimum(tx, 1.0 - tx), np.minimum(ty, 1.0 - ty))
    grout = np.clip(1.0 - dist_edge / 0.022, 0.0, 1.0)

    tid = (np.floor(xx * tiles).astype(np.int32) * 7 + np.floor(yy * tiles).astype(np.int32) * 13) % 9
    tile_var = 0.92 + 0.14 * (tid / 8.0)

    vein = np.sin((xx * 6.0 + yy * 2.0 + 2.2 * n1) * math.pi) * 0.5 + 0.5
    col_lin = np.zeros((N, N, 3), dtype=np.float32)
    for c in range(3):
        col_lin[..., c] = base_lin[c] * tile_var * (0.85 + 0.22 * n1 + 0.08 * vein)
    col_lin = col_lin * (1.0 - 0.55 * grout[..., None]) + np.array([0.12, 0.11, 0.10], dtype=np.float32) * (0.55 * grout[..., None])

    rough = np.clip(rough_base + 0.12 * (n2 - 0.5) + 0.30 * grout, 0.05, 0.95)
    height = 0.5 * n1 + 0.25 * n2 - 0.9 * grout
    norm = _height_to_normal(height, strength=1.8)

    return (
        _pack_image(f"{name}_col", _linear_to_srgb(col_lin), "sRGB"),
        _pack_image(f"{name}_rough", np.repeat(rough[..., None], 3, axis=-1), "Non-Color"),
        _pack_image(f"{name}_norm", norm, "Non-Color"),
    )


def make_plaster_textures(name: str, base_lin: tuple[float, float, float], rough_base: float, seed: int):
    N = 512
    n1 = _smooth_noise(N, N, seed, octaves=5)
    n2 = _smooth_noise(N, N, seed + 31, octaves=6)
    col_lin = np.zeros((N, N, 3), dtype=np.float32)
    for c in range(3):
        col_lin[..., c] = base_lin[c] * (0.93 + 0.14 * n1)
    rough = np.clip(rough_base + 0.08 * (n2 - 0.5), 0.1, 0.98)
    norm = _height_to_normal(0.6 * n1 + 0.4 * n2, strength=0.9)
    return (
        _pack_image(f"{name}_col", _linear_to_srgb(col_lin), "sRGB"),
        _pack_image(f"{name}_rough", np.repeat(rough[..., None], 3, axis=-1), "Non-Color"),
        _pack_image(f"{name}_norm", norm, "Non-Color"),
    )


def make_bauhaus_art_texture(name: str):
    N = 512
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32) / N
    canvas = np.ones((N, N, 3), dtype=np.float32) * np.array([0.82, 0.78, 0.70], dtype=np.float32)
    # Warm sun circle
    r2 = (xx - 0.58) ** 2 + (yy - 0.62) ** 2
    canvas[r2 < 0.045] = np.array([0.74, 0.18, 0.08], dtype=np.float32)
    # Deep indigo arch / block
    mask_blue = (xx > 0.15) & (xx < 0.46) & (yy > 0.16) & (yy < 0.78)
    canvas[mask_blue] = np.array([0.07, 0.16, 0.34], dtype=np.float32)
    # Ochre bar
    mask_ochre = (xx > 0.38) & (xx < 0.84) & (yy > 0.22) & (yy < 0.38)
    canvas[mask_ochre] = np.array([0.76, 0.48, 0.10], dtype=np.float32)
    # Dark charcoal line
    mask_line = (np.abs(xx - 0.46) < 0.012) & (yy > 0.12) & (yy < 0.88)
    canvas[mask_line] = np.array([0.04, 0.04, 0.04], dtype=np.float32)
    n_weave = _smooth_noise(N, N, 901, octaves=5)
    canvas *= (0.94 + 0.12 * n_weave[..., None])
    return _pack_image(name, _linear_to_srgb(canvas), "sRGB")


# ---------------------------------------------------------------------------
# Scene & Mesh Construction Helpers
# ---------------------------------------------------------------------------

def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == "OPTIX")
    scene.cycles.device = "GPU"
    scene.display_settings.display_device = "sRGB"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 0.0
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100


def apply_box_uv(mesh: bpy.types.Mesh, scale: float = 0.5) -> None:
    bm = bmesh.new()
    bm.from_mesh(mesh)
    uv_layer = bm.loops.layers.uv.verify()
    for face in bm.faces:
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in face.loops:
            co = loop.vert.co
            if az >= ax and az >= ay:
                u, v = co.x * scale, co.y * scale
            elif ax >= ay and ax >= az:
                u, v = co.y * scale, co.z * scale
            else:
                u, v = co.x * scale, co.z * scale
            loop[uv_layer].uv = (u, v)
    bm.to_mesh(mesh)
    bm.free()


def make_principled_mat(
    name: str,
    base_color=(0.8, 0.8, 0.8),
    metallic: float = 0.0,
    roughness: float = 0.5,
    ior: float = 1.45,
    emission=(0.0, 0.0, 0.0),
    emission_strength: float = 0.0,
    col_img=None,
    rough_img=None,
    norm_img=None,
    normal_strength: float = 1.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["IOR"].default_value = ior
    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength

    if col_img is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = col_img
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if rough_img is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = rough_img
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Roughness"])
    if norm_img is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = norm_img
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = normal_strength
        nt.links.new(tex.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def add_box(
    name: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    mat: bpy.types.Material,
    uv_scale: float = 0.5,
    bevel: float = 0.0,
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    if bevel > 0.0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=2, affect="EDGES")
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    apply_box_uv(mesh, scale=uv_scale)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = center
    obj.data.materials.append(mat)
    bpy.context.collection.objects.link(obj)
    return obj


def add_sphere(
    name: str,
    center: tuple[float, float, float],
    radius: float,
    mat: bpy.types.Material,
    segments: int = 48,
    rings: int = 24,
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=segments, v_segments=rings, radius=radius)
    for f in bm.faces:
        f.smooth = True
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    apply_box_uv(mesh, scale=1.0 / max(radius, 0.2))
    obj = bpy.data.objects.new(name, mesh)
    obj.location = center
    obj.data.materials.append(mat)
    bpy.context.collection.objects.link(obj)
    return obj


def add_cylinder(
    name: str,
    center: tuple[float, float, float],
    radius1: float,
    radius2: float,
    depth: float,
    mat: bpy.types.Material,
    segments: int = 36,
    smooth: bool = True,
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments, radius1=radius1, radius2=radius2, depth=depth)
    if smooth:
        for f in bm.faces:
            # Keep cap faces flat, side faces smooth
            if abs(f.normal.z) < 0.7:
                f.smooth = True
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    apply_box_uv(mesh, scale=0.5)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = center
    obj.data.materials.append(mat)
    bpy.context.collection.objects.link(obj)
    return obj


def add_camera(
    name: str,
    pos: tuple[float, float, float],
    target: tuple[float, float, float],
    lens_mm: float = 28.0,
) -> bpy.types.Object:
    cdata = bpy.data.cameras.new(name)
    cdata.lens = lens_mm
    cdata.sensor_width = 36.0
    cdata.clip_start = 0.05
    cdata.clip_end = 500.0
    cobj = bpy.data.objects.new(name, cdata)
    cobj.location = pos
    direction = Vector(target) - Vector(pos)
    cobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(cobj)
    bpy.context.scene.camera = cobj
    return cobj


def set_physical_sky(
    sun_elev_deg: float,
    sun_rot_deg: float,
    strength: float = 0.35,
    sun_disc: bool = True,
    sun_intensity: float = 1.0,
    turbidity: float = 2.4,
    ground_albedo: float = 0.3,
) -> None:
    w = bpy.data.worlds.new("PhysicalSky")
    w.use_nodes = True
    bpy.context.scene.world = w
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_disc = sun_disc
    sky.sun_elevation = math.radians(sun_elev_deg)
    sky.sun_rotation = math.radians(sun_rot_deg)
    sky.sun_intensity = sun_intensity
    sky.turbidity = turbidity
    sky.ground_albedo = ground_albedo
    bg.inputs["Strength"].default_value = strength
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


# ---------------------------------------------------------------------------
# Hero Scene 1: Sunlit Architectural Interior (Window Bounce & Color Bleed)
# ---------------------------------------------------------------------------

def build_scene1() -> None:
    clear_scene()
    scene = bpy.context.scene
    scene.view_settings.exposure = 0.15

    # Procedural textures
    oak_c, oak_r, oak_n = make_wood_textures("s1_oak", (0.42, 0.24, 0.11), 0.38, seed=101, planks=10)
    plaster_w_c, plaster_w_r, plaster_w_n = make_plaster_textures("s1_plaster_w", (0.78, 0.76, 0.72), 0.85, seed=102)
    plaster_red_c, plaster_red_r, plaster_red_n = make_plaster_textures("s1_vermilion", (0.68, 0.11, 0.055), 0.86, seed=103)
    trav_c, trav_r, trav_n = make_stone_tile_textures("s1_trav", (0.72, 0.67, 0.58), 0.42, seed=104, tiles=4)
    art_img = make_bauhaus_art_texture("s1_bauhaus")

    mat_oak = make_principled_mat("OakFloor", col_img=oak_c, rough_img=oak_r, norm_img=oak_n, normal_strength=0.9)
    mat_white = make_principled_mat("WhitePlaster", col_img=plaster_w_c, rough_img=plaster_w_r, norm_img=plaster_w_n, normal_strength=0.7)
    mat_vermilion = make_principled_mat("VermilionWall", col_img=plaster_red_c, rough_img=plaster_red_r, norm_img=plaster_red_n, normal_strength=0.8)
    mat_ochre = make_principled_mat("OchrePanel", base_color=(0.74, 0.44, 0.10), roughness=0.82)
    mat_trav = make_principled_mat("Travertine", col_img=trav_c, rough_img=trav_r, norm_img=trav_n, normal_strength=0.8)
    mat_bronze = make_principled_mat("DarkBronze", base_color=(0.14, 0.11, 0.09), metallic=0.92, roughness=0.32)
    mat_gold = make_principled_mat("BrushedGold", base_color=(0.88, 0.66, 0.28), metallic=1.0, roughness=0.20)
    mat_ceramic = make_principled_mat("TealCeramic", base_color=(0.06, 0.34, 0.32), roughness=0.14, ior=1.54)
    mat_art = make_principled_mat("GalleryArt", col_img=art_img, roughness=0.68)

    # Room shell: X in [-3.2, 3.2], Y in [-3.8, 4.2], Z in [0.0, 3.5]
    add_box("Floor", (0.0, 0.2, -0.1), (6.8, 8.4, 0.2), mat_oak, uv_scale=0.35)
    add_box("Ceiling", (0.0, 0.2, 3.6), (6.8, 8.4, 0.2), mat_white, uv_scale=0.4)
    add_box("BackWall", (0.0, 4.3, 1.75), (6.8, 0.2, 3.7), mat_white, uv_scale=0.4)
    add_box("FrontWall", (0.0, -3.9, 1.75), (6.8, 0.2, 3.7), mat_white, uv_scale=0.4)

    # Left (-X) saturated vermilion accent wall + ochre alcove niche
    add_box("LeftWallVermilion", (-3.3, 0.2, 1.75), (0.2, 8.4, 3.7), mat_vermilion, uv_scale=0.4)
    add_box("OchrePlinthWall", (-2.95, 1.6, 1.4), (0.5, 2.2, 2.8), mat_ochre, uv_scale=0.5, bevel=0.015)

    # Right (+X) wall with tall sunlit window opening (Y in [-0.2, 2.5], Z in [0.45, 3.05])
    add_box("RightWall_South", (3.3, -2.0, 1.75), (0.2, 3.6, 3.7), mat_white, uv_scale=0.4)
    add_box("RightWall_North", (3.3, 3.35, 1.75), (0.2, 1.7, 3.7), mat_white, uv_scale=0.4)
    add_box("RightWall_Sill", (3.3, 1.15, 0.225), (0.24, 2.7, 0.45), mat_white, uv_scale=0.4)
    add_box("RightWall_Header", (3.3, 1.15, 3.275), (0.24, 2.7, 0.45), mat_white, uv_scale=0.4)

    # Window mullions casting crisp shadow geometry
    add_box("Mullion_Top", (3.28, 1.15, 3.02), (0.12, 2.7, 0.06), mat_bronze)
    add_box("Mullion_Bot", (3.28, 1.15, 0.48), (0.12, 2.7, 0.06), mat_bronze)
    for my in (-0.16, 0.72, 1.60, 2.46):
        add_box(f"Mullion_V_{my:.2f}", (3.28, my, 1.75), (0.10, 0.06, 2.54), mat_bronze)

    # Exterior sunlit courtyard terrace + low garden wall outside window
    add_box("ExtTerrace", (5.5, 1.15, -0.15), (4.4, 8.0, 0.2), mat_trav, uv_scale=0.3)
    add_box("ExtGardenWall", (7.4, 1.15, 0.55), (0.3, 8.0, 1.3), mat_trav, uv_scale=0.35)

    # Interior architecture & sculptures (lit primarily by indirect window bounce & color bleed)
    add_cylinder("Column_BackLeft", (-1.85, 2.85, 1.75), 0.26, 0.24, 3.5, mat_white, segments=40)
    add_cylinder("Column_BackRight", (1.85, 3.15, 1.75), 0.26, 0.24, 3.5, mat_white, segments=40)

    # Central travertine architectural table/plinth + sculptures
    add_box("HeroPlinth", (-0.35, 1.25, 0.36), (1.35, 0.90, 0.72), mat_trav, uv_scale=0.6, bevel=0.015)
    add_sphere("GoldSphere", (-0.60, 1.20, 0.96), 0.24, mat_gold)
    add_sphere("WhitePlasterOrb", (0.05, 1.35, 0.90), 0.18, mat_white)
    add_cylinder("TealVase", (-0.25, 1.00, 0.91), 0.11, 0.07, 0.38, mat_ceramic, segments=36)

    # Framed Bauhaus artwork on back wall (in deep indirect GI!)
    add_box("ArtFrame", (0.0, 4.17, 1.90), (1.66, 0.06, 1.26), mat_bronze, bevel=0.008)
    add_box("ArtCanvas", (0.0, 4.14, 1.90), (1.54, 0.02, 1.14), mat_art, uv_scale=0.8)

    # Bench along right-front interior
    add_box("BenchTop", (1.25, 0.35, 0.42), (1.50, 0.55, 0.07), mat_oak, uv_scale=0.6, bevel=0.01)
    add_box("BenchLegL", (0.62, 0.35, 0.20), (0.08, 0.48, 0.40), mat_bronze)
    add_box("BenchLegR", (1.88, 0.35, 0.20), (0.08, 0.48, 0.40), mat_bronze)

    # Lighting: Physical sky dome (no sun_disc) + aligned SUN light angled into the window
    sun_elev = 26.0
    sun_rot = 72.0  # shines from +X, +Y through the +X window onto floor & vermilion wall
    set_physical_sky(sun_elev_deg=sun_elev, sun_rot_deg=sun_rot, strength=0.35, sun_disc=False, turbidity=2.2)

    sun_data = bpy.data.lights.new("SunBeam", type="SUN")
    sun_data.energy = 16.0
    sun_data.angle = math.radians(0.6)
    sun_data.color = (1.0, 0.92, 0.80)
    sun_obj = bpy.data.objects.new("SunBeam", sun_data)
    # Direction TO sun = (sin(rot)*cos(elev), cos(rot)*cos(elev), sin(elev)) -> align +Z to_sun
    ce, se = math.cos(math.radians(sun_elev)), math.sin(math.radians(sun_elev))
    to_sun = Vector((math.sin(math.radians(sun_rot)) * ce, math.cos(math.radians(sun_rot)) * ce, se)).normalized()
    sun_obj.rotation_euler = to_sun.to_track_quat("Z", "Y").to_euler()
    sun_obj.location = (6.0, 2.0, 6.0)
    bpy.context.collection.objects.link(sun_obj)

    add_camera("HeroCam1", pos=(-1.65, -3.15, 1.48), target=(0.15, 1.40, 1.15), lens_mm=26.0)

    blend_path = SCENES_DIR / "scene1_sunlit_interior.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    export_current_scene(EXPORTED_DIR / "scene1")
    print("Built and exported Scene 1:", blend_path)


# ---------------------------------------------------------------------------
# Hero Scene 2: Moody Dusk/Night Room with Practical Warm Lamps
# ---------------------------------------------------------------------------

def build_scene2() -> None:
    clear_scene()
    scene = bpy.context.scene
    scene.view_settings.exposure = 0.25

    walnut_c, walnut_r, walnut_n = make_wood_textures("s2_walnut", (0.14, 0.065, 0.032), 0.18, seed=201, planks=6)
    floor_c, floor_r, floor_n = make_wood_textures("s2_floor", (0.20, 0.11, 0.055), 0.28, seed=202, planks=12)
    plaster_c, plaster_r, plaster_n = make_plaster_textures("s2_plaster", (0.48, 0.46, 0.44), 0.88, seed=203)

    mat_floor = make_principled_mat("DarkWoodFloor", col_img=floor_c, rough_img=floor_r, norm_img=floor_n, normal_strength=0.9)
    mat_walnut = make_principled_mat("VarnishedWalnut", col_img=walnut_c, rough_img=walnut_r, norm_img=walnut_n, normal_strength=0.7)
    mat_plaster = make_principled_mat("DuskPlaster", col_img=plaster_c, rough_img=plaster_r, norm_img=plaster_n, normal_strength=0.8)
    mat_brass = make_principled_mat("BrushedBrass", base_color=(0.86, 0.62, 0.26), metallic=1.0, roughness=0.22)
    mat_chrome = make_principled_mat("Chrome", base_color=(0.90, 0.91, 0.93), metallic=1.0, roughness=0.05)
    mat_emerald = make_principled_mat("GlazedEmerald", base_color=(0.03, 0.26, 0.16), roughness=0.08, ior=1.55)
    mat_terracotta = make_principled_mat("MatteTerracotta", base_color=(0.56, 0.20, 0.11), roughness=0.78)
    mat_black = make_principled_mat("MatteBlackMetal", base_color=(0.04, 0.04, 0.045), metallic=0.85, roughness=0.40)
    mat_linen = make_principled_mat("LinenShade", base_color=(0.82, 0.74, 0.60), roughness=0.86)
    mat_bulb_warm = make_principled_mat("WarmBulb", base_color=(1.0, 0.72, 0.38), roughness=0.2, emission=(1.0, 0.65, 0.28), emission_strength=32.0)
    mat_bulb_amber = make_principled_mat("AmberBulb", base_color=(1.0, 0.60, 0.24), roughness=0.2, emission=(1.0, 0.52, 0.18), emission_strength=28.0)

    # Room shell: X in [-3.0, 3.0], Y in [-3.3, 3.6], Z in [0.0, 3.1]
    add_box("Floor", (0.0, 0.15, -0.1), (6.4, 7.2, 0.2), mat_floor, uv_scale=0.35)
    add_box("Ceiling", (0.0, 0.15, 3.2), (6.4, 7.2, 0.2), mat_plaster, uv_scale=0.4)
    add_box("LeftWall", (-3.1, 0.15, 1.55), (0.2, 7.2, 3.3), mat_plaster, uv_scale=0.4)
    add_box("RightWall", (3.1, 0.15, 1.55), (0.2, 7.2, 3.3), mat_plaster, uv_scale=0.4)
    add_box("FrontWall", (0.0, -3.4, 1.55), (6.4, 0.2, 3.3), mat_plaster, uv_scale=0.4)

    # Back wall (Y=3.6) with twilight window on left (X in [-2.3, -0.3], Z in [0.45, 2.75])
    add_box("BackWall_Right", (1.45, 3.7, 1.55), (3.5, 0.2, 3.3), mat_plaster, uv_scale=0.4)
    add_box("BackWall_Left", (-2.75, 3.7, 1.55), (0.9, 0.2, 3.3), mat_plaster, uv_scale=0.4)
    add_box("BackWall_Sill", (-1.3, 3.7, 0.225), (2.0, 0.24, 0.45), mat_plaster, uv_scale=0.4)
    add_box("BackWall_Header", (-1.3, 3.7, 2.925), (2.0, 0.24, 0.35), mat_plaster, uv_scale=0.4)
    add_box("WinFrame_C", (-1.3, 3.68, 1.60), (0.06, 0.10, 2.30), mat_black)

    # Varnished dark walnut coffee table (glossy surface catching lamps & twilight)
    add_box("WalnutTableTop", (0.20, 0.90, 0.72), (2.10, 1.15, 0.07), mat_walnut, uv_scale=0.5, bevel=0.012)
    for lx in (-0.70, 1.10):
        for ly in (0.42, 1.38):
            add_cylinder(f"TableLeg_{lx}_{ly}", (lx, ly, 0.345), 0.032, 0.024, 0.69, mat_black, segments=20)

    # Hero glossy & matte props on table
    add_sphere("BrassSphere", (0.25, 0.85, 0.945), 0.19, mat_brass)
    add_sphere("ChromeSphere", (0.68, 1.10, 0.895), 0.14, mat_chrome)
    add_cylinder("EmeraldVase", (-0.08, 1.18, 0.945), 0.11, 0.065, 0.38, mat_emerald, segments=36)
    add_cylinder("TerracottaBowl", (0.55, 0.62, 0.815), 0.13, 0.17, 0.12, mat_terracotta, segments=36)

    # Practical Lamp 1: Table Lamp (left side of table, open top/bottom shade + emissive bulb + POINT light)
    add_cylinder("TLamp_Base", (-0.58, 0.85, 0.785), 0.11, 0.09, 0.06, mat_brass)
    add_cylinder("TLamp_Stem", (-0.58, 0.85, 0.96), 0.016, 0.016, 0.30, mat_brass)
    add_sphere("TLamp_Bulb", (-0.58, 0.85, 1.13), 0.040, mat_bulb_warm, segments=24, rings=16)
    # Open hollow conical shade built from cylinder ring
    bm = bmesh.new()
    segs = 36
    r_bot, r_top, z_bot, z_top = 0.22, 0.14, 1.07, 1.34
    v_bot = [bm.verts.new((r_bot * math.cos(2 * math.pi * i / segs), r_bot * math.sin(2 * math.pi * i / segs), z_bot)) for i in range(segs)]
    v_top = [bm.verts.new((r_top * math.cos(2 * math.pi * i / segs), r_top * math.sin(2 * math.pi * i / segs), z_top)) for i in range(segs)]
    for i in range(segs):
        j = (i + 1) % segs
        f = bm.faces.new((v_bot[i], v_bot[j], v_top[j], v_top[i]))
        f.smooth = True
    sh_mesh = bpy.data.meshes.new("TLamp_Shade")
    bm.to_mesh(sh_mesh)
    bm.free()
    apply_box_uv(sh_mesh, scale=1.0)
    sh_obj = bpy.data.objects.new("TLamp_Shade", sh_mesh)
    sh_obj.location = (-0.58, 0.85, 0.0)
    sh_obj.data.materials.append(mat_linen)
    bpy.context.collection.objects.link(sh_obj)

    pt1 = bpy.data.lights.new("TableLamp_Point", type="POINT")
    pt1.energy = 95.0
    pt1.shadow_soft_size = 0.03
    pt1.color = (1.0, 0.68, 0.34)
    pt1_obj = bpy.data.objects.new("TableLamp_Point", pt1)
    pt1_obj.location = (-0.58, 0.85, 1.22)
    bpy.context.collection.objects.link(pt1_obj)

    # Practical Lamp 2: Floor Sconce / Uplight in back-right corner (emissive bulb + AREA uplight)
    add_cylinder("FloorLamp_Base", (2.15, 2.35, 0.03), 0.18, 0.18, 0.06, mat_black)
    add_cylinder("FloorLamp_Pole", (2.15, 2.35, 0.90), 0.020, 0.020, 1.72, mat_black)
    add_cylinder("FloorLamp_Cup", (2.15, 2.35, 1.80), 0.06, 0.15, 0.16, mat_brass)
    add_sphere("FloorLamp_Bulb", (2.15, 2.35, 1.84), 0.055, mat_bulb_amber, segments=24, rings=16)

    ar_up = bpy.data.lights.new("FloorSconce_Area", type="AREA")
    ar_up.shape = "DISK"
    ar_up.size = 0.24
    ar_up.energy = 120.0
    ar_up.color = (1.0, 0.62, 0.28)
    ar_up_obj = bpy.data.objects.new("FloorSconce_Area", ar_up)
    ar_up_obj.location = (2.15, 2.35, 1.92)
    ar_up_obj.rotation_euler = (math.pi, 0.0, 0.0)  # points upward (+Z)
    bpy.context.collection.objects.link(ar_up_obj)

    # Practical Lamp 3: Pendant Dome over right side of table (emissive bulb + downward AREA)
    add_cylinder("Pendant_Cord", (0.85, 0.72, 2.55), 0.008, 0.008, 1.10, mat_black)
    add_cylinder("Pendant_Dome", (0.85, 0.72, 2.02), 0.21, 0.05, 0.16, mat_black)
    add_sphere("Pendant_Bulb", (0.85, 0.72, 1.93), 0.055, mat_bulb_warm, segments=24, rings=16)

    ar_pend = bpy.data.lights.new("Pendant_Area", type="AREA")
    ar_pend.shape = "DISK"
    ar_pend.size = 0.20
    ar_pend.energy = 125.0
    ar_pend.color = (1.0, 0.74, 0.42)
    ar_pend_obj = bpy.data.objects.new("Pendant_Area", ar_pend)
    ar_pend_obj.location = (0.85, 0.72, 1.86)
    ar_pend_obj.rotation_euler = (0.0, 0.0, 0.0)  # points downward (-Z)
    bpy.context.collection.objects.link(ar_pend_obj)

    # Cool deep-twilight exterior sky + balcony parapet silhouette outside window
    add_box("ExtBalcony", (-1.3, 4.9, 0.35), (3.4, 1.8, 0.9), mat_black)
    set_physical_sky(sun_elev_deg=0.5, sun_rot_deg=145.0, strength=0.05, sun_disc=False, turbidity=2.4)

    add_camera("HeroCam2", pos=(-0.95, -2.45, 1.40), target=(0.35, 1.00, 1.02), lens_mm=30.0)

    blend_path = SCENES_DIR / "scene2_dusk_lamps.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    export_current_scene(EXPORTED_DIR / "scene2")
    print("Built and exported Scene 2:", blend_path)


# ---------------------------------------------------------------------------
# Hero Scene 3: Outdoor / Semi-Open Golden-Hour Pavilion (HDR Sky + Reflections)
# ---------------------------------------------------------------------------

def build_scene3() -> None:
    clear_scene()
    scene = bpy.context.scene
    scene.view_settings.exposure = -1.35

    trav_c, trav_r, trav_n = make_stone_tile_textures("s3_trav", (0.76, 0.68, 0.56), 0.44, seed=301, tiles=6)
    slate_c, slate_r, slate_n = make_stone_tile_textures("s3_slate", (0.09, 0.10, 0.11), 0.25, seed=302, tiles=4)
    timber_c, timber_r, timber_n = make_wood_textures("s3_cedar", (0.26, 0.13, 0.06), 0.52, seed=303, planks=4)

    mat_trav = make_principled_mat("TravertineDeck", col_img=trav_c, rough_img=trav_r, norm_img=trav_n, normal_strength=0.9)
    mat_slate = make_principled_mat("DarkSlate", col_img=slate_c, rough_img=slate_r, norm_img=slate_n, normal_strength=0.7)
    mat_cedar = make_principled_mat("PergolaCedar", col_img=timber_c, rough_img=timber_r, norm_img=timber_n, normal_strength=0.8)
    mat_water = make_principled_mat("ReflectingPool", base_color=(0.015, 0.042, 0.055), roughness=0.025, ior=1.45)
    mat_gold = make_principled_mat("BrushedGold", base_color=(0.90, 0.68, 0.28), metallic=1.0, roughness=0.18)
    mat_alabaster = make_principled_mat("Alabaster", base_color=(0.86, 0.83, 0.78), roughness=0.68)
    mat_basalt = make_principled_mat("PolishedBasalt", base_color=(0.07, 0.07, 0.08), roughness=0.14, ior=1.55)

    # Terrace stone perimeter + infinity-edge parapet wall overlooking golden-hour horizon
    add_box("Terrace_South", (0.3, -1.8, -0.1), (11.0, 4.4, 0.2), mat_trav, uv_scale=0.35)
    add_box("Terrace_Left", (-3.65, 2.8, -0.1), (3.7, 5.2, 0.2), mat_trav, uv_scale=0.35)
    add_box("Terrace_Right", (4.1, 2.8, -0.1), (3.4, 5.2, 0.2), mat_trav, uv_scale=0.35)
    add_box("Terrace_Far", (0.3, 6.2, -0.1), (11.0, 2.0, 0.2), mat_trav, uv_scale=0.35)
    add_box("Terrace_Parapet", (0.3, 6.8, 0.22), (11.0, 0.35, 0.44), mat_trav, uv_scale=0.35, bevel=0.01)

    # Reflecting pool basin & smooth mirror water plane
    add_box("PoolBasin", (0.3, 2.8, -0.22), (4.4, 5.0, 0.16), mat_slate, uv_scale=0.5)
    add_box("PoolWater", (0.3, 2.8, -0.02), (4.2, 4.8, 0.02), mat_water, uv_scale=0.5)

    # Stone coping edge around pool
    add_box("PoolEdge_S", (0.3, 0.35, 0.02), (4.5, 0.18, 0.06), mat_trav, uv_scale=0.6, bevel=0.008)
    add_box("PoolEdge_N", (0.3, 5.25, 0.02), (4.5, 0.18, 0.06), mat_trav, uv_scale=0.6, bevel=0.008)

    # Travertine colonnade & pergola beam structure
    col_xs = (-2.6, 3.1)
    col_ys = (-0.4, 2.2, 4.8)
    for cx in col_xs:
        for cy in col_ys:
            add_box(f"ColBase_{cx}_{cy}", (cx, cy, 0.08), (0.56, 0.56, 0.16), mat_trav, bevel=0.01)
            add_box(f"Col_{cx}_{cy}", (cx, cy, 1.72), (0.40, 0.40, 3.12), mat_trav, uv_scale=0.45, bevel=0.01)
    # Main side header beams
    add_box("HeaderBeam_L", (-2.6, 2.2, 3.42), (0.44, 6.2, 0.28), mat_trav, bevel=0.01)
    add_box("HeaderBeam_R", (3.1, 2.2, 3.42), (0.44, 6.2, 0.28), mat_trav, bevel=0.01)

    # Pergola shadow slats overhead (casting crisp golden-hour stripes across columns & water)
    for i in range(13):
        sy = -0.6 + i * 0.48
        add_box(f"PergolaSlat_{i}", (0.25, sy, 3.64), (6.3, 0.12, 0.20), mat_cedar, uv_scale=0.6)

    # Hero sculptures on stepped basalt & travertine plinths beside the reflecting pool
    add_box("SculptPlinth_L", (-1.15, 2.15, 0.26), (0.72, 0.72, 0.52), mat_basalt, bevel=0.012)
    add_sphere("GoldSculpture", (-1.15, 2.15, 0.77), 0.25, mat_gold)

    add_box("SculptPlinth_R", (1.65, 3.35, 0.34), (0.80, 0.80, 0.68), mat_trav, bevel=0.012)
    add_sphere("AlabasterSphere", (1.65, 3.35, 0.94), 0.26, mat_alabaster)
    add_cylinder("AlabasterObelisk", (1.65, 4.15, 0.75), 0.22, 0.06, 1.50, mat_alabaster, segments=4, smooth=False)

    # Low-elevation golden-hour physical sky + sun disc (golden warmth + HDR stability)
    set_physical_sky(
        sun_elev_deg=11.0,
        sun_rot_deg=24.0,
        strength=0.45,
        sun_disc=True,
        sun_intensity=1.0,
        turbidity=3.0,
        ground_albedo=0.25,
    )

    add_camera("HeroCam3", pos=(-1.65, -3.10, 1.38), target=(0.45, 2.80, 1.15), lens_mm=28.0)

    blend_path = SCENES_DIR / "scene3_golden_hour.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    export_current_scene(EXPORTED_DIR / "scene3")
    print("Built and exported Scene 3:", blend_path)


def main() -> None:
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    EXPORTED_DIR.mkdir(parents=True, exist_ok=True)
    build_scene1()
    build_scene2()
    build_scene3()


if __name__ == "__main__":
    main()
