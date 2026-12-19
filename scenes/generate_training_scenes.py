"""Generate the NIRC pretraining scenes (Blender 5.3) and export them as FastLightScene packages.

These scenes exist so the pretrained NIRC network never sees the three evaluation
(hero) scenes built by generate_hero_scenes.py. They differ from the hero scenes in
layout, interior vs exterior, sun elevation, lamp setup and materials:

    t01_noon_courtyard      exterior  high sun (68 deg) with sky sun disc, terracotta and stucco
    t02_overcast_alley      exterior  sky light only (no sun disc, no sun lamp), brick canyon
    t03_office_night        interior  emissive ceiling panels and desk lamps, night sky
    t04_gallery_skylight    interior  high sun lamp (55 deg) through roof skylights
    t05_galley_kitchen      interior  low sun lamp (13 deg) straight down a galley, checker floor
    t06_warehouse_night     interior  high-bay point lights, sodium lamp, corrugated metal
    t07_bathroom            interior  glossy tiles, mirror, disk area light, small sky window
    t08_desert_ruins        exterior  mid sun (34 deg) with sky sun disc, sandstone ruins
    t09_rooftop_twilight    exterior  string lights and lit windows at twilight
    t10_library_evening     interior  bookshelves, banker lamps, chandelier, low sunset beam

Each scene is saved to scenes/training/<name>.blend and exported (with Blender's sky
baked by Cycles) to scenes/training/<name>/. colab_pretrain.py --scenes-dir
scenes/training trains on every exported directory found there.

Usage:
    "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" --background --python scenes/generate_training_scenes.py
    ... --python scenes/generate_training_scenes.py -- --only t01_noon_courtyard t04_gallery_skylight --preview

--preview also writes a quick 640x360 Cycles render of each scene to scenes/training/previews/.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector

SCENES_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCENES_DIR.parent
for _p in (str(REPO_ROOT), str(SCENES_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# The hero generator's material, texture, mesh, camera and sky helpers, reused as-is.
import generate_hero_scenes as hero

from blender_tools.export_scene import export_current_scene

TRAINING_DIR = SCENES_DIR / "training"
PREVIEW_DIR = TRAINING_DIR / "previews"

add_box = hero.add_box
add_sphere = hero.add_sphere
add_cylinder = hero.add_cylinder
add_camera = hero.add_camera
set_physical_sky = hero.set_physical_sky


# ---------------------------------------------------------------------------
# Extra procedural textures, built the same way as the hero helpers
# ---------------------------------------------------------------------------

def make_brick_textures(
    name: str,
    base_lin: tuple[float, float, float],
    mortar_lin: tuple[float, float, float],
    rough_base: float,
    seed: int,
    rows: int = 16,
    cols: int = 6,
):
    N = 512
    n1 = hero._smooth_noise(N, N, seed, octaves=5)
    n2 = hero._smooth_noise(N, N, seed + 7, octaves=6)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32) / N

    row = np.floor(yy * rows).astype(np.int32)
    v = yy * rows - row
    u = xx * cols + 0.5 * (row % 2)
    col = np.floor(u).astype(np.int32)
    fu = u - col
    dv = np.minimum(v, 1.0 - v)
    du = np.minimum(fu, 1.0 - fu)
    mortar = np.clip(1.0 - np.minimum(dv / 0.09, du / 0.04), 0.0, 1.0)

    bid = (row * 31 + (col % cols) * 17) % 13
    tint = 0.78 + 0.40 * (bid / 12.0)
    hue = 0.94 + 0.12 * ((bid * 7 % 5) / 4.0)
    col_lin = np.zeros((N, N, 3), dtype=np.float32)
    for c in range(3):
        t = tint * (hue if c == 0 else 1.0)
        col_lin[..., c] = base_lin[c] * t * (0.84 + 0.30 * n1)
    mortar_rgb = np.array(mortar_lin, dtype=np.float32) * (0.9 + 0.2 * n2[..., None])
    col_lin = col_lin * (1.0 - mortar[..., None]) + mortar_rgb * mortar[..., None]

    rough = np.clip(rough_base + 0.10 * (n2 - 0.5) + 0.12 * mortar, 0.05, 0.98)
    height = 0.45 * n1 + 0.20 * n2 - 1.0 * mortar
    norm = hero._height_to_normal(height, strength=1.6)
    return (
        hero._pack_image(f"{name}_col", hero._linear_to_srgb(col_lin), "sRGB"),
        hero._pack_image(f"{name}_rough", np.repeat(rough[..., None], 3, axis=-1), "Non-Color"),
        hero._pack_image(f"{name}_norm", norm, "Non-Color"),
    )


def make_checker_textures(
    name: str,
    c1_lin: tuple[float, float, float],
    c2_lin: tuple[float, float, float],
    rough_base: float,
    seed: int,
    tiles: int = 8,
):
    N = 512
    n1 = hero._smooth_noise(N, N, seed, octaves=5)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32) / N
    tx = np.floor(xx * tiles).astype(np.int32)
    ty = np.floor(yy * tiles).astype(np.int32)
    chk = ((tx + ty) % 2).astype(np.float32)[..., None]
    fx = (xx * tiles) % 1.0
    fy = (yy * tiles) % 1.0
    dist_edge = np.minimum(np.minimum(fx, 1.0 - fx), np.minimum(fy, 1.0 - fy))
    grout = np.clip(1.0 - dist_edge / 0.02, 0.0, 1.0)

    col_lin = chk * np.array(c1_lin, dtype=np.float32) + (1.0 - chk) * np.array(c2_lin, dtype=np.float32)
    col_lin = col_lin * (0.95 + 0.08 * n1[..., None])
    col_lin = col_lin * (1.0 - 0.5 * grout[..., None]) + 0.2 * 0.5 * grout[..., None]
    rough = np.clip(rough_base + 0.06 * (n1 - 0.5) + 0.35 * grout, 0.04, 0.95)
    norm = hero._height_to_normal(0.2 * n1 - 0.8 * grout, strength=1.2)
    return (
        hero._pack_image(f"{name}_col", hero._linear_to_srgb(col_lin.astype(np.float32)), "sRGB"),
        hero._pack_image(f"{name}_rough", np.repeat(rough[..., None], 3, axis=-1), "Non-Color"),
        hero._pack_image(f"{name}_norm", norm, "Non-Color"),
    )


def make_corrugated_textures(
    name: str,
    base_lin: tuple[float, float, float],
    rough_base: float,
    seed: int,
    ribs: int = 20,
):
    N = 512
    n1 = hero._smooth_noise(N, N, seed, octaves=5)
    n2 = hero._smooth_noise(N, N, seed + 11, octaves=3)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32) / N
    rib = 0.5 + 0.5 * np.sin(xx * ribs * 2.0 * math.pi)
    # Grime streaks running down from the top
    streak = np.clip(1.6 * n2 - 0.6, 0.0, 1.0) * (0.3 + 0.7 * yy)
    col_lin = np.zeros((N, N, 3), dtype=np.float32)
    for c in range(3):
        col_lin[..., c] = base_lin[c] * (0.86 + 0.18 * n1 + 0.06 * rib)
    col_lin *= (1.0 - 0.45 * streak[..., None])
    rough = np.clip(rough_base + 0.25 * streak + 0.06 * (n1 - 0.5), 0.05, 0.95)
    norm = hero._height_to_normal(1.4 * rib + 0.1 * n1, strength=2.5)
    return (
        hero._pack_image(f"{name}_col", hero._linear_to_srgb(col_lin), "sRGB"),
        hero._pack_image(f"{name}_rough", np.repeat(rough[..., None], 3, axis=-1), "Non-Color"),
        hero._pack_image(f"{name}_norm", norm, "Non-Color"),
    )


def textured_mat(name: str, tex: tuple, normal_strength: float = 0.8, metallic: float = 0.0) -> bpy.types.Material:
    c, r, n = tex
    return hero.make_principled_mat(
        name, metallic=metallic, col_img=c, rough_img=r, norm_img=n, normal_strength=normal_strength
    )


def mat(name: str, color, rough: float = 0.5, metallic: float = 0.0, ior: float = 1.45) -> bpy.types.Material:
    return hero.make_principled_mat(name, base_color=color, metallic=metallic, roughness=rough, ior=ior)


def emissive_mat(name: str, color, strength: float) -> bpy.types.Material:
    return hero.make_principled_mat(
        name, base_color=color, roughness=0.3, emission=color, emission_strength=strength
    )


# ---------------------------------------------------------------------------
# Mesh and light helpers
# ---------------------------------------------------------------------------

class BoxBatch:
    """Many boxes in one mesh object, each with its own material slot (books, rocks, crates)."""

    def __init__(self, name: str, mats: list[bpy.types.Material]) -> None:
        self.name = name
        self.mats = mats
        self.bm = bmesh.new()

    def add(self, center, size, mat_idx: int = 0, rot_z: float = 0.0) -> None:
        ret = bmesh.ops.create_cube(self.bm, size=1.0)
        verts = ret["verts"]
        bmesh.ops.scale(self.bm, vec=size, verts=verts)
        if rot_z != 0.0:
            bmesh.ops.rotate(
                self.bm, cent=(0.0, 0.0, 0.0), matrix=_rot_z_matrix(rot_z), verts=verts
            )
        bmesh.ops.translate(self.bm, vec=center, verts=verts)
        for f in {f for v in verts for f in v.link_faces}:
            f.material_index = mat_idx

    def add_rock(self, center, radius: float, squash: float, mat_idx: int, seed: int) -> None:
        ret = bmesh.ops.create_icosphere(self.bm, subdivisions=1, radius=radius)
        verts = ret["verts"]
        rng = np.random.default_rng(seed)
        for v in verts:
            v.co *= float(rng.uniform(0.75, 1.15))
            v.co.z *= squash
        bmesh.ops.translate(self.bm, vec=center, verts=verts)
        for f in {f for v in verts for f in v.link_faces}:
            f.material_index = mat_idx

    def finish(self, uv_scale: float = 0.5) -> bpy.types.Object:
        mesh = bpy.data.meshes.new(self.name)
        self.bm.normal_update()
        self.bm.to_mesh(mesh)
        self.bm.free()
        hero.apply_box_uv(mesh, scale=uv_scale)
        obj = bpy.data.objects.new(self.name, mesh)
        for m in self.mats:
            obj.data.materials.append(m)
        bpy.context.collection.objects.link(obj)
        return obj


def _rot_z_matrix(angle: float):
    from mathutils import Matrix

    return Matrix.Rotation(angle, 3, "Z")


def add_sun_lamp(name: str, elev_deg: float, rot_deg: float, energy: float, color, angle_deg: float = 0.55) -> None:
    """SUN light aligned with the physical sky's sun (same convention as hero scene1)."""
    data = bpy.data.lights.new(name, type="SUN")
    data.energy = energy
    data.angle = math.radians(angle_deg)
    data.color = color
    obj = bpy.data.objects.new(name, data)
    ce, se = math.cos(math.radians(elev_deg)), math.sin(math.radians(elev_deg))
    to_sun = Vector((math.sin(math.radians(rot_deg)) * ce, math.cos(math.radians(rot_deg)) * ce, se)).normalized()
    obj.rotation_euler = to_sun.to_track_quat("Z", "Y").to_euler()
    obj.location = tuple(8.0 * to_sun)
    bpy.context.collection.objects.link(obj)


def add_point_lamp(name: str, loc, energy: float, color, radius: float = 0.05) -> None:
    data = bpy.data.lights.new(name, type="POINT")
    data.energy = energy
    data.shadow_soft_size = radius
    data.color = color
    obj = bpy.data.objects.new(name, data)
    obj.location = loc
    bpy.context.collection.objects.link(obj)


def add_area_lamp(
    name: str,
    loc,
    energy: float,
    color,
    size: float,
    size_y: float | None = None,
    shape: str = "RECTANGLE",
    rotation=(0.0, 0.0, 0.0),
) -> None:
    """AREA light; with no rotation it shines straight down (-Z)."""
    data = bpy.data.lights.new(name, type="AREA")
    data.shape = shape
    data.size = size
    if size_y is not None:
        data.size_y = size_y
    data.energy = energy
    data.color = color
    obj = bpy.data.objects.new(name, data)
    obj.location = loc
    obj.rotation_euler = rotation
    bpy.context.collection.objects.link(obj)


def add_rot_cylinder(name, center, r1, r2, depth, material, rotation, segments: int = 24) -> bpy.types.Object:
    obj = add_cylinder(name, center, r1, r2, depth, material, segments=segments)
    obj.rotation_euler = rotation
    return obj


def finish_scene(name: str, exposure: float) -> None:
    scene = bpy.context.scene
    scene.view_settings.exposure = exposure
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    blend_path = TRAINING_DIR / f"{name}.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    fl = export_current_scene(TRAINING_DIR / name)
    print(
        f"[training scene] {name}: {fl.num_triangles} tris, {len(fl.materials)} mats, "
        f"{len(fl.textures)} tex, {len(fl.lights)} lights, env={fl.env.mode} -> {blend_path}",
        flush=True,
    )


def render_preview(name: str, samples: int = 64) -> None:
    scene = bpy.context.scene
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.resolution_percentage = 50
    scene.render.image_settings.file_format = "PNG"
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(PREVIEW_DIR / f"{name}.png")
    bpy.ops.render.render(write_still=True)
    scene.render.resolution_percentage = 100


# ---------------------------------------------------------------------------
# t01: Noon courtyard (exterior, high sun with sky disc)
# ---------------------------------------------------------------------------

def build_t01_noon_courtyard() -> float:
    hero.clear_scene()
    m_tile = textured_mat("TerracottaPavers", hero.make_stone_tile_textures("t01_terracotta", (0.50, 0.20, 0.10), 0.62, seed=1101, tiles=8), 0.9)
    m_stucco = textured_mat("CreamStucco", hero.make_plaster_textures("t01_stucco", (0.80, 0.73, 0.60), 0.90, seed=1102), 0.9)
    m_stone = textured_mat("LimestoneTrim", hero.make_stone_tile_textures("t01_lime", (0.70, 0.66, 0.56), 0.55, seed=1103, tiles=2), 0.7)
    m_blue = mat("CobaltDoor", (0.04, 0.12, 0.42), rough=0.45)
    m_green = mat("ShutterGreen", (0.07, 0.24, 0.12), rough=0.55)
    m_water = mat("FountainWater", (0.02, 0.05, 0.06), rough=0.03, ior=1.33)
    m_leaf = mat("Foliage", (0.05, 0.18, 0.04), rough=0.75)
    m_pot = mat("ClayPot", (0.45, 0.17, 0.08), rough=0.8)
    m_iron = mat("WroughtIron", (0.03, 0.03, 0.03), metallic=0.9, rough=0.5)
    m_wood = textured_mat("TeakBench", hero.make_wood_textures("t01_teak", (0.30, 0.16, 0.07), 0.5, seed=1104, planks=3), 0.6)

    add_box("Ground", (0.0, 0.0, -0.1), (13.6, 13.6, 0.2), m_tile, uv_scale=0.3)
    H = 6.5
    add_box("WallNorth", (0.0, 6.6, H / 2), (13.6, 0.4, H), m_stucco, uv_scale=0.3)
    add_box("WallSouth", (0.0, -6.6, H / 2), (13.6, 0.4, H), m_stucco, uv_scale=0.3)
    add_box("WallWest", (-6.6, 0.0, H / 2), (0.4, 13.6, H), m_stucco, uv_scale=0.3)
    # East side: shaded arcade (columns + beam + gallery roof + back wall)
    add_box("ArcadeBackWall", (8.9, 0.0, H / 2), (0.4, 13.6, H), m_stucco, uv_scale=0.3)
    add_box("ArcadeFloor", (7.8, 0.0, -0.1), (2.4, 13.6, 0.2), m_stone, uv_scale=0.4)
    add_box("ArcadeRoof", (7.75, 0.0, 3.5), (2.7, 13.6, 0.3), m_stucco, uv_scale=0.3)
    add_box("ArcadeUpperWall", (6.6, 0.0, 5.0), (0.4, 13.6, 2.9), m_stucco, uv_scale=0.3)
    for i, y in enumerate(np.linspace(-5.6, 5.6, 7)):
        add_box(f"ArcadePier_{i}", (6.6, float(y), 1.6), (0.45, 0.45, 3.2), m_stone, uv_scale=0.6, bevel=0.02)
    add_box("ArcadeBeam", (6.6, 0.0, 3.3), (0.5, 13.6, 0.3), m_stone, uv_scale=0.5)

    # Doors and shutters on the north wall
    for i, x in enumerate((-3.6, 0.0, 3.6)):
        add_box(f"Door_{i}", (x, 6.38, 1.15), (1.2, 0.06, 2.3), m_blue, bevel=0.01)
        add_box(f"DoorFrame_{i}", (x, 6.36, 2.4), (1.5, 0.1, 0.18), m_stone)
        for j, dx in enumerate((-0.55, 0.55)):
            add_box(f"Shutter_{i}_{j}", (x + dx, 6.37, 4.3), (0.5, 0.06, 1.3), m_green, bevel=0.005)
        add_box(f"WindowDark_{i}", (x, 6.39, 4.3), (0.6, 0.04, 1.3), m_iron)
    # West balcony
    add_box("BalconySlab", (-5.9, -1.0, 3.6), (1.1, 3.4, 0.15), m_stone, bevel=0.01)
    for k in range(9):
        add_box(f"BalconyBar_{k}", (-5.4, -2.6 + k * 0.4, 4.1), (0.03, 0.03, 0.9), m_iron)
    add_box("BalconyRail", (-5.4, -1.0, 4.56), (0.05, 3.4, 0.05), m_iron)

    # Octagonal fountain
    add_cylinder("FountainBasin", (0.0, 0.5, 0.25), 1.5, 1.5, 0.5, m_stone, segments=8, smooth=False)
    add_cylinder("FountainWater", (0.0, 0.5, 0.49), 1.38, 1.38, 0.02, m_water, segments=8, smooth=False)
    add_cylinder("FountainColumn", (0.0, 0.5, 0.95), 0.16, 0.12, 0.9, m_stone, segments=16)
    add_cylinder("FountainBowl", (0.0, 0.5, 1.45), 0.25, 0.6, 0.18, m_stone, segments=24)

    # Potted trees in the corners
    for i, (x, y) in enumerate(((-5.2, 5.2), (4.9, 5.2), (-5.2, -5.2), (4.9, -5.2), (-2.6, -2.2))):
        add_cylinder(f"Pot_{i}", (x, y, 0.3), 0.36, 0.26, 0.6, m_pot, segments=20)
        add_sphere(f"Shrub_{i}", (x, y, 1.05), 0.55, m_leaf, segments=20, rings=12)
    add_box("BenchSeat", (-2.6, 2.6, 0.45), (1.8, 0.5, 0.08), m_wood, bevel=0.01)
    add_box("BenchBaseA", (-3.3, 2.6, 0.21), (0.2, 0.45, 0.42), m_stone)
    add_box("BenchBaseB", (-1.9, 2.6, 0.21), (0.2, 0.45, 0.42), m_stone)

    set_physical_sky(sun_elev_deg=68.0, sun_rot_deg=200.0, strength=0.30, sun_disc=True, turbidity=2.0, ground_albedo=0.35)
    add_camera("Cam_t01", pos=(-4.8, -5.4, 1.65), target=(1.8, 2.4, 1.9), lens_mm=22.0)
    return -3.9


# ---------------------------------------------------------------------------
# t02: Overcast alley (exterior, sky light only)
# ---------------------------------------------------------------------------

def build_t02_overcast_alley() -> float:
    hero.clear_scene()
    m_cobble = textured_mat("Cobbles", hero.make_stone_tile_textures("t02_cobble", (0.20, 0.19, 0.18), 0.55, seed=1201, tiles=20), 1.2)
    m_brick = textured_mat("RedBrick", make_brick_textures("t02_brick", (0.42, 0.14, 0.08), (0.45, 0.43, 0.40), 0.82, seed=1202), 1.0)
    m_ochre = textured_mat("OchrePlaster", hero.make_plaster_textures("t02_ochre", (0.70, 0.46, 0.18), 0.88, seed=1203), 0.9)
    m_glass = mat("DarkWindow", (0.02, 0.025, 0.03), rough=0.06, ior=1.5)
    m_wood = textured_mat("WeatheredWood", hero.make_wood_textures("t02_wood", (0.22, 0.17, 0.12), 0.7, seed=1204, planks=5), 0.8)
    m_iron = mat("RailIron", (0.05, 0.05, 0.05), metallic=0.85, rough=0.45)
    m_zinc = mat("ZincPipe", (0.55, 0.57, 0.58), metallic=1.0, rough=0.35)
    m_sign = mat("SignRed", (0.55, 0.04, 0.03), rough=0.4)

    L = 26.0
    add_box("Ground", (0.0, 9.0, -0.1), (3.4, L, 0.2), m_cobble, uv_scale=0.25)
    add_box("WallLeft", (-1.9, 9.0, 5.0), (0.4, L, 10.0), m_brick, uv_scale=0.35)
    add_box("WallRight", (1.9, 9.0, 5.0), (0.4, L, 10.0), m_ochre, uv_scale=0.3)
    add_box("EndWall", (0.0, 22.2, 5.0), (3.4, 0.4, 10.0), m_brick, uv_scale=0.35)
    add_box("ArchBridge", (0.0, 14.0, 6.2), (3.4, 2.2, 1.6), m_brick, uv_scale=0.35)

    for i, y in enumerate((0.5, 5.0, 9.5, 18.0)):
        for z in (3.0, 6.0, 8.6):
            add_box(f"WinL_{i}_{z:.0f}", (-1.68, y, z), (0.05, 0.9, 1.3), m_glass)
            add_box(f"SillL_{i}_{z:.0f}", (-1.62, y, z - 0.72), (0.18, 1.1, 0.08), m_ochre)
    for i, y in enumerate((2.5, 7.5, 12.0, 17.0)):
        for z in (3.3, 6.3):
            add_box(f"WinR_{i}_{z:.0f}", (1.68, y, z), (0.05, 0.9, 1.4), m_glass)
            add_box(f"ShutterR_{i}_{z:.0f}", (1.62, y - 0.7, z), (0.06, 0.45, 1.4), m_wood)
        add_box(f"Balcony_{i}", (1.3, y, 2.4), (0.8, 1.6, 0.12), m_ochre)
        add_box(f"BalconyRail_{i}", (0.93, y, 2.95), (0.04, 1.6, 0.04), m_iron)
        for k in range(6):
            add_box(f"BalconyBar_{i}_{k}", (0.93, y - 0.75 + k * 0.3, 2.7), (0.025, 0.025, 0.5), m_iron)
    add_box("DoorL", (-1.67, 3.0, 1.1), (0.06, 1.1, 2.2), m_wood)
    add_box("DoorR", (1.67, 10.0, 1.1), (0.06, 1.0, 2.2), m_wood)
    add_cylinder("Drainpipe", (-1.62, 7.3, 4.5), 0.06, 0.06, 9.0, m_zinc, segments=12)
    add_box("HangingSign", (-1.2, 6.0, 3.2), (0.04, 0.9, 0.55), m_sign)
    add_box("SignBracket", (-1.45, 6.0, 3.55), (0.5, 0.03, 0.03), m_iron)

    crates = BoxBatch("Crates", [m_wood])
    for i, (x, y, z, s) in enumerate(((-1.25, 4.6, 0.25, 0.5), (-1.25, 5.15, 0.25, 0.5), (-1.25, 4.85, 0.72, 0.44), (1.3, 12.8, 0.3, 0.6))):
        crates.add((x, y, z), (s, s, s), 0, rot_z=0.1 * i)
    crates.finish(uv_scale=1.0)
    for i, y in enumerate((8.4, 8.95)):
        add_cylinder(f"Barrel_{i}", (1.35, y, 0.45), 0.27, 0.27, 0.9, m_zinc, segments=24)

    add_point_lamp("WallLantern", (-1.45, 2.3, 2.6), 35.0, (1.0, 0.72, 0.42), radius=0.06)
    set_physical_sky(sun_elev_deg=42.0, sun_rot_deg=130.0, strength=0.6, sun_disc=False, turbidity=4.0, ground_albedo=0.3)
    add_camera("Cam_t02", pos=(0.45, -2.6, 1.6), target=(-0.25, 12.0, 3.2), lens_mm=26.0)
    return -0.6


# ---------------------------------------------------------------------------
# t03: Open-plan office at night (emissive ceiling panels + desk lamps)
# ---------------------------------------------------------------------------

def build_t03_office_night() -> float:
    hero.clear_scene()
    m_carpet = textured_mat("BlueGreyCarpet", hero.make_plaster_textures("t03_carpet", (0.14, 0.16, 0.20), 0.97, seed=1301), 0.4)
    m_ceiling = textured_mat("AcousticTiles", hero.make_stone_tile_textures("t03_ceiling", (0.74, 0.74, 0.72), 0.92, seed=1302, tiles=6), 0.4)
    m_wall = mat("PaleGreyPaint", (0.58, 0.58, 0.56), rough=0.8)
    m_accent = mat("BurntOrangePaint", (0.78, 0.30, 0.07), rough=0.75)
    m_desk = mat("WhiteLaminate", (0.82, 0.81, 0.78), rough=0.3)
    m_steel = mat("BrushedSteel", (0.62, 0.63, 0.65), metallic=1.0, rough=0.32)
    m_black = mat("BlackPlastic", (0.025, 0.025, 0.028), rough=0.35)
    m_fabric = mat("CharcoalFabric", (0.06, 0.065, 0.07), rough=0.95)
    m_screen = emissive_mat("MonitorScreen", (0.55, 0.70, 1.0), 2.2)
    m_panel = emissive_mat("CeilingPanel", (0.95, 0.97, 1.0), 9.0)
    m_leaf = mat("OfficePlant", (0.04, 0.20, 0.06), rough=0.7)
    m_pot = mat("WhitePot", (0.85, 0.85, 0.83), rough=0.25)

    add_box("Floor", (0.0, 0.0, -0.1), (14.4, 10.4, 0.2), m_carpet, uv_scale=0.3)
    add_box("Ceiling", (0.0, 0.0, 3.1), (14.4, 10.4, 0.2), m_ceiling, uv_scale=0.3)
    add_box("WallSouth", (0.0, -5.1, 1.5), (14.4, 0.2, 3.2), m_wall, uv_scale=0.4)
    add_box("WallNorth", (0.0, 5.1, 1.5), (14.4, 0.2, 3.2), m_accent, uv_scale=0.4)
    add_box("WallWest", (-7.1, 0.0, 1.5), (0.2, 10.4, 3.2), m_wall, uv_scale=0.4)
    # East wall: a window band (night outside)
    add_box("WallEastLow", (7.1, 0.0, 0.45), (0.2, 10.4, 0.9), m_wall, uv_scale=0.4)
    add_box("WallEastHigh", (7.1, 0.0, 2.8), (0.2, 10.4, 0.4), m_wall, uv_scale=0.4)
    for k, y in enumerate(np.linspace(-5.0, 5.0, 6)):
        add_box(f"WindowMullion_{k}", (7.1, float(y), 1.75), (0.12, 0.08, 1.7), m_black)
    add_box("ColumnA", (-1.5, -0.2, 1.5), (0.5, 0.5, 3.0), m_wall)
    add_box("ColumnB", (3.5, -0.2, 1.5), (0.5, 0.5, 3.0), m_wall)

    # Ceiling panels (emissive geometry only, no lamp objects)
    for i, x in enumerate((-4.5, -0.5, 3.5)):
        for j, y in enumerate((-2.6, 2.2)):
            add_box(f"Panel_{i}_{j}", (x, y, 2.985), (1.2, 0.6, 0.03), m_panel)

    desk_k = 0
    for x in (-4.6, -0.6, 3.4):
        for y in (-2.8, -1.0, 1.4, 3.2):
            add_box(f"DeskTop_{desk_k}", (x, y, 0.74), (1.6, 0.8, 0.04), m_desk, bevel=0.005)
            for lx in (-0.75, 0.75):
                add_box(f"DeskLeg_{desk_k}_{lx}", (x + lx, y, 0.36), (0.05, 0.7, 0.72), m_steel)
            add_box(f"Monitor_{desk_k}", (x, y + 0.25, 1.08), (0.56, 0.03, 0.34), m_black)
            add_box(f"Screen_{desk_k}", (x, y + 0.233, 1.08), (0.52, 0.005, 0.30), m_screen)
            add_box(f"MonitorStand_{desk_k}", (x, y + 0.3, 0.85), (0.05, 0.05, 0.2), m_steel)
            add_box(f"ChairSeat_{desk_k}", (x + 0.1, y - 0.65, 0.48), (0.5, 0.5, 0.08), m_fabric)
            add_box(f"ChairBack_{desk_k}", (x + 0.1, y - 0.9, 0.82), (0.48, 0.06, 0.55), m_fabric)
            add_cylinder(f"ChairStem_{desk_k}", (x + 0.1, y - 0.65, 0.24), 0.03, 0.03, 0.44, m_steel, segments=10)
            desk_k += 1
    # Desk lamps on two desks: shade + point light
    for k, (x, y) in enumerate(((-4.0, -1.0), (4.0, 3.2))):
        add_cylinder(f"DeskLampPole_{k}", (x + 0.12, y, 0.97), 0.012, 0.012, 0.42, m_black, segments=8)
        add_cylinder(f"DeskLampShade_{k}", (x, y, 1.2), 0.1, 0.05, 0.1, m_black, segments=20)
        add_point_lamp(f"DeskLamp_{k}", (x, y, 1.10), 18.0, (1.0, 0.82, 0.6), radius=0.03)
    for i in range(5):
        add_box(f"Cabinet_{i}", (-6.7, -3.0 + i * 1.0, 0.65), (0.6, 0.9, 1.3), m_steel, bevel=0.005)
    add_cylinder("PlantPot", (6.4, -4.4, 0.3), 0.3, 0.22, 0.6, m_pot, segments=20)
    add_sphere("PlantLeaves", (6.4, -4.4, 1.1), 0.5, m_leaf, segments=20, rings=12)

    set_physical_sky(sun_elev_deg=1.0, sun_rot_deg=270.0, strength=0.02, sun_disc=False, turbidity=2.2)
    add_camera("Cam_t03", pos=(-6.3, -4.4, 1.55), target=(2.0, 1.8, 1.0), lens_mm=20.0)
    return 0.4


# ---------------------------------------------------------------------------
# t04: Gallery lit from roof skylights (high sun lamp)
# ---------------------------------------------------------------------------

def build_t04_gallery_skylight() -> float:
    hero.clear_scene()
    m_concrete = textured_mat("PolishedConcrete", hero.make_stone_tile_textures("t04_concrete", (0.34, 0.34, 0.33), 0.22, seed=1401, tiles=3), 0.5)
    m_white = textured_mat("GalleryWhite", hero.make_plaster_textures("t04_white", (0.82, 0.82, 0.80), 0.85, seed=1402), 0.5)
    m_red = mat("RedLacquer", (0.55, 0.025, 0.02), rough=0.08, ior=1.5)
    m_copper = mat("Copper", (0.93, 0.55, 0.38), metallic=1.0, rough=0.25)
    m_obsidian = mat("Obsidian", (0.015, 0.015, 0.02), rough=0.05, ior=1.5)
    m_felt = mat("BlueFelt", (0.04, 0.09, 0.45), rough=0.95)
    m_yellow = mat("CanvasYellow", (0.85, 0.62, 0.04), rough=0.85)
    m_teal = mat("CanvasTeal", (0.02, 0.35, 0.34), rough=0.85)
    m_plinth = mat("PlinthWhite", (0.86, 0.86, 0.85), rough=0.6)
    m_oak = textured_mat("BenchOak", hero.make_wood_textures("t04_oak", (0.45, 0.30, 0.16), 0.45, seed=1403, planks=2), 0.6)

    H = 5.5
    add_box("Floor", (0.0, 0.0, -0.1), (14.4, 9.4, 0.2), m_concrete, uv_scale=0.25)
    add_box("WallNorth", (0.0, 4.6, H / 2), (14.4, 0.2, H), m_white, uv_scale=0.3)
    add_box("WallSouth", (0.0, -4.6, H / 2), (14.4, 0.2, H), m_white, uv_scale=0.3)
    add_box("WallWest", (-7.1, 0.0, H / 2), (0.2, 9.4, H), m_white, uv_scale=0.3)
    add_box("WallEast", (7.1, 0.0, H / 2), (0.2, 9.4, H), m_white, uv_scale=0.3)
    # Ceiling with two long skylight slots along X (y in [-2.0,-1.0] and [1.0,2.0])
    add_box("CeilSouth", (0.0, -3.3, H + 0.1), (14.4, 2.6, 0.2), m_white, uv_scale=0.3)
    add_box("CeilMid", (0.0, 0.0, H + 0.1), (14.4, 2.0, 0.2), m_white, uv_scale=0.3)
    add_box("CeilNorth", (0.0, 3.3, H + 0.1), (14.4, 2.6, 0.2), m_white, uv_scale=0.3)
    add_box("CeilEndsW", (-6.2, -1.5, H + 0.1), (2.0, 1.0, 0.2), m_white)
    add_box("CeilEndsW2", (-6.2, 1.5, H + 0.1), (2.0, 1.0, 0.2), m_white)
    for k, y in enumerate((-2.05, -0.95, 0.95, 2.05)):
        add_box(f"SkylightWell_{k}", (1.0, y, H + 0.5), (12.2, 0.1, 0.8), m_white)

    add_box("PlinthA", (-3.0, 0.6, 0.4), (1.4, 1.4, 0.8), m_plinth, bevel=0.01)
    add_sphere("RedSphere", (-3.0, 0.6, 1.55), 0.75, m_red, segments=64, rings=32)
    add_cylinder("CopperDrum", (0.6, -1.6, 0.7), 0.55, 0.55, 1.4, m_copper, segments=48)
    add_cylinder("ObsidianCone", (3.2, 1.4, 1.3), 0.6, 0.0, 2.6, m_obsidian, segments=64)
    stack = BoxBatch("CubeStack", [m_felt, m_plinth])
    stack.add((5.0, -2.2, 0.4), (0.8, 0.8, 0.8), 0, rot_z=0.2)
    stack.add((5.0, -2.2, 1.1), (0.6, 0.6, 0.6), 1, rot_z=0.75)
    stack.add((5.0, -2.2, 1.6), (0.4, 0.4, 0.4), 0, rot_z=1.2)
    stack.finish(uv_scale=1.0)
    add_box("CanvasYellow", (-1.5, 4.47, 2.4), (3.2, 0.05, 2.2), m_yellow)
    add_box("CanvasTeal", (7.0 - 0.03, 0.0, 2.2), (0.05, 2.4, 1.8), m_teal)
    add_box("Bench", (0.0, 2.6, 0.42), (2.2, 0.55, 0.08), m_oak, bevel=0.01)
    add_box("BenchLegA", (-0.95, 2.6, 0.2), (0.08, 0.5, 0.4), m_obsidian)
    add_box("BenchLegB", (0.95, 2.6, 0.2), (0.08, 0.5, 0.4), m_obsidian)

    elev, rot = 55.0, 160.0
    set_physical_sky(sun_elev_deg=elev, sun_rot_deg=rot, strength=0.4, sun_disc=False, turbidity=2.2)
    add_sun_lamp("SunSkylight", elev, rot, energy=7.0, color=(1.0, 0.97, 0.92), angle_deg=0.55)
    add_camera("Cam_t04", pos=(-6.2, -3.8, 1.7), target=(1.5, 0.8, 1.6), lens_mm=20.0)
    return -0.3


# ---------------------------------------------------------------------------
# t05: Galley kitchen, very low morning sun straight down the room
# ---------------------------------------------------------------------------

def build_t05_galley_kitchen() -> float:
    hero.clear_scene()
    m_checker = textured_mat("CheckerFloor", make_checker_textures("t05_checker", (0.80, 0.79, 0.76), (0.03, 0.03, 0.035), 0.25, seed=1501, tiles=8), 0.6)
    m_wall = textured_mat("WarmWhiteWall", hero.make_plaster_textures("t05_wall", (0.78, 0.75, 0.68), 0.85, seed=1502), 0.5)
    m_splash = textured_mat("TealSplash", hero.make_stone_tile_textures("t05_splash", (0.08, 0.36, 0.38), 0.08, seed=1503, tiles=16), 0.7)
    m_butcher = textured_mat("ButcherBlock", hero.make_wood_textures("t05_maple", (0.55, 0.36, 0.18), 0.4, seed=1504, planks=12), 0.6)
    m_sage = mat("SageCabinet", (0.30, 0.40, 0.31), rough=0.5)
    m_steel = mat("StainlessSteel", (0.72, 0.72, 0.73), metallic=1.0, rough=0.28)
    m_copper = mat("CopperPot", (0.92, 0.52, 0.34), metallic=1.0, rough=0.18)
    m_black = mat("MatteBlack", (0.02, 0.02, 0.02), rough=0.6)
    m_orange = mat("Orange", (0.85, 0.30, 0.02), rough=0.45)
    m_lemon = mat("Lemon", (0.85, 0.70, 0.04), rough=0.45)
    m_ceramic = mat("WhiteCeramic", (0.88, 0.88, 0.86), rough=0.08, ior=1.5)

    add_box("Floor", (0.0, 0.5, -0.1), (3.6, 7.6, 0.2), m_checker, uv_scale=0.55)
    add_box("Ceiling", (0.0, 0.5, 2.8), (3.6, 7.6, 0.2), m_wall, uv_scale=0.4)
    add_box("WallLeft", (-1.7, 0.5, 1.35), (0.2, 7.6, 2.9), m_wall, uv_scale=0.4)
    add_box("WallRight", (1.7, 0.5, 1.35), (0.2, 7.6, 2.9), m_wall, uv_scale=0.4)
    add_box("WallBack", (0.0, -3.2, 1.35), (3.6, 0.2, 2.9), m_wall, uv_scale=0.4)
    # End wall at y=4.2 with a wide window (x in [-1.2,1.2], z in [0.95,2.3])
    add_box("EndWallLow", (0.0, 4.2, 0.475), (3.6, 0.2, 0.95), m_wall)
    add_box("EndWallHigh", (0.0, 4.2, 2.55), (3.6, 0.2, 0.5), m_wall)
    add_box("EndWallL", (-1.45, 4.2, 1.625), (0.7, 0.2, 1.35), m_wall)
    add_box("EndWallR", (1.45, 4.2, 1.625), (0.7, 0.2, 1.35), m_wall)
    add_box("WindowMullion", (0.0, 4.2, 1.625), (0.05, 0.12, 1.35), m_black)
    add_box("WindowTransom", (0.0, 4.2, 1.9), (2.4, 0.12, 0.04), m_black)
    add_box("OutsideHedge", (0.0, 6.5, 0.6), (6.0, 0.8, 1.2), mat("Hedge", (0.04, 0.16, 0.04), rough=0.8))

    for side, x in (("L", -1.3), ("R", 1.3)):
        add_box(f"BaseCab_{side}", (x, 0.6, 0.44), (0.6, 5.6, 0.88), m_sage, bevel=0.006)
        add_box(f"Counter_{side}", (x - 0.02 * np.sign(x), 0.6, 0.905), (0.64, 5.6, 0.05), m_butcher, uv_scale=0.8)
        add_box(f"Splash_{side}", (x + 0.29 * np.sign(x), 0.6, 1.2), (0.02, 5.6, 0.55), m_splash, uv_scale=0.5)
        for k in range(7):
            add_box(f"Handle_{side}_{k}", (x - 0.31 * np.sign(x), -1.9 + k * 0.8, 0.75), (0.02, 0.18, 0.02), m_steel)
    add_box("UpperCab_L", (-1.42, 0.6, 2.0), (0.36, 5.6, 0.8), m_sage, bevel=0.006)
    add_box("Fridge", (1.3, -2.55, 0.95), (0.7, 0.7, 1.9), m_steel, bevel=0.02)
    add_box("RangeHood", (1.35, 1.4, 2.1), (0.5, 0.9, 0.4), m_steel)
    add_box("Cooktop", (1.3, 1.4, 0.935), (0.5, 0.7, 0.015), m_black)
    add_cylinder("Pot", (1.3, 1.25, 1.03), 0.14, 0.14, 0.18, m_copper, segments=32)
    add_cylinder("Pan", (1.3, 1.6, 0.97), 0.13, 0.11, 0.05, m_copper, segments=32)
    add_cylinder("FruitBowl", (-1.25, 2.2, 0.98), 0.12, 0.2, 0.1, m_ceramic, segments=32)
    for k, (dx, dy, m) in enumerate(((-0.05, -0.05, m_orange), (0.07, 0.02, m_lemon), (0.0, 0.08, m_orange))):
        add_sphere(f"Fruit_{k}", (-1.25 + dx, 2.2 + dy, 1.08), 0.05, m, segments=16, rings=10)
    add_box("Sink", (-1.28, -0.4, 0.9), (0.45, 0.7, 0.04), m_steel)
    add_cylinder("Faucet", (-1.5, -0.4, 1.08), 0.015, 0.015, 0.34, m_steel, segments=10)
    for k, y in enumerate((-1.5, 0.3, 2.1)):
        add_cylinder(f"PendantCord_{k}", (0.0, y, 2.4), 0.006, 0.006, 0.6, m_black, segments=6)
        add_cylinder(f"PendantShade_{k}", (0.0, y, 2.05), 0.2, 0.05, 0.14, m_black, segments=24)

    elev, rot = 13.0, 4.0
    set_physical_sky(sun_elev_deg=elev, sun_rot_deg=rot, strength=0.4, sun_disc=False, turbidity=2.6)
    add_sun_lamp("MorningSun", elev, rot, energy=9.0, color=(1.0, 0.84, 0.66), angle_deg=0.55)
    add_camera("Cam_t05", pos=(0.3, 3.5, 1.65), target=(-0.15, -3.0, 0.75), lens_mm=22.0)
    return 0.2


# ---------------------------------------------------------------------------
# t06: Warehouse at night (high-bay point lights, sodium lamp, exit sign)
# ---------------------------------------------------------------------------

def build_t06_warehouse_night() -> float:
    hero.clear_scene()
    m_floor = textured_mat("WarehouseConcrete", hero.make_stone_tile_textures("t06_floor", (0.30, 0.29, 0.28), 0.7, seed=1601, tiles=4), 0.6)
    m_corr = textured_mat("CorrugatedSteel", make_corrugated_textures("t06_corr", (0.42, 0.46, 0.50), 0.45, seed=1602, ribs=24), 1.0, metallic=0.7)
    m_crate = textured_mat("PineCrate", hero.make_wood_textures("t06_pine", (0.52, 0.36, 0.18), 0.7, seed=1603, planks=4), 0.8)
    m_yellow = mat("SafetyYellow", (0.78, 0.55, 0.03), rough=0.5)
    m_rack = mat("RackOrange", (0.75, 0.18, 0.03), rough=0.5, metallic=0.3)
    m_beam = mat("GreySteel", (0.25, 0.26, 0.27), metallic=0.9, rough=0.5)
    m_cardboard = mat("Cardboard", (0.45, 0.31, 0.17), rough=0.92)
    m_wrap = mat("ShrinkWrap", (0.78, 0.80, 0.82), rough=0.25)
    m_exit = emissive_mat("ExitSign", (0.1, 1.0, 0.25), 12.0)
    m_bulb = emissive_mat("HighBayLens", (0.92, 0.96, 1.0), 40.0)
    m_sodium = emissive_mat("SodiumLens", (1.0, 0.55, 0.15), 40.0)

    add_box("Floor", (0.0, 0.0, -0.1), (20.4, 14.4, 0.2), m_floor, uv_scale=0.2)
    add_box("Roof", (0.0, 0.0, 7.1), (20.4, 14.4, 0.2), m_corr, uv_scale=0.25)
    add_box("WallSouth", (0.0, -7.1, 3.5), (20.4, 0.2, 7.0), m_corr, uv_scale=0.25)
    add_box("WallWest", (-10.1, 0.0, 3.5), (0.2, 14.4, 7.0), m_corr, uv_scale=0.25)
    add_box("WallEast", (10.1, 0.0, 3.5), (0.2, 14.4, 7.0), m_corr, uv_scale=0.25)
    # North wall: clerestory window band z in [5.4, 6.4]
    add_box("WallNorthLow", (0.0, 7.1, 2.7), (20.4, 0.2, 5.4), m_corr, uv_scale=0.25)
    add_box("WallNorthHigh", (0.0, 7.1, 6.7), (20.4, 0.2, 0.6), m_corr, uv_scale=0.25)
    add_box("LoadingDoor", (4.0, 6.98, 2.0), (4.0, 0.06, 4.0), m_beam)
    add_box("ExitSign", (-6.0, 6.95, 2.6), (0.6, 0.06, 0.22), m_exit)

    for i, x in enumerate(np.linspace(-8.0, 8.0, 5)):
        add_box(f"Truss_{i}", (float(x), 0.0, 6.6), (0.25, 14.0, 0.5), m_beam)
    for i, x in enumerate((-5.0, 0.0, 5.0)):
        for j, y in enumerate((-3.5, 3.5)):
            add_box(f"Column_{i}_{j}", (x, y, 3.3), (0.35, 0.35, 6.6), m_yellow)

    # Pallet racks along the south and west, loaded with crates and boxes
    rng = np.random.default_rng(1604)
    loads = BoxBatch("RackLoads", [m_crate, m_cardboard, m_wrap])
    for r, y0 in enumerate((-6.2, -3.9)):
        for bay in range(6):
            x0 = -8.6 + bay * 2.8
            for lvl, z in enumerate((0.0, 1.8, 3.6)):
                add_box(f"RackBeam_{r}_{bay}_{lvl}", (x0 + 1.4, y0, z + 0.05), (2.8, 1.1, 0.1), m_rack)
                for slot in range(2):
                    if rng.random() < 0.18:
                        continue
                    h = float(rng.uniform(0.7, 1.4))
                    loads.add((x0 + 0.72 + slot * 1.35, y0, z + 0.1 + h / 2), (1.15, 0.95, h), int(rng.integers(0, 3)), rot_z=float(rng.uniform(-0.05, 0.05)))
            for ux in (x0, x0 + 2.8):
                add_box(f"RackPost_{r}_{bay}_{ux:.1f}", (ux, y0, 2.6), (0.09, 1.1, 5.2), m_rack)
    for k in range(7):
        x, y = float(rng.uniform(-6.0, 7.0)), float(rng.uniform(-1.5, 4.5))
        loads.add((x, y, 0.45), (1.2, 1.0, 0.9), int(rng.integers(0, 3)), rot_z=float(rng.uniform(-0.6, 0.6)))
    loads.finish(uv_scale=0.8)
    add_box("ForkliftBody", (2.5, 1.0, 0.75), (1.2, 2.0, 1.1), m_yellow, bevel=0.03)
    add_box("ForkliftMast", (2.5, 2.1, 1.6), (0.9, 0.12, 2.8), m_beam)
    add_box("ForkliftGuard", (2.5, 0.9, 2.1), (1.1, 1.2, 0.06), m_beam)

    for i, x in enumerate((-6.0, 0.0, 6.0)):
        for j, y in enumerate((-2.0, 3.0)):
            add_cylinder(f"HighBayHood_{i}_{j}", (x, y, 6.15), 0.4, 0.15, 0.35, m_beam, segments=24)
            add_cylinder(f"HighBayLens_{i}_{j}", (x, y, 5.97), 0.36, 0.36, 0.01, m_bulb, segments=24)
            add_point_lamp(f"HighBay_{i}_{j}", (x, y, 5.85), 700.0, (0.88, 0.94, 1.0), radius=0.08)
    add_cylinder("SodiumHood", (7.8, 5.6, 4.5), 0.25, 0.12, 0.25, m_beam, segments=20)
    add_cylinder("SodiumLens", (7.8, 5.6, 4.37), 0.22, 0.22, 0.01, m_sodium, segments=20)
    add_point_lamp("SodiumLamp", (7.8, 5.6, 4.25), 450.0, (1.0, 0.55, 0.15), radius=0.06)

    set_physical_sky(sun_elev_deg=1.5, sun_rot_deg=300.0, strength=0.04, sun_disc=False, turbidity=2.4)
    add_camera("Cam_t06", pos=(-8.6, -0.6, 1.8), target=(3.0, 1.5, 2.4), lens_mm=20.0)
    return -1.2


# ---------------------------------------------------------------------------
# t07: Bathroom (glossy tile, mirror, disk area light, small sky window)
# ---------------------------------------------------------------------------

def build_t07_bathroom() -> float:
    hero.clear_scene()
    m_tile = textured_mat("GlossWhiteTile", hero.make_stone_tile_textures("t07_tile", (0.85, 0.85, 0.84), 0.10, seed=1701, tiles=14), 0.6)
    m_floor = textured_mat("SlateFloorTile", hero.make_stone_tile_textures("t07_slate", (0.07, 0.08, 0.09), 0.35, seed=1702, tiles=8), 0.8)
    m_paint = textured_mat("DustyPinkPaint", hero.make_plaster_textures("t07_paint", (0.72, 0.55, 0.50), 0.82, seed=1703), 0.4)
    m_ceramic = mat("Porcelain", (0.90, 0.90, 0.88), rough=0.05, ior=1.5)
    m_chrome = mat("Chrome", (0.92, 0.93, 0.94), metallic=1.0, rough=0.04)
    m_mirror = mat("Mirror", (0.95, 0.95, 0.95), metallic=1.0, rough=0.01)
    m_walnut = textured_mat("VanityWalnut", hero.make_wood_textures("t07_walnut", (0.18, 0.09, 0.045), 0.35, seed=1704, planks=4), 0.6)
    m_towel = mat("TealTowel", (0.03, 0.30, 0.32), rough=0.98)
    m_mustard = mat("MustardTowel", (0.70, 0.45, 0.05), rough=0.98)
    m_bulb = emissive_mat("VanityBulb", (1.0, 0.92, 0.80), 25.0)

    add_box("Floor", (0.0, 0.0, -0.1), (3.4, 4.0, 0.2), m_floor, uv_scale=0.5)
    add_box("Ceiling", (0.0, 0.0, 2.7), (3.4, 4.0, 0.2), m_paint, uv_scale=0.5)
    for name, c, s in (
        ("WallSouth", (0.0, -1.9, 1.3), (3.4, 0.2, 2.6)),
        ("WallNorth", (0.0, 1.9, 1.3), (3.4, 0.2, 2.6)),
        ("WallWest", (-1.6, 0.0, 1.3), (0.2, 4.0, 2.6)),
    ):
        add_box(name + "Tile", (c[0], c[1], 0.7), (s[0], s[1], 1.4), m_tile, uv_scale=0.45)
        add_box(name + "Paint", (c[0], c[1], 2.0), (s[0], s[1], 1.2), m_paint, uv_scale=0.5)
    # East wall with a small window at z in [1.8, 2.3], y in [-0.3, 0.3]
    add_box("WallEastTile", (1.6, 0.0, 0.7), (0.2, 4.0, 1.4), m_tile, uv_scale=0.45)
    add_box("WallEastPaintLow", (1.6, 0.0, 1.6), (0.2, 4.0, 0.4), m_paint)
    add_box("WallEastPaintHigh", (1.6, 0.0, 2.45), (0.2, 4.0, 0.3), m_paint)
    add_box("WallEastPaintS", (1.6, -1.15, 2.05), (0.2, 1.7, 0.5), m_paint)
    add_box("WallEastPaintN", (1.6, 1.15, 2.05), (0.2, 1.7, 0.5), m_paint)

    add_box("TubOuter", (0.45, 1.42, 0.28), (1.9, 0.75, 0.56), m_ceramic, bevel=0.03)
    add_box("TubRim", (0.45, 1.42, 0.575), (1.94, 0.79, 0.03), m_ceramic, bevel=0.01)
    add_cylinder("TubSpout", (0.45, 1.75, 0.75), 0.025, 0.025, 0.22, m_chrome, segments=12)
    add_box("Vanity", (-1.25, -0.2, 0.42), (0.5, 1.1, 0.84), m_walnut, bevel=0.01)
    add_box("VanityTop", (-1.23, -0.2, 0.86), (0.55, 1.14, 0.04), m_ceramic)
    add_cylinder("Basin", (-1.2, -0.2, 0.93), 0.2, 0.17, 0.1, m_ceramic, segments=32)
    add_cylinder("Tap", (-1.42, -0.2, 1.0), 0.015, 0.015, 0.22, m_chrome, segments=10)
    add_box("Mirror", (-1.48, -0.2, 1.62), (0.02, 0.9, 0.9), m_mirror)
    add_box("MirrorFrame", (-1.49, -0.2, 1.62), (0.02, 0.96, 0.96), m_chrome)
    add_cylinder("VanityLightBar", (-1.4, -0.2, 2.18), 0.035, 0.035, 0.6, m_chrome, segments=12).rotation_euler = (math.pi / 2, 0.0, 0.0)
    for k, y in enumerate((-0.4, -0.2, 0.0)):
        add_sphere(f"VanityBulb_{k}", (-1.36, y, 2.12), 0.035, m_bulb, segments=12, rings=8)
    add_area_lamp("VanityArea", (-1.3, -0.2, 2.1), 45.0, (1.0, 0.92, 0.80), size=0.25, shape="DISK", rotation=(0.0, math.radians(-60.0), 0.0))
    add_point_lamp("CeilingLight", (0.0, 0.0, 2.5), 55.0, (1.0, 0.95, 0.88), radius=0.08)
    add_box("ToiletBase", (0.8, -1.45, 0.22), (0.38, 0.5, 0.44), m_ceramic, bevel=0.03)
    add_box("ToiletTank", (0.8, -1.72, 0.65), (0.42, 0.18, 0.42), m_ceramic, bevel=0.02)
    add_box("TowelRail", (-0.4, -1.76, 1.15), (0.7, 0.03, 0.03), m_chrome)
    add_box("TowelTeal", (-0.55, -1.74, 0.85), (0.32, 0.05, 0.6), m_towel)
    add_box("TowelMustard", (-0.2, -1.74, 0.9), (0.3, 0.05, 0.5), m_mustard)

    set_physical_sky(sun_elev_deg=30.0, sun_rot_deg=60.0, strength=0.5, sun_disc=False, turbidity=3.0)
    add_camera("Cam_t07", pos=(1.05, -1.5, 1.55), target=(-0.9, 0.7, 1.05), lens_mm=16.0)
    return 0.3


# ---------------------------------------------------------------------------
# t08: Desert ruins (exterior, mid sun with sky disc)
# ---------------------------------------------------------------------------

def build_t08_desert_ruins() -> float:
    hero.clear_scene()
    m_sand = textured_mat("Sand", hero.make_plaster_textures("t08_sand", (0.62, 0.45, 0.28), 0.95, seed=1801), 1.2)
    m_sandstone = textured_mat("Sandstone", hero.make_stone_tile_textures("t08_sandstone", (0.66, 0.47, 0.31), 0.8, seed=1802, tiles=2), 1.2)
    m_red = textured_mat("RedRock", hero.make_plaster_textures("t08_redrock", (0.42, 0.16, 0.08), 0.85, seed=1803), 1.0)
    m_dark = mat("DarkRock", (0.10, 0.08, 0.07), rough=0.8)
    m_bronze = mat("PatinaBronze", (0.20, 0.42, 0.34), metallic=0.6, rough=0.55)

    add_box("Ground", (0.0, 2.0, -0.1), (24.0, 24.0, 0.2), m_sand, uv_scale=0.15)
    rng = np.random.default_rng(1804)
    blocks = BoxBatch("RuinBlocks", [m_sandstone, m_red])
    # Broken wall: courses of blocks, missing more toward the top
    for course in range(7):
        z = 0.25 + course * 0.5
        x = -7.0 + (0.4 if course % 2 else 0.0)
        while x < 3.0:
            w = float(rng.uniform(0.7, 1.2))
            if rng.random() > course * 0.12:
                blocks.add((x + w / 2, 6.0, z), (w - 0.03, 0.7, 0.48), 0, rot_z=float(rng.uniform(-0.03, 0.03)))
            x += w
    # Second, lower wall at right angles
    for course in range(3):
        z = 0.25 + course * 0.5
        y = -1.0
        while y < 5.5:
            h = float(rng.uniform(0.7, 1.1))
            if rng.random() > 0.15 + course * 0.2:
                blocks.add((4.2, y + h / 2, z), (0.7, h - 0.03, 0.48), 1)
            y += h
    # Fallen blocks
    for k in range(14):
        blocks.add(
            (float(rng.uniform(-7.0, 6.0)), float(rng.uniform(-2.0, 5.0)), 0.22),
            (float(rng.uniform(0.5, 1.1)), float(rng.uniform(0.4, 0.8)), 0.44),
            int(rng.integers(0, 2)),
            rot_z=float(rng.uniform(-1.0, 1.0)),
        )
    blocks.finish(uv_scale=0.6)

    # Colonnade: standing, broken and one lintel
    for k, (x, h) in enumerate(((-5.0, 5.2), (-2.6, 5.2), (-0.2, 3.1), (2.2, 1.4))):
        add_cylinder(f"ColumnBase_{k}", (x, 2.5, 0.15), 0.65, 0.65, 0.3, m_sandstone, segments=16)
        add_cylinder(f"Column_{k}", (x, 2.5, 0.3 + h / 2), 0.42, 0.38, h, m_sandstone, segments=16)
    add_box("Lintel", (-3.8, 2.5, 5.75), (3.4, 0.9, 0.7), m_sandstone, uv_scale=0.6)
    add_rot_cylinder("FallenDrumA", (1.2, 0.2, 0.4), 0.4, 0.4, 1.6, m_sandstone, (math.pi / 2, 0.0, 0.6), segments=16)
    add_rot_cylinder("FallenDrumB", (3.0, -0.6, 0.4), 0.4, 0.4, 1.2, m_sandstone, (math.pi / 2, 0.0, -0.3), segments=16)
    rocks = BoxBatch("Rocks", [m_dark, m_red])
    for k in range(18):
        r = float(rng.uniform(0.25, 1.1))
        rocks.add_rock(
            (float(rng.uniform(-10.0, 10.0)), float(rng.uniform(-6.0, 12.0)), r * 0.3),
            r, float(rng.uniform(0.45, 0.8)), int(rng.integers(0, 2)), seed=1900 + k,
        )
    rocks.finish(uv_scale=0.8)
    add_box("StatuePlinth", (-1.2, -1.4, 0.5), (1.0, 1.0, 1.0), m_sandstone, bevel=0.02)
    add_sphere("BronzeHead", (-1.2, -1.4, 1.35), 0.38, m_bronze, segments=32, rings=16)

    set_physical_sky(sun_elev_deg=34.0, sun_rot_deg=290.0, strength=0.3, sun_disc=True, turbidity=3.5, ground_albedo=0.45)
    add_camera("Cam_t08", pos=(-7.4, -6.6, 1.7), target=(0.5, 3.5, 2.0), lens_mm=26.0)
    return -2.8


# ---------------------------------------------------------------------------
# t09: Rooftop at twilight (string lights, lit windows next door)
# ---------------------------------------------------------------------------

def build_t09_rooftop_twilight() -> float:
    hero.clear_scene()
    m_deck = textured_mat("RoofPavers", hero.make_stone_tile_textures("t09_pavers", (0.36, 0.35, 0.33), 0.75, seed=2001, tiles=6), 0.8)
    m_brick = textured_mat("YellowBrick", make_brick_textures("t09_brick", (0.55, 0.42, 0.22), (0.30, 0.29, 0.27), 0.85, seed=2002), 1.0)
    m_stucco = textured_mat("GreyStucco", hero.make_plaster_textures("t09_stucco", (0.40, 0.40, 0.42), 0.9, seed=2003), 0.8)
    m_cedar = textured_mat("CedarPlanter", hero.make_wood_textures("t09_cedar", (0.38, 0.18, 0.08), 0.6, seed=2004, planks=4), 0.7)
    m_metal = mat("GalvanisedMetal", (0.55, 0.56, 0.57), metallic=1.0, rough=0.4)
    m_black = mat("BlackSteel", (0.03, 0.03, 0.03), metallic=0.8, rough=0.45)
    m_leaf = mat("Shrub", (0.05, 0.16, 0.05), rough=0.75)
    m_cushion = mat("TerracottaCushion", (0.55, 0.16, 0.07), rough=0.95)
    m_bulb = emissive_mat("StringBulb", (1.0, 0.72, 0.40), 60.0)
    m_window = emissive_mat("LitWindow", (1.0, 0.80, 0.55), 3.0)
    m_doorglow = emissive_mat("DoorGlow", (1.0, 0.85, 0.65), 4.0)
    m_darkglass = mat("DarkGlass", (0.02, 0.02, 0.03), rough=0.05, ior=1.5)

    add_box("Deck", (0.0, 0.0, -0.1), (16.0, 12.0, 0.2), m_deck, uv_scale=0.3)
    for name, c, s in (
        ("ParapetS", (0.0, -6.15, 0.55), (16.0, 0.3, 1.1)),
        ("ParapetN", (0.0, 6.15, 0.55), (16.0, 0.3, 1.1)),
        ("ParapetW", (-8.15, 0.0, 0.55), (0.3, 12.6, 1.1)),
        ("ParapetE", (8.15, 0.0, 0.55), (0.3, 12.6, 1.1)),
    ):
        add_box(name, c, s, m_brick, uv_scale=0.4)
    add_box("StairBulkhead", (-5.5, 3.8, 1.5), (3.0, 3.0, 3.0), m_stucco, uv_scale=0.4)
    add_box("BulkheadDoor", (-4.0 + 0.02, 3.8, 1.05), (0.04, 0.9, 2.1), m_doorglow)
    add_cylinder("WaterTank", (5.8, 4.2, 3.2), 1.3, 1.3, 2.4, m_cedar, segments=32)
    add_cylinder("WaterTankRoof", (5.8, 4.2, 4.7), 1.4, 0.1, 0.6, m_black, segments=32)
    for k, (dx, dy) in enumerate(((-0.9, -0.9), (0.9, -0.9), (-0.9, 0.9), (0.9, 0.9))):
        add_box(f"TankLeg_{k}", (5.8 + dx, 4.2 + dy, 1.0), (0.12, 0.12, 2.0), m_black)
    for k, x in enumerate((1.0, 3.0)):
        add_box(f"ACUnit_{k}", (x, -4.8, 0.6), (1.4, 1.0, 1.2), m_metal, bevel=0.02)
        add_cylinder(f"ACFan_{k}", (x, -4.8, 1.22), 0.4, 0.4, 0.04, m_black, segments=24)
    for k, (x, y) in enumerate(((-7.2, -2.0), (-7.2, 0.5), (-2.0, 5.3), (0.8, 5.3))):
        add_box(f"Planter_{k}", (x, y, 0.35), (1.0, 1.0, 0.7), m_cedar, bevel=0.01)
        add_sphere(f"PlanterShrub_{k}", (x, y, 1.0), 0.55, m_leaf, segments=16, rings=10)
    add_box("LoungeA", (-1.5, -1.5, 0.25), (0.8, 2.0, 0.3), m_cushion, bevel=0.04)
    add_box("LoungeB", (0.2, -1.5, 0.25), (0.8, 2.0, 0.3), m_cushion, bevel=0.04)
    add_cylinder("SideTable", (-0.65, -0.4, 0.3), 0.3, 0.3, 0.04, m_metal, segments=24)

    # Neighbour building to the north with lit and dark windows
    add_box("Neighbour", (0.0, 11.0, 5.0), (18.0, 4.0, 12.0), m_brick, uv_scale=0.2)
    rng = np.random.default_rng(2005)
    lit = BoxBatch("NeighbourWindows", [m_window, m_darkglass])
    for col in range(8):
        for row in range(4):
            lit.add((-7.0 + col * 2.0, 8.98, 1.6 + row * 2.6), (1.0, 0.04, 1.5), 0 if rng.random() < 0.4 else 1)
    lit.finish()

    # String lights: two sagging runs between poles
    for k, (x, y) in enumerate(((-7.0, -5.0), (6.5, -5.0), (-7.0, 1.0), (6.5, 1.0))):
        add_cylinder(f"Pole_{k}", (x, y, 1.6), 0.04, 0.04, 3.2, m_black, segments=10)
    for run, y in enumerate((-5.0, 1.0)):
        n = 8
        for i in range(n):
            t = (i + 0.5) / n
            x = -7.0 + t * 13.5
            z = 3.1 - 0.8 * math.sin(math.pi * t)
            add_sphere(f"Bulb_{run}_{i}", (x, y, z), 0.045, m_bulb, segments=10, rings=6)
            add_point_lamp(f"StringLight_{run}_{i}", (x, y, z - 0.1), 9.0, (1.0, 0.72, 0.40), radius=0.03)

    set_physical_sky(sun_elev_deg=1.5, sun_rot_deg=250.0, strength=0.12, sun_disc=False, turbidity=2.4)
    add_camera("Cam_t09", pos=(-6.6, -5.2, 1.65), target=(2.0, 2.0, 1.6), lens_mm=22.0)
    return 1.0


# ---------------------------------------------------------------------------
# t10: Two-storey library in the evening (banker lamps, chandelier, sunset beam)
# ---------------------------------------------------------------------------

def _bookshelf(prefix: str, axis: str, back: float, sgn: float, u0: float, u1: float, z0: float,
               height: float, levels: int, frame_mat, book_mats, rng) -> None:
    """Shelf against a wall: axis 'x' runs along X with its back at y=back, 'y' along Y at x=back.
    sgn is +1 when the shelf faces +y/+x (books toward increasing coordinate)."""
    depth = 0.32

    def place(u, d, z):
        return (u, back + sgn * d, z) if axis == "x" else (back + sgn * d, u, z)

    def size(su, sd, sz):
        return (su, sd, sz) if axis == "x" else (sd, su, sz)

    length = u1 - u0
    frame = BoxBatch(f"{prefix}_Frame", [frame_mat])
    frame.add(place(0.5 * (u0 + u1), 0.01, z0 + height / 2), size(length, 0.02, height))
    for side in (u0, u1):
        frame.add(place(side, depth / 2, z0 + height / 2), size(0.04, depth, height))
    spacing = height / levels
    for lv in range(levels + 1):
        frame.add(place(0.5 * (u0 + u1), depth / 2, z0 + lv * spacing + 0.015), size(length, depth, 0.03))
    frame.finish(uv_scale=0.8)

    books = BoxBatch(f"{prefix}_Books", book_mats)
    for lv in range(levels):
        zb = z0 + lv * spacing + 0.03
        u = u0 + 0.04
        while u < u1 - 0.08:
            w = float(rng.uniform(0.025, 0.07))
            if rng.random() < 0.06:
                u += float(rng.uniform(0.1, 0.25))
                continue
            h = float(min(rng.uniform(0.6, 0.92) * spacing, spacing - 0.05))
            d = float(rng.uniform(0.17, 0.25))
            books.add(place(u + w / 2, 0.03 + d / 2, zb + h / 2), size(w * 0.95, d, h), int(rng.integers(0, len(book_mats))))
            u += w
    books.finish(uv_scale=2.0)


def build_t10_library_evening() -> float:
    hero.clear_scene()
    m_cherry = textured_mat("CherryPanel", hero.make_wood_textures("t10_cherry", (0.26, 0.09, 0.04), 0.35, seed=2101, planks=6), 0.7)
    m_floor = textured_mat("OakParquet", hero.make_wood_textures("t10_oak", (0.36, 0.22, 0.12), 0.3, seed=2102, planks=14), 0.8)
    m_ceiling = textured_mat("CreamCeiling", hero.make_plaster_textures("t10_ceiling", (0.74, 0.68, 0.56), 0.88, seed=2103), 0.5)
    m_rug = textured_mat("CrimsonRug", hero.make_plaster_textures("t10_rug", (0.32, 0.035, 0.04), 0.97, seed=2104), 0.5)
    m_shelf = mat("DarkStainedPine", (0.10, 0.05, 0.025), rough=0.5)
    m_brass = mat("AgedBrass", (0.75, 0.55, 0.25), metallic=1.0, rough=0.3)
    m_green = mat("BankerGreenGlass", (0.02, 0.22, 0.07), rough=0.12, ior=1.5)
    m_leather = mat("OxbloodLeather", (0.20, 0.03, 0.02), rough=0.45)
    m_bulb = emissive_mat("ChandelierBulb", (1.0, 0.78, 0.50), 30.0)
    book_mats = [
        mat("BookRed", (0.40, 0.05, 0.04), rough=0.6),
        mat("BookNavy", (0.03, 0.06, 0.20), rough=0.6),
        mat("BookGreen", (0.05, 0.20, 0.08), rough=0.6),
        mat("BookOchre", (0.55, 0.38, 0.10), rough=0.65),
        mat("BookCream", (0.70, 0.64, 0.50), rough=0.7),
        mat("BookBrown", (0.20, 0.10, 0.05), rough=0.55),
        mat("BookBlack", (0.03, 0.03, 0.03), rough=0.5),
        mat("BookTeal", (0.04, 0.25, 0.26), rough=0.6),
    ]

    H = 6.4
    add_box("Floor", (0.0, 0.0, -0.1), (12.4, 10.4, 0.2), m_floor, uv_scale=0.35)
    add_box("Ceiling", (0.0, 0.0, H + 0.1), (12.4, 10.4, 0.2), m_ceiling, uv_scale=0.35)
    for i, x in enumerate((-3.0, 0.0, 3.0)):
        add_box(f"CeilingBeam_{i}", (x, 0.0, H - 0.15), (0.3, 10.0, 0.3), m_cherry)
    add_box("WallSouth", (0.0, -5.1, H / 2), (12.4, 0.2, H), m_cherry, uv_scale=0.35)
    add_box("WallNorth", (0.0, 5.1, H / 2), (12.4, 0.2, H), m_cherry, uv_scale=0.35)
    add_box("WallWest", (-6.1, 0.0, H / 2), (0.2, 10.4, H), m_cherry, uv_scale=0.35)
    # East wall with a tall window (y in [-1.0, 1.0], z in [1.0, 5.0])
    add_box("WallEastS", (6.1, -3.0, H / 2), (0.2, 4.0, H), m_cherry, uv_scale=0.35)
    add_box("WallEastN", (6.1, 3.0, H / 2), (0.2, 4.0, H), m_cherry, uv_scale=0.35)
    add_box("WallEastLow", (6.1, 0.0, 0.5), (0.2, 2.0, 1.0), m_cherry)
    add_box("WallEastHigh", (6.1, 0.0, 5.7), (0.2, 2.0, 1.4), m_cherry)
    add_box("WindowMullion", (6.1, 0.0, 3.0), (0.14, 0.06, 4.0), m_shelf)
    for k, z in enumerate((2.0, 3.0, 4.0)):
        add_box(f"WindowTransom_{k}", (6.1, 0.0, z), (0.14, 2.0, 0.05), m_shelf)

    # Mezzanine along the north wall with a railing
    add_box("Mezzanine", (0.0, 4.2, 3.2), (12.0, 1.6, 0.18), m_cherry)
    add_box("MezzRail", (0.0, 3.45, 4.15), (12.0, 0.06, 0.06), m_brass)
    for k in range(25):
        add_box(f"MezzBaluster_{k}", (-5.8 + k * 0.48, 3.45, 3.72), (0.035, 0.035, 0.85), m_shelf)
    for k, x in enumerate((-4.0, 0.0, 4.0)):
        add_cylinder(f"MezzColumn_{k}", (x, 3.5, 1.55), 0.1, 0.1, 3.1, m_brass, segments=16)

    rng = np.random.default_rng(2105)
    _bookshelf("ShelfN_low", "x", 4.98, -1.0, -5.8, 5.8, 0.0, 3.0, 6, m_shelf, book_mats, rng)
    _bookshelf("ShelfN_high", "x", 4.98, -1.0, -5.8, 5.8, 3.3, 2.9, 5, m_shelf, book_mats, rng)
    _bookshelf("ShelfW", "y", -5.98, 1.0, -4.6, 2.8, 0.0, 3.6, 7, m_shelf, book_mats, rng)
    _bookshelf("ShelfS", "x", -4.98, 1.0, -5.6, 3.0, 0.0, 3.6, 7, m_shelf, book_mats, rng)

    add_box("Rug", (0.0, -0.5, 0.005), (6.0, 4.0, 0.01), m_rug, uv_scale=0.5)
    for t, (x, y) in enumerate(((-1.8, -0.6), (1.8, -0.6))):
        add_box(f"Table_{t}", (x, y, 0.76), (2.2, 1.0, 0.06), m_cherry, bevel=0.01)
        for lx in (-0.95, 0.95):
            for ly in (-0.4, 0.4):
                add_box(f"TableLeg_{t}_{lx}_{ly}", (x + lx, y + ly, 0.37), (0.07, 0.07, 0.74), m_shelf)
        add_cylinder(f"LampBase_{t}", (x, y + 0.2, 0.81), 0.08, 0.08, 0.04, m_brass, segments=20)
        add_cylinder(f"LampStem_{t}", (x, y + 0.32, 0.9), 0.012, 0.012, 0.18, m_brass, segments=8)
        add_rot_cylinder(f"LampShade_{t}", (x, y + 0.2, 1.1), 0.1, 0.1, 0.36, m_green, (0.0, math.pi / 2, 0.0), segments=24)
        add_point_lamp(f"BankerLamp_{t}", (x, y + 0.2, 0.95), 22.0, (1.0, 0.78, 0.48), radius=0.03)
        for c, cx in enumerate((-0.6, 0.6)):
            add_box(f"Chair_{t}_{c}", (x + cx, y - 0.85, 0.45), (0.5, 0.5, 0.08), m_leather, bevel=0.02)
            add_box(f"ChairBack_{t}_{c}", (x + cx, y - 1.1, 0.8), (0.5, 0.06, 0.65), m_leather, bevel=0.02)
    # Chandelier
    add_cylinder("ChandelierRod", (0.0, -0.5, 5.6), 0.02, 0.02, 1.4, m_brass, segments=8)
    add_cylinder("ChandelierRing", (0.0, -0.5, 4.9), 0.6, 0.6, 0.05, m_brass, segments=32)
    for k in range(8):
        a = 2.0 * math.pi * k / 8
        add_sphere(f"ChandelierBulb_{k}", (0.6 * math.cos(a), -0.5 + 0.6 * math.sin(a), 5.0), 0.05, m_bulb, segments=12, rings=8)
    add_point_lamp("Chandelier", (0.0, -0.5, 4.6), 260.0, (1.0, 0.8, 0.55), radius=0.1)

    elev, rot = 4.0, 95.0
    set_physical_sky(sun_elev_deg=elev, sun_rot_deg=rot, strength=0.15, sun_disc=False, turbidity=2.8)
    add_sun_lamp("SunsetBeam", elev, rot, energy=3.5, color=(1.0, 0.58, 0.32), angle_deg=0.55)
    add_camera("Cam_t10", pos=(-5.2, -4.3, 1.6), target=(2.5, 1.6, 2.3), lens_mm=18.0)
    return 0.6


SCENES = {
    "t01_noon_courtyard": build_t01_noon_courtyard,
    "t02_overcast_alley": build_t02_overcast_alley,
    "t03_office_night": build_t03_office_night,
    "t04_gallery_skylight": build_t04_gallery_skylight,
    "t05_galley_kitchen": build_t05_galley_kitchen,
    "t06_warehouse_night": build_t06_warehouse_night,
    "t07_bathroom": build_t07_bathroom,
    "t08_desert_ruins": build_t08_desert_ruins,
    "t09_rooftop_twilight": build_t09_rooftop_twilight,
    "t10_library_evening": build_t10_library_evening,
}


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Build and export the NIRC pretraining scenes.")
    parser.add_argument("--only", nargs="+", choices=sorted(SCENES), help="Build only these scenes")
    parser.add_argument("--preview", action="store_true", help="Also render a 640x360 Cycles preview of each scene")
    parser.add_argument("--preview-samples", type=int, default=64)
    args = parser.parse_args(argv)

    for name in args.only or list(SCENES):
        exposure = SCENES[name]()
        finish_scene(name, exposure)
        if args.preview:
            render_preview(name, samples=args.preview_samples)


if __name__ == "__main__":
    main()
