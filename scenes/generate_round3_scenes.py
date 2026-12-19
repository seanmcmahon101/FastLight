"""Independent round 3 test scenes. Run with Blender 5.3 in background mode.

blender --background --python scenes/generate_round3_scenes.py -- --preview
Append --only r01 r04 to select scenes. All dimensions are metres, Z is up.
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
from itertools import product
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

SCENES_DIR = Path(__file__).resolve().parent
OUT = SCENES_DIR / "round3"
sys.dont_write_bytecode = True
sys.path[:0] = [str(SCENES_DIR), str(SCENES_DIR.parent)]

from generate_training_scenes import (
    BoxBatch, add_box as hero_box, add_camera, add_cylinder, add_point_lamp, add_rot_cylinder,
    add_sphere, add_sun_lamp, emissive_mat, hero, make_brick_textures,
    make_checker_textures, mat, set_physical_sky, textured_mat,
)
from blender_tools.export_scene import export_current_scene
from headtohead import camera_path


def camera_poses(scene):
    """Sample the comparison's static and moving views from one immutable base."""
    bpy.context.view_layer.update()
    base = scene.camera.matrix_world.copy()
    pos = base.translation
    fwd = (base.to_3x3() @ Vector((0, 0, -1))).normalized()
    for frame in range(camera_path.NUM_FRAMES):
        motion = camera_path.pose(pos, fwd, frame)
        if motion is None:
            yield pos, fwd
        else:
            eye, target = map(Vector, motion)
            yield eye, (target - eye).normalized()


def check_camera(name, scene, poses):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    directions = [Vector(v).normalized() for v in product((-1, 0, 1), repeat=3) if any(v)]
    nearest = centre_min = math.inf
    backface_max = 0
    for frame, (eye, forward) in enumerate(poses):
        backfaces = 0
        for direction in directions:
            hit, point, normal, *_ = scene.ray_cast(depsgraph, eye, direction)
            if hit:
                nearest = min(nearest, (point - eye).length)
                backfaces += normal.dot(direction) > 0
        hit, point, *_ = scene.ray_cast(depsgraph, eye, forward)
        if hit:
            centre_min = min(centre_min, (point - eye).length)
        nearest = min(nearest, centre_min)
        backface_max = max(backface_max, backfaces)
        if nearest < 0.30 or centre_min < 0.50 or backfaces > 8:
            raise RuntimeError(f"CAMERA_CHECK {name} failed frame={frame} min_dist={nearest:.4f} "
                               f"centre_min={centre_min:.4f} backfaces={backfaces}")
    print(f"CAMERA_CHECK {name} ok min_dist={nearest:.4f} centre_min={centre_min:.4f} "
          f"backface_max={backface_max}", flush=True)


def render_previews(name, scene, poses):
    folder = OUT / "previews"
    folder.mkdir(exist_ok=True)
    scene.cycles.samples = 64
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = True
    scene.render.resolution_percentage = 50
    scene.render.image_settings.file_format = "PNG"
    cam = scene.camera
    base = cam.matrix_world.copy()
    try:
        for frame in (0, camera_path.NUM_FRAMES - 1):
            if frame:
                eye, forward = poses[frame]
                cam.location = eye
                cam.rotation_euler = forward.to_track_quat("-Z", "Y").to_euler()
            scene.render.filepath = str(folder / f"{name}_f{frame:02d}.png")
            bpy.ops.render.render(write_still=True)
    finally:
        cam.matrix_world = base
        scene.render.resolution_percentage = 100


def finish_scene(name, exposure, preview):
    scene = bpy.context.scene
    scene.view_settings.exposure = exposure
    poses = list(camera_poses(scene))
    check_camera(name, scene, poses)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / f"{name}.blend"))
    fl = export_current_scene(OUT / name, bake_sky=True)
    counts = fl.num_triangles, len(fl.lights), len(fl.textures)
    print(f"[round3] {name} tris={counts[0]} lamps={counts[1]} tex={counts[2]} "
          f"env={fl.env.mode}", flush=True)
    # Training minima and conservative upper bounds from t10_library_evening.
    if not (1248 <= counts[0] <= 52732 and counts[1] <= 4 and 6 <= counts[2] <= 12):
        raise ValueError(f"{name} outside scene budget: {counts}")
    if preview:
        render_previews(name, scene, poses)


def stone(name, color, rough, seed, tiles=5):
    return textured_mat(name, hero.make_stone_tile_textures(name, color, rough, seed, tiles), 0.65)


def wood(name, color, seed, planks=4):
    return textured_mat(name, hero.make_wood_textures(name, color, 0.44, seed, planks), 0.55)


def plaster(name, color, seed):
    return textured_mat(name, hero.make_plaster_textures(name, color, 0.83, seed), 0.55)


def add_box(name, centre, size, material, uv_scale=.5, bevel=0):
    obj = hero_box(name, centre, size, material, uv_scale=uv_scale)
    if bevel:
        # Explicit circular profile: Blender's bmesh default cuts a square
        # notch, particularly visible on the large upholstered edges.
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.normal_update()
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, profile=.5,
                        segments=4 if bevel >= .05 else 2, affect="EDGES")
        bm.to_mesh(obj.data)
        bm.free()
        hero.apply_box_uv(obj.data, scale=uv_scale)
    return obj


def drum(name, centre, radius, height, material, sides=20):
    return add_cylinder(name, centre, radius, radius, height, material, segments=sides)


def oval(name, centre, radii, material, segments=12):
    obj = add_sphere(name, centre, 1, material, segments=segments, rings=segments // 2 + 1)
    obj.scale = radii
    return obj


def plant(x, y, z, size, pot, leaves):
    """A flared crock and a rosette of broad leaves."""
    s = size
    add_cylinder("Planter", (x, y, z + .23*s), .17*s, .25*s, .46*s, pot, segments=20)
    drum("Rim", (x, y, z + .43*s), .265*s, .06*s, pot)
    for i in range(9):
        a, tilt = i * 2.4, .30 + .31 * (i % 4)
        dx = .37*s*math.sin(tilt)
        centre = (x + dx*math.cos(a), y + dx*math.sin(a), z + (.42 + .37*math.cos(tilt))*s)
        leaf = oval("Leaf", centre, (.035*s, .09*s, .41*s), leaves[i % len(leaves)], 8)
        leaf.rotation_euler = (0, tilt, a)


def room(w, d, h, floor, walls, ceiling, open_side=None):
    """Closed shell, optionally leaving one side for a window assembly."""
    add_box("Floor", (0, 0, -.1), (w+.4, d+.4, .2), floor, uv_scale=.32)
    add_box("Ceiling", (0, 0, h+.1), (w+.4, d+.4, .2), ceiling, uv_scale=.32)
    for sign in (-1, 1):
        add_box("EndWall", (0, sign*(d/2+.1), h/2), (w+.4, .2, h), walls, uv_scale=.35)
        if sign != open_side:
            add_box("SideWall", (sign*(w/2+.1), 0, h/2), (.2, d, h), walls, uv_scale=.35)


def window_wall(x, depth, h, bottom, top, bays, wall, trim):
    """Open bays between opaque piers. x is the inside face of the wall."""
    mid = x + math.copysign(.1, x)
    for z0, z1 in ((0, bottom), (top, h)):
        add_box("Spandrel", (mid, 0, (z0+z1)/2), (.2, depth, z1-z0), wall)
    edge = -depth/2
    for start, stop in bays:
        add_box("Pier", (mid, (edge+start)/2, (bottom+top)/2), (.2, start-edge, top-bottom), wall)
        y = (start+stop)/2
        add_box("Sill", (x, y, bottom), (.44, stop-start+.1, .06), trim)
        add_box("Mullion", (mid, y, (bottom+top)/2), (.13, .055, top-bottom), trim)
        add_box("Transom", (mid, y, top-.28*(top-bottom)), (.11, stop-start, .05), trim)
        edge = stop
    add_box("Pier", (mid, (edge+depth/2)/2, (bottom+top)/2), (.2, depth/2-edge, top-bottom), wall)


# r01: Produce market. The sun is part of the physical sky, as in t01/t08.
def build_r01():
    paving = stone("Travertine", (.48, .41, .32), .59, 3101, 7)
    lime = plaster("Limewash", (.77, .64, .45), 3102)
    brick = textured_mat("Stonework", make_brick_textures(
        "Ashlar", (.42, .35, .29), (.58, .54, .46), .72, 3103, rows=9, cols=5))
    pine = wood("Pine", (.48, .26, .105), 3104)
    rose = mat("RoseStucco", (.68, .29, .17), .78)
    red = mat("Madder", (.74, .048, .025), .76)
    cream = mat("Canvas", (.9, .8, .59), .8)
    teal = mat("PaintedWood", (.025, .215, .19), .46)
    iron = mat("Iron", (.06, .075, .08), .32, .93)
    shadow = mat("Inset", (.027, .039, .048), .3)
    produce = [mat("Citrus", (.95, .36, .017)), mat("Pear", (.37, .54, .06)), red]
    add_box("Plaza", (0, 1, -.12), (32, 30, .24), paving, uv_scale=.27)
    for i, (x, h) in enumerate(((-7, 6.5), (-2, 7.4), (3, 6.1), (8, 7.8))):
        y = 7.5 - .35*(i % 2)
        add_box("House", (x, y+2, h/2), (5, 4, h), (lime, rose, lime, brick)[i], .3)
        add_box("Cornice", (x, y+1.85, h), (5, 4.5, .22), cream)
        add_box("TileRoof", (x, y+1.85, h+.18), (5, 4.54, .14), rose)
        add_box("Dado", (x, y-.07, .45), (5, .14, .9), brick)
        add_box("Door", (x, y-.16, 1.26), (1.5, .14, 2.52), teal, bevel=.025)
        add_box("Lintel", (x, y-.18, 2.66), (1.86, .36, .23), cream)
        for dx in (-1.18, 1.18):
            add_box("Window", (x+dx, y-.05, 4.39), (1, .1, 1.68), shadow)
            add_box("Sill", (x+dx, y-.16, 3.5), (1.38, .34, .13), cream)
            for offset in (-.78, .78):
                add_box("Shutter", (x+dx+offset, y-.065, 4.39), (.48, .13, 1.7), teal)
                for z in (3.84, 4.94):
                    add_box("Strap", (x+dx+offset, y-.145, z), (.43, .03, .042), iron)
    add_box("WestWing", (-10.5, 1, 2.42), (2, 14, 4.84), brick, .29)
    add_box("WestCoping", (-10.5, 1, 4.94), (2.5, 14, .2), cream)
    add_box("Hall", (9, 1, 2.5), (3, 12, 5), brick, .29)
    for y in (-3, .5, 4):
        add_box("HallDoor", (7.46, y, 1.42), (.08, 1.94, 2.84), pine)
        add_box("Portico", (6.87, y, 3), (1.3, 2.6, .18), lime)

    for k, (x, y, stripe) in enumerate(((-3.15, -.45, red), (2.72, 2.12, teal), (-2, 5, red))):
        for dx in (-1.5, 1.5):
            for dy in (-.76, .76):
                high = 2.57 + .27*dy
                drum("Post", (x+dx, y+dy, high/2), .042, high, iron, 10)
        for j in range(11):
            cloth = stripe if j % 2 == 0 else cream
            u = x + (j-5)*.32
            roof = add_box("Awning", (u, y, 2.57), (.32, 2.28, .044), cloth)
            roof.rotation_euler.x = .26
            add_box("Valance", (u, y-1.10, 2.19), (.32, .036, .19), cloth)
        add_box("Counter", (x, y-.52, .44), (2.88, .84, .88), pine)
        add_box("PaintedApron", (x, y-.95, .68), (2.88, .04, .21), teal)
        for j in range(3):
            u = x + (j-1)*.92
            add_box("Tray", (u, y-.52, .925), (.88, .68, .09), pine)
            for a, b in product(range(5), range(3)):
                fruit = produce[(k+j) % 3]
                add_sphere("Fruit", (u+.155*(a-2)+.024*(b%2), y-.52+.15*(b-1), 1.045),
                           .078, fruit, segments=8, rings=5)
    for x, y in ((-1.05, -2.4), (1.35, -.9), (5.35, 3.4)):
        drum("Bollard", (x, y, .34), .105, .68, iron, 12)
        drum("Collar", (x, y, .61), .13, .06, iron, 12)
    set_physical_sky(40, 222, strength=.30, sun_disc=True, turbidity=2.6)
    add_camera("Cam_r01", (-.15, -5.85, 1.63), (.52, 1.2, 1.86), 22)
    return -3.35


# r02: A garden walk beside a reflecting pool, under broad timber eaves.
def build_r02():
    slate = stone("Slate", (.25, .29, .29), .56, 3201, 4)
    cedar = wood("Cedar", (.32, .135, .058), 3202)
    wall = plaster("Clay", (.73, .68, .54), 3203)
    roof = mat("CharcoalTile", (.044, .056, .067), .43)
    bark = mat("Bark", (.11, .056, .028), .83)
    water = mat("Pool", (.025, .085, .085), .085, ior=1.33)
    greens = [mat("Pine", (.035, .134, .061), .83), mat("Moss", (.153, .27, .058), .85)]
    add_box("Garden", (0, 0, -.45), (25, 24, .4), slate)
    add_box("Pond", (-2.6, -.5, -.185), (6.8, 14, .11), water)
    add_box("Walk", (2.5, 0, -.13), (3.4, 16, .26), slate, .26)
    add_box("PoolEdge", (.88, 0, .03), (.16, 16, .06), roof)
    add_box("GardenWall", (-6.18, 0, 1.14), (.36, 16, 2.8), wall)
    add_box("Coping", (-6.18, 0, 2.6), (.65, 16, .12), roof)
    add_box("Gallery", (5.82, 0, 1.45), (3.4, 16, 3.4), wall)
    add_box("Veranda", (3.4, 0, .105), (1.55, 16, .21), cedar)
    add_box("GalleryEaves", (3.34, 0, 2.95), (3.55, 16, .24), roof)
    add_box("Lintel", (2.79, 0, 2.72), (.17, 16, .24), cedar)
    for i in range(7):
        y = (i-3)*2.35
        add_box("Post", (2.79, y, 1.41), (.17, .17, 2.4), cedar)
        add_box("Foot", (2.79, y, .34), (.24, .24, .26), slate)
        if i % 2 == 0:
            for j in range(9):
                add_box("Screen", (4.04, y+.17*(j-4), 1.46), (.15, .065, 2.5), bark)
    for i in range(31):
        add_box("Rafter", (2.91, .5*(i-15), 2.78), (2.6, .09, .13), cedar)
    add_box("TeaRoom", (-1.04, 7.65, 1.35), (10.08, 2, 3.2), wall)
    add_box("Deck", (-1.04, 5.94, -.01), (10.08, 1.6, .48), cedar)
    add_box("PavilionRoof", (-1.05, 6.51, 3.13), (10.6, 4, .32), roof)
    for x in (-5.4, -3.5, -1.6, .3, 2.2):
        add_box("Pillar", (x, 5.42, 1.6), (.15, .15, 2.74), cedar)
        add_box("Panel", (x+.6, 6.62, 1.43), (1.08, .1, 2.38), cedar)
    for i in range(5):
        add_box("SteppingStone", (.24-.58*i, 2.24+.59*i, -.1), (.7, .66, .25), slate,
                bevel=.035).rotation_euler.z = -.18 + .12*i
    rocks = BoxBatch("Bank", [slate, roof, greens[1]])
    for i in range(24):
        rocks.add_rock((-5.3+.55*math.cos(5*i), -6+.48*i, -.12),
                       .55+.09*(i%4), .71, i%3, 3204+i)
    for x, y, s in ((-1.7, .55, .94), (-4.6, 3.64, 1.34), (-4.88, -2.5, 1.12)):
        rocks.add_rock((x, y, -.08), .94*s, .68, 0, 3260)
        rocks.add_rock((x+.48*s, y-.48*s, -.12), .52*s, .69, 2, 3261)
        add_cylinder("Trunk", (x, y, 1.32*s), .123*s, .061*s, 2.08*s, bark, segments=10)
        for i in range(5):
            a, z = i*2.35, (1.32+.28*i)*s
            dx, dy = math.cos(a)*.61*s, math.sin(a)*.61*s
            branch = drum("Branch", (x+dx/2, y+dy/2, z-.15*s), .048*s, .7*s, bark, 8)
            branch.rotation_euler = Vector((dx, dy, .30*s)).to_track_quat("Z", "Y").to_euler()
            oval("Crown", (x+dx, y+dy, z), (.81*s, .69*s, .32*s), greens[i%2])
        oval("Leader", (x, y, 2.65*s), (.7*s, .68*s, .41*s), greens[0])
    rocks.finish()
    set_physical_sky(32, 295, strength=.52, sun_disc=False, turbidity=4.2)
    add_camera("Cam_r02", (1.41, -4.95, 1.56), (-.83, 2.1, 1.18), 21)
    return -1.05


# r03: Shopfronts staggered along a narrow street with a T junction.
def build_r03():
    brick = textured_mat("Clinker", make_brick_textures(
        "Clinker", (.27, .121, .077), (.32, .27, .24), .71, 3301))
    street = stone("Setts", (.095, .105, .13), .26, 3302, 10)
    kerb = stone("Kerb", (.32, .32, .31), .53, 3303)
    putty = plaster("Putty", (.44, .43, .36), 3304)
    steel = mat("BlackSteel", (.055, .064, .076), .31, .87)
    paint = mat("BlueEnamel", (.025, .115, .17), .31)
    wine = mat("WineRed", (.32, .036, .04), .42)
    amber = emissive_mat("Bakery", (1, .52, .19), 2.4)
    cool = emissive_mat("Pharmacy", (.31, .77, 1), 1.65)
    green = emissive_mat("Cross", (.09, 1, .52), 5)
    bulb = emissive_mat("Lamp", (1, .71, .36), 9)
    add_box("Street", (0, 3, -.1), (26, 32, .2), street, .29)
    for sign in (-1, 1):
        add_box("Pavement", (sign*2.51, 2, .07), (1.26, 20, .14), kerb, .34)
        for i in range(4):
            y = -5.5+5*i
            x = sign*3.12
            facade = brick if (i+sign) % 3 else putty
            trim = paint if i % 2 else wine
            add_box("Tenement", (x+sign*2, y, 4.55), (4, 5, 9.1), facade, .28)
            add_box("ShopFront", (x-sign*.07, y, 1.58), (.14, 4.85, 2.9), trim)
            light = cool if (sign, i) in ((1, 1), (-1, 3)) else amber
            if (sign, i) in ((1, 2), (-1, 0)):
                light = steel
            add_box("Display", (x-sign*.16, y-.61, 1.56), (.05, 3.08, 1.77), light)
            for j in (-1, 0, 1):
                add_box("Frame", (x-sign*.212, y-.61+j*.77, 1.56), (.06, .057, 1.81), steel)
            add_box("Transom", (x-sign*.214, y-.61, 2.03), (.075, 3.12, .052), steel)
            add_box("Door", (x-sign*.16, y+1.62, 1.3), (.07, 1.08, 2.32), steel)
            add_box("Fanlight", (x-sign*.21, y+1.62, 2.19), (.033, .89, .37), light)
            add_box("Canopy", (x-sign*.53, y, 3.04), (1.08, 4.9, .15), trim)
            drum("Downpipe", (x-sign*.12, y+2.44, 4.56), .07, 8.86, steel, 10)
            for z, offset in product((4.5, 7.3), (-1.14, 1.14)):
                add_box("Upper", (x-sign*.04, y+offset, z), (.08, 1.27, 1.63), steel)
                add_box("Sill", (x-sign*.14, y+offset, z-.86), (.31, 1.5, .12), kerb)
            drum("Bollard", (sign*1.99, y+1.92, .53), .084, .78, steel, 12)
    add_box("EndBlock", (0, 17, 4), (26, 3, 8), brick, .25)
    for i in range(-5, 6):
        add_box("EndWindow", (2*i, 15.44, 3.9), (1.18, .12, 1.64), amber if i%4 == 1 else steel)
        add_box("Architrave", (2*i, 15.43, 1.21), (1.52, .14, 2.42), paint)
    for i, (sign, y) in enumerate(((-1, -3.42), (1, .93), (-1, 5.92), (1, 10.78))):
        x = sign*1.65
        add_box("Bracket", (sign*2.38, y, 3.52), (1.5, .07, .085), steel)
        drum("Socket", (x, y, 3.32), .061, .36, steel)
        add_cylinder("Shade", (x, y, 3.11), .34, .115, .21, steel, segments=24)
        drum("Lens", (x, y, 2.99), .24, .04, bulb)
        add_point_lamp(f"StreetLamp_{i}", (x, y, 2.84), 95, (1, .68, .37), .055)
    add_box("SignRail", (2.32, -.65, 3.86), (1.6, .07, .08), steel)
    add_box("Hanger", (1.58, -.65, 3.72), (.063, .07, .28), steel)
    add_box("PharmacyCross", (1.58, -.65, 3.28), (.83, .12, .24), green, bevel=.012)
    for dz in (-.2675, .2675):
        add_box("PharmacyCross", (1.58, -.65, 3.28+dz), (.24, .12, .295), green, bevel=.012)
    set_physical_sky(1, 80, strength=.009, sun_disc=False)
    add_camera("Cam_r03", (-.88, -5.55, 1.67), (.54, 3.6, 2.13), 24)
    return .12

# r04: Low afternoon sun crosses the seating group from the right.
def build_r04():
    oak = wood("Oak", (.46, .24, .11), 3401, 11)
    wall = plaster("Chalk", (.79, .74, .64), 3402)
    walnut = wood("Walnut", (.23, .088, .04), 3403)
    rug = textured_mat("Woven", make_checker_textures(
        "Woven", (.49, .33, .21), (.62, .49, .36), .89, 3404, tiles=10), .22)
    fabric = mat("Peacock", (.028, .215, .223), .84)
    ochre = mat("Ochre", (.87, .43, .085), .79)
    linen = mat("Linen", (.86, .78, .64), .87)
    rust = mat("Sienna", (.58, .109, .047), .78)
    ink = mat("Ink", (.035, .051, .072), .57)
    brass = mat("Brass", (.78, .48, .19), .29, 1)
    leaves = [mat("Jade", (.043, .26, .089), .65), mat("Olive", (.19, .32, .056), .7)]
    room(8, 8, 3.45, oak, wall, wall, open_side=1)
    window_wall(4, 8, 3.45, .55, 3.06, [(-3.35, -.85), (-.49, 2.4)], wall, walnut)
    add_box("Garden", (10, 0, -.25), (12, 23, .25), leaves[1])
    add_box("Boundary", (13, 0, .61), (.25, 22, 1.6), wall)
    add_box("Skirting", (0, 3.96, .08), (8, .08, .16), walnut)
    add_box("Carpet", (.18, .8, .012), (4.55, 3.56, .024), rug, .38)
    for y in (-.85, 2.45):
        add_box("Border", (.18, y, .026), (4.54, .066, .005), rust)
    # Low three-seat sofa with loose cushions.
    for dx, dy in product((-1.39, 1.39), (-.39, .39)):
        drum("Foot", (dx, 2.95+dy, .09), .056, .18, walnut, 10)
    add_box("Plinth", (0, 2.95, .26), (3.19, 1.13, .22), fabric, bevel=.065)
    for x in (-1.49, 1.49):
        add_box("Arm", (x, 2.95, .61), (.24, 1.12, .56), fabric, bevel=.087)
    for x in (-.91, 0, .91):
        add_box("Seat", (x, 2.84, .48), (.90, .91, .23), fabric, bevel=.087)
        back = add_box("Back", (x, 3.34, .86), (.90, .28, 1.04), fabric, bevel=.105)
        back.rotation_euler.x = -.13
    for x, color in ((-1.05, ochre), (.96, linen)):
        pillow = add_box("Pillow", (x, 2.99, .887), (.55, .235, .54), color, bevel=.11)
        pillow.rotation_euler = (-.31, x*.27, -.12*x)
    # A pair of framed relief prints.
    for x, color in ((-.75, rust), (.75, fabric)):
        add_box("Frame", (x, 3.955, 2.26), (1.27, .09, 1.51), walnut)
        add_box("Paper", (x, 3.899, 2.26), (1.18, .025, 1.42), linen)
        add_rot_cylinder("Print", (x, 3.88, 2.43), .39, .39, .016, color, (math.pi/2, 0, 0), 48)
        add_box("PrintBand", (x, 3.862, 2.01), (.83, .02, .22), ink)
    for x, y, r, h in ((-.34, .96, .73, .45), (.73, .5, .43, .56)):
        drum("CoffeeTable", (x, y, h), r, .058, walnut, 40)
        for i in range(3):
            a = i*math.tau/3
            drum("Leg", (x+.72*r*math.cos(a), y+.72*r*math.sin(a), h/2), .029, h-.05, brass, 10)
    for i, cover in enumerate((rust, linen, ink)):
        add_box("Book", (-.53, .97, .5+.042*i), (.39, .27, .042), cover).rotation_euler.z = .14*i
    oval("Vase", (.73, .5, .74), (.138, .138, .17), linen, 20)
    drum("Neck", (.73, .5, .905), .067, .13, linen)
    add_box("ChairBase", (-2.41, .85, .055), (.79, .8, .11), walnut)
    add_box("Armchair", (-2.41, .85, .34), (1.04, 1.02, .51), rust, bevel=.12)
    add_box("ChairBack", (-2.85, .85, .78), (.29, 1.02, .82), rust, bevel=.12)
    for y in (.4, 1.3):
        add_box("ChairArm", (-2.37, y, .64), (.84, .17, .37), rust, bevel=.075)
    drum("LampBase", (-2.28, 3.01, .04), .25, .08, brass)
    drum("Stand", (-2.28, 3.01, .96), .023, 1.84, brass)
    add_cylinder("Shade", (-2.28, 3.01, 1.76), .39, .23, .52, linen)
    plant(2.82, 2.94, 0, 1.66, rust, leaves)
    plant(3.13, -1.81, 0, .92, ink, leaves)
    set_physical_sky(19, 113, strength=.34, sun_disc=False, turbidity=2.6)
    add_sun_lamp("LateSun", 19, 113, 8.5, (1, .77, .52))
    add_camera("Cam_r04", (-2.36, -3.19, 1.55), (.54, 1.35, 1.12), 20)
    return .20


# r05: A community recital hall with a clerestory, a stage and an upright piano.
def build_r05():
    ash = wood("Ash", (.52, .32, .145), 3501, 12)
    birch = wood("Birch", (.6, .395, .235), 3502)
    walls = plaster("Gypsum", (.76, .78, .74), 3503)
    beams = mat("Glulam", (.30, .14, .055), .56)
    blue = mat("Felt", (.042, .14, .24), .93)
    sea = mat("Acoustic", (.103, .31, .33), .87)
    black = mat("PianoLacquer", (.019, .016, .015), .19)
    keys = mat("Ivory", (.9, .84, .7), .29)
    bronze = mat("Bronze", (.56, .35, .13), .31, .98)
    room(11, 16, 6.4, ash, walls, walls, open_side=-1)
    bays = [(-7.56+3.08*i, -4.91+3.08*i) for i in range(5)]
    window_wall(-5.5, 16, 6.4, 2.43, 5.95, bays, walls, beams)
    for i in range(6):
        y = -7.77+3.08*i
        add_box("Truss", (0, y, 6.1), (11, .26, .6), beams)
        for side in (-1, 1):
            add_box("Column", (side*5.31, y, 2.9), (.38, .26, 5.8), beams)
            brace = add_box("Knee", (side*4.66, y, 5.14), (.21, .23, 2.08), beams)
            brace.rotation_euler.y = -side*.785
    add_box("Stage", (0, 6.07, .27), (10.18, 3.86, .54), birch, .36)
    for i in range(2):
        add_box("Step", (-2.68, 3.66+i*.32, .09*(i+1)), (2.1, .32, .18*(i+1)), ash)
    for i in range(13):
        x = (i-6)*.73
        height = 2.7 + .57*math.cos(i*.93)
        add_box("Baffle", (x, 7.86, 3.28), (.62, .26, height), (blue, sea, birch)[i%3], bevel=.038)
    for i in range(5):
        y = -6.23+3.08*i
        add_box("SideBaffle", (5.43, y, 3.67), (.14, 2.08, 2.59), sea if i%2 else blue)
        add_box("Wainscot", (-5.45, y, .84), (.10, 2.68, 1.68), birch)
    # Upholstered benches in two banks, with a cross aisle.
    for y in (-4.56, -3.36, -2.16, -.2, 1, 2.2):
        for x in (-2.51, 2.51):
            for dx in (-1.22, 1.22):
                add_box("Support", (x+dx, y, .22), (.105, .51, .44), beams)
            add_box("Bench", (x, y, .43), (3.17, .55, .09), birch, bevel=.018)
            add_box("Cushion", (x, y, .519), (3.08, .49, .09), blue, bevel=.033)
            back = add_box("Back", (x, y-.28, .74), (3.17, .088, .61), birch, bevel=.025)
            back.rotation_euler.x = .112
    add_box("Upright", (.36, 6, 1.19), (1.62, .45, 1.30), black, bevel=.034)
    add_box("Lid", (.36, 6, 1.87), (1.68, .5, .06), black, bevel=.012)
    add_box("Keyboard", (.36, 5.644, 1.26), (1.57, .29, .13), black)
    add_box("Naturals", (.36, 5.64, 1.34), (1.4, .26, .03), keys)
    for i in range(51):
        if i%7 not in (2, 6):
            add_box("Sharp", (-.31+.027*i, 5.69, 1.37), (.015, .15, .035), black)
    for x in (-.37, 1.09):
        drum("PianoLeg", (x, 5.58, .87), .035, .66, black)
        drum("Caster", (x, 5.58, .58), .046, .076, bronze)
    add_box("Stool", (.36, 5.01, .99), (.81, .38, .11), beams, bevel=.033)
    for x in (.05, .67):
        add_box("StoolLeg", (x, 5.01, .74), (.06, .32, .4), black)
    set_physical_sky(39, 256, strength=.59, sun_disc=False, turbidity=3.9)
    add_camera("Cam_r05", (.13, -5.92, 1.68), (-1.03, 4.2, 2.57), 19)
    return .28


# r06: A sealed service corridor. Only the luminous diffuser meshes emit light.
def build_r06():
    floor = stone("PolishedTerrazzo", (.23, .29, .33), .16, 3601, 5)
    wall = plaster("MineralPaint", (.64, .69, .72), 3602)
    metal = mat("Stainless", (.56, .61, .64), .26, .94)
    graphite = mat("Graphite", (.042, .053, .069), .33, .68)
    blue = mat("Enamel", (.052, .225, .315), .31)
    amber = mat("Marigold", (.95, .36, .033), .39)
    white = mat("Porcelain", (.83, .84, .79), .25)
    light = emissive_mat("Diffuser", (.82, .92, 1), 13)
    room(5.8, 18, 3.46, floor, wall, wall)
    for x in (-1.64, 1.64):
        add_box("InlaidLine", (x, 0, .002), (.075, 18, .004), amber)
    for i, y in enumerate((-7.55, -4.55, -1.55, 1.45, 4.45, 7.45)):
        x = .54 if i%2 else -.54
        add_box("Housing", (x, y, 3.395), (1.44, 1.08, .13), graphite)
        add_box("Panel", (x, y, 3.315), (1.31, .94, .03), light)
        for sign in (-1, 1):
            add_box("Buttress", (sign*2.68, y-1.21, 1.73), (.44, .32, 3.46), wall)
            add_box("KickPlate", (sign*2.66, y-1.21, .19), (.49, .35, .38), metal)
            add_box("Band", (sign*2.66, y-1.21, 1.27), (.49, .35, .13), amber)
            if (i + sign) % 3:
                add_box("LockerBody", (sign*2.635, y+.29, 1.19), (.53, 2.56, 2.38), graphite)
                for j in range(4):
                    v = y+.29+(j-1.5)*.635
                    add_box("Locker", (sign*2.35, v, 1.22), (.06, .616, 2.23),
                            blue if sign == -1 else white, bevel=.017)
                    add_box("Pull", (sign*2.295, v-.195, 1.19), (.052, .044, .24), metal)
                    for k in range(3):
                        add_box("Vent", (sign*2.315, v, 2.04-.066*k), (.012, .31, .024), graphite)
            else:
                add_box("Recess", (sign*2.86, y+.29, 1.32), (.08, 2.34, 2.64), graphite)
                for dy in (-.55, .55):
                    v = y+.29+dy
                    add_box("SlidingDoor", (sign*2.79, v, 1.28), (.065, 1.08, 2.56), metal)
                    add_box("Inset", (sign*2.75, v, 1.64), (.02, .53, .55), blue)
    for sign in (-1, 1):
        add_box("Duct", (sign*2.05, 0, 3.21), (.63, 18, .47), metal)
        add_box("EndDoor", (sign*.62, 8.91, 1.34), (1.22, .18, 2.68), blue)
        add_box("PushBar", (sign*.62, 8.78, 1.13), (1.07, .105, .08), metal)
        add_box("Skirt", (sign*.62, 8.809, .26), (1.21, .025, .51), metal)
    # Stainless instrument trolley pulled out of the right-hand recess.
    for dx, dy in product((-.32, .32), (-.55, .55)):
        x, y = 1.61+dx, -.86+dy
        add_rot_cylinder("Wheel", (x, y, .088), .085, .085, .052, graphite, (0, math.pi/2, 0), 16)
        drum("Upright", (x, y, .63), .026, 1.04, metal, 12)
    for z in (.23, .61, .99):
        add_box("Tray", (1.61, -.86, z), (.72, 1.19, .063), metal, bevel=.021)
    for y in (-1.16, -.66):
        add_box("Case", (1.64, y, 1.148), (.49, .41, .25), amber, bevel=.038)
        add_box("Lid", (1.64, y, 1.29), (.51, .43, .044), graphite, bevel=.014)
    set_physical_sky(1, 190, strength=.004, sun_disc=False)
    add_camera("Cam_r06", (-.92, -5.46, 1.59), (.53, 2.57, 1.45), 21)
    return -.45


# r07: Dusk espresso bar, a short run of windows opposite the counter.
def build_r07():
    tile = textured_mat("Mosaic", make_checker_textures(
        "Mosaic", (.24, .108, .066), (.56, .4, .25), .39, 3701, tiles=11), .55)
    wall = plaster("Oatmeal", (.67, .55, .42), 3702)
    cherry = wood("Cherry", (.29, .106, .043), 3703)
    tiles = textured_mat("GreenTiles", make_brick_textures(
        "GreenTiles", (.039, .213, .169), (.45, .44, .35), .23, 3704, rows=13, cols=7))
    gold = mat("BrushedGold", (.73, .47, .18), .29, .93)
    steel = mat("Nickel", (.55, .59, .62), .23, .94)
    black = mat("Charcoal", (.024, .032, .031), .43)
    cream = mat("China", (.83, .76, .62), .21)
    leather = mat("Cognac", (.37, .098, .043), .48)
    shade = mat("BottleGreen", (.024, .124, .087), .26)
    light = emissive_mat("Opal", (1, .58, .25), 7)
    room(8.8, 10, 3.64, tile, wall, wall, open_side=-1)
    window_wall(-4.4, 10, 3.64, 1.26, 2.61, [(-2.38, -.76), (.44, 2.06), (2.86, 4.04)], wall, cherry)
    add_box("Banquette", (-3.84, .64, .29), (1.07, 7.26, .58), cherry)
    for y in (-2, -.24, 1.52, 3.28):
        add_box("Seat", (-3.84, y, .58), (1.07, 1.73, .19), leather, bevel=.08)
        add_box("Pad", (-4.24, y, .94), (.26, 1.73, .56), leather, bevel=.089)
        drum("Base", (-2.91, y, .042), .32, .084, black)
        drum("Pedestal", (-2.91, y, .44), .058, .8, gold)
        drum("BistroTable", (-2.91, y, .861), .52, .065, cherry, 32)
        drum("Saucer", (-2.95, y, .906), .114, .025, cream)
        add_cylinder("Cup", (-2.95, y, .973), .05, .078, .11, cream, segments=16)
        drum("Coffee", (-2.95, y, 1.029), .067, .003, black, 16)
    add_box("Bar", (1.59, .62, .533), (1.21, 6, 1.066), tiles, .57)
    add_box("Countertop", (1.57, .62, 1.13), (1.48, 6.26, .13), cherry, bevel=.032)
    add_rot_cylinder("FootRail", (.75, .62, .24), .034, .034, 5.94, gold, (math.pi/2, 0, 0))
    for y in (-1.76, -.37, 1.02, 2.41):
        add_box("RailBracket", (.87, y, .24), (.24, .05, .05), gold)
        drum("StoolBase", (.24, y, .035), .26, .07, black)
        drum("StoolStem", (.24, y, .39), .051, .71, gold)
        drum("StoolSeat", (.24, y, .775), .278, .115, leather, 24)
    add_box("BackBar", (3.99, .64, .53), (.82, 7.45, 1.06), cherry)
    add_box("Splashback", (4.34, .64, 1.94), (.12, 7.45, 1.76), tiles)
    for z in (1.71, 2.32):
        add_box("Shelf", (4.065, .67, z), (.54, 6.94, .069), cherry)
        for i in range(16):
            y = -2.46+i*.402
            jar = (cream, shade, leather)[i%3]
            h = .23+.047*(i%4)
            drum("Canister", (4, y, z+.035+h/2), .117, h, jar, 12)
            drum("TinLid", (4, y, z+.052+h), .122, .034, gold, 12)
    add_box("EspressoMachine", (1.63, .69, 1.5), (.69, 1.47, .61), steel, bevel=.069)
    add_box("Fascia", (1.27, .69, 1.52), (.055, 1.22, .39), shade, bevel=.026)
    for i in range(6):
        drum("Cup", (1.52, .19+i*.2, 1.868), .074, .125, cream, 16)
    add_box("MenuFrame", (.12, 4.92, 2.19), (3.5, .16, 1.61), cherry)
    add_box("Slate", (.12, 4.82, 2.19), (3.36, .056, 1.46), black)
    for x in (-.93, .12, 1.17):
        add_box("Heading", (x, 4.785, 2.62), (.61, .015, .071), gold)
        for i in range(5):
            w = .36+.09*((i+round(3*x))%3)
            add_box("Chalk", (x-.35+w/2, 4.784, 2.37-.154*i), (w, .016, .027), cream)
            add_box("Price", (x+.31, 4.784, 2.37-.154*i), (.106, .016, .027), cream)
    for i, (x, y, z) in enumerate(((1.08, -1.54, 2.35), (1.08, .55, 2.58),
                                   (1.08, 2.64, 2.35), (-2.65, .58, 2.45))):
        drum("Cord", (x, y, (3.64+z)/2), .015, 3.64-z, black, 8)
        add_cylinder("Pendant", (x, y, z+.18), .36, .105, .34, shade, segments=28)
        drum("Trim", (x, y, z+.009), .368, .042, gold, 28)
        oval("Diffuser", (x, y, z-.024), (.26, .26, .086), light)
        add_point_lamp(f"Pendant_{i}", (x, y, z-.18), 59, (1, .59, .31), .047)
    set_physical_sky(3, 135, strength=.115, sun_disc=False, turbidity=2.8)
    add_camera("Cam_r07", (-1.84, -4.33, 1.61), (-.18, 1.17, 1.45), 19)
    return .34


SCENES = {
    "r01": build_r01,
    "r02": build_r02,
    "r03": build_r03,
    "r04": build_r04,
    "r05": build_r05,
    "r06": build_r06,
    "r07": build_r07,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=sorted(SCENES))
    parser.add_argument("--preview", action="store_true", help="Render both endpoints in Cycles")
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    OUT.mkdir(exist_ok=True)
    tempfile.tempdir = str(OUT)  # Keep even the exporter's temporary sky renders here.
    for name in args.only or SCENES:
        # Same factory bounce limits, Cycles device, AgX look and resolution as training.
        hero.clear_scene()
        exposure = SCENES[name]()
        finish_scene(name, exposure, args.preview)


if __name__ == "__main__":
    main()
