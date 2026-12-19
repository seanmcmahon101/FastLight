"""Independent round 4 test scenes. Run with Blender 5.3 in background mode.

blender --background --python scenes/generate_round4_scenes.py -- --preview
Append --only u01 u04 to select scenes. All dimensions are metres, Z is up.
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
OUT = SCENES_DIR / "round4"
sys.dont_write_bytecode = True
sys.path[:0] = [str(SCENES_DIR), str(SCENES_DIR.parent)]

from generate_training_scenes import (
    add_box as hero_box, add_camera, add_cylinder, add_point_lamp, add_rot_cylinder,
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
    original_frame = scene.frame_current
    try:
        for frame in (0, camera_path.NUM_FRAMES - 1):
            scene.frame_set(frame)
            if frame:
                eye, forward = poses[frame]
                cam.location = eye
                cam.rotation_euler = forward.to_track_quat("-Z", "Y").to_euler()
            scene.render.filepath = str(folder / f"{name}_f{frame:02d}.png")
            bpy.ops.render.render(write_still=True)
    finally:
        scene.frame_set(original_frame)
        cam.matrix_world = base
        scene.render.resolution_percentage = 100


def finish_scene(name, exposure, preview):
    scene = bpy.context.scene
    scene.view_settings.exposure = exposure
    scene.name = name
    for obj in scene.objects:
        if obj.type != "CAMERA":
            obj.name = f"{name}_{obj.name}"
        obj.data.name = obj.name
    poses = list(camera_poses(scene))
    check_camera(name, scene, poses)
    bpy.context.preferences.filepaths.save_version = 0
    # Keep Blender from writing file-browser thumbnails outside the output tree.
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / f"{name}.blend"))
    fl = export_current_scene(OUT / name, bake_sky=True)
    counts = fl.num_triangles, len(fl.lights), len(fl.textures)
    print(f"[round4] {name} tris={counts[0]} lamps={counts[1]} tex={counts[2]} "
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


def box(name, centre, size, material, uv_scale=.5, bevel=0):
    obj = hero_box(name, centre, size, material, uv_scale=uv_scale)
    if bevel:
        # Use a circular profile for the rounded edges.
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


HALF_PI = math.pi / 2


def disc(name, centre, radius, depth, material, sides=32):
    """A round face parallel to the XZ plane."""
    return add_rot_cylinder(name, centre, radius, radius, depth, material, (HALF_PI, 0, 0), sides)


def rod(name, a, b, radius, material, sides=10):
    delta = Vector(b) - Vector(a)
    obj = drum(name, (Vector(a) + Vector(b)) / 2, radius, delta.length, material, sides)
    obj.rotation_euler = delta.to_track_quat("Z", "Y").to_euler()
    return obj


def shell(w, d, h, floor, walls, ceiling, floor_uv=.32):
    """Interior with the west wall left for the window assembly."""
    box("Floor", (0, 0, -.1), (w+.4, d+.4, .2), floor, floor_uv)
    box("Ceiling", (0, 0, h+.1), (w+.4, d+.4, .2), ceiling)
    for s in (-1, 1):
        box("End", (0, s*(d/2+.1), h/2), (w+.4, .2, h), walls, .32)
    box("East", (w/2+.1, 0, h/2), (.2, d, h), walls, .32)


def windows(x, d, h, sill, head, centres, width, walls, trim):
    """Solid reveals around open apertures. Centres run south to north."""
    box("Apron", (x-.1, 0, sill/2), (.2, d, sill), walls)
    box("Header", (x-.1, 0, (head+h)/2), (.2, d, h-head), walls)
    start = -d/2
    mid = (sill+head)/2
    for y in centres:
        end = y-width/2
        box("Pier", (x-.1, (start+end)/2, mid), (.2, end-start, head-sill), walls)
        start = y+width/2
        box("Ledge", (x, y, sill), (.48, width+.18, .075), trim)
        for offset in (-width/2+.04, 0, width/2-.04):
            box("Mullion", (x-.07, y+offset, mid), (.13, .08, head-sill), trim)
        box("Rail", (x-.07, y, head-.42), (.12, width, .06), trim)
    box("Pier", (x-.1, (start+d/2)/2, mid), (.2, d/2-start, head-sill), walls)


def build_u01():
    """Station forecourt with a projecting clock bay and a covered entrance."""
    flags = stone("Pennant", (.32, .31, .30), .61, 4101)
    render = plaster("ButterYellow", (.78, .56, .285), 4102)
    paint = wood("OxBlood", (.285, .036, .054), 4103)
    ashlar = stone("Sandstone", (.67, .57, .45), .68, 4104, 3)
    iron = mat("PatinatedIron", (.059, .135, .119), .36, .66)
    zinc = mat("Zinc", (.31, .37, .39), .32, .93)
    ink = mat("Recess", (.024, .042, .064), .29)
    ivory = mat("Porcelain", (.94, .87, .65), .35)
    leather = mat("Saddle", (.45, .15, .039), .58)
    box("Square", (0, 0, -.12), (46, 45, .24), flags, .29)
    # The parcel depot closes the west side of the square during the orbit.
    for y, h in [(-1, 4.7), (6, 5.4), (13, 4.7), (20, 5.4)]:
        box("Depot", (-19, y, h/2), (5, 7, h), ashlar, .26)
        box("Coping", (-19, y, h), (5.4, 7.22, .21), iron)
        for dy in (-1.55, 1.55):
            box("Shutter", (-16.45, y+dy, 1.58), (.13, 2.52, 3.16), paint)
            box("Vent", (-16.45, y+dy, 3.83), (.14, 2.34, .48), ink)
    for x, y, w, h in [(-9, 10, 12, 6.25), (0, 9, 6, 8.45), (9, 10, 12, 6.25)]:
        box("Station", (x, y+2, h/2), (w, 4, h), render, .22)
        box("Plinth", (x, y-.07, .38), (w, .14, .76), ashlar, .38)
        for z, t, m in [(3.85, .15, ashlar), (h-.24, .21, ashlar), (h, .19, iron)]:
            box("Cornice", (x, y+2, z), (w+.24, 4.55, t), m)
        for a in (-1, 1):
            box("Quoin", (x+a*(w/2-.24), y-.08, h/2), (.46, .16, h), ashlar)
        if x:
            for i in range(5):
                u = x+(i-2)*2.15
                for z in (1.97, 4.91):
                    box("Sash", (u, y-.05, z), (1.35, .1, 1.68), paint)
                    box("Inset", (u, y-.12, z), (1.16, .05, 1.47), ink)
                    box("GlazingBar", (u, y-.16, z), (.062, .06, 1.47), ivory)
                    box("Transom", (u, y-.16, z+.23), (1.16, .06, .064), ivory)
                    box("Cill", (u, y-.14, z-.86), (1.54, .32, .12), ashlar)
    for i in range(4):
        x = (i-1.5)*1.13
        box("Door", (x, 8.78, 1.61), (1.115, .18, 3.22), paint)
        box("UpperPanel", (x, 8.676, 1.96), (.87, .04, 1.94), ink)
        box("PushPlate", (x, 8.64, 1.11), (.96, .04, .105), zinc)
        box("Kick", (x, 8.67, .15), (1, .04, .23), zinc)
    for y, r, m in [(8.88, 1.48, ashlar), (8.73, 1.25, iron), (8.62, 1.15, ivory)]:
        disc("Dial", (0, y, 5.99), r, .19, m, 48)
    for i in range(12):
        a = i*math.pi/6
        box("Hour", (math.sin(a), 8.51, 5.99+math.cos(a)), (.068, .036, .185), ink).rotation_euler.y = a
    for dx, dz in ((-.49, .29), (.72, .47)):
        rod("Hand", (0, 8.46, 5.99), (dx, 8.46, 5.99+dz), .047, ink)
    disc("Spindle", (0, 8.41, 5.99), .096, .08, paint)
    box("Awning", (0, 7.38, 3.61), (15.5, 3.2, .19), iron)
    box("Fascia", (0, 5.76, 3.61), (15.6, .14, .078), ivory)
    for x in (-7, -2.67, 2.67, 7):
        drum("Post", (x, 6.1, 1.75), .092, 3.5, iron)
        drum("Foot", (x, 6.1, .32), .16, .64, iron)
        for s in (-1, 1):
            rod("Knee", (x, 6.1, 2.56), (x+s, 6.1, 3.52), .048, iron)
    for x in (-5, 5):
        for dx in (-1, 1):
            box("BenchEnd", (x+dx, 2, .23), (.19, .62, .46), ashlar)
            box("BackSupport", (x+dx, 2.26, .69), (.09, .09, .66), iron)
        for i in range(4):
            box("Slat", (x, 1.75+.14*i, .5), (2.73, .126, .078), paint)
        for z in (.73, .915):
            box("Back", (x, 2.18, z), (2.73, .08, .154), paint)
        for z, w, m in ((.71, .85, leather), (1.025, .71, iron)):
            box("Suitcase", (x-.33, 1.94, z), (w, .44, .31), m, bevel=.048)
            for dx in (-.22, .22):
                box("Strap", (x-.33+dx, 1.94, z), (.046, .446, .32), zinc, bevel=.012)
    for x in (-3.12, -1.93):
        box("Leg", (x, 4, .94), (.074, .09, 1.88), iron)
    box("Timetable", (-2.525, 4, 1.68), (1.44, .15, 1.1), iron)
    for i in range(7):
        for x, w in [(-3, .21), (-2.52, .58), (-2.05, .18)]:
            box("Service", (x, 3.92, 2.06-.125*i), (w, .018, .043), ivory if i else leather)
    set_physical_sky(41, 218, strength=.30, sun_disc=True, turbidity=2.45)
    add_camera("u01", (3.35, -5.05, 1.63), (-.28, 6.32, 2.91), 22)
    return -3.2


def build_u02():
    """The end of a fish quay, with two moored launches and a breakwater."""
    granite = stone("Quay", (.28, .32, .34), .71, 4201, 4)
    siding = wood("Pumpkin", (.62, .185, .045), 4202, 7)
    concrete = plaster("Cement", (.44, .42, .37), 4203)
    navy = mat("Marine", (.018, .065, .16), .26)
    rope = mat("Hemp", (.54, .43, .24), .82)
    snow = mat("Salt", (.84, .87, .82), .42)
    rubber = mat("Rubber", (.023, .025, .026), .67)
    sea = mat("Sound", (.021, .107, .137), .135, ior=1.33)
    red = mat("Rescue", (.83, .06, .018), .35)
    box("Sea", (0, 0, -1.32), (200, 200, .24), sea)
    box("Wharf", (-7, 0, -1), (16, 33, 2), granite, .265)
    box("Edge", (.82, 0, .067), (.36, 33, .134), concrete)
    for i in range(4):
        y = -6+6*i
        box("BoatShed", (-6, y, 2.46), (4, 5.98, 4.92), siding if i%2 else concrete)
        box("LoadingDoor", (-3.93, y, 1.45), (.14, 3.88, 2.9), navy)
        for j in range(6):
            box("DoorRib", (-3.84, y, .27+.45*j), (.065, 3.88, .067), snow)
        box("Eave", (-2.85, y, 3.5), (3.2, 6, .24), navy)
        for dy in (-2.62, 2.62):
            box("Timber", (-1.63, y+dy, 1.69), (.19, .19, 3.38), siding)
            rod("Brace", (-1.63, y+dy, 2.38), (-2.68, y+dy, 3.39), .078, snow)
        for j in (-1, 0, 1):
            box("Vent", (-3.97, y+1.5*j, 4.2), (.1, 1.16, .59), navy)
    for y in (-3, 2, 7, 12):
        drum("Mooring", (.39, y, .205), .156, .41, rubber)
        drum("Cap", (.39, y, .43), .237, .084, rubber)
        for z in (.12, .175, .23):
            drum("Coil", (.39, y, z), .19, .048, rope)
    for x, y, n in [(-2.28, -.8, 3), (-2.37, .22, 2), (-1.52, 4, 2), (-2.7, 6, 4)]:
        for i in range(n):
            z = .22+.45*i
            box("FishBox", (x, y, z), (.82, .96, .44), red if i%2 else navy, bevel=.032)
            box("Lip", (x, y, z+.17), (.88, 1, .076), rope)
            box("Grip", (x+.41, y, z+.04), (.024, .29, .07), rubber)
    for x, y, hull in [(3.33, 1.9, navy), (4.15, 10.3, red)]:
        oval("Keel", (x, y, -1.07), (1.44, 3.5, .81), hull, 28)
        oval("Gunwale", (x, y, -.68), (1.33, 3.19, .35), snow, 28)
        box("Wheelhouse", (x, y+.47, .016), (1.83, 2.39, 1.04), snow, bevel=.09)
        box("Visor", (x, y+.47, .76), (1.76, 2.27, .68), navy, bevel=.064)
        for dx, dy in product((-.84, .84), (-1.1, 0, 1.1)):
            box("Stanchion", (x+dx, y+.47+dy, .8), (.1, .11, .75), snow)
        box("CabinRoof", (x, y+.47, 1.18), (2.1, 2.58, .176), hull, bevel=.046)
        drum("Mast", (x, y+.9, 2.58), .056, 2.67, snow)
        box("Yard", (x, y+.9, 3.1), (1.92, .08, .09), snow)
        drum("Beacon", (x, y+.9, 3.99), .105, .17, red)
        for s in (-1, 1):
            rod("Stay", (x+s, y+.9, 1.25), (x, y+.9, 3.82), .013, rope)
            oval("Buoy", (x-1.37, y+s, -.71), (.18, .18, .37), red)
        rod("Painter", (.4, y, .24), (x-1, y-1.48, -.46), .028, rope)
    box("Mole", (5, 26, -.33), (55, 3, 2.64), concrete)
    for i in range(4):
        add_cylinder("Tower", (4, 26, 2+i*2), 1.68-.19*i, 1.49-.19*i, 2,
                     snow if i%2 else red, segments=24)
    for z, r, h, m in [(9, 1.4, .24, navy), (9.82, .9, 1.4, navy), (10.6, 1.18, .23, red)]:
        drum("Lantern", (4, 26, z), r, h, m)
    set_physical_sky(24, 115, strength=.44, sun_disc=False, turbidity=4.4)
    add_camera("u02", (-.88, -5.57, 1.58), (1.34, 3.3, 1.29), 21)
    return -1.37


def build_u03():
    """An Art Deco cinema on a broad night street, seen from across the road."""
    asphalt = plaster("Asphalt", (.073, .071, .092), 4301)
    sidewalk = stone("Sidewalk", (.29, .261, .269), .36, 4302)
    lilac = plaster("Lilac", (.48, .375, .48), 4303)
    brick = textured_mat("Coal", make_brick_textures(
        "Coal", (.14, .13, .18), (.22, .21, .23), .76, 4304))
    plum = mat("Aubergine", (.11, .018, .075), .29)
    chrome = mat("Chrome", (.54, .55, .62), .24, .95)
    gold = mat("Mustard", (.81, .39, .06), .52)
    black = mat("Black", (.019, .018, .032), .38)
    rose = emissive_mat("Neon", (1, .045, .18), 5.8)
    ice = emissive_mat("Ice", (.135, .67, 1), 3.75)
    cream = emissive_mat("BoxOffice", (1, .64, .32), 2.25)
    box("Road", (0, 0, -.12), (70, 31, .24), asphalt)
    for y in (-6, 5):
        box("Pavement", (0, y, .075), (70, 4.6, .15), sidewalk, .34)
    for x in range(-22, 24, 4):
        box("Lane", (x, -.5, .004), (2, .115, .008), gold)
    box("Theatre", (0, 11, 4.5), (13, 7.4, 9), lilac)
    for s in (-1, 1):
        box("Wing", (s*5.25, 7, 4), (2.5, 1.16, 8), plum)
        for j in range(3):
            box("Fin", (s*(4.79+.46*j), 6.37, 5.28), (.123, .19, 4.77-.37*j), rose)
        box("PosterFrame", (s*5.25, 6.32, 1.83), (1.61, .21, 2.35), chrome)
        box("Poster", (s*5.25, 6.19, 1.83), (1.44, .066, 2.18), ice if s<0 else cream)
        disc("Eclipse", (s*5.25, 6.14, 2.16), .52, .047, plum)
        for j in range(5):
            box("Skyline", (s*5.25+.28*(j-2), 6.14, 1+.09*(j%3)), (.27, .04, .52+.18*(j%3)), black)
        for j in range(3):
            x = s*(1.43+j*.94)
            box("Entry", (x, 7.2, 1.6), (.93, .2, 2.9), plum)
            box("Lite", (x, 7.08, 1.94), (.72, .055, 1.74), black)
            box("Push", (x, 7.02, 1.22), (.81, .07, .092), chrome)
        box("Arcade", (s*14, 11.5, 5.5), (15, 7, 11), brick, .28)
        for j in range(6):
            x = s*(7.8+2.5*j)
            for z in (1.72, 5, 8.4):
                box("Recess", (x, 7.94, z), (1.74, .14, 2.05), cream if (j+z+s)%5<1 else black)
                box("Mullion", (x, 7.81, z), (.067, .14, 2.05), chrome)
                box("Sill", (x, 7.82, z-1.05), (2, .41, .11), lilac)
    box("Marquee", (0, 5.58, 3.84), (9.13, 3.44, 1.19), plum, bevel=.16)
    for z in (3.43, 4.23):
        box("Neon", (0, 5.55, z), (9.18, 3.52, .066), ice, bevel=.022)
    for j in range(-11, 12):
        disc("Chaser", (.36*j, 3.84, 3.83), .092, .08, cream, 12)
    # A crown of concentric stepped rays over the entrance.
    for i in range(-4, 5):
        a = i*.294
        rod("Sunburst", (0, 7.14, 4.55), (3.36*math.sin(a), 7.14, 4.55+3.36*math.cos(a)), .065, rose)
    disc("Medallion", (0, 7, 4.55), 1.28, .18, chrome)
    disc("Centre", (0, 6.87, 4.55), 1.08, .12, ice)
    for z, r, h, m in [(.68, .98, 1.06, plum), (1.27, 1.08, .12, chrome),
                        (1.97, .86, 1.29, cream), (2.94, .99, .66, plum)]:
        drum("Tickets", (0, 5.22, z), r, h, m, 32)
    for i in range(10):
        a = math.pi*i/5
        drum("Bar", (.86*math.cos(a), 5.22+.86*math.sin(a), 1.97), .035, 1.29, chrome)
    for s in (-1, 1):
        for x in (1.5, 2.6, 3.7):
            drum("Queue", (s*x, 3.52, .65), .042, 1, chrome)
            drum("Base", (s*x, 3.52, .2), .192, .1, black)
            oval("Knob", (s*x, 3.52, 1.15), (.082,)*3, gold)
        box("Tape", (s*2.6, 3.52, 1), (2.2, .04, .087), plum)
        add_point_lamp("Downlight", (s*2.5, 5.36, 3.01), 66, (1, .57, .33), .05)
        x = s*7.55
        drum("Standard", (x, 3.08, 2.42), .084, 4.55, black)
        rod("Outreach", (x, 3.08, 4.6), (x, 1.47, 4.6), .07, black)
        box("Housing", (x, 1.47, 4.51), (.48, .93, .22), black)
        box("Lens", (x, 1.47, 4.37), (.39, .83, .072), cream)
        add_point_lamp("Street", (x, 1.47, 4.21), 210, (.62, .73, 1), .06)
    set_physical_sky(1, 230, strength=.008, sun_disc=False)
    add_camera("u03", (-6.72, -4.34, 1.78), (.18, 5.21, 2.79), 23)
    return .12


def vessel(x, y, z, r, h, glaze, style):
    """Turn a closed ceramic shell with a recessed mouth and rounded shoulder."""
    outlines = (
        [(.48, 0), (.5, .08), (.84, .25), (1, .51), (.94, .66), (.43, .83), (.38, .98), (.45, 1)],
        [(.69, 0), (.72, .1), (.85, .2), (.97, .61), (1, 1)],
        [(.5, 0), (.56, .12), (.89, .36), (.95, .75), (.73, .91), (.71, 1)],
    )
    outside = outlines[style]
    profile = outside + [(u-.105, v) for u, v in reversed(outside[1:])]
    n = 20
    verts = [(r*u*math.cos(i*math.tau/n), r*u*math.sin(i*math.tau/n), h*v)
             for u, v in profile for i in range(n)]
    faces = [tuple(reversed(range(n)))]
    for j in range(0, len(verts)-n, n):
        for i in range(n):
            a, b = j+i, j+(i+1)%n
            faces.append((a, b, b+n, a+n))
    faces.append(tuple(range(len(verts)-n, len(verts))))
    mesh = bpy.data.meshes.new("Pot")
    mesh.from_pydata(verts, [], faces)
    for face in mesh.polygons:
        face.use_smooth = len(face.vertices) == 4
    hero.apply_box_uv(mesh)
    obj = bpy.data.objects.new("Pot", mesh)
    obj.location = (x, y, z)
    mesh.materials.append(glaze)
    bpy.context.collection.objects.link(obj)


def build_u04():
    """Potter's studio. Low western sun across the work tables and drying racks."""
    floor = wood("SmokedOak", (.245, .145, .088), 4401, 8)
    wall = plaster("Lime", (.72, .665, .574), 4402)
    pine = wood("Pine", (.54, .343, .19), 4403)
    milk = mat("Milk", (.88, .85, .79), .7)
    duck = mat("Celadon", (.248, .526, .43), .21)
    indigo = mat("Indigo", (.048, .086, .305), .18)
    clay = mat("Biscuit", (.57, .234, .138), .81)
    ash = mat("Ash", (.28, .26, .23), .47, .78)
    sage = mat("Sage", (.155, .235, .155), .54)
    glazes = [duck, clay, indigo, milk]
    shell(8, 9, 3.8, floor, wall, milk, .45)
    windows(-4, 9, 3.8, .85, 3.4, [-2.55, .27, 2.84], 2.1, wall, sage)
    for x in (-3.5, -.04, 3.5):
        box("Joist", (x, 0, 3.66), (.19, 9, .28), pine)
    for x in (-2.54, .08):
        for dx in (-1.17, 1.17):
            box("RackEnd", (x+dx, 4.1, 1.325), (.09, .62, 2.65), sage)
        for i in range(4):
            z = .22+i*.655
            box("Shelf", (x, 4.1, z-.035), (2.25, .63, .07), pine)
            for j in range(4):
                k = (i+2*j+int(x))%4
                if (i+j)%5 != 0:
                    vessel(x-.81+.54*j, 4.06, z, .155+.023*k, .235+.089*k,
                           glazes[(i+j)%4], (i+j)%3)
    for x, y, w, d in [(-1.02, 1.08, 3.06, 1.26), (3.34, 1.24, 1.13, 5.35)]:
        box("Slab", (x, y, .916), (w, d, .108), pine, bevel=.019)
        for a, b in product((-1, 1), repeat=2):
            box("Leg", (x+a*(w/2-.136), y+b*(d/2-.136), .431), (.125, .125, .862), sage)
        box("UnderShelf", (x, y, .2), (w-.29, d-.29, .075), pine)
    for x, y, r, h, m, style in [(-1.95, 1.17, .24, .61, indigo, 0), (-1.32, .96, .26, .22, duck, 1),
                                    (-.36, 1.29, .17, .45, clay, 2), (.08, .86, .14, .19, milk, 1)]:
        vessel(x, y, .97, r, h, m, style)
    for i in range(7):
        vessel(3.28, -1+i*.724, .97, .22, .36+.085*(i%4), clay, i%3)
    for i in range(3):
        z = 1.91+.43*i
        box("ToolRail", (3.93, 1.2, z), (.13, 4.7, .13), pine)
        for j in range(8):
            y = -.83+.55*j
            rod("Handle", (3.81, y, z+.026), (3.81, y, z-.19), .03, sage)
            box("Blade", (3.81, y, z-.25), (.038, .07+.03*(j%3), .126), ash)
    for x, y in [(1.68, -.81), (-2.92, -1.42)]:
        add_cylinder("Pedestal", (x, y, .32), .35, .225, .64, sage)
        drum("Tray", (x, y, .662), .476, .102, milk)
        drum("Wheel", (x, y, .741), .338, .06, ash)
        vessel(x, y, .771, .206, .31, clay, 2)
        drum("Seat", (x-.1, y-.83, .51), .282, .09, pine)
        for a in (0, 2.094, 4.189):
            dx, dy = math.cos(a), math.sin(a)
            rod("Stool", (x-.1+.258*dx, y-.83+.258*dy, .02),
                (x-.1+.164*dx, y-.83+.164*dy, .48), .031, ash)
    box("Door", (2.59, 4.46, 1.18), (1.43, .09, 2.36), sage)
    for z in (.65, 1.74):
        box("Panel", (2.59, 4.39, z), (1.13, .057, .912), pine)
    disc("Knob", (2.02, 4.3, 1.13), .058, .13, ash)
    set_physical_sky(20, 249, strength=.29, sun_disc=False, turbidity=2.8)
    add_sun_lamp("Evening", 20, 249, 7.4, (1, .695, .41))
    add_camera("u04", (-1.57, -3.88, 1.61), (.56, 1.5, 1.21), 19)
    return .12


def build_u05():
    """Daylit science classroom, viewed up the aisle towards a solar system diagram."""
    floor = textured_mat("Cork", make_checker_textures(
        "Cork", (.48, .384, .26), (.427, .316, .196), .54, 4501, tiles=6))
    wall = plaster("Apricot", (.86, .702, .54), 4502)
    birch = wood("Birch", (.717, .544, .32), 4503)
    chalk = mat("Chalk", (.89, .88, .78), .84)
    board = mat("Board", (.037, .113, .092), .83)
    steel = mat("Tube", (.34, .37, .38), .44, .84)
    orange = mat("Persimmon", (.79, .147, .039), .42)
    gum = mat("Gum", (.079, .072, .062), .61)
    sky = mat("Blue", (.052, .274, .607), .5)
    sun = mat("Sunflower", (.95, .572, .083), .58)
    shell(10, 12, 4.1, floor, wall, chalk)
    windows(-5, 12, 4.1, .83, 3.78, [-4.53, -1.51, 1.51, 4.53], 2.67, wall, chalk)
    for y in (-4.4, -1.38, 1.64, 4.66):
        box("Beam", (0, y, 3.89), (10, .26, .42), chalk)
    box("Frame", (0, 5.89, 1.93), (6.38, .21, 2.25), birch)
    box("Blackboard", (0, 5.76, 1.93), (6.21, .073, 2.07), board)
    box("Tray", (0, 5.64, .91), (6.36, .23, .071), steel)
    disc("Sun", (-2.76, 5.7, 1.97), .285, .04, sun)
    for i, r in enumerate((.055, .108, .124, .08, .266, .221, .166, .147)):
        x = -2.12+.677*i
        z = 1.96+.26*math.sin(i*2.45)
        disc("Planet", (x, 5.7, z), r, .04, (chalk, orange, sky, orange, sun, chalk, sky, sky)[i])
        if i==5:
            box("Ring", (x, 5.66, z), (.764, .027, .055), sun).rotation_euler.y = -.31
        for k in range(2):
            box("Label", (x, 5.71, 1.32-.079*k), (.37-.14*k, .021, .028), chalk)
    # A bank of coloured storage cubbies along the wall opposite the daylight.
    for j in range(9):
        y = -3.6+j
        box("Case", (4.62, y, .76), (.76, .995, 1.52), birch)
        for k in range(3):
            z = .31+.46*k
            box("Bin", (4.21, y, z), (.127, .89, .39), (sky, orange, sun)[(j+k)%3])
            box("Slot", (4.14, y, z+.054), (.021, .29, .061), gum)
    for x, y in product((-2.73, 1.87), (-3.38, -1.21, .96, 3.13)):
        box("Desk", (x, y, .761), (2.67, .84, .084), birch, bevel=.018)
        box("Apron", (x, y+.31, .618), (2.42, .067, .206), gum)
        for s in (-1, 1):
            for dy in (-.31, .31):
                box("Leg", (x+s*1.17, y+dy, .36), (.065, .065, .72), steel)
            u, v = x+s*.654, y-.682
            box("Seat", (u, v, .446), (.5, .48, .082), orange, bevel=.032)
            box("Back", (u, v-.235, .815), (.52, .072, .331), orange, bevel=.031)
            for a in (-.198, .198):
                rod("Post", (u+a, v-.213, .048), (u+a, v-.213, .833), .023, steel)
                rod("Foot", (u+a, v-.26, .03), (u+a, v+.253, .03), .025, steel)
                rod("Front", (u+a, v+.193, .03), (u+a, v+.193, .42), .023, steel)
            if s*x>0 or y>0:
                box("Notebook", (u, y, .826), (.32, .398, .046), sky if s<0 else chalk).rotation_euler.z = y*.092
                box("Pencil", (u+.26, y, .811), (.016, .21, .016), sun)
    box("DemoBench", (-1.19, 4.71, .47), (2.81, .88, .94), birch)
    box("Worktop", (-1.19, 4.71, .99), (2.94, .98, .1), gum)
    # Tabletop model with planets on inclined arms.
    drum("Stand", (-1.42, 4.68, 1.29), .044, .5, steel)
    oval("Star", (-1.42, 4.68, 1.56), (.2,)*3, sun, 20)
    for i, m in enumerate([chalk, sky, orange, gum]):
        a = i*2.42
        end = (-1.42+(.45+.16*i)*math.cos(a), 4.68+.39*math.sin(a), 1.37+.12*i)
        rod("Orbit", (-1.42, 4.68, 1.34), end, .016, steel)
        oval("Model", end, (.072+.012*i,)*3, m)
    set_physical_sky(36, 288, strength=.55, sun_disc=False, turbidity=4.5)
    add_camera("u05", (-.36, -5.17, 1.67), (-.58, 3.6, 1.35), 19)
    return .17


def build_u06():
    """Underground parking level. The only emitters are ceiling diffusers."""
    epoxy = stone("Resin", (.224, .244, .234), .185, 4601, 2)
    cement = plaster("Concrete", (.416, .415, .397), 4602)
    jade = mat("Jade", (.028, .293, .162), .42)
    white = mat("Line", (.83, .85, .78), .5)
    steel = mat("Steel", (.51, .53, .55), .25, .92)
    tyre = mat("Tyre", (.025, .027, .03), .73)
    dark = mat("SmokedEnamel", (.027, .043, .055), .156, .28)
    red = mat("Vermilion", (.539, .047, .019), .235, .39)
    silver = mat("Pewter", (.375, .412, .446), .243, .69)
    light = emissive_mat("Diffuser", (.88, .97, 1), 11.5)
    shell(19, 28, 3.47, epoxy, cement, cement, .19)
    box("West", (-9.6, 0, 1.74), (.2, 28, 3.48), cement)
    box("EndBand", (0, 13.98, 1.57), (19, .06, .87), jade)
    box("RampGate", (-1.2, 13.88, 1.36), (5.68, .18, 2.72), steel)
    for j in range(15):
        box("Shutter", (-1.2, 13.77, .15+j*.17), (5.66, .05, .046), dark)
    for s in (-1, 1):
        box("Band", (s*9.48, 0, 1.57), (.06, 28, .87), jade)
        for i in range(11):
            y = -13.5+2.7*i
            box("Bay", (s*6.18, y, .004), (5.22, .087, .008), white)
            if i%2:
                box("Pier", (s*3.95, y, 1.735), (.77, .65, 3.47), cement)
                box("Paint", (s*3.95, y, 1.58), (.78, .662, 1.23), jade)
                for z in (.26, .56, 2.06):
                    box("Stripe", (s*3.95, y, z), (.794, .68, .113), white)
                for dx in (-.34, .34):
                    drum("Guard", (s*3.95+dx, y-.48, .39), .081, .78, steel)
            if i<10:
                box("Stop", (s*8.17, y+1.35, .084), (.236, 1.78, .168), tyre, bevel=.034)
        for x in (1.46, 1.86):
            rod("Pipe", (s*x, -14, 2.821), (s*x, 14, 2.821), .088, red if x<1.5 else steel, 16)
    for i in range(5):
        y = -10.8+i*5.4
        box("Beam", (0, y, 3.21), (19, .69, .52), cement)
        for x in (-6.12, 0, 6.12):
            box("Reflector", (x, y+1.94, 3.35), (2.64, .48, .24), steel)
            box("Panel", (x, y+1.94, 3.212), (2.48, .37, .05), light)
    for y in (-5.4, 3.3, 10):
        box("Arrow", (0, y, .008), (.19, 1.61, .016), white)
        for s in (-1, 1):
            box("Arrowhead", (s*.289, y+.54, .011), (.185, .89, .016), white).rotation_euler.z = s*.785
    for s, y, paint in [(-1, -6.75, white), (1, -4.05, red), (-1, -1.35, silver),
                        (-1, 1.35, red), (1, 4.05, dark), (-1, 6.75, white), (1, 9.45, silver)]:
        x = s*6.22
        box("Body", (x, y, .671), (4.36, 1.81, .752), paint, bevel=.224)
        box("Cab", (x+.17*s, y, 1.188), (2.74, 1.674, .84), dark, bevel=.358)
        box("Roof", (x+.17*s, y, 1.587), (2.084, 1.15, .081), paint, bevel=.039)
        box("Grille", (x-2.18*s, y, .57), (.044, .94, .246), tyre)
        box("Bumper", (x-2.18*s, y, .385), (.106, 1.61, .11), steel, bevel=.041)
        box("Plate", (x-2.215*s, y, .561), (.023, .52, .118), white)
        for a in (-1, 1):
            box("Headlamp", (x-2.166*s, y+a*.606, .799), (.045, .418, .132), white, bevel=.019)
            box("Pillar", (x+.28*s, y+a*.832, 1.215), (.12, .05, .445), paint)
            oval("Mirror", (x-.87*s, y+a*.909, 1.104), (.088, .158, .078), paint)
            for b in (-1, 1):
                disc("Wheel", (x+b*1.38, y+a*.841, .349), .349, .226, tyre, 20)
                disc("Hub", (x+b*1.38, y+a*.959, .349), .228, .026, steel, 20)
                disc("Axle", (x+b*1.38, y+a*.984, .349), .086, .031, dark, 12)
    set_physical_sky(0, 180, strength=.003, sun_disc=False)
    add_camera("u06", (-2.38, -8.54, 1.54), (.67, 2.59, 1.22), 23)
    return -.32


def build_u07():
    """Dusk at a small record shop with freestanding browsing bins."""
    parquet = wood("Cherry", (.322, .11, .065), 4701, 8)
    wall = plaster("DustyPink", (.57, .308, .326), 4702)
    ply = wood("Plywood", (.549, .383, .234), 4703, 3)
    ebony = mat("Ebony", (.036, .026, .043), .48)
    vinyl = mat("Vinyl", (.017, .015, .022), .208)
    gold = mat("Champagne", (.71, .525, .339), .34, .94)
    biscuit = mat("Vanilla", (.92, .753, .505), .65)
    grape = mat("Grape", (.166, .061, .265), .61)
    coral = mat("Coral", (.79, .088, .112), .55)
    aqua = mat("Aqua", (.057, .454, .535), .52)
    covers = [grape, biscuit, coral, aqua, ebony]
    lamp = emissive_mat("Opaline", (1, .67, .391), 4.1)
    shell(7, 9, 3.55, parquet, wall, biscuit, .49)
    windows(-3.5, 9, 3.55, 1.48, 2.93, [-2.82, -.88, 1.06, 3], 1.32, wall, ebony)
    # Listening counter on the right with twin decks and a mixer.
    box("Counter", (2.18, 1.82, .51), (1.03, 4.01, 1.02), grape)
    for i in range(17):
        box("Flute", (1.646, -.09+i*.24, .53), (.048, .074, .968), ply)
    box("Top", (2.18, 1.82, 1.066), (1.24, 4.15, .092), ply, bevel=.022)
    for y in (.49, 1.72):
        box("Deck", (2.085, y, 1.176), (.69, .78, .128), ebony, bevel=.025)
        drum("Platter", (2.051, y, 1.27), .287, .067, gold, 32)
        drum("LP", (2.051, y, 1.309), .266, .012, vinyl, 32)
        drum("Label", (2.051, y, 1.32), .082, .012, coral)
        rod("Arm", (2.36, y+.3, 1.36), (2.16, y-.108, 1.34), .014, gold)
        drum("Pivot", (2.36, y+.3, 1.296), .045, .13, gold)
    box("Mixer", (2.09, 1.1, 1.185), (.68, .394, .146), ebony)
    for i, j in product(range(5), range(3)):
        drum("Dial", (1.87+.11*i, 1+.1*j, 1.288), .029, .062, biscuit)
    for x in (-2.74, -.67):
        for y in (-1.05, 1.75):
            box("Cabinet", (x, y, .45), (1.14, 1.86, .9), ply)
            box("Well", (x, y, .911), (1.09, 1.81, .04), ebony)
            for dx in (-.541, 0, .541):
                box("Divider", (x+dx, y, .99), (.043, 1.86, .242), ply)
            for k in range(4):
                v = y-.893+.45*k
                box("Fence", (x, v, .982), (1.12, .036, .182), ply)
                for s in (-1, 1):
                    u = x+.268*s
                    for j in range(9):
                        b = (j+int(3*x)+k+s)%5
                        box("Sleeve", (u, v+.061+.041*j, 1.092+.011*j),
                            (.396, .031, .399), covers[b]).rotation_euler.x = -.113
                    disc("Artwork", (u, v+.024, 1.181), .082, .017, covers[(k+s+2)%5], 16)
    for x in (-2.72, 2.73):
        box("Speaker", (x, 4.096, 1.16), (.91, .772, 2.32), ebony, bevel=.034)
        for z, r in [(.66, .341), (1.48, .31), (2.013, .135)]:
            disc("Rim", (x, 3.69, z), r, .073, gold)
            disc("Cone", (x, 3.64, z), r*.925, .051, vinyl)
            disc("DustCap", (x, 3.59, z), r*.31, .073, ebony)
    box("Display", (0, 4.415, 1.84), (4.18, .17, 2.95), ply)
    for j in range(3):
        z = 1.1+.83*j
        box("Rail", (0, 4.24, z-.34), (4.17, .19, .064), ebony)
        for i in range(5):
            x = (i-2)*.81
            box("Jacket", (x, 4.292, z), (.637, .066, .637), covers[(i+2*j)%5])
            disc("Single", (x, 4.24, z), .251, .036, vinyl)
            disc("Roundel", (x, 4.21, z), .093, .032, covers[(i+2*j+1)%5])
    for x, y, z in [(-1.51, -1.23, 2.62), (-1.52, 1.95, 2.63), (2.04, 1.13, 2.47)]:
        drum("Flex", (x, y, (3.55+z)/2), .016, 3.55-z, ebony, 10)
        drum("Socket", (x, y, z+.133), .104, .19, gold)
        oval("Opal", (x, y, z), (.26, .26, .185), lamp, 20)
        add_point_lamp("Warm", (x, y, z-.264), 56, (1, .612, .374), .043)
    set_physical_sky(4, 304, strength=.118, sun_disc=False, turbidity=2.7)
    add_camera("u07", (1.24, -3.94, 1.62), (-.294, 1.57, 1.4), 19)
    return .46


SCENES = {
    "u01": build_u01,
    "u02": build_u02,
    "u03": build_u03,
    "u04": build_u04,
    "u05": build_u05,
    "u06": build_u06,
    "u07": build_u07,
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
