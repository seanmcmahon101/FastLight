"""Independent round 5 test scenes. Run with Blender 5.3 in background mode.

blender --background --python scenes/generate_round5_scenes.py -- --preview
Append --only v01 v04 to select scenes. All dimensions are metres, Z is up.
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
OUT = SCENES_DIR / "round5"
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
    scene.render.resolution_percentage = 50  # 1280 x 720 at half scale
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
    if sum(obj.type == 'CAMERA' for obj in scene.objects) != 1:
        raise ValueError("Expected one camera")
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
    print(f"[round5] {name} tris={counts[0]} lamps={counts[1]} tex={counts[2]} "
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


def shell(w, d, h, floor, walls, ceiling, open_sides=(), scale=.32):
    """Room centred on the origin. Leave selected side walls for the windows."""
    box("Floor", (0, 0, -.1), (w+.4, d+.4, .2), floor, scale)
    box("Ceiling", (0, 0, h+.1), (w+.4, d+.4, .2), ceiling)
    for s in (-1, 1):
        box("End", (0, s*(d/2+.1), h/2), (w+.4, .2, h), walls, .32)
        if s not in open_sides:
            box("Side", (s*(w/2+.1), 0, h/2), (.2, d, h), walls, .32)


def windows(x, depth, h, sill, head, bays, wall, trim):
    """Side wall with open apertures. Each bay gives the two jamb positions."""
    x += math.copysign(.1, x)
    box("Spandrel", (x, 0, sill/2), (.2, depth, sill), wall)
    box("Header", (x, 0, (head+h)/2), (.2, depth, h-head), wall)
    start = -depth/2
    mid = (sill+head)/2
    for lo, hi in bays:
        box("Pier", (x, (start+lo)/2, mid), (.2, lo-start, head-sill), wall)
        start = hi
        box("Sill", (x, (lo+hi)/2, sill), (.53, hi-lo+.12, .07), trim)
        for y in (lo+.035, (lo+hi)/2, hi-.035):
            box("Mullion", (x, y, mid), (.17, .07, head-sill), trim)
        box("Transom", (x, (lo+hi)/2, head-.26*(head-sill)), (.14, hi-lo, .06), trim)
    box("Pier", (x, (start+depth/2)/2, mid), (.2, depth/2-start, head-sill), wall)


def build_v01():
    """Hillside town square with a copper-roofed bandstand and gabled inns."""
    paving = stone("BlueGranite", (.29, .335, .385), .62, 5101, 7)
    base = stone("Dolomite", (.65, .615, .55), .67, 5102, 3)
    blue = wood("CornflowerPaint", (.089, .202, .43), 5103)
    pink = plaster("ShellPink", (.765, .421, .322), 5104)
    white = mat("MilkPaint", (.88, .86, .734), .57)
    copper = mat("OxidisedCopper", (.074, .275, .248), .52, .42)
    roof = mat("SlateRoof", (.061, .085, .14), .6)
    brass = mat("Finial", (.8, .53, .175), .27, .95)
    dark = mat("Window", (.029, .048, .07), .22)
    iron = mat("CastIron", (.056, .069, .082), .4, .83)
    box("Promenade", (0, 0, -.13), (42, 38, .26), paving, .29)
    # Stepped gables on the uphill side of the square.
    for i in range(6):
        x, y = -16+6*i, 8.3-1.3*(i%3)
        h = (6.7, 7.4, 6.1)[i%3]
        facade = pink if i%2 else white
        box("Inn", (x, y+3, h/2), (6, 6, h), facade, .3)
        box("Skirt", (x, y-.06, .36), (6, .12, .72), base)
        for j in range(4):
            box("Gable", (x, y+3, h+.235+j*.47), (5.8-j*1.45, 6, .47), facade)
            box("Cap", (x, y+3, h+.47+j*.47), (5.94-j*1.45, 6.22, .09), roof)
        disc("Oculus", (x, y-.03, h+.84), .39, .095, blue)
        disc("Inset", (x, y-.09, h+.84), .28, .045, dark)
        box("Door", (x, y-.138, 1.32), (1.48, .16, 2.64), blue)
        box("Hood", (x, y-.4, 2.73), (2, .94, .15), roof)
        for dx in (-1.97, 0, 1.97):
            for z in (1.86, h-1.56):
                if not dx and z < 3:
                    continue
                box("Casement", (x+dx, y-.046, z), (1.07, .095, 1.76), dark)
                box("Sash", (x+dx, y-.11, z), (.057, .05, 1.77), white)
                box("Sash", (x+dx, y-.117, z+.27), (1.08, .05, .061), white)
                box("Sill", (x+dx, y-.13, z-.91), (1.35, .34, .11), base)
                for s in (-1, 1):
                    box("Shutter", (x+dx+s*.73, y-.08, z), (.32, .115, 1.79), blue)
    for x in (-11, 10):
        box("RetainingWall", (x, -1, .52), (.55, 15, 1.04), base)
        box("Coping", (x, -1, 1.05), (.67, 15, .14), white)
    # The bandstand has an open stair on its south face.
    cx, cy = -1.3, 1.17
    for z, r1, r2, h, m in [(.34, 2.81, 2.81, .68, base), (.705, 2.88, 2.88, .11, blue),
                            (3.69, 3.26, 3.26, .18, white), (4.25, 3.34, .41, .96, copper),
                            (4.81, .39, .22, .19, blue), (5.08, .13, .057, .38, brass)]:
        obj = add_cylinder("Pavilion", (cx, cy, z), r1, r2, h, m, segments=8, smooth=False)
        obj.rotation_euler.z = math.pi/8
    oval("Finial", (cx, cy, 5.35), (.14, .14, .18), brass)
    for i in range(4):
        box("Stair", (cx, cy-3.68+i*.32, .091*(i+1)), (1.87, .33, .182*(i+1)), base)
    corners = [Vector((cx+2.59*math.sin(a*math.pi/4), cy-2.59*math.cos(a*math.pi/4), 0))
               for a in (i+.5 for i in range(8))]
    for i, p in enumerate(corners):
        q = corners[(i+1)%8]
        drum("Post", (*p.xy, 2.17), .089, 2.86, blue)
        for z, m in ((.94, white), (1.61, brass), (3.46, white)):
            drum("Collar", (*p.xy, z), .138, .23, m)
        for a, b in ((p, q), (q, p)):
            rod("Bracket", (*a.xy, 2.96), (*a.lerp(b, .31).xy, 3.61), .06, blue)
        if i != 7:
            for z in (.91, 1.57):
                rod("Rail", (*p.xy, z), (*q.xy, z), .052, blue)
            for j in range(1, 9):
                drum("Baluster", (*p.lerp(q, j/9).xy, 1.23), .026, .64, white, 8)
    for x, y in ((.97, -4.6), (3.32, -3.31), (5.67, -2.02), (8.02, -.73)):
        drum("Bollard", (x, y, .47), .1, .94, iron)
        drum("Band", (x, y, .85), .113, .062, brass)
        oval("Cap", (x, y, .95), (.125, .125, .105), iron)
    set_physical_sky(39, 229, strength=.3, sun_disc=True, turbidity=2.35)
    add_camera("v01", (3.83, -7.63, 1.61), (-.74, 1.16, 2.15), 23)
    return -3.21


def build_v02():
    """Open-air lido, viewed across the starting blocks towards the changing huts."""
    deck = stone("ShellAggregate", (.57, .536, .441), .52, 5201, 6)
    tile = textured_mat("PoolTile", make_checker_textures(
        "PoolTile", (.088, .381, .47), (.143, .5, .58), .3, 5202, tiles=12))
    concrete = plaster("IvoryRender", (.803, .804, .713), 5203)
    coral = wood("GuavaPaint", (.792, .167, .09), 5204, 6)
    white = mat("Float", (.87, .9, .89), .28)
    yellow = mat("Lemon", (.92, .678, .035), .37)
    teal = mat("Petrol", (.018, .145, .206), .28)
    steel = mat("Handrail", (.62, .67, .68), .24, .96)
    water = mat("ChlorinatedPool", (.025, .226, .294), .138, ior=1.33)
    box("Water", (0, 1, -.28), (12, 18, .24), water)
    for s in (-1, 1):
        box("EndDeck", (0, 1+s*12, -.22), (30, 6, .44), deck, .37)
        box("SideDeck", (s*10.5, 1, -.22), (9, 18, .44), deck, .37)
        box("Edge", (s*6.11, 1, .015), (.24, 18, .03), white)
        box("Edge", (0, 1+s*9.11, .015), (12.5, .24, .03), white)
        box("Boundary", (s*13.3, 1, 1.44), (.34, 29, 2.88), tile, .36)
        # Deep side canopies and integral benches.
        box("Sunshade", (s*10.61, 1, 3.19), (5.86, 22.5, .29), concrete)
        box("Lip", (s*7.68, 1, 3.18), (.07, 22.58, .31), teal)
        for i in range(7):
            y = -9.5+3.5*i
            box("Support", (s*8.36, y, 1.53), (.26, .34, 3.06), concrete)
            box("Corbel", (s*8.83, y, 2.66), (.21, .28, 1.44), concrete).rotation_euler.y = s*.79
            if i < 6:
                box("Seat", (s*10.25, y+1.75, .49), (.6, 3.42, .108), coral)
                for offset in (.52, 2.98):
                    box("Leg", (s*10.25, y+offset, .22), (.47, .14, .44), concrete)
    box("Cabana", (0, 14, 1.54), (27, 3, 3.08), concrete)
    box("Awning", (0, 12.53, 3.18), (27.46, 5.25, .22), teal)
    for i in range(-5, 6):
        x = i*2.29
        box("Booth", (x, 12.44, 1.15), (1.19, .15, 2.3), (coral, teal, yellow)[i%3])
        box("Pull", (x+.43, 12.31, 1.04), (.063, .13, .32), steel)
        for j in range(4):
            box("Vent", (x, 12.345, 1.8+j*.09), (.79, .07, .029), white)
        box("Partition", (x-1, 11.6, 1.52), (.16, 1.91, 3.04), tile)
    for x in (-4, -2, 0, 2, 4):
        rod("Rope", (x, -8, -.145), (x, 10, -.145), .018, teal)
        for j in range(36):
            y = -7.75+j*.5
            colour = coral if j < 4 or j >= 32 else (white, yellow)[j%2]
            rod("Float", (x, y-.204, -.142), (x, y+.204, -.142), .069, colour, 10)
    for x in range(-5, 6, 2):
        box("Block", (x, -8.42, .325), (.47, .52, .65), tile)
        box("Platform", (x, -8.36, .679), (.74, .75, .084), white, bevel=.024)
        box("Grip", (x, -8.36, .728), (.617, .64, .018), teal)
        for dx in (-.273, .273):
            rod("Handhold", (x+dx, -8.13, .64), (x+dx, -7.91, .26), .026, steel)
        rod("Bar", (x-.29, -7.91, .26), (x+.29, -7.91, .26), .026, steel)
    # Tall lifeguard chair on the far apron.
    for x in (-7.48, -6.6):
        for s in (-1, 1):
            rod("Ladder", (x, 5+s*.84, 0), (x, 5+s*.29, 2.42), .05, steel)
    for j in range(7):
        rod("Rung", (-7.48, 5.84-j*.061, .27*j), (-6.6, 5.84-j*.061, .27*j), .038, steel)
    box("HighSeat", (-7.04, 5, 1.94), (1, .99, .12), coral)
    box("Back", (-7.04, 5.37, 2.33), (1, .1, .68), coral)
    set_physical_sky(26, 105, strength=.45, sun_disc=False, turbidity=4.6)
    add_camera("v02", (6.88, -11.12, 1.65), (.25, .44, 1.07), 23)
    return -1.29


def build_v03():
    """Stepped noodle lane at night, with hanging lanterns and a bowl sign."""
    street = stone("Basalt", (.134, .122, .096), .335, 5301, 8)
    facade = plaster("Sagewash", (.357, .452, .363), 5302)
    timber = wood("CharredLarch", (.102, .046, .022), 5303, 7)
    tile = textured_mat("Brick", make_brick_textures(
        "BoneBrick", (.582, .477, .33), (.272, .25, .21), .61, 5304))
    black = mat("Wire", (.02, .022, .025), .42, .66)
    blue = mat("MidnightCloth", (.034, .052, .155), .87)
    vermilion = mat("Chilli", (.595, .052, .016), .45)
    paper = emissive_mat("Lantern", (1, .113, .029), 4.9)
    shop = emissive_mat("Shoji", (1, .6, .283), 1.86)
    sign = emissive_mat("Sign", (.48, .826, 1), 3.35)
    box("Lane", (0, 0, -.16), (15, 26, .32), street, .37)
    for k in range(6):
        box("Step", (0, 1.25+.37*k, .0825*(k+1)), (5.4, .37, .165*(k+1)), street)
    box("UpperLane", (0, 8.1, .495), (12, 9.63, .99), street, .37)
    for s in (-1, 1):
        for i, y in enumerate((-5.4, -1.1, 5.62, 9.92)):
            z = .99 if i >= 2 else 0
            x = s*(2.34+.25*((s+i+1)%3))
            h = 6.35+(i%3)*1.13
            box("House", (x+s*2.5, y, h/2), (5, 4.3, h), facade if i%2 else tile, .32)
            box("Eave", (x-s*.21, y, z+2.98), (.74, 4.27, .2), timber)
            box("Lintel", (x-s*.14, y, z+2.72), (.28, 4.27, .34), timber)
            for j in range(4):
                yy = y-1.56+1.03*j
                box("Screen", (x-s*.046, yy, z+1.42), (.107, .96, 2.06), shop if j != 3 else timber)
                box("Frame", (x-s*.13, yy-.51, z+1.32), (.16, .11, 2.64), timber)
                box("Slat", (x-s*.112, yy, z+1.42), (.037, .034, 2.06), timber)
                box("Loft", (x-s*.048, yy, z+4.37), (.12, .82, 1.41), blue)
                if j >= 2:
                    box("Curtain", (x-s*.61, yy, z+2.28), (.04, .983, .77), blue if i%2 else vermilion)
            for height in (.4, .92, 1.78, 2.38):
                box("Lattice", (x-s*.13, y-.529, z+height), (.06, 3.06, .059), timber)
            rod("Pole", (x-s*.61, y-.19, z+2.68), (x-s*.61, y+2.12, z+2.68), .04, black)
            for dy in (-1.41, 1.56):
                box("Stool", (x-s*.62, y+dy, z+.415), (.49, .49, .08), vermilion, bevel=.025)
                for a, b in product((-.16, .16), repeat=2):
                    drum("Leg", (x-s*.62+a, y+dy+b, z+.19), .036, .38, timber, 8)
        box("StairWall", (s*3.06, 2.26, 3.21), (.94, 2.42, 6.42), tile)
        rod("Rail", (s*2.29, .99, .91), (s*2.29, 3.69, 2.01), .046, black)
        for y, z in ((1.01, 0), (3.66, .99)):
            drum("Post", (s*2.29, y, z+.48), .044, .96, black)
    box("EndHouse", (1, 12.31, 4.5), (13, .44, 9), facade)
    box("Kitchen", (.63, 12.03, 2.32), (4.46, .19, 1.58), shop)
    for x in range(-2, 4):
        box("Batten", (x, 11.86, 2.33), (.11, .24, 2.66), timber)
    # Projecting circular restaurant sign with a luminous bowl and chopsticks.
    sx = 1.01
    disc("Enamel", (sx, -.28, 3.25), .716, .151, blue, 48)
    rod("Bracket", (sx, -.28, 3.47), (2.97, -.28, 3.47), .075, black)
    for j in range(6):
        box("Bowl", (sx, -.372, 3.21-j*.058), (.866-.012*j*j, .047, .058), sign)
    for j in (-1, 1):
        rod("Chopstick", (sx-.07+j*.064, -.38, 3.28), (sx+.22+j*.086, -.38, 3.69), .022, sign)
    for i, (y, z) in enumerate(((-3, 3.21), (.65, 3.34), (4.35, 4.26), (9.07, 4.24))):
        for s in (-1, 1):
            rod("Cable", (s*3, y, z+.44), (0, y, z), .015, black)
        for j in range(-2, 3):
            x, h = .719*j, z+.105*abs(j)-.29
            oval("Lantern", (x, y, h), (.184, .184, .27), paper, 16)
            for dz in (-.249, .249):
                drum("Cap", (x, y, h+dz), .114, .081, black)
            for dz in (-.145, 0, .145):
                drum("Rib", (x, y, h+dz), .188 if not dz else .16, .014, vermilion)
        add_point_lamp("Pool", ((-1)**i*.719, y, z-.72), 84, (1, .415, .169), .055)
    set_physical_sky(1, 174, strength=.012, sun_disc=False)
    add_camera("v03", (-.85, -5.81, 1.56), (.34, 2.17, 2.24), 21)
    return .06


def build_v04():
    """Dressmaker's atelier. Raking sunshine crosses the cutting table."""
    floor = wood("WashedMaple", (.571, .447, .308), 5401, 9)
    wall = plaster("Pistachio", (.461, .592, .383), 5402)
    table = wood("Beech", (.397, .212, .102), 5403)
    chalk = mat("Chalk", (.864, .838, .748), .76)
    canvas = mat("Calico", (.782, .628, .416), .92)
    lilac = mat("Heather", (.42, .263, .551), .84)
    red = mat("Raspberry", (.618, .037, .106), .66)
    pine = mat("Spruce", (.032, .142, .108), .84)
    ink = mat("Lacquer", (.022, .028, .025), .215, .27)
    metal = mat("Brass", (.671, .427, .167), .34, .94)
    cloth = (red, pine, lilac, chalk, canvas)
    shell(7.8, 7.2, 3.32, floor, wall, chalk, (-1,), .45)
    windows(-3.9, 7.2, 3.32, .67, 2.99, [(-3.14, -.49), (-.16, 2.23)], wall, chalk)
    box("Outside", (-12, 0, -.38), (16, 30, .24), wall)
    box("Fence", (-11, 0, .69), (.16, 24, 1.6), table)
    for x in (-3.83, 3.83):
        box("Skirt", (x, 0, .11), (.12, 7.2, .22), chalk)
    box("Skirt", (0, 3.53, .11), (7.8, .12, .22), chalk)
    # Fabric rolls with visible cardboard cores, racked on the back wall.
    for x in (.03, 1.65, 3.27):
        box("Upright", (x, 3.085, 1.3), (.082, .96, 2.6), table)
    for k in range(5):
        z = .19+k*.59
        box("Shelf", (1.65, 3.08, z), (3.4, 1.02, .066), chalk)
        if k == 4:
            break
        for j in range(10):
            x = .236+.294*j+.15*(j//5)
            y = 2.49+.048*((k+j)%3)
            disc("Bolt", (x, y+.475, z+.173), .139, .95, cloth[(2*j+k)%5], 16)
            disc("Core", (x, y-.014, z+.173), .049, .035, table, 12)
            disc("Hole", (x, y-.034, z+.173), .029, .009, ink, 12)
    # Three cloth-covered tailoring forms with turned stands and waist tapes.
    for x, y, m, skirt, angle in [(-1.86, 2.53, canvas, red, -.24),
                                   (-.77, 1.93, chalk, lilac, .4),
                                   (2.13, .24, canvas, pine, -.53)]:
        drum("Base", (x, y, .037), .324, .074, ink, 32)
        drum("Foot", (x, y, .104), .154, .089, metal)
        drum("Stem", (x, y, .607), .028, 1.05, ink)
        for lo, hi, r1, r2, fabric in [(.59, .942, .392, .235, skirt), (.942, 1.12, .235, .153, skirt),
                                        (1.12, 1.345, .153, .236, m), (1.345, 1.46, .236, .218, m),
                                        (1.46, 1.535, .218, .084, m), (1.535, 1.64, .084, .077, m)]:
            obj = add_cylinder("Form", (x, y, (lo+hi)/2), r1, r2, hi-lo, fabric, segments=24)
            obj.scale.y = .74
            obj.rotation_euler.z = angle
        band = drum("Tape", (x, y, 1.119), .17, .051, ink)
        band.scale.y = .75
        band.rotation_euler.z = angle
        oval("Knob", (x, y, 1.673), (.062, .062, .061), metal)
    box("CuttingTable", (-.83, -.595, .854), (3.1, 1.46, .102), table, bevel=.019)
    for x, y in product((-2.16, .5), (-1.18, -.01)):
        box("Leg", (x, y, .401), (.106, .106, .802), pine)
    box("Pattern", (-1.55, -.67, .912), (1.22, .94, .012), chalk).rotation_euler.z = -.145
    box("Rule", (-1.47, -.71, .931), (1.23, .074, .018), table).rotation_euler.z = .31
    # Enamel sewing machine, handwheel, needle and thread.
    box("Bed", (.019, -.65, .951), (.932, .445, .09), ink, bevel=.03)
    box("Pillar", (.305, -.65, 1.18), (.214, .263, .455), ink, bevel=.067)
    box("Arm", (.029, -.65, 1.382), (.778, .246, .185), ink, bevel=.063)
    box("Head", (-.291, -.65, 1.29), (.182, .252, .246), ink, bevel=.054)
    drum("Needle", (-.29, -.654, 1.091), .013, .186, metal)
    rod("Wheel", (.378, -.65, 1.35), (.494, -.65, 1.35), .17, metal, 28)
    for i, (x, y, z) in enumerate(((.21, -.65, 1.476), (-.72, -.32, .906), (-.84, -.22, .915),
                                    (.42, -1.05, .906), (.245, -1.095, .906))):
        drum("Thread", (x, y, z+.074), .054, .134, cloth[i])
        for dz in (.009, .145):
            drum("Spool", (x, y, z+dz), .067, .018, canvas)
    for x, y in ((-1.25, .64), (1.18, -.63)):
        drum("Stool", (x, y, .55), .322, .11, red, 28)
        for j in range(3):
            a = j*math.tau/3
            rod("Foot", (x+.27*math.cos(a), y+.27*math.sin(a), 0),
                (x+.18*math.cos(a), y+.18*math.sin(a), .51), .037, table)
    set_physical_sky(18, 252, strength=.31, sun_disc=False, turbidity=2.63)
    add_sun_lamp("Evening", 18, 252, 8, (1, .742, .492))
    add_camera("v04", (2.16, -3.04, 1.61), (-.64, .96, 1.17), 19)
    return .14


def arc(name, x, y, z, radius, width, material, start=0, span=math.tau, segments=48):
    """Flat painted arc on a horizontal surface, wound upwards."""
    verts, faces = [], []
    for i in range(segments+1):
        a = start+span*i/segments
        for r in (radius-width/2, radius+width/2):
            verts.append((r*math.cos(a), r*math.sin(a), 0))
        if i:
            faces.append((2*i-2, 2*i-1, 2*i+1, 2*i))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    hero.apply_box_uv(mesh)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = (x, y, z)
    mesh.materials.append(material)
    bpy.context.collection.objects.link(obj)


def build_v05():
    """Double-height basketball hall with clerestories and retractable bleachers."""
    floor = wood("VarnishedPine", (.642, .38, .166), 5501, 13)
    wall = plaster("Mist", (.672, .744, .779), 5502)
    block = textured_mat("Block", make_brick_textures(
        "Block", (.308, .365, .41), (.53, .572, .582), .78, 5503, rows=7, cols=4))
    white = mat("Line", (.89, .884, .789), .47)
    blue = mat("Royal", (.024, .084, .378), .33)
    orange = mat("SafetyOrange", (.928, .176, .023), .46)
    steel = mat("Trusses", (.136, .17, .209), .44, .8)
    rubber = mat("Rubber", (.019, .019, .023), .67)
    ball = mat("Leather", (.532, .113, .029), .66)
    shell(18, 28, 8, floor, wall, white, (-1, 1), .315)
    for s in (-1, 1):
        windows(9*s, 28, 8, 3.31, 7.46, [(-13.49+4.6*j, -9.5+4.6*j) for j in range(6)], wall, steel)
        box("Masonry", (s*8.95, 0, 1.46), (.1, 28, 2.92), block, .46)
        box("Stripe", (s*8.87, 0, 2.96), (.072, 28, .187), orange)
        box("Sideline", (s*6.6, 0, .004), (.072, 24, .008), white)
        box("Baseline", (0, s*12, .004), (13.26, .072, .008), white)
        box("Key", (0, s*9.3, .002), (4.84, 5.32, .004), blue)
        arc("FreeThrow", 0, s*6.61, .011, 1.78, .071, white)
        arc("ThreePoint", 0, s*10.6, .011, 6.24, .072, white, math.pi if s == 1 else 0, math.pi)
        for x in (-2.42, 2.42):
            box("KeyLine", (x, s*9.31, .005), (.062, 5.38, .01), white)
        box("FoulLine", (0, s*6.61, .005), (4.9, .069, .01), white)
        for j in range(-4, 5):
            box("WallPad", (j*.82, s*13.83, 1.17), (.805, .29, 2.26), blue, bevel=.044)
        for x in (-.703, .703):
            for h in (3.28, 5.1):
                rod("HoopSupport", (x, s*13.97, h), (x, s*11.04, 3.58), .055, steel)
        box("Backboard", (0, s*11, 3.51), (1.86, .124, 1.16), white)
        for x in (-.32, .32):
            box("Target", (x, s*10.93, 3.34), (.051, .025, .52), orange)
        for h in (3.08, 3.6):
            box("Target", (0, s*10.93, h), (.69, .025, .051), orange)
        box("Bracket", (0, s*10.834, 3.05), (.16, .22, .07), orange)
        for j in range(20):
            def rim(k, r, h):
                a = k*math.tau/20
                return (r*math.cos(a), s*10.51+r*math.sin(a), h)
            rod("Rim", rim(j, .236, 3.05), rim(j+1, .236, 3.05), .019, orange, 8)
            if j%2 == 0:
                for k in (-2, 2):
                    rod("Net", rim(j, .226, 3.04), rim(j+k, .141, 2.65), .006, white, 6)
    arc("Centre", 0, 0, .012, 1.8, .07, blue)
    box("Halfway", (0, 0, .004), (13.15, .07, .008), blue)
    for i in range(7):
        y = (i-3)*4.6
        for z in (6.85, 7.88):
            box("Truss", (0, y, z), (18, .115, .17), steel)
        for j in range(12):
            x = -9+j*1.5
            rod("Web", (x, y, 6.85+j%2), (x+1.5, y, 7.85-j%2), .049, steel)
    for y in (-5.87, 3.04, 9.66):
        for j in range(4):
            x = 6.98+j*.538
            box("Tier", (x, y, .182*(j+1)), (.534, 6.22, .364*(j+1)), block)
            box("Seat", (x-.026, y, .364*(j+1)+.042), (.568, 6.24, .084), (orange, white)[j%2])
    for x, y in ((-3.47, 5.34), (-3.08, 5.15), (3.9, 8.8)):
        oval("Ball", (x, y, .122), (.122, .122, .122), ball, 24)
        for a in (0, HALF_PI):
            seam = disc("Seam", (x, y, .122), .123, .006, rubber, 40)
            seam.rotation_euler.z = a+.27
        drum("Seam", (x, y, .122), .123, .006, rubber, 40)
    set_physical_sky(37, 303, strength=.58, sun_disc=False, turbidity=3.75)
    add_camera("v05", (-6.14, .57, 1.58), (.41, 8, 2.52), 21)
    return .12


def build_v06():
    """Night metro concourse. Recessed light panels above a fan of fare gates."""
    floor = stone("GreenGabbro", (.084, .157, .144), .155, 5601, 4)
    walls = textured_mat("Subway", make_brick_textures(
        "Subway", (.733, .746, .663), (.41, .45, .394), .28, 5602, rows=11, cols=5))
    ceiling = plaster("Soffit", (.463, .47, .42), 5603)
    metal = mat("SatinSteel", (.482, .534, .535), .285, .94)
    dark = mat("Rubber", (.015, .031, .032), .37)
    lemon = mat("Chartreuse", (.669, .82, .035), .32)
    green = mat("PineEnamel", (.025, .164, .142), .26)
    white = mat("White", (.918, .92, .857), .41)
    glow = emissive_mat("LightBox", (.897, .97, 1), 10.5)
    shell(11.2, 25, 3.88, floor, walls, ceiling, scale=.293)
    for x in (-3.41, 0, 3.41):
        for y in (-10, -6, -2, 2, 6, 10):
            box("Recess", (x, y, 3.82), (.711, 3.38, .12), dark)
            box("Panel", (x, y, 3.747), (.548, 3.22, .035), glow)
            for i in (-1, 1):
                box("Baffle", (x, y+i*.55, 3.705), (.66, .039, .067), metal)
    for s in (-1, 1):
        box("Stripe", (s*5.576, 0, 1.665), (.064, 25, .44), green)
        box("Trim", (s*5.573, 0, 1.384), (.069, 25, .074), lemon)
        box("Kick", (s*5.56, 0, .137), (.08, 25, .274), metal)
        for y in (-7.6, 2.43, 9.2):
            x = s*3.94
            drum("Column", (x, y, 1.93), .398, 3.86, white, 32)
            for z, h, m in ((.284, .568, metal), (1.704, .32, green), (1.48, .082, lemon), (3.7, .36, metal)):
                drum("Wrap", (x, y, z), .412, h, m, 32)
    # Wide centre aisle and two banks of ticket barriers.
    for x in (-5.05, -3.79, -2.53, -1.27, 1.27, 2.53, 3.79, 5.05):
        y = -1.44+.31*abs(x)
        box("Plinth", (x, y, .09), (.344, 1.683, .18), dark, bevel=.042)
        box("Gate", (x, y, .565), (.419, 1.794, .88), metal, bevel=.104)
        box("Cap", (x, y, 1.016), (.432, 1.79, .132), green, bevel=.054)
        box("Reader", (x, y-.562, 1.094), (.29, .38, .023), dark, bevel=.009)
        drum("Touch", (x, y-.58, 1.115), .096, .024, lemon)
        disc("Badge", (x, y-.899, .756), .123, .031, dark)
        for s in (-1, 1):
            rod("Chevron", (x+s*.071, y-.922, .723), (x, y-.922, .796), .017, lemon, 8)
        if abs(x) > 1.3:
            dx = -math.copysign(1, x)
            box("Flap", (x+dx*.54, y, .708), (.69, .098, .507), lemon, bevel=.042)
    # Route markers lead around the central core towards the two exits.
    box("Core", (0, 9.718, 1.94), (4.67, 5.47, 3.88), walls, .36)
    for x, y, z, span in ((0, -1.1, 2.758, 5.14), (0, 6.915, 1.92, 4.27)):
        box("Wayfinding", (x, y, z), (span, .167, .917), dark)
        if y < 0:
            for dx in (-1.81, 1.81):
                drum("Hanger", (dx, y, 3.51), .036, .743, metal)
        for s in (-1, 1):
            cx = x+s*(span/2-.608)
            disc("Roundel", (cx, y-.098, z), .354, .047, lemon)
            box("Arrow", (cx, y-.135, z), (.467, .032, .074), dark)
            for dz in (-.18, .18):
                rod("Arrow", (cx+.023*s, y-.14, z+dz), (cx+.216*s, y-.14, z), .043, dark, 8)
            for k in range(3):
                box("Route", (x+.64*s, y-.094, z+.19-k*.19), (.94-.185*k, .038, .071), white)
    for x in (-3.91, 3.91):
        for dx in (-.528, .528):
            box("ExitDoor", (x+dx, 12.422, 1.31), (1.04, .151, 2.62), green)
            box("Push", (x+dx, 12.318, 1.097), (.927, .09, .13), metal)
    set_physical_sky(0, 132, strength=.003, sun_disc=False)
    add_camera("v06", (-1.81, -6.74, 1.58), (.66, 1.94, 1.54), 21)
    return -.53


def build_v07():
    """Dusk at a milliner's, with oval hat stands and ribboned felt hats."""
    floor = textured_mat("Carpet", make_checker_textures(
        "Carpet", (.236, .129, .168), (.194, .089, .125), .94, 5701, tiles=6), .32)
    wall = plaster("PowderBlue", (.358, .543, .619), 5702)
    woodwork = wood("DarkWalnut", (.132, .064, .035), 5703, 3)
    cream = mat("Bone", (.86, .774, .592), .43)
    brass = mat("Brass", (.825, .528, .209), .263, .96)
    felt = [mat("Merlot", (.317, .025, .052), .83), mat("Camel", (.639, .361, .156), .87),
            mat("Marine", (.023, .059, .137), .83), mat("Peony", (.683, .232, .244), .86),
            mat("DuckEgg", (.214, .521, .545), .85)]
    opal = emissive_mat("PleatedLamp", (1, .704, .415), 4.76)
    shell(7.2, 8, 3.52, floor, wall, cream, (1,), .45)
    windows(3.6, 8, 3.52, 1.34, 2.66, [(-2.46, -1.058), (.12, 1.52), (2.24, 3.49)], wall, cream)
    for x in (-3.53, 3.53):
        box("Panel", (x, 0, .49), (.136, 8, .98), woodwork)
        box("Bead", (x, 0, 1.01), (.18, 8, .063), brass)
    box("Panel", (0, 3.93, .49), (7.2, .137, .98), woodwork)

    def hat(x, y, z, i, stand):
        fabric, ribbon = felt[i%5], felt[(i+2)%5] if i%3 else cream
        drum("Foot", (x, y, z+.026), .137, .052, woodwork)
        drum("Stand", (x, y, z+stand/2), .021, stand, brass)
        oval("Block", (x, y, z+stand), (.107, .124, .136), cream)
        h = z+stand+.047
        brim = .205+.039*(i%3)
        oval("Brim", (x, y, h), (brim, brim*1.065, .018), fabric, 20)
        add_cylinder("Crown", (x, y, h+.076), .139, .119, .15, fabric, segments=24)
        oval("Top", (x, y, h+.144), (.12, .12, .06 if i%2 else .026), fabric, 16)
        drum("Ribbon", (x, y, h+.042), .138, .05, ribbon, 24)
        for s in (-1, 1):
            oval("Bow", (x+.036*s, y-.136, h+.046), (.043, .019, .035), ribbon, 8)

    for x in (-2.35, -.31, 1.73):
        box("DisplayBack", (x, 3.78, 1.603), (1.963, .208, 3.17), cream)
        for dx in (-.948, .948):
            box("Stile", (x+dx, 3.49, 1.613), (.102, .716, 3.22), woodwork)
        for j in range(4):
            z = .677+.819*j
            box("Shelf", (x, 3.441, z), (1.85, .678, .074), woodwork)
            if j < 3:
                for k in (-1, 1):
                    hat(x+.411*k, 3.4, z+.037, int(x*4)+2*j+k, .328)
        box("Drawer", (x, 3.438, .348), (1.782, .645, .606), woodwork)
        for dx in (-.457, .457):
            disc("Pull", (x+dx, 3.092, .38), .048, .082, brass, 16)
    # Staggered display drums and hatboxes.
    for i, (x, y, h, r) in enumerate([(-1.33, -.86, .78, .634), (-.58, .13, 1.054, .51),
                                       (-1.58, .72, 1.215, .52), (2.624, .638, .804, .628)]):
        drum("Plinth", (x, y, h/2), r-.04, h, cream, 36)
        drum("Foot", (x, y, .065), r-.022, .13, brass, 36)
        drum("Top", (x, y, h), r, .082, woodwork, 40)
        hat(x, y, h+.041, i+2, .376)
        if r > .6:
            drum("Box", (x+.337, y-.228, h+.156), .195, .23, felt[i])
            drum("Lid", (x+.337, y-.228, h+.283), .204, .045, cream)
    box("Counter", (-2.978, .06, .507), (1.07, 4.44, 1.014), woodwork)
    box("Top", (-2.978, .06, 1.065), (1.161, 4.58, .103), cream, bevel=.03)
    for j in range(4):
        for k in range(1+j%3):
            drum("Hatbox", (-3, -.98+j*.862, 1.235+.252*k), .269, .237, felt[(j+k)%5], 24)
            drum("Lid", (-3, -.98+j*.862, 1.348+.252*k), .28, .043, cream, 24)
    for x, y, z in ((-1.24, -.65, 2.47), (.49, 2.26, 2.557), (1.913, -1.254, 2.6)):
        drum("Cord", (x, y, (z+3.52)/2), .016, 3.52-z, woodwork)
        add_cylinder("Shade", (x, y, z), .331, .189, .398, opal, segments=24, smooth=False)
        for dz, r in ((-.2, .334), (.2, .195)):
            drum("Binding", (x, y, z+dz), r, .028, brass, 24)
        add_point_lamp("Pendant", (x, y, z-.312), 75, (1, .635, .354), .049)
    set_physical_sky(3, 120, strength=.137, sun_disc=False, turbidity=3.14)
    add_camera("v07", (.736, -3.539, 1.569), (-.206, 1.23, 1.49), 19)
    return .48


SCENES = {
    "v01": build_v01,
    "v02": build_v02,
    "v03": build_v03,
    "v04": build_v04,
    "v05": build_v05,
    "v06": build_v06,
    "v07": build_v07,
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
