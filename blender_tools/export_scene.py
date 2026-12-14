"""Blender 5.3 (bpy) to FastLightScene exporter.

Can be imported and called via `export_current_scene(output_dir)` or executed via CLI:
    blender --background scene.blend --python blender_tools/export_scene.py -- --out <dir>
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Ensure repository root is importable inside Blender's embedded Python
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from fastlight_rt.schema import (  # noqa: E402
    CameraDesc,
    EnvDesc,
    FastLightScene,
    InstanceDesc,
    LightDesc,
    MaterialDesc,
    TextureDesc,
)
from fastlight_rt.sky import sun_direction_from_blender  # noqa: E402


def _srgb_to_linear_np(arr: np.ndarray) -> np.ndarray:
    x = np.clip(arr, 0.0, 1.0)
    return np.where(
        x <= 0.04045,
        x / 12.92,
        np.power((x + 0.055) / 1.055, 2.4),
    ).astype(np.float32)


def _orthonormal_tangent_from_normal(n: np.ndarray) -> np.ndarray:
    sign = 1.0 if n[2] >= 0.0 else -1.0
    a = -1.0 / (sign + n[2])
    b = n[0] * n[1] * a
    t = np.array([1.0 + sign * n[0] * n[0] * a, sign * b, -sign * n[0]], dtype=np.float32)
    norm = float(np.linalg.norm(t))
    if norm > 1e-8:
        t = t / norm
    else:
        t = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    return np.array([t[0], t[1], t[2], 1.0], dtype=np.float32)


def _load_blender_image(
    img: Any,
    tex_cache: dict[str, int],
    textures: list[TextureDesc],
    force_linear: bool = False,
    fallback_rgba: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
) -> int:
    if img is None:
        return -1
    key = f"{img.name_full}::{int(force_linear)}"
    if key in tex_cache:
        return tex_cache[key]

    try:
        w, h = int(img.size[0]), int(img.size[1])
        if w == 0 or h == 0:
            img.reload()
            w, h = int(img.size[0]), int(img.size[1])
    except Exception:
        w, h = 0, 0

    if w <= 0 or h <= 0 or len(img.pixels) == 0:
        # Missing / unloaded image fallback (2x2 constant texture)
        data = np.tile(np.array(fallback_rgba, dtype=np.float32), (2, 2, 1))
        tex_idx = len(textures)
        textures.append(
            TextureDesc(
                name=getattr(img, "name", f"missing_{tex_idx}"),
                width=2,
                height=2,
                channels=4,
                colorspace="linear",
                data=data,
            )
        )
        tex_cache[key] = tex_idx
        return tex_idx

    raw = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(raw)
    # Blender stores pixels bottom-to-top; flip vertically so row 0 = top (v=1)
    arr = raw.reshape(h, w, 4)[::-1, :, :].copy()

    cs_name = getattr(getattr(img, "colorspace_settings", None), "name", "sRGB") or "sRGB"
    is_srgb = (not force_linear) and (cs_name.lower() in ("srgb", "gamma 2.2 encoded rec.709", ""))
    if is_srgb:
        arr[..., :3] = _srgb_to_linear_np(arr[..., :3])

    tex_idx = len(textures)
    textures.append(
        TextureDesc(
            name=img.name,
            width=w,
            height=h,
            channels=4,
            colorspace="linear",
            data=np.ascontiguousarray(arr, dtype=np.float32),
        )
    )
    tex_cache[key] = tex_idx
    return tex_idx


def _trace_scalar_or_tex(
    socket: Any,
    tex_cache: dict[str, int],
    textures: list[TextureDesc],
    default_val: float,
) -> tuple[float, int]:
    if socket is None:
        return float(default_val), -1
    if not socket.is_linked:
        val = socket.default_value
        if hasattr(val, "__len__"):
            return float(val[0]), -1
        return float(val), -1

    node = socket.links[0].from_node
    if node.bl_idname == "ShaderNodeTexImage" and node.image is not None:
        tid = _load_blender_image(node.image, tex_cache, textures, force_linear=True)
        return 1.0, tid
    if node.bl_idname == "ShaderNodeMath" and node.operation == "MULTIPLY":
        v0, t0 = _trace_scalar_or_tex(node.inputs[0], tex_cache, textures, 1.0)
        v1, t1 = _trace_scalar_or_tex(node.inputs[1], tex_cache, textures, 1.0)
        return v0 * v1, (t0 if t0 >= 0 else t1)
    if node.bl_idname == "ShaderNodeValToRGB":
        return float(default_val), -1
    val = getattr(socket, "default_value", default_val)
    if hasattr(val, "__len__"):
        return float(val[0]), -1
    return float(val), -1


def _trace_color_or_tex(
    socket: Any,
    tex_cache: dict[str, int],
    textures: list[TextureDesc],
    default_rgb: tuple[float, float, float] = (0.8, 0.8, 0.8),
) -> tuple[list[float], int]:
    if socket is None:
        return [float(default_rgb[0]), float(default_rgb[1]), float(default_rgb[2])], -1
    if not socket.is_linked:
        v = socket.default_value
        return [float(v[0]), float(v[1]), float(v[2])], -1

    node = socket.links[0].from_node
    if node.bl_idname == "ShaderNodeTexImage" and node.image is not None:
        tid = _load_blender_image(node.image, tex_cache, textures, force_linear=False)
        return [1.0, 1.0, 1.0], tid
    if node.bl_idname == "ShaderNodeMix" and getattr(node, "data_type", "") == "RGBA":
        # Follow Mix color multiply or dominant input
        btype = getattr(node, "blend_type", "MIX")
        a_in = node.inputs.get("A") or node.inputs[6]
        b_in = node.inputs.get("B") or node.inputs[7]
        c_a, t_a = _trace_color_or_tex(a_in, tex_cache, textures, default_rgb)
        c_b, t_b = _trace_color_or_tex(b_in, tex_cache, textures, (1.0, 1.0, 1.0))
        if btype == "MULTIPLY":
            return [c_a[0] * c_b[0], c_a[1] * c_b[1], c_a[2] * c_b[2]], (t_a if t_a >= 0 else t_b)
        fac = float(node.inputs[0].default_value) if not node.inputs[0].is_linked else 0.5
        col = [c_a[i] * (1.0 - fac) + c_b[i] * fac for i in range(3)]
        return col, (t_b if (t_b >= 0 and fac >= 0.5) else t_a)
    if node.bl_idname == "ShaderNodeHueSaturation":
        col_sock = node.inputs.get("Color")
        col, tid = _trace_color_or_tex(col_sock, tex_cache, textures, default_rgb)
        val_mul = float(node.inputs["Value"].default_value) if "Value" in node.inputs else 1.0
        return [c * val_mul for c in col], tid
    if node.bl_idname == "ShaderNodeRGB":
        v = node.outputs[0].default_value
        return [float(v[0]), float(v[1]), float(v[2])], -1
    v = getattr(socket, "default_value", default_rgb)
    if hasattr(v, "__len__") and len(v) >= 3:
        return [float(v[0]), float(v[1]), float(v[2])], -1
    return [float(default_rgb[0]), float(default_rgb[1]), float(default_rgb[2])], -1


def _trace_normal_map(
    socket: Any,
    tex_cache: dict[str, int],
    textures: list[TextureDesc],
) -> tuple[float, int]:
    if socket is None or not socket.is_linked:
        return 1.0, -1
    node = socket.links[0].from_node
    if node.bl_idname == "ShaderNodeNormalMap":
        strength = float(node.inputs["Strength"].default_value) if "Strength" in node.inputs else 1.0
        col_in = node.inputs.get("Color")
        if col_in is not None and col_in.is_linked:
            src = col_in.links[0].from_node
            if src.bl_idname == "ShaderNodeTexImage" and src.image is not None:
                tid = _load_blender_image(
                    src.image,
                    tex_cache,
                    textures,
                    force_linear=True,
                    fallback_rgba=(0.5, 0.5, 1.0, 1.0),
                )
                return strength, tid
    elif node.bl_idname == "ShaderNodeTexImage" and node.image is not None:
        tid = _load_blender_image(
            node.image,
            tex_cache,
            textures,
            force_linear=True,
            fallback_rgba=(0.5, 0.5, 1.0, 1.0),
        )
        return 1.0, tid
    return 1.0, -1


def _extract_material(
    mat: Any,
    tex_cache: dict[str, int],
    textures: list[TextureDesc],
) -> MaterialDesc:
    if mat is None or not getattr(mat, "use_nodes", False) or mat.node_tree is None:
        if mat is not None:
            dc = getattr(mat, "diffuse_color", (0.8, 0.8, 0.8, 1.0))
            return MaterialDesc(
                name=mat.name,
                base_color=[float(dc[0]), float(dc[1]), float(dc[2])],
                roughness=float(getattr(mat, "roughness", 0.5)),
                metallic=float(getattr(mat, "metallic", 0.0)),
            )
        return MaterialDesc(name="Default")

    nt = mat.node_tree
    out_node = None
    for n in nt.nodes:
        if n.bl_idname == "ShaderNodeOutputMaterial" and getattr(n, "is_active_output", True):
            out_node = n
            break
    if out_node is None:
        for n in nt.nodes:
            if n.bl_idname == "ShaderNodeOutputMaterial":
                out_node = n
                break
    if out_node is None or not out_node.inputs["Surface"].is_linked:
        return MaterialDesc(name=mat.name)

    shader = out_node.inputs["Surface"].links[0].from_node
    # Follow MixShader to dominant shader branch
    if shader.bl_idname == "ShaderNodeMixShader":
        fac = float(shader.inputs[0].default_value) if not shader.inputs[0].is_linked else 0.5
        s1 = shader.inputs[1].links[0].from_node if shader.inputs[1].is_linked else None
        s2 = shader.inputs[2].links[0].from_node if shader.inputs[2].is_linked else None
        shader = s2 if (s2 is not None and (fac >= 0.5 or s1 is None)) else (s1 or shader)

    if shader.bl_idname == "ShaderNodeEmission":
        em_col, em_tex = _trace_color_or_tex(shader.inputs.get("Color"), tex_cache, textures, (1.0, 1.0, 1.0))
        em_str, _ = _trace_scalar_or_tex(shader.inputs.get("Strength"), tex_cache, textures, 1.0)
        return MaterialDesc(
            name=mat.name,
            base_color=[0.0, 0.0, 0.0],
            roughness=1.0,
            emission=em_col,
            emission_strength=em_str,
            emission_tex=em_tex,
        )

    if shader.bl_idname == "ShaderNodeBsdfDiffuse":
        bc, bc_tex = _trace_color_or_tex(shader.inputs.get("Color"), tex_cache, textures, (0.8, 0.8, 0.8))
        rough, r_tex = _trace_scalar_or_tex(shader.inputs.get("Roughness"), tex_cache, textures, 1.0)
        n_str, n_tex = _trace_normal_map(shader.inputs.get("Normal"), tex_cache, textures)
        return MaterialDesc(
            name=mat.name,
            base_color=bc,
            roughness=max(rough, 0.85),
            ior=1.0,
            base_color_tex=bc_tex,
            roughness_tex=r_tex,
            normal_strength=n_str,
            normal_tex=n_tex,
        )

    if shader.bl_idname == "ShaderNodeBsdfPrincipled":
        bc, bc_tex = _trace_color_or_tex(shader.inputs.get("Base Color"), tex_cache, textures, (0.8, 0.8, 0.8))
        metallic, m_tex = _trace_scalar_or_tex(shader.inputs.get("Metallic"), tex_cache, textures, 0.0)
        rough, r_tex = _trace_scalar_or_tex(shader.inputs.get("Roughness"), tex_cache, textures, 0.5)
        ior, _ = _trace_scalar_or_tex(shader.inputs.get("IOR"), tex_cache, textures, 1.45)
        trans_sock = shader.inputs.get("Transmission Weight") or shader.inputs.get("Transmission")
        trans, _ = _trace_scalar_or_tex(trans_sock, tex_cache, textures, 0.0)
        em_col_sock = shader.inputs.get("Emission Color") or shader.inputs.get("Emission")
        em_col, em_tex = _trace_color_or_tex(em_col_sock, tex_cache, textures, (0.0, 0.0, 0.0))
        em_str, _ = _trace_scalar_or_tex(shader.inputs.get("Emission Strength"), tex_cache, textures, 0.0)
        n_str, n_tex = _trace_normal_map(shader.inputs.get("Normal"), tex_cache, textures)

        # Detect packed metallic-roughness texture if same texture feeds both G/B
        mr_tex = -1
        mr_packed = False
        if m_tex >= 0 and r_tex == m_tex:
            mr_tex = m_tex
            mr_packed = True
            m_tex = -1
            r_tex = -1

        return MaterialDesc(
            name=mat.name,
            base_color=bc,
            metallic=metallic,
            roughness=rough,
            ior=ior,
            transmission=trans,
            emission=em_col,
            emission_strength=em_str,
            normal_strength=n_str,
            base_color_tex=bc_tex,
            roughness_tex=r_tex,
            metallic_tex=m_tex,
            metallic_roughness_tex=mr_tex,
            mr_packed=mr_packed,
            normal_tex=n_tex,
            emission_tex=em_tex,
        )

    return MaterialDesc(name=mat.name)


def _extract_env(scene: Any) -> EnvDesc:
    world = scene.world
    if world is None or not getattr(world, "use_nodes", False) or world.node_tree is None:
        if world is not None:
            c = getattr(world, "color", (0.0, 0.0, 0.0))
            return EnvDesc(mode="constant", color=[float(c[0]), float(c[1]), float(c[2])], intensity=1.0)
        return EnvDesc(mode="constant", color=[0.0, 0.0, 0.0], intensity=1.0)

    nt = world.node_tree
    out_node = None
    for n in nt.nodes:
        if n.bl_idname == "ShaderNodeOutputWorld":
            out_node = n
            break
    if out_node is None or not out_node.inputs["Surface"].is_linked:
        return EnvDesc(mode="constant", color=[0.0, 0.0, 0.0], intensity=1.0)

    bg = out_node.inputs["Surface"].links[0].from_node
    if bg.bl_idname != "ShaderNodeBackground":
        return EnvDesc(mode="constant", color=[0.05, 0.05, 0.05], intensity=1.0)

    strength = float(bg.inputs["Strength"].default_value) if "Strength" in bg.inputs else 1.0
    col_sock = bg.inputs["Color"]
    if not col_sock.is_linked:
        c = col_sock.default_value
        return EnvDesc(mode="constant", color=[float(c[0]), float(c[1]), float(c[2])], intensity=strength)

    src = col_sock.links[0].from_node
    if src.bl_idname == "ShaderNodeTexSky":
        elev = float(getattr(src, "sun_elevation", math.radians(20.0)))
        rot = float(getattr(src, "sun_rotation", 0.0))
        sdir = sun_direction_from_blender(elev, rot)
        ga = float(getattr(src, "ground_albedo", 0.3))
        turb = float(getattr(src, "turbidity", 2.2))
        aerosol = float(getattr(src, "aerosol_density", 1.0))
        eff_turb = max(1.0, turb * aerosol) if hasattr(src, "aerosol_density") else turb
        return EnvDesc(
            mode="physical_sky",
            intensity=strength,
            sun_dir=[float(sdir[0]), float(sdir[1]), float(sdir[2])],
            sun_elevation_rad=elev,
            sun_azimuth_rad=rot,
            turbidity=eff_turb,
            ground_albedo=[ga, ga, ga],
            sky_intensity=1.0,
            sun_intensity=float(getattr(src, "sun_intensity", 1.0)),
            sun_disc=bool(getattr(src, "sun_disc", True)),
            sun_angular_diameter_rad=float(getattr(src, "sun_size", 0.009512)),
        )

    if src.bl_idname == "ShaderNodeTexEnvironment" and src.image is not None:
        img = src.image
        w, h = int(img.size[0]), int(img.size[1])
        if w > 0 and h > 0 and len(img.pixels) > 0:
            raw = np.empty(w * h * 4, dtype=np.float32)
            img.pixels.foreach_get(raw)
            env_map = np.ascontiguousarray(raw.reshape(h, w, 4)[::-1, :, :3], dtype=np.float32)
            return EnvDesc(
                mode="hdri",
                intensity=strength,
                hdri_width=w,
                hdri_height=h,
                env_map=env_map,
            )

    c = col_sock.default_value
    return EnvDesc(mode="constant", color=[float(c[0]), float(c[1]), float(c[2])], intensity=strength)


def _extract_camera(scene: Any) -> CameraDesc:
    r = scene.render
    scale = float(r.resolution_percentage) / 100.0
    width = max(int(round(r.resolution_x * scale)), 1)
    height = max(int(round(r.resolution_y * scale)), 1)
    exposure = float(scene.view_settings.exposure)

    cam_obj = scene.camera
    if cam_obj is None or cam_obj.type != "CAMERA":
        return CameraDesc.from_look_at(
            position=(0.0, -4.0, 1.5),
            target=(0.0, 0.0, 1.0),
            width=width,
            height=height,
            exposure=exposure,
        )

    from mathutils import Vector

    mw = cam_obj.matrix_world
    rot = mw.to_3x3()
    pos = mw.translation
    right = (rot @ Vector((1.0, 0.0, 0.0))).normalized()
    up = (rot @ Vector((0.0, 1.0, 0.0))).normalized()
    forward = (rot @ Vector((0.0, 0.0, -1.0))).normalized()

    cdata = cam_obj.data
    aspect = float(width) / max(float(height), 1.0)
    if cdata.sensor_fit == "VERTICAL":
        fov_y = 2.0 * math.atan(0.5 * cdata.sensor_height / max(cdata.lens, 1e-4))
    elif cdata.sensor_fit == "HORIZONTAL" or (cdata.sensor_fit == "AUTO" and aspect >= 1.0):
        fov_x = 2.0 * math.atan(0.5 * cdata.sensor_width / max(cdata.lens, 1e-4))
        fov_y = 2.0 * math.atan(math.tan(0.5 * fov_x) / aspect)
    else:
        fov_y = 2.0 * math.atan(0.5 * cdata.sensor_width / max(cdata.lens, 1e-4))

    return CameraDesc(
        position=[float(pos.x), float(pos.y), float(pos.z)],
        forward=[float(forward.x), float(forward.y), float(forward.z)],
        right=[float(right.x), float(right.y), float(right.z)],
        up=[float(up.x), float(up.y), float(up.z)],
        fov_y_rad=float(fov_y),
        width=width,
        height=height,
        near=float(getattr(cdata, "clip_start", 0.05)),
        far=float(getattr(cdata, "clip_end", 1000.0)),
        exposure=exposure,
    )


def export_current_scene(output_dir: str | Path, bake_sky: bool = True) -> FastLightScene:
    """Export the active Blender scene (depsgraph) to FastLightScene at output_dir.

    With bake_sky, a physical sky also carries Blender's own sky and sun disc,
    rendered by Cycles (blender_tools/bake_sky.py), so FastLight matches it exactly.
    """
    import bpy
    from mathutils import Vector

    depsgraph = bpy.context.evaluated_depsgraph_get()
    scene = bpy.context.scene

    materials: list[MaterialDesc] = [MaterialDesc(name="__Default")]
    mat_map: dict[str, int] = {}
    textures: list[TextureDesc] = []
    tex_cache: dict[str, int] = {}

    def get_mat_id(b_mat: Any) -> int:
        if b_mat is None:
            return 0
        key = b_mat.name_full
        if key in mat_map:
            return mat_map[key]
        mid = len(materials)
        materials.append(_extract_material(b_mat, tex_cache, textures))
        mat_map[key] = mid
        return mid

    all_pos: list[np.ndarray] = []
    all_norm: list[np.ndarray] = []
    all_tang: list[np.ndarray] = []
    all_uv: list[np.ndarray] = []
    all_idx: list[np.ndarray] = []
    all_tmat: list[np.ndarray] = []
    all_tobj: list[np.ndarray] = []
    instances: list[InstanceDesc] = []
    lights: list[LightDesc] = []

    v_offset = 0
    tri_offset = 0
    obj_id = 0

    for inst in depsgraph.object_instances:
        obj = inst.object
        if obj.type == "LIGHT" and not inst.is_instance:
            ld = obj.data
            mw = inst.matrix_world
            rot = mw.to_3x3()
            pos = mw.translation
            col = [float(ld.color[0]), float(ld.color[1]), float(ld.color[2])]
            if ld.type == "AREA":
                u_vec = rot @ Vector((1.0, 0.0, 0.0))
                v_vec = rot @ Vector((0.0, 1.0, 0.0))
                u_scale = max(u_vec.length, 1e-6)
                v_scale = max(v_vec.length, 1e-6)
                u_axis = u_vec / u_scale
                v_axis = v_vec / v_scale
                n_axis = (rot @ Vector((0.0, 0.0, -1.0))).normalized()
                sx = float(ld.size) * u_scale
                sy = float(ld.size_y if ld.shape in ("RECTANGLE", "ELLIPSE") else ld.size) * v_scale
                if ld.shape in ("DISK", "ELLIPSE"):
                    # Match disk/ellipse area (pi/4 * sx * sy) while keeping rectangle sampler
                    fac = math.sqrt(math.pi / 4.0)
                    sx *= fac
                    sy *= fac
                lights.append(
                    LightDesc(
                        light_type="AREA",
                        position=[float(pos.x), float(pos.y), float(pos.z)],
                        u_axis=[float(u_axis.x), float(u_axis.y), float(u_axis.z)],
                        v_axis=[float(v_axis.x), float(v_axis.y), float(v_axis.z)],
                        normal=[float(n_axis.x), float(n_axis.y), float(n_axis.z)],
                        size_x=sx,
                        size_y=sy,
                        color=col,
                        power=float(ld.energy),
                        two_sided=False,
                        name=obj.name,
                    )
                )
            elif ld.type == "SUN":
                # Blender SUN shines along local -Z => direction TO sun is local +Z
                to_sun = (rot @ Vector((0.0, 0.0, 1.0))).normalized()
                lights.append(
                    LightDesc(
                        light_type="SUN",
                        direction=[float(to_sun.x), float(to_sun.y), float(to_sun.z)],
                        angular_diameter_rad=float(ld.angle),
                        color=col,
                        irradiance=float(ld.energy),
                        name=obj.name,
                    )
                )
            elif ld.type == "POINT":
                lights.append(
                    LightDesc(
                        light_type="POINT",
                        position=[float(pos.x), float(pos.y), float(pos.z)],
                        radius=float(max(ld.shadow_soft_size, 1e-3)),
                        color=col,
                        power=float(ld.energy),
                        name=obj.name,
                    )
                )
            continue

        if obj.type not in ("MESH", "CURVE", "SURFACE", "FONT", "META"):
            continue

        mesh = None
        try:
            mesh = obj.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
            if mesh is None or len(mesh.polygons) == 0:
                continue

            # CRITICAL GUARD: calc_loop_triangles() MUST precede calc_tangents()
            mesh.calc_loop_triangles()
            num_lt = len(mesh.loop_triangles)
            if num_lt == 0:
                continue

            uv_layer = mesh.uv_layers.active
            has_uv = uv_layer is not None and len(uv_layer.data) == len(mesh.loops)
            has_tangents = False
            if has_uv:
                try:
                    mesh.calc_tangents(uvmap=uv_layer.name)
                    has_tangents = True
                except RuntimeError:
                    has_tangents = False

            mw = inst.matrix_world
            m3 = mw.to_3x3()
            det = float(m3.determinant())
            det_sign = -1.0 if det < 0.0 else 1.0
            try:
                norm_mat = np.array(m3.inverted_safe().transposed(), dtype=np.float32)
            except Exception:
                norm_mat = np.eye(3, dtype=np.float32)
            mw_np = np.array(mw, dtype=np.float32)
            m3_np = np.array(m3, dtype=np.float32)

            # Read raw vertex positions & transform to world
            n_verts = len(mesh.vertices)
            v_pos_local = np.empty(n_verts * 3, dtype=np.float32)
            mesh.vertices.foreach_get("co", v_pos_local)
            v_pos_local = v_pos_local.reshape(n_verts, 3)
            v_pos_world = v_pos_local @ m3_np.T + mw_np[:3, 3]

            # Corner normals (Blender 4.1+/5.x split corner normals)
            n_loops = len(mesh.loops)
            corner_normals = np.empty(n_loops * 3, dtype=np.float32)
            if hasattr(mesh, "corner_normals") and len(mesh.corner_normals) == n_loops:
                mesh.corner_normals.foreach_get("vector", corner_normals)
            else:
                mesh.loops.foreach_get("normal", corner_normals)
            corner_normals = corner_normals.reshape(n_loops, 3) @ norm_mat.T
            n_len = np.linalg.norm(corner_normals, axis=-1, keepdims=True)
            corner_normals = corner_normals / np.maximum(n_len, 1e-8)

            # Corner UVs
            if has_uv:
                corner_uvs = np.empty(n_loops * 2, dtype=np.float32)
                uv_layer.data.foreach_get("uv", corner_uvs)
                corner_uvs = corner_uvs.reshape(n_loops, 2)
            else:
                corner_uvs = np.zeros((n_loops, 2), dtype=np.float32)

            # Corner tangents (or orthonormal fallback when UV missing)
            if has_tangents:
                t_xyz = np.empty(n_loops * 3, dtype=np.float32)
                b_sign = np.empty(n_loops, dtype=np.float32)
                mesh.loops.foreach_get("tangent", t_xyz)
                mesh.loops.foreach_get("bitangent_sign", b_sign)
                t_xyz = t_xyz.reshape(n_loops, 3) @ m3_np.T
                # Gram-Schmidt orthonormalize against transformed normal
                dots = np.sum(t_xyz * corner_normals, axis=-1, keepdims=True)
                t_xyz = t_xyz - corner_normals * dots
                t_len = np.linalg.norm(t_xyz, axis=-1, keepdims=True)
                bad = (t_len[:, 0] < 1e-6)
                t_xyz = t_xyz / np.maximum(t_len, 1e-8)
                corner_tangents = np.concatenate([t_xyz, (b_sign * det_sign)[:, None]], axis=1).astype(np.float32)
                if np.any(bad):
                    for li in np.nonzero(bad)[0]:
                        corner_tangents[li] = _orthonormal_tangent_from_normal(corner_normals[li])
            else:
                corner_tangents = np.zeros((n_loops, 4), dtype=np.float32)
                # Vectorized orthonormal tangent synthesis from corner_normals
                nx, ny, nz = corner_normals[:, 0], corner_normals[:, 1], corner_normals[:, 2]
                sgn = np.where(nz >= 0.0, 1.0, -1.0)
                a = -1.0 / (sgn + nz + np.where(np.abs(sgn + nz) < 1e-6, 1e-6, 0.0))
                b = nx * ny * a
                tx = 1.0 + sgn * nx * nx * a
                ty = sgn * b
                tz = -sgn * nx
                t_arr = np.stack([tx, ty, tz], axis=-1)
                t_arr = t_arr / np.maximum(np.linalg.norm(t_arr, axis=-1, keepdims=True), 1e-8)
                corner_tangents[:, :3] = t_arr
                corner_tangents[:, 3] = 1.0

            # Read triangle corner vertex indices, loop indices, and material indices
            tri_v = np.empty(num_lt * 3, dtype=np.int32)
            tri_l = np.empty(num_lt * 3, dtype=np.int32)
            tri_m = np.empty(num_lt, dtype=np.int32)
            mesh.loop_triangles.foreach_get("vertices", tri_v)
            mesh.loop_triangles.foreach_get("loops", tri_l)
            mesh.loop_triangles.foreach_get("material_index", tri_m)
            tri_v = tri_v.reshape(num_lt, 3)
            tri_l = tri_l.reshape(num_lt, 3)

            # Degenerate zero-area triangle guard in world space
            p0 = v_pos_world[tri_v[:, 0]]
            p1 = v_pos_world[tri_v[:, 1]]
            p2 = v_pos_world[tri_v[:, 2]]
            area2 = np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=-1)
            valid_mask = area2 > 1e-10
            if not np.any(valid_mask):
                continue

            tri_v = tri_v[valid_mask]
            tri_l = tri_l[valid_mask]
            tri_m = tri_m[valid_mask]
            n_valid = tri_v.shape[0]

            # Map slot material indices to global material IDs
            slot_mats = [get_mat_id(s.material) for s in obj.material_slots] if len(obj.material_slots) > 0 else [0]
            tri_m = np.clip(tri_m, 0, len(slot_mats) - 1)
            global_mat_ids = np.array([slot_mats[m] for m in tri_m], dtype=np.uint32)

            # Emit per-triangle-corner vertices (preserves sharp edges, split normals, and UV seams)
            flat_l = tri_l.ravel()
            flat_v = tri_v.ravel()
            mesh_pos = v_pos_world[flat_v]
            mesh_norm = corner_normals[flat_l]
            mesh_tang = corner_tangents[flat_l]
            mesh_uv = corner_uvs[flat_l]
            mesh_idx = np.arange(n_valid * 3, dtype=np.uint32).reshape(n_valid, 3) + v_offset

            all_pos.append(mesh_pos)
            all_norm.append(mesh_norm)
            all_tang.append(mesh_tang)
            all_uv.append(mesh_uv)
            all_idx.append(mesh_idx)
            all_tmat.append(global_mat_ids)
            all_tobj.append(np.full((n_valid,), obj_id, dtype=np.uint32))

            mw_flat = [float(x) for row in mw for x in row]
            instances.append(
                InstanceDesc(
                    object_id=obj_id,
                    tri_start=tri_offset,
                    tri_count=n_valid,
                    transform=mw_flat,
                    prev_transform=mw_flat,
                    dynamic=False,
                    name=obj.name,
                )
            )
            v_offset += n_valid * 3
            tri_offset += n_valid
            obj_id += 1
        finally:
            if mesh is not None:
                obj.to_mesh_clear()

    if not all_pos:
        positions = np.zeros((0, 3), dtype=np.float32)
        normals = np.zeros((0, 3), dtype=np.float32)
        tangents = np.zeros((0, 4), dtype=np.float32)
        uvs = np.zeros((0, 2), dtype=np.float32)
        indices = np.zeros((0, 3), dtype=np.uint32)
        tri_mat_ids = np.zeros((0,), dtype=np.uint32)
        tri_obj_ids = np.zeros((0,), dtype=np.uint32)
    else:
        positions = np.concatenate(all_pos, axis=0)
        normals = np.concatenate(all_norm, axis=0)
        tangents = np.concatenate(all_tang, axis=0)
        uvs = np.concatenate(all_uv, axis=0)
        indices = np.concatenate(all_idx, axis=0)
        tri_mat_ids = np.concatenate(all_tmat, axis=0)
        tri_obj_ids = np.concatenate(all_tobj, axis=0)

    env = _extract_env(scene)
    if bake_sky and env.mode == "physical_sky":
        from blender_tools.bake_sky import apply_bake, bake_world_sky

        apply_bake(env, bake_world_sky(scene.world))

    fl_scene = FastLightScene(
        positions=positions,
        normals=normals,
        tangents=tangents,
        uvs=uvs,
        indices=indices,
        tri_material_ids=tri_mat_ids,
        tri_object_ids=tri_obj_ids,
        instances=instances,
        materials=materials,
        textures=textures,
        lights=lights,
        env=env,
        camera=_extract_camera(scene),
    )
    fl_scene.save(output_dir)
    return fl_scene


def _main() -> None:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Export current Blender scene to FastLightScene.")
    parser.add_argument("--out", required=True, help="Output directory for scene.json + scene.bin")
    parser.add_argument("--no-sky-bake", action="store_true", help="Skip baking a physical sky with Cycles")
    args = parser.parse_args(argv)
    scene = export_current_scene(args.out, bake_sky=not args.no_sky_bake)
    print(
        f"Exported FastLightScene -> {args.out}: "
        f"{scene.num_vertices} verts, {scene.num_triangles} tris, "
        f"{len(scene.materials)} mats, {len(scene.textures)} tex, {len(scene.lights)} lights"
    )


if __name__ == "__main__":
    _main()
