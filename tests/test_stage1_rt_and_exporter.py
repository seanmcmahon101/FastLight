"""Independent black-box Stage 1 acceptance tests for fastlight_rt, blender_tools, and hero scenes."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("CUPY_CACHE_DIR", str(REPO_ROOT / ".cuda"))
import cupy as cp  # noqa: E402

from fastlight_rt.agx import agx_tonemap  # noqa: E402
from fastlight_rt.bvh import GPUBVH  # noqa: E402
from fastlight_rt.renderer import FastLightRayTracer  # noqa: E402
from fastlight_rt.schema import (  # noqa: E402
    CameraDesc,
    EnvDesc,
    FastLightScene,
    InstanceDesc,
    LightDesc,
    MaterialDesc,
    TextureDesc,
)
from fastlight_rt.sky import eval_physical_sky, sun_direction_from_blender  # noqa: E402

BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")
CUDA_REQUIRED = pytest.mark.skipif(not cp.cuda.is_available(), reason="CUDA required")


def _make_simple_scene() -> FastLightScene:
    positions = np.array(
        [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, -1.0, 2.0],
            [1.0, -1.0, 2.0],
            [0.0, 1.0, 2.0],
        ],
        dtype=np.float32,
    )
    normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (6, 1))
    tangents = np.tile(np.array([[1.0, 0.0, 0.0, 1.0]], dtype=np.float32), (6, 1))
    uvs = np.array(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
        dtype=np.float32,
    )
    indices = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint32)
    tri_mat = np.array([0, 1], dtype=np.uint32)
    tri_obj = np.array([0, 1], dtype=np.uint32)

    # Odd dimensions (5x3 and 3x7) stress 16-byte alignment padding in scene.bin.
    tex0 = TextureDesc(
        name="albedo_odd",
        width=3,
        height=5,
        channels=4,
        colorspace="linear",
        data=np.linspace(0.1, 0.9, 5 * 3 * 4, dtype=np.float32).reshape(5, 3, 4),
    )
    tex1 = TextureDesc(
        name="mr_odd_rgb",
        width=7,
        height=3,
        channels=4,
        colorspace="linear",
        data=np.linspace(0.2, 0.8, 3 * 7 * 3, dtype=np.float32).reshape(3, 7, 3),
    )
    mats = [
        MaterialDesc(
            name="PBR",
            base_color=[0.7, 0.5, 0.3],
            metallic=0.25,
            roughness=0.35,
            ior=1.5,
            base_color_tex=0,
            metallic_roughness_tex=1,
            mr_packed=True,
            double_sided=True,
        ),
        MaterialDesc(
            name="Emitter",
            base_color=[0.0, 0.0, 0.0],
            roughness=1.0,
            emission=[2.0, 1.5, 0.5],
            emission_strength=4.0,
            double_sided=False,
        ),
    ]
    lights = [
        LightDesc(light_type="AREA", position=[0.0, 0.0, 3.0], size_x=1.2, size_y=0.8, power=120.0),
        LightDesc(light_type="SUN", direction=[0.3, 0.4, 0.86], angular_diameter_rad=0.01, irradiance=3.5),
        LightDesc(light_type="POINT", position=[1.0, -1.0, 1.5], radius=0.15, power=60.0),
    ]
    env = EnvDesc(mode="physical_sky", turbidity=2.5, sun_elevation_rad=0.4, sky_intensity=1.2)
    cam = CameraDesc.from_look_at(
        position=(0.0, -4.0, 1.2),
        target=(0.0, 0.0, 0.8),
        fov_y_deg=45.0,
        width=160,
        height=90,
        exposure=0.35,
    )
    cam_prev = CameraDesc.from_look_at(
        position=(0.2, -4.1, 1.2),
        target=(0.0, 0.0, 0.8),
        fov_y_deg=45.0,
        width=160,
        height=90,
    )
    cam.prev_view_proj = list(cam_prev.view_proj)

    return FastLightScene(
        positions=positions,
        normals=normals,
        tangents=tangents,
        uvs=uvs,
        indices=indices,
        tri_material_ids=tri_mat,
        tri_object_ids=tri_obj,
        instances=[
            InstanceDesc(object_id=0, tri_start=0, tri_count=1, dynamic=False, name="Tri0"),
            InstanceDesc(object_id=1, tri_start=1, tri_count=1, dynamic=True, name="Tri1"),
        ],
        materials=mats,
        textures=[tex0, tex1],
        lights=lights,
        env=env,
        camera=cam,
    )


def _make_cornell_box_scene(width: int = 64, height: int = 64) -> FastLightScene:
    """Build a minimal closed Cornell-like box mesh scene with an area light."""
    tris_p = []
    tris_n = []
    tris_m = []

    def add_quad(p0, p1, p2, p3, n, mat_id):
        pts = [p0, p1, p2, p0, p2, p3]
        for p in pts:
            tris_p.append(p)
            tris_n.append(n)
        tris_m.extend([mat_id, mat_id])

    # Floor (z=0), Ceiling (z=2), Back (y=2), Left red (x=-1), Right green (x=1)
    add_quad((-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0), (0, 0, 1), 0)
    add_quad((-1, 1, 2), (1, 1, 2), (1, -1, 2), (-1, -1, 2), (0, 0, -1), 0)
    add_quad((-1, 1, 0), (1, 1, 0), (1, 1, 2), (-1, 1, 2), (0, -1, 0), 0)
    add_quad((-1, -1, 0), (-1, 1, 0), (-1, 1, 2), (-1, -1, 2), (1, 0, 0), 1)
    add_quad((1, 1, 0), (1, -1, 0), (1, -1, 2), (1, 1, 2), (-1, 0, 0), 2)
    # Inner cube on floor
    add_quad((-0.3, -0.3, 0.6), (0.3, -0.3, 0.6), (0.3, 0.3, 0.6), (-0.3, 0.3, 0.6), (0, 0, 1), 0)
    add_quad((-0.3, -0.3, 0), (0.3, -0.3, 0), (0.3, -0.3, 0.6), (-0.3, -0.3, 0.6), (0, -1, 0), 0)

    positions = np.array(tris_p, dtype=np.float32)
    normals = np.array(tris_n, dtype=np.float32)
    v = positions.shape[0]
    t = v // 3
    tangents = np.tile(np.array([[1.0, 0.0, 0.0, 1.0]], dtype=np.float32), (v, 1))
    uvs = np.zeros((v, 2), dtype=np.float32)
    indices = np.arange(v, dtype=np.uint32).reshape(t, 3)

    mats = [
        MaterialDesc(name="White", base_color=[0.75, 0.75, 0.75], roughness=0.8),
        MaterialDesc(name="Red", base_color=[0.75, 0.12, 0.12], roughness=0.8),
        MaterialDesc(name="Green", base_color=[0.12, 0.75, 0.15], roughness=0.8),
    ]
    lights = [
        LightDesc(
            light_type="AREA",
            position=[0.0, 0.0, 1.95],
            u_axis=[1.0, 0.0, 0.0],
            v_axis=[0.0, 1.0, 0.0],
            normal=[0.0, 0.0, -1.0],
            size_x=0.6,
            size_y=0.6,
            color=[1.0, 0.95, 0.88],
            power=45.0,
        )
    ]
    cam = CameraDesc.from_look_at(
        position=(0.0, -2.2, 1.0),
        target=(0.0, 0.5, 0.8),
        fov_y_deg=50.0,
        width=width,
        height=height,
    )
    return FastLightScene(
        positions=positions,
        normals=normals,
        tangents=tangents,
        uvs=uvs,
        indices=indices,
        tri_material_ids=np.array(tris_m, dtype=np.uint32),
        tri_object_ids=np.zeros((t,), dtype=np.uint32),
        instances=[InstanceDesc(object_id=0, tri_start=0, tri_count=t, name="Cornell")],
        materials=mats,
        lights=lights,
        env=EnvDesc(mode="constant", color=[0.02, 0.02, 0.02]),
        camera=cam,
    )


def test_fastlight_scene_binary_roundtrip(tmp_path: Path):
    scene = _make_simple_scene()
    scene.save(tmp_path)

    json_path = tmp_path / "scene.json"
    bin_path = tmp_path / "scene.bin"
    assert json_path.is_file() and bin_path.is_file()

    meta = json.loads(json_path.read_text(encoding="utf-8"))
    bin_size = bin_path.stat().st_size
    assert meta["format"] == "FastLightScene"
    assert meta["coordinate_system"] == "right_handed_z_up"
    assert meta["bin_bytes"] == bin_size
    assert meta["num_vertices"] == 6
    assert meta["num_triangles"] == 2

    required_keys = {
        "positions",
        "normals",
        "tangents",
        "uvs",
        "indices",
        "tri_material_ids",
        "tri_object_ids",
        "emissive_tri_indices",
        "emissive_tri_cdf",
        "tex_0",
        "tex_1",
    }
    assert required_keys.issubset(meta["buffers"].keys())
    for key, buf in meta["buffers"].items():
        assert buf["offset"] % 16 == 0, f"{key} offset {buf['offset']} is not 16-byte aligned"
        assert buf["offset"] + buf["byte_length"] <= bin_size
        assert buf["dtype"] in ("float32", "uint32")

    assert meta["emissive_total_power"] > 0.0

    loaded = FastLightScene.load(tmp_path)
    np.testing.assert_array_equal(loaded.positions, scene.positions)
    np.testing.assert_array_equal(loaded.normals, scene.normals)
    np.testing.assert_array_equal(loaded.tangents, scene.tangents)
    np.testing.assert_array_equal(loaded.uvs, scene.uvs)
    np.testing.assert_array_equal(loaded.indices, scene.indices)
    np.testing.assert_array_equal(loaded.tri_material_ids, scene.tri_material_ids)
    np.testing.assert_array_equal(loaded.tri_object_ids, scene.tri_object_ids)

    np.testing.assert_array_equal(loaded.emissive_tri_indices, np.array([1], dtype=np.uint32))
    assert loaded.emissive_tri_cdf.dtype == np.float32
    assert np.isclose(loaded.emissive_tri_cdf[-1], 1.0)
    assert np.all(np.diff(loaded.emissive_tri_cdf) >= 0.0)

    assert len(loaded.instances) == 2 and loaded.instances[1].dynamic is True
    assert len(loaded.materials) == 2
    assert loaded.materials[0].mr_packed is True
    assert loaded.materials[0].metallic_roughness_tex == 1
    assert loaded.materials[1].emission_strength == pytest.approx(4.0)

    assert len(loaded.textures) == 2
    assert loaded.textures[0].data.shape == (5, 3, 4)
    assert loaded.textures[1].data.shape == (3, 7, 4)
    np.testing.assert_allclose(loaded.textures[0].data, scene.textures[0].data, atol=1e-6)
    np.testing.assert_allclose(loaded.textures[1].data[:, :, :3], scene.textures[1].data, atol=1e-6)
    np.testing.assert_allclose(loaded.textures[1].data[:, :, 3], 1.0, atol=1e-6)

    assert [lt.light_type for lt in loaded.lights] == ["AREA", "SUN", "POINT"]
    assert loaded.env.mode == "physical_sky"
    assert loaded.camera.width == 160 and loaded.camera.height == 90
    assert loaded.camera.exposure == pytest.approx(0.35)
    assert len(loaded.camera.view_proj) == 16 and len(loaded.camera.prev_view_proj) == 16
    assert loaded.camera.view_proj != loaded.camera.prev_view_proj
    np.testing.assert_allclose(loaded.camera.view_proj, scene.camera.view_proj, atol=1e-6)
    np.testing.assert_allclose(loaded.camera.prev_view_proj, scene.camera.prev_view_proj, atol=1e-6)


def test_fastlight_scene_hdri_cdf_roundtrip(tmp_path: Path):
    env_map = np.full((8, 16, 3), 0.1, dtype=np.float32)
    env_map[2, 7] = [20.0, 15.0, 10.0]
    scene = FastLightScene(
        positions=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
        normals=np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=np.float32),
        tangents=np.array([[1, 0, 0, 1], [1, 0, 0, 1], [1, 0, 0, 1]], dtype=np.float32),
        uvs=np.zeros((3, 2), dtype=np.float32),
        indices=np.array([[0, 1, 2]], dtype=np.uint32),
        tri_material_ids=np.array([0], dtype=np.uint32),
        tri_object_ids=np.array([0], dtype=np.uint32),
        materials=[MaterialDesc()],
        env=EnvDesc(mode="hdri", env_map=env_map),
    )
    scene.save(tmp_path)
    loaded = FastLightScene.load(tmp_path)
    assert loaded.env.mode == "hdri"
    assert loaded.env.env_map.shape == (8, 16, 3)
    assert loaded.env.env_marginal_cdf.shape == (8,)
    assert loaded.env.env_cond_cdf.shape == (8, 16)
    assert np.all(np.diff(loaded.env.env_marginal_cdf) >= 0.0)
    assert np.isclose(loaded.env.env_marginal_cdf[-1], 1.0)
    assert np.all(np.diff(loaded.env.env_cond_cdf, axis=1) >= 0.0)
    np.testing.assert_allclose(loaded.env.env_cond_cdf[:, -1], 1.0, atol=1e-6)


@CUDA_REQUIRED
def test_gpu_bvh_closest_hit_any_hit_and_refit():
    # Two separated quads at z=2.0 (tri 0,1) and z=5.0 (tri 2,3).
    positions = np.array(
        [
            [-1.0, -1.0, 2.0], [1.0, -1.0, 2.0], [1.0, 1.0, 2.0], [-1.0, 1.0, 2.0],
            [-1.0, -1.0, 5.0], [1.0, -1.0, 5.0], [1.0, 1.0, 5.0], [-1.0, 1.0, 5.0],
        ],
        dtype=np.float32,
    )
    indices = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.uint32)

    # Empty-mesh guard
    empty_bvh = GPUBVH()
    empty_bvh.build(cp.zeros((0, 3), dtype=cp.float32), cp.zeros((0, 3), dtype=cp.uint32))
    assert empty_bvh.num_tris == 0

    pos_gpu = cp.asarray(positions, dtype=cp.float32)
    idx_gpu = cp.asarray(indices, dtype=cp.uint32)
    bvh = GPUBVH()
    bvh.build(pos_gpu, idx_gpu)
    nodes_ptr = bvh.nodes.data.ptr

    kernels_dir = REPO_ROOT / "fastlight_rt" / "kernels"
    probe_mod = cp.RawModule(
        code=r"""
#include "bvh_kernels.cuh"

extern "C" __global__ void test_bvh_probe_kernel(
    int n_rays,
    int num_tris,
    const FLBVHNode* nodes,
    const float* positions,
    const unsigned int* indices,
    const float* origs,
    const float* dirs,
    const float* tmaxs,
    int* out_hit,
    float* out_t,
    float* out_uv,
    int* out_tri,
    int* out_any
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rays) return;
    float3 o = make_float3(origs[i*3+0], origs[i*3+1], origs[i*3+2]);
    float3 d = make_float3(dirs[i*3+0], dirs[i*3+1], dirs[i*3+2]);
    FLHit h = fl_bvh_closest_hit(num_tris, nodes, positions, indices, o, d, 1e-4f, tmaxs[i]);
    out_hit[i] = h.hit;
    out_t[i] = h.t;
    out_uv[i*2+0] = h.u;
    out_uv[i*2+1] = h.v;
    out_tri[i] = h.tri_id;
    out_any[i] = fl_bvh_any_hit(num_tris, nodes, positions, indices, o, d, 1e-4f, tmaxs[i]) ? 1 : 0;
}
""",
        options=("-std=c++17", f"-I{kernels_dir}"),
    )
    k_probe = probe_mod.get_function("test_bvh_probe_kernel")

    origs = cp.array(
        [[0.2, 0.1, 0.0], [0.0, 0.0, 0.0], [0.2, 0.1, 0.0], [0.2, 0.1, 0.0]],
        dtype=cp.float32,
    )
    dirs = cp.array(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        dtype=cp.float32,
    )
    tmaxs = cp.array([100.0, 100.0, 3.0, 1.5], dtype=cp.float32)

    out_hit = cp.zeros((4,), dtype=cp.int32)
    out_t = cp.zeros((4,), dtype=cp.float32)
    out_uv = cp.zeros((4, 2), dtype=cp.float32)
    out_tri = cp.zeros((4,), dtype=cp.int32)
    out_any = cp.zeros((4,), dtype=cp.int32)

    k_probe(
        (1,), (32,),
        (np.int32(4), np.int32(bvh.num_tris), bvh.nodes, pos_gpu, idx_gpu, origs, dirs, tmaxs, out_hit, out_t, out_uv, out_tri, out_any),
    )

    hits = cp.asnumpy(out_hit)
    ts = cp.asnumpy(out_t)
    uvs = cp.asnumpy(out_uv)
    tris = cp.asnumpy(out_tri)
    anys = cp.asnumpy(out_any)

    assert hits.tolist() == [1, 0, 1, 0]
    assert anys.tolist() == [1, 0, 1, 0]
    assert ts[0] == pytest.approx(2.0, abs=1e-4)
    assert tris[0] in (0, 1)
    assert np.all(uvs[0] >= 0.0) and float(uvs[0].sum()) <= 1.0 + 1e-5

    # Refit front quad from z=2.0 to z=1.0 without rebuilding
    shifted = positions.copy()
    shifted[:4, 2] = 1.0
    pos_shifted_gpu = cp.asarray(shifted, dtype=cp.float32)
    bvh.refit(pos_shifted_gpu, idx_gpu)
    assert bvh.nodes.data.ptr == nodes_ptr

    k_probe(
        (1,), (32,),
        (np.int32(4), np.int32(bvh.num_tris), bvh.nodes, pos_shifted_gpu, idx_gpu, origs, dirs, tmaxs, out_hit, out_t, out_uv, out_tri, out_any),
    )
    assert cp.asnumpy(out_hit).tolist() == [1, 0, 1, 1]
    assert cp.asnumpy(out_any).tolist() == [1, 0, 1, 1]
    assert float(cp.asnumpy(out_t)[0]) == pytest.approx(1.0, abs=1e-4)
    assert float(cp.asnumpy(out_t)[3]) == pytest.approx(1.0, abs=1e-4)


@CUDA_REQUIRED
def test_raytracer_dynamic_updates_no_bvh_rebuild():
    scene = _make_cornell_box_scene(width=64, height=64)
    rt = FastLightRayTracer(scene)
    nodes_ptr = rt.bvh.nodes.data.ptr

    lin1, srgb1 = rt.render(spp=4, seed=101, return_agx=True)
    assert lin1.shape == (64, 64, 3) and srgb1.shape == (64, 64, 3)
    assert np.isfinite(lin1).all() and np.isfinite(srgb1).all()
    assert np.all(lin1 >= 0.0)
    assert np.all((srgb1 >= 0.0) & (srgb1 <= 1.0))
    assert float(lin1.mean()) > 0.01

    # Dynamic camera update: zero BVH rebuild
    new_cam = CameraDesc.from_look_at(
        position=(0.45, -2.0, 1.3),
        target=(0.0, 0.5, 0.8),
        fov_y_deg=50.0,
        width=64,
        height=64,
    )
    rt.update_camera(new_cam)
    assert rt.bvh.nodes.data.ptr == nodes_ptr
    lin2 = rt.render(spp=4, seed=101, return_agx=False)
    assert np.isfinite(lin2).all() and not np.allclose(lin1, lin2)

    # Dynamic light update: zero BVH rebuild
    bright_red_light = LightDesc(
        light_type="AREA",
        position=[0.0, 0.0, 1.95],
        u_axis=[1.0, 0.0, 0.0],
        v_axis=[0.0, 1.0, 0.0],
        normal=[0.0, 0.0, -1.0],
        size_x=0.6,
        size_y=0.6,
        color=[1.0, 0.1, 0.1],
        power=200.0,
    )
    rt.update_lights([bright_red_light])
    assert rt.bvh.nodes.data.ptr == nodes_ptr
    lin3 = rt.render(spp=4, seed=101, return_agx=False)
    assert np.isfinite(lin3).all() and not np.allclose(lin2, lin3)
    assert float(lin3[..., 0].mean()) > float(lin3[..., 2].mean())

    # Dynamic vertex refit
    moved = scene.positions.copy()
    moved[-6:, 2] += 0.25
    rt.refit_positions(moved)
    assert rt.bvh.nodes.data.ptr == nodes_ptr
    lin4 = rt.render(spp=4, seed=101, return_agx=False)
    assert np.isfinite(lin4).all()


@pytest.mark.skipif(not BLENDER_EXE.is_file(), reason="Blender 5.3.1 executable not found")
def test_blender_exporter_adversarial_edge_cases(tmp_path: Path):
    export_dir = tmp_path / "exported"
    script_path = tmp_path / "run_adversarial_export.py"
    blend_path = tmp_path / "adversarial.blend"

    driver = f'''
import math
import sys
from pathlib import Path
import bpy
import bmesh
from mathutils import Euler

sys.path.insert(0, r"{REPO_ROOT}")
from blender_tools.export_scene import export_current_scene

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

# 1. Mesh with NO UV layer (must not crash calc_tangents)
mesh_nouv = bpy.data.meshes.new("NoUVMesh")
bm = bmesh.new()
bmesh.ops.create_cube(bm, size=1.0)
bm.to_mesh(mesh_nouv)
bm.free()
assert len(mesh_nouv.uv_layers) == 0
obj_nouv = bpy.data.objects.new("NoUVCube", mesh_nouv)
obj_nouv.location = (-2.0, 0.0, 0.5)
mat_pbr = bpy.data.materials.new("MetalPBR")
mat_pbr.use_nodes = True
bsdf = mat_pbr.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = (0.7, 0.4, 0.2, 1.0)
bsdf.inputs["Metallic"].default_value = 0.8
bsdf.inputs["Roughness"].default_value = 0.25
obj_nouv.data.materials.append(mat_pbr)
scene.collection.objects.link(obj_nouv)

# 2. Mesh with 1 valid triangle + 1 degenerate zero-area triangle
mesh_deg = bpy.data.meshes.new("DegenerateMesh")
mesh_deg.from_pydata(
    [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (2.0, 2.0, 2.0)],
    [],
    [(0, 1, 2), (0, 0, 3)],
)
obj_deg = bpy.data.objects.new("DegenerateQuad", mesh_deg)
obj_deg.location = (0.0, 2.0, 0.0)
scene.collection.objects.link(obj_deg)

# 3. Mesh with non-uniform scale (1, 2, 0.25) and tilted local normal (-1/sqrt(2), 0, 1/sqrt(2))
mesh_nu = bpy.data.meshes.new("NonUniformMesh")
mesh_nu.from_pydata(
    [(0.0, 0.0, 0.0), (1.0, 0.0, 1.0), (0.0, 1.0, 0.0)],
    [],
    [(0, 1, 2)],
)
obj_nu = bpy.data.objects.new("NonUniformPlane", mesh_nu)
obj_nu.scale = (1.0, 2.0, 0.25)
scene.collection.objects.link(obj_nu)

# 4. Mesh with Principled BSDF + missing linked textures + NormalMap + Emission
mesh_tex = bpy.data.meshes.new("MissingTexMesh")
mesh_tex.from_pydata(
    [(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0)],
    [],
    [(0, 1, 2, 3)],
)
uv_layer = mesh_tex.uv_layers.new(name="UVMap")
for loop_idx, uv in enumerate([(0, 0), (1, 0), (1, 1), (0, 1)]):
    uv_layer.data[loop_idx].uv = uv
obj_tex = bpy.data.objects.new("MissingTexPlane", mesh_tex)
obj_tex.location = (2.0, 0.0, 0.5)
mat_missing = bpy.data.materials.new("MissingTexMat")
mat_missing.use_nodes = True
nt = mat_missing.node_tree
bsdf2 = nt.nodes["Principled BSDF"]
img_missing = bpy.data.images.new("MissingAlbedo", width=4, height=4)
img_missing.source = "FILE"
img_missing.filepath = r"{tmp_path / 'does_not_exist.png'}"
tex_node = nt.nodes.new("ShaderNodeTexImage")
tex_node.image = img_missing
nt.links.new(tex_node.outputs["Color"], bsdf2.inputs["Base Color"])
nmap = nt.nodes.new("ShaderNodeNormalMap")
nmap.inputs["Strength"].default_value = 0.7
nt.links.new(tex_node.outputs["Color"], nmap.inputs["Color"])
nt.links.new(nmap.outputs["Normal"], bsdf2.inputs["Normal"])
em_sock = bsdf2.inputs.get("Emission Color") or bsdf2.inputs.get("Emission")
em_sock.default_value = (1.0, 0.5, 0.2, 1.0)
bsdf2.inputs["Emission Strength"].default_value = 2.5
obj_tex.data.materials.append(mat_missing)
scene.collection.objects.link(obj_tex)

# 5. AREA, SUN, POINT lights
area_d = bpy.data.lights.new("TestArea", type="AREA")
area_d.energy = 80.0
area_d.size = 1.5
area_o = bpy.data.objects.new("TestArea", area_d)
area_o.location = (0.0, 0.0, 4.0)
scene.collection.objects.link(area_o)

sun_d = bpy.data.lights.new("TestSun", type="SUN")
sun_d.energy = 4.0
sun_d.angle = 0.02
sun_o = bpy.data.objects.new("TestSun", sun_d)
sun_o.rotation_euler = Euler((math.radians(30.0), 0.0, math.radians(20.0)), "XYZ")
scene.collection.objects.link(sun_o)

pt_d = bpy.data.lights.new("TestPoint", type="POINT")
pt_d.energy = 50.0
pt_d.shadow_soft_size = 0.2
pt_o = bpy.data.objects.new("TestPoint", pt_d)
pt_o.location = (1.5, -1.5, 2.0)
scene.collection.objects.link(pt_o)

# 6. World Sky
world = bpy.data.worlds.new("SkyWorld")
scene.world = world
world.use_nodes = True
wnt = world.node_tree
wnt.nodes.clear()
w_out = wnt.nodes.new("ShaderNodeOutputWorld")
w_bg = wnt.nodes.new("ShaderNodeBackground")
w_sky = wnt.nodes.new("ShaderNodeTexSky")
w_sky.sun_elevation = math.radians(25.0)
w_sky.turbidity = 2.8
wnt.links.new(w_sky.outputs["Color"], w_bg.inputs["Color"])
wnt.links.new(w_bg.outputs["Background"], w_out.inputs["Surface"])

# 7. Active Camera
cam_d = bpy.data.cameras.new("AdvCam")
cam_o = bpy.data.objects.new("AdvCam", cam_d)
cam_o.location = (0.0, -6.0, 2.0)
cam_o.rotation_euler = Euler((math.radians(78.0), 0.0, 0.0), "XYZ")
scene.collection.objects.link(cam_o)
scene.camera = cam_o
scene.render.resolution_x = 128
scene.render.resolution_y = 72

bpy.ops.wm.save_as_mainfile(filepath=r"{blend_path}")
export_current_scene(r"{export_dir}")
'''
    script_path.write_text(driver, encoding="utf-8")

    proc = subprocess.run(
        [str(BLENDER_EXE), "--background", "--factory-startup", "--python", str(script_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"Blender exporter failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    loaded = FastLightScene.load(export_dir)
    assert loaded.num_triangles > 0 and loaded.num_vertices > 0
    assert np.isfinite(loaded.positions).all()
    assert np.isfinite(loaded.normals).all()
    assert np.isfinite(loaded.tangents).all()
    assert np.isfinite(loaded.uvs).all()

    # Unit normals & orthonormal tangents
    n_len = np.linalg.norm(loaded.normals, axis=-1)
    np.testing.assert_allclose(n_len, 1.0, atol=1e-4)
    t_len = np.linalg.norm(loaded.tangents[:, :3], axis=-1)
    np.testing.assert_allclose(t_len, 1.0, atol=1e-4)
    dots = np.abs(np.sum(loaded.normals * loaded.tangents[:, :3], axis=-1))
    assert float(dots.max()) < 1e-4
    assert np.all(np.isin(loaded.tangents[:, 3], [-1.0, 1.0]))

    # Degenerate triangle filtered out (every exported triangle has positive world area)
    p0 = loaded.positions[loaded.indices[:, 0]]
    p1 = loaded.positions[loaded.indices[:, 1]]
    p2 = loaded.positions[loaded.indices[:, 2]]
    areas2 = np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=-1)
    assert np.all(areas2 > 1e-10)

    inst_by_name = {inst.name: inst for inst in loaded.instances}
    assert inst_by_name["DegenerateQuad"].tri_count == 1

    # Missing UV mesh kept UV == 0 and valid orthonormal tangents
    nouv = inst_by_name["NoUVCube"]
    nouv_idx = loaded.indices[nouv.tri_start : nouv.tri_start + nouv.tri_count].ravel()
    np.testing.assert_array_equal(loaded.uvs[nouv_idx], 0.0)

    # Non-uniform scale (1, 2, 0.25) on plane with local normal (-1, 0, 1)/sqrt(2)
    # Inverse-transpose maps (-1, 0, 1) -> (-1/1, 0/2, 1/0.25) = (-1, 0, 4)
    nu = inst_by_name["NonUniformPlane"]
    nu_idx = loaded.indices[nu.tri_start : nu.tri_start + nu.tri_count].ravel()
    expected_n = np.array([-1.0, 0.0, 4.0], dtype=np.float32)
    expected_n /= np.linalg.norm(expected_n)
    nu_normals = loaded.normals[nu_idx]
    assert np.all(nu_normals @ expected_n > 0.999)

    # Lights & Sky & Missing texture fallback & emissive CDF
    assert {lt.light_type for lt in loaded.lights} == {"AREA", "SUN", "POINT"}
    assert loaded.env.mode == "physical_sky"
    # The exporter bakes Blender's own sky (blender_tools/bake_sky.py) for the renderers.
    assert loaded.env.sky_bake_usable() and loaded.env.sky_bake.shape == (512, 1024, 3)
    assert np.isfinite(loaded.env.sky_bake).all() and loaded.env.sky_bake.mean() > 0.0
    assert loaded.emissive_tri_indices.size >= 2
    assert len(loaded.textures) >= 1

    if cp.cuda.is_available():
        rt = FastLightRayTracer(loaded)
        lin = rt.render(spp=2, width=128, height=72, seed=7)
        assert lin.shape == (72, 128, 3) and np.isfinite(lin).all() and float(lin.mean()) > 0.0


@pytest.mark.parametrize(
    "scene_key,blend_name",
    [
        ("scene1", "scene1_sunlit_interior.blend"),
        ("scene2", "scene2_dusk_lamps.blend"),
        ("scene3", "scene3_golden_hour.blend"),
    ],
)
def test_hero_scenes_exports_and_cycles_references(scene_key: str, blend_name: str):
    blend_path = REPO_ROOT / "scenes" / blend_name
    assert blend_path.is_file() and blend_path.stat().st_size > 100_000

    exp_dir = REPO_ROOT / "scenes" / "exported" / scene_key
    json_path = exp_dir / "scene.json"
    bin_path = exp_dir / "scene.bin"
    assert json_path.is_file() and bin_path.is_file()

    meta_exp = json.loads(json_path.read_text(encoding="utf-8"))
    assert meta_exp["format"] == "FastLightScene"
    assert meta_exp["bin_bytes"] == bin_path.stat().st_size
    for key, buf in meta_exp["buffers"].items():
        assert buf["offset"] % 16 == 0, f"{scene_key}/{key} misaligned"

    scene = FastLightScene.load(exp_dir)
    assert scene.num_triangles > 100
    assert np.isfinite(scene.positions).all()
    assert np.isfinite(scene.normals).all()
    assert scene.camera.width == 1280 and scene.camera.height == 720
    if scene_key == "scene1":
        assert scene.env.mode == "physical_sky"
        assert any(lt.light_type == "SUN" for lt in scene.lights)
    elif scene_key == "scene2":
        assert len(scene.lights) >= 2 and scene.emissive_tri_indices.size > 0
    else:
        assert scene.env.mode == "physical_sky" and scene.env.sun_disc is True

    ref_dir = REPO_ROOT / "scenes" / "references" / scene_key
    ref_meta = json.loads((ref_dir / "meta.json").read_text(encoding="utf-8"))
    assert ref_meta["scene"] == scene_key
    assert ref_meta["view_transform"] == "AgX"
    assert ref_meta["spp"] >= 512
    assert "OPTIX" in ref_meta["device"]

    for tag, (w, h) in [("720p", (1280, 720)), ("1080p", (1920, 1080))]:
        lin_path = ref_dir / f"ref_linear_{tag}.npy"
        png_path = ref_dir / f"ref_agx_{tag}.png"
        assert lin_path.is_file() and png_path.is_file()

        lin = np.load(lin_path)
        assert lin.shape == (h, w, 3) and lin.dtype == np.float32
        assert np.isfinite(lin).all()
        assert float(lin.mean()) > 0.01 and float(lin.std()) > 0.01

        with Image.open(png_path) as im:
            assert im.size == (w, h) and im.mode == "RGB"
            arr = np.asarray(im, dtype=np.float32)
            assert float(arr.std()) > 5.0


def test_agx_tonemapper_calibration_and_sky():
    ramp = np.linspace(0.0, 100.0, 200, dtype=np.float32)[:, None] * np.ones((1, 3), dtype=np.float32)
    for look in ("Medium High Contrast", "None"):
        out = agx_tonemap(ramp, exposure=0.0, look=look, as_uint8=False)
        assert out.shape == (200, 3) and out.dtype == np.float32
        assert np.isfinite(out).all()
        assert np.all((out >= 0.0) & (out <= 1.0))
        assert np.all(np.diff(out, axis=0) >= -1e-6)

    # Dynamic range checks (AgX compresses multi-decade HDR smoothly into [0, 1])
    probes = np.array([[0.0, 0.0, 0.0], [0.18, 0.18, 0.18], [1.0, 1.0, 1.0], [4.0, 4.0, 4.0], [100.0, 100.0, 100.0]], dtype=np.float32)
    mapped = agx_tonemap(probes, exposure=0.0, look="Medium High Contrast")
    assert mapped[0, 0] < 0.01
    assert 0.20 < mapped[1, 0] < 0.70
    assert mapped[1, 0] < mapped[2, 0] < mapped[3, 0] < mapped[4, 0] <= 1.0

    # Exposure scaling: EV +2 == 4x linear radiance
    base = np.array([[0.15, 0.35, 0.8], [2.0, 0.5, 12.0]], dtype=np.float32)
    np.testing.assert_allclose(
        agx_tonemap(base, exposure=2.0),
        agx_tonemap(base * 4.0, exposure=0.0),
        atol=1e-6,
    )

    # Sanitization & uint8 output
    dirty = np.array([[np.nan, np.inf, -5.0]], dtype=np.float32)
    u8 = agx_tonemap(dirty, as_uint8=True)
    assert u8.dtype == np.uint8 and np.all((u8 >= 0) & (u8 <= 255))

    with pytest.raises(ValueError):
        agx_tonemap(base, look="UnknownLook")

    # Agreement with Blender 5.3 Cycles AgX output on Scene 1 reference
    ref_meta = json.loads((REPO_ROOT / "scenes" / "references" / "scene1" / "meta.json").read_text(encoding="utf-8"))
    ref_lin = np.load(REPO_ROOT / "scenes" / "references" / "scene1" / "ref_linear_720p.npy")
    with Image.open(REPO_ROOT / "scenes" / "references" / "scene1" / "ref_agx_720p.png") as im:
        ref_png = np.asarray(im, dtype=np.float32) / 255.0
    pred_png = agx_tonemap(ref_lin, exposure=ref_meta["exposure"], look=ref_meta["look"])
    assert float(np.mean(np.abs(pred_png - ref_png))) < 0.02

    # Physical sky sanity
    sdir = sun_direction_from_blender(math.radians(15.0), math.radians(30.0))
    env = EnvDesc(mode="physical_sky", sun_dir=sdir.tolist(), turbidity=2.5, sun_disc=True)
    dirs = np.stack([sdir, np.array([0.0, 0.0, 1.0], dtype=np.float32)], axis=0)
    rad_with_sun = eval_physical_sky(dirs, env, include_sun_disc=True)
    rad_no_sun = eval_physical_sky(dirs, env, include_sun_disc=False)
    assert np.isfinite(rad_with_sun).all() and np.all(rad_with_sun >= 0.0)
    assert float(rad_with_sun[1].mean()) > 0.0
    assert float(rad_with_sun[0].mean()) > float(rad_no_sun[0].mean())


@CUDA_REQUIRED
@pytest.mark.parametrize("scene_key", ["scene1", "scene3"])
def test_raytracer_hero_scene_render_sanity(scene_key: str):
    scene = FastLightScene.load(REPO_ROOT / "scenes" / "exported" / scene_key)
    rt = FastLightRayTracer(scene)
    linear, srgb = rt.render(spp=8, max_bounces=4, width=160, height=90, seed=42, return_agx=True)
    assert linear.shape == (90, 160, 3) and srgb.shape == (90, 160, 3)
    assert np.isfinite(linear).all() and np.isfinite(srgb).all()
    assert np.all(linear >= 0.0)
    assert np.all((srgb >= 0.0) & (srgb <= 1.0))
    assert float(linear.mean()) > 0.01 and float(srgb.std()) > 0.05


def test_third_party_notices_present():
    notices = REPO_ROOT / "THIRD_PARTY_NOTICES.md"
    assert notices.is_file() and notices.stat().st_size > 200
    text = notices.read_text(encoding="utf-8")
    for required in ("Blender", "CuPy", "AgX", "Mitsuba", "FLIP"):
        assert required in text
