"""The Blender-baked sky (blender_tools/bake_sky.py) as FLEnv carries it to the GPU."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("CUPY_CACHE_DIR", str(REPO_ROOT / ".cuda"))
import cupy as cp  # noqa: E402

from fastlight_rt.renderer import _pack_env  # noqa: E402
from fastlight_rt.schema import (  # noqa: E402
    CameraDesc,
    EnvDesc,
    FastLightScene,
    InstanceDesc,
    MaterialDesc,
)
from fastlight_rt.sky import sun_direction_from_blender  # noqa: E402

CUDA_REQUIRED = pytest.mark.skipif(not cp.cuda.is_available(), reason="CUDA required")

PROBE = r"""
#include "sky_v2.cuh"

extern "C" __global__ void layout(int* out) {
    out[0] = (int)sizeof(FLEnv);
    out[1] = (int)((const char*)&((const FLEnv*)0)->sky_table - (const char*)0);
}

extern "C" __global__ void sky(int n, const FLEnv env, const float* dirs, int v2, int disc, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float3 d = make_float3(dirs[3 * i], dirs[3 * i + 1], dirs[3 * i + 2]);
    float3 L = v2 ? fl_eval_physical_sky_v2(d, env, disc != 0) : fl_eval_physical_sky(d, env, disc != 0);
    out[3 * i] = L.x; out[3 * i + 1] = L.y; out[3 * i + 2] = L.z;
}

extern "C" __global__ void sun(const FLEnv env, float* out) {
    float3 e = fl_sky_sun_beam_irradiance(env);
    out[0] = e.x; out[1] = e.y; out[2] = e.z;
}
"""

_MODULE = None


def _module():
    global _MODULE
    if _MODULE is None:
        inc = [f"-I{REPO_ROOT / 'fastlight_rt' / 'kernels'}", f"-I{REPO_ROOT / 'fastlight_neural' / 'kernels'}"]
        _MODULE = cp.RawModule(code=PROBE, options=("-std=c++17", *inc))
    return _MODULE


def _env(elev_deg=20.0, rot_deg=30.0, bake=None, bake_sun=None, irr=None) -> EnvDesc:
    env = EnvDesc(
        mode="physical_sky",
        sun_dir=sun_direction_from_blender(math.radians(elev_deg), math.radians(rot_deg)).tolist(),
        sun_elevation_rad=math.radians(elev_deg),
        sun_azimuth_rad=math.radians(rot_deg),
        intensity=0.5,
        sky_intensity=1.25,
        sun_intensity=2.0,
        sun_disc=True,
    )
    env.sky_bake = bake
    env.sky_bake_sun_dir = None if bake_sun is None else list(bake_sun)
    env.sun_bake_irradiance = irr
    return env


def _table(h=32, w=64) -> np.ndarray:
    rng = np.random.default_rng(3)
    return (0.2 + rng.random((h, w, 3))).astype(np.float32)


def _gpu_table(table: np.ndarray) -> cp.ndarray:
    t = np.zeros((*table.shape[:2], 4), np.float32)
    t[..., :3] = table
    return cp.asarray(t)


def _eval(env: EnvDesc, table_gpu, dirs: np.ndarray, v2: bool, disc: bool = False) -> np.ndarray:
    env_bytes = _pack_env(SimpleNamespace(env=env), table_gpu)
    d = cp.asarray(dirs, dtype=cp.float32)
    out = cp.zeros_like(d)
    n = len(dirs)
    _module().get_function("sky")(
        ((n + 127) // 128,), (128,), (np.int32(n), np.void(env_bytes), d, np.int32(v2), np.int32(disc), out)
    )
    return out.get()


def _bilinear(table: np.ndarray, d: np.ndarray, rot: float = 0.0) -> np.ndarray:
    h, w, _ = table.shape
    u = ((np.arctan2(d[:, 0], d[:, 1]) - rot) / (2 * np.pi) + 0.5) % 1.0
    v = np.arccos(np.clip(d[:, 2], -1, 1)) / np.pi
    fx, fy = u * w - 0.5, v * h - 0.5
    x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    tx, ty = (fx - x0)[:, None], (fy - y0)[:, None]
    x1, x0 = (x0 + 1) % w, x0 % w
    y1, y0 = np.clip(y0 + 1, 0, h - 1), np.clip(y0, 0, h - 1)
    top = table[y0, x0] * (1 - tx) + table[y0, x1] * tx
    bot = table[y1, x0] * (1 - tx) + table[y1, x1] * tx
    return top * (1 - ty) + bot * ty


def _dirs(n=4096) -> np.ndarray:
    d = np.random.default_rng(5).normal(size=(n, 3))
    return (d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float32)


@CUDA_REQUIRED
def test_env_struct_matches_the_python_packer():
    out = cp.zeros(2, cp.int32)
    _module().get_function("layout")((1,), (1,), (out,))
    size, table_offset = out.get().tolist()
    assert size == len(_pack_env(SimpleNamespace(env=_env())))
    assert table_offset == 128


@CUDA_REQUIRED
@pytest.mark.parametrize("v2", [False, True], ids=["pt_sky", "rt_sky"])
def test_baked_table_is_looked_up_bilinearly_and_scaled(v2):
    env0 = _env()
    table = _table()
    env = _env(bake=table, bake_sun=env0.sun_dir)
    dirs = _dirs()
    got = _eval(env, _gpu_table(table), dirs, v2)
    np.testing.assert_allclose(got, _bilinear(table, dirs) * 0.5 * 1.25, rtol=2e-4, atol=1e-6)


@CUDA_REQUIRED
def test_turning_the_sun_rotates_the_baked_sky_with_it():
    table = _table()
    baked = _env(rot_deg=30.0)
    env = _env(rot_deg=30.0, bake=table, bake_sun=baked.sun_dir)
    turned = _env(rot_deg=75.0, bake=table, bake_sun=baked.sun_dir)
    dirs = _dirs()
    a = math.radians(45.0)  # Turning the sun by rotation +a moves azimuth atan2(x, y) by +a.
    rot = np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]], np.float32)
    g = _gpu_table(table)
    np.testing.assert_allclose(_eval(turned, g, dirs @ rot.T, True), _eval(env, g, dirs, True), rtol=2e-3, atol=1e-5)


@CUDA_REQUIRED
def test_a_new_sun_elevation_falls_back_to_the_analytic_sky():
    table = _table()
    baked = _env(elev_deg=20.0)
    moved = _env(elev_deg=35.0, bake=table, bake_sun=baked.sun_dir, irr=[9.0, 8.0, 7.0])
    assert not moved.sky_bake_usable()
    dirs = _dirs()
    analytic = _env(elev_deg=35.0)
    np.testing.assert_array_equal(_eval(moved, _gpu_table(table), dirs, True, True), _eval(analytic, None, dirs, True, True))


@CUDA_REQUIRED
def test_measured_sun_irradiance_replaces_the_model():
    baked = _env()
    env = _env(bake=_table(), bake_sun=baked.sun_dir, irr=[9.0, 8.0, 7.0])
    out = cp.zeros(3, cp.float32)
    _module().get_function("sun")((1,), (1,), (np.void(_pack_env(SimpleNamespace(env=env), _gpu_table(_table()))), out))
    np.testing.assert_allclose(out.get(), np.array([9.0, 8.0, 7.0]) * 0.5 * 2.0, rtol=1e-6)


def test_bake_survives_save_and_load(tmp_path: Path):
    table = _table(8, 16)
    env = _env(bake=table, bake_sun=_env().sun_dir, irr=[1.0, 2.0, 3.0])
    scene = FastLightScene(
        positions=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32),
        normals=np.tile(np.array([[0, 0, 1]], np.float32), (3, 1)),
        tangents=np.tile(np.array([[1, 0, 0, 1]], np.float32), (3, 1)),
        uvs=np.zeros((3, 2), np.float32),
        indices=np.array([[0, 1, 2]], np.uint32),
        tri_material_ids=np.zeros(1, np.uint32),
        tri_object_ids=np.zeros(1, np.uint32),
        instances=[InstanceDesc(name="tri", object_id=0, tri_start=0, tri_count=1)],
        materials=[MaterialDesc(name="m")],
        textures=[],
        lights=[],
        env=env,
        camera=CameraDesc(),
    )
    scene.save(tmp_path)
    loaded = FastLightScene.load(tmp_path).env
    np.testing.assert_array_equal(loaded.sky_bake, table)
    assert loaded.sky_bake_sun_dir == pytest.approx(env.sky_bake_sun_dir)
    assert loaded.sun_bake_irradiance == pytest.approx([1.0, 2.0, 3.0])
    assert loaded.sky_bake_usable()


@CUDA_REQUIRED
@pytest.mark.skipif(os.environ.get("FASTLIGHT_SKIP_GPU") == "1", reason="GPU disabled")
def test_realtime_sky_matches_cycles_in_the_hero_scene():
    import torch

    from fastlight_neural.pipeline import FastLightNeuralPipeline, NeuralConfig
    from scipy import ndimage

    scene = FastLightScene.load(REPO_ROOT / "scenes" / "exported" / "scene2")
    if not scene.env.sky_bake_usable():
        pytest.skip("scene2 export has no sky bake")
    pipe = FastLightNeuralPipeline(
        scene,
        NeuralConfig(spp=1, online_train=False, enable_temporal=False, use_jitter=False),
        init_weights=REPO_ROOT / "models" / "pretrained_nirc.pt",
    )
    res = pipe.render_frame(width=1280, height=720, return_agx=False, return_linear=True)
    depth = pipe.restir_buf.prev_pos_depth[: 1280 * 720, 3].cpu().numpy().reshape(720, 1280)
    sky = ndimage.binary_erosion(~((depth > 0) & (depth < 1e5)), iterations=3)
    ref = np.load(REPO_ROOT / "scenes" / "references" / "scene2" / "ref_linear_720p.npy")[..., :3]
    assert sky.mean() > 0.05
    ratio = res.linear_rgb[sky].mean(0) / ref[sky].mean(0)
    np.testing.assert_allclose(ratio, 1.0, atol=0.01)
    del pipe
    torch.cuda.empty_cache()
