"""SAH and LBVH builds must return the same closest hits as brute force."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("CUPY_CACHE_DIR", str(REPO_ROOT / ".cuda"))
import cupy as cp  # noqa: E402

from fastlight_rt.bvh import GPUBVH, sah_topology  # noqa: E402

CUDA_REQUIRED = pytest.mark.skipif(not cp.cuda.is_available(), reason="CUDA required")

PROBE = r"""
#include "bvh_kernels.cuh"

extern "C" __global__ void probe(
    int n_rays, int num_tris, const FLBVHNode* nodes, const float* positions,
    const unsigned int* indices, const float* origs, const float* dirs,
    float* out_t, int* out_tri, int* out_any
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rays) return;
    float3 o = make_float3(origs[i*3+0], origs[i*3+1], origs[i*3+2]);
    float3 d = make_float3(dirs[i*3+0], dirs[i*3+1], dirs[i*3+2]);
    FLHit h = fl_bvh_closest_hit(num_tris, nodes, positions, indices, o, d, 1e-4f, 1e30f);
    out_t[i] = h.hit ? h.t : -1.0f;
    out_tri[i] = h.tri_id;
    out_any[i] = fl_bvh_any_hit(num_tris, nodes, positions, indices, o, d, 1e-4f, 1e30f) ? 1 : 0;
}
"""


def _soup(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Small triangles scattered in a box plus a few huge wall-sized ones, the
    mix that hurts Morton ordering in the hero rooms."""
    centres = rng.uniform(-4.0, 4.0, size=(n, 1, 3))
    tris = centres + rng.normal(scale=0.15, size=(n, 3, 3))
    tris[:8] = rng.uniform(-6.0, 6.0, size=(8, 3, 3))
    return tris.reshape(-1, 3).astype(np.float32), np.arange(3 * n, dtype=np.uint32).reshape(n, 3)


def _brute_force(pos: np.ndarray, idx: np.ndarray, o: np.ndarray, d: np.ndarray) -> np.ndarray:
    v0, v1, v2 = (pos[idx[:, k]].astype(np.float64) for k in range(3))
    e1, e2 = v1 - v0, v2 - v0
    p = np.cross(d[:, None], e2[None])
    det = np.einsum("tk,rtk->rt", e1, p)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    tv = o[:, None] - v0[None]
    u = np.einsum("rtk,rtk->rt", tv, p) * inv
    q = np.cross(tv, e1[None])
    v = np.einsum("rk,rtk->rt", d, q) * inv
    t = np.einsum("tk,rtk->rt", e2, q) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-4)
    t = np.where(hit, t, np.inf)
    best = t.min(axis=1)
    return np.where(np.isfinite(best), best, -1.0)


def _probe(bvh: GPUBVH, pos: np.ndarray, idx: np.ndarray, o: np.ndarray, d: np.ndarray):
    mod = cp.RawModule(code=PROBE, options=("-std=c++17", f"-I{REPO_ROOT / 'fastlight_rt' / 'kernels'}"))
    n = len(o)
    t = cp.zeros(n, cp.float32)
    tri = cp.zeros(n, cp.int32)
    anyhit = cp.zeros(n, cp.int32)
    mod.get_function("probe")(
        ((n + 127) // 128,), (128,),
        (np.int32(n), np.int32(bvh.num_tris), bvh.nodes, cp.asarray(pos), cp.asarray(idx),
         cp.asarray(o, dtype=cp.float32), cp.asarray(d, dtype=cp.float32), t, tri, anyhit),
    )
    return cp.asnumpy(t), cp.asnumpy(tri), cp.asnumpy(anyhit)


def _depth(children: np.ndarray, n: int) -> int:
    depth, frontier = 0, [0]
    while frontier:
        depth += 1
        frontier = [int(c) for node in frontier for c in children[node] if c < n - 1]
    return depth


@CUDA_REQUIRED
@pytest.mark.parametrize("method", ["sah", "lbvh"])
def test_bvh_matches_brute_force_before_and_after_refit(method):
    rng = np.random.default_rng(7)
    pos, idx = _soup(rng, 600)
    o = rng.uniform(-5.0, 5.0, size=(2048, 3))
    d = rng.normal(size=(2048, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)

    bvh = GPUBVH()
    bvh.build(cp.asarray(pos), cp.asarray(idx), method=method)
    assert bvh.method == method
    t, tri, anyhit = _probe(bvh, pos, idx, o, d)
    ref = _brute_force(pos, idx, o, d)
    assert (ref >= 0).mean() > 0.3  # The rays actually hit things.
    np.testing.assert_array_equal(t >= 0, ref >= 0)
    np.testing.assert_allclose(t[ref >= 0], ref[ref >= 0], rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(anyhit, (ref >= 0).astype(np.int32))
    assert np.all(tri[ref < 0] == -1)

    # Refit keeps the topology and must still be exact after the mesh moves.
    moved = pos + rng.normal(scale=0.05, size=pos.shape).astype(np.float32)
    ptr = bvh.nodes.data.ptr
    bvh.refit(cp.asarray(moved), cp.asarray(idx))
    assert bvh.nodes.data.ptr == ptr
    t, _, _ = _probe(bvh, moved, idx, o, d)
    ref = _brute_force(moved, idx, o, d)
    np.testing.assert_array_equal(t >= 0, ref >= 0)
    np.testing.assert_allclose(t[ref >= 0], ref[ref >= 0], rtol=1e-4, atol=1e-4)


def test_sah_topology_is_a_complete_binary_tree_within_the_stack_limit():
    rng = np.random.default_rng(3)
    # Many identical centroids force the degenerate median fallback.
    lo = np.concatenate([rng.uniform(0, 1, size=(500, 3)), np.zeros((300, 3))]).astype(np.float32)
    hi = lo + 0.01
    n = len(lo)
    children, leaf_tris, parent = sah_topology(lo, hi)
    assert sorted(leaf_tris.tolist()) == list(range(n))
    assert sorted(children.ravel().tolist()) == list(range(1, 2 * n - 1))
    assert parent[0] == -1
    for node, (left, right) in enumerate(children):
        assert parent[left] == node and parent[right] == node
    assert _depth(children, n) < 60
