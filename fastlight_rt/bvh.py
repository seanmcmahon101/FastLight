"""GPU LBVH (30-bit Morton + GPU radix sort + Karras binary radix tree + atomic AABB refit)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

os.environ.setdefault("CUPY_CACHE_DIR", str(Path(__file__).resolve().parent.parent / ".cuda"))
import cupy as cp  # noqa: E402

_KERNELS_DIR = Path(__file__).resolve().parent / "kernels"

_LBVH_MODULE: cp.RawModule | None = None


def _get_lbvh_module() -> cp.RawModule:
    global _LBVH_MODULE
    if _LBVH_MODULE is None:
        import hashlib
        raw = (_KERNELS_DIR / "bvh_kernels.cuh").read_text(encoding="utf-8")
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        _LBVH_MODULE = cp.RawModule(
            code=f"// bvh_sha256: {digest}\n" + raw,
            options=("-std=c++17", f"-I{_KERNELS_DIR}"),
        )
    return _LBVH_MODULE


# Scenes up to this size get a CPU binned-SAH topology (about 0.1 ms per triangle);
# larger ones keep the GPU Morton LBVH. On the hero rooms SAH halves the expected
# traversal cost because large wall triangles wreck Morton-order clustering.
SAH_MAX_TRIS = 65536
SAH_BINS = 32
# Traversal kernels keep a 64-entry stack and silently drop overflow, so the tree
# depth must stay well below it. Past this depth splits fall back to the median,
# which adds at most log2(SAH_MAX_TRIS) = 16 levels: worst case 52 + 1 entries.
SAH_MAX_DEPTH = 36


def _surface_area(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    d = np.maximum(hi - lo, 0.0)
    return 2.0 * (d[..., 0] * d[..., 1] + d[..., 1] * d[..., 2] + d[..., 2] * d[..., 0])


def sah_topology(tri_lo: np.ndarray, tri_hi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Binned-SAH binary tree with one triangle per leaf, in the Karras layout used
    by the LBVH: internal nodes 0..N-2 (root 0), leaf k at index N-1+k.

    Returns (children int32[N-1, 2], leaf_tris int32[N], parent int32[2N-1]).
    Bounds are left to the GPU leaf-init and refit kernels.
    """
    n = len(tri_lo)
    cent = 0.5 * (tri_lo + tri_hi)
    children = np.zeros((max(n - 1, 0), 2), dtype=np.int32)
    leaf_tris = np.zeros(n, dtype=np.int32)
    parent = np.full(2 * n - 1, -1, dtype=np.int32)
    next_internal, next_leaf = 1, n - 1
    stack = [(np.arange(n), 0, 0)]
    while stack:
        ids, slot, depth = stack.pop()
        mask = None
        if depth < SAH_MAX_DEPTH:
            best = np.inf
            clo, chi = cent[ids].min(0), cent[ids].max(0)
            for ax in range(3):
                ext = chi[ax] - clo[ax]
                if ext <= 1e-12:
                    continue
                b = np.minimum(((cent[ids, ax] - clo[ax]) / ext * SAH_BINS).astype(np.int64), SAH_BINS - 1)
                cnt = np.bincount(b, minlength=SAH_BINS)
                blo = np.full((SAH_BINS, 3), np.inf, np.float32)
                bhi = np.full((SAH_BINS, 3), -np.inf, np.float32)
                np.minimum.at(blo, b, tri_lo[ids])
                np.maximum.at(bhi, b, tri_hi[ids])
                left_area = _surface_area(np.minimum.accumulate(blo), np.maximum.accumulate(bhi))
                right_area = _surface_area(
                    np.minimum.accumulate(blo[::-1])[::-1], np.maximum.accumulate(bhi[::-1])[::-1]
                )
                lc, rc = np.cumsum(cnt), np.cumsum(cnt[::-1])[::-1]
                cost = left_area[:-1] * lc[:-1] + right_area[1:] * rc[1:]
                cost[(lc[:-1] == 0) | (rc[1:] == 0)] = np.inf
                k = int(np.argmin(cost))
                if cost[k] < best:
                    best, mask = cost[k], b <= k
        if mask is None:
            # Degenerate centroids or depth cap: balanced median split.
            ax = int(np.argmax(cent[ids].max(0) - cent[ids].min(0)))
            order = np.argsort(cent[ids, ax], kind="stable")
            mask = np.zeros(len(ids), dtype=bool)
            mask[order[: len(ids) // 2]] = True
        for side, part in enumerate((ids[mask], ids[~mask])):
            if len(part) == 1:
                child = next_leaf
                leaf_tris[child - (n - 1)] = part[0]
                next_leaf += 1
            else:
                child = next_internal
                next_internal += 1
                stack.append((part, child, depth + 1))
            children[slot, side] = child
            parent[child] = slot
    assert next_internal == n - 1 and next_leaf == 2 * n - 1
    return children, leaf_tris, parent


class GPUBVH:
    """Compact GPU BVH2 (CPU binned SAH or GPU LBVH) over triangle meshes with
    zero-rebuild refit support."""

    def __init__(self) -> None:
        self.method: str = "lbvh"
        self.num_tris: int = 0
        self.nodes: cp.ndarray | None = None  # float32/int32 view: (num_nodes, 8) -> 32 bytes/node
        self.parent_ids: cp.ndarray | None = None  # int32[num_nodes]
        self.visited: cp.ndarray | None = None  # int32[max(num_tris - 1, 1)]
        self.morton_keys: cp.ndarray | None = None  # uint64[num_tris]
        self.sorted_keys: cp.ndarray | None = None  # uint64[num_tris]
        self.scene_min: np.ndarray = np.zeros(3, dtype=np.float32)
        self.scene_max: np.ndarray = np.ones(3, dtype=np.float32)

    def build(self, positions_gpu: cp.ndarray, indices_gpu: cp.ndarray, method: str = "auto") -> None:
        """Build from float32[V, 3] positions and uint32[T, 3] indices.

        method: "sah" (CPU binned-SAH topology), "lbvh" (GPU Morton), or "auto"
        (SAH up to SAH_MAX_TRIS triangles). Both share the node layout, leaf
        order key (low 32 bits of sorted_keys) and GPU refit.
        """
        if method not in ("auto", "sah", "lbvh"):
            raise ValueError(f"Unknown BVH method: {method}")
        assert positions_gpu.dtype == cp.float32 and positions_gpu.ndim == 2
        assert indices_gpu.dtype == cp.uint32 and indices_gpu.ndim == 2
        num_tris = int(indices_gpu.shape[0])
        self.num_tris = num_tris
        if num_tris == 0:
            self.nodes = cp.zeros((1, 8), dtype=cp.int32)
            self.parent_ids = cp.zeros((1,), dtype=cp.int32)
            self.visited = cp.zeros((1,), dtype=cp.int32)
            self.sorted_keys = cp.zeros((0,), dtype=cp.uint64)
            return

        mod = _get_lbvh_module()
        k_mortons = mod.get_function("fl_lbvh_mortons_kernel")
        k_init_leaves = mod.get_function("fl_lbvh_init_leaves_kernel")
        k_karras = mod.get_function("fl_lbvh_build_karras_kernel")
        k_refit = mod.get_function("fl_lbvh_refit_kernel")

        pmin = cp.asnumpy(positions_gpu.min(axis=0)).astype(np.float32) - 1e-4
        pmax = cp.asnumpy(positions_gpu.max(axis=0)).astype(np.float32) + 1e-4
        self.scene_min = pmin
        self.scene_max = pmax
        extent = np.maximum(pmax - pmin, 1e-5)
        inv_ext = (1.0 / extent).astype(np.float32)

        block = 256
        grid_tris = (num_tris + block - 1) // block
        num_nodes = max(2 * num_tris - 1, 1)
        use_sah = num_tris >= 2 and (method == "sah" or (method == "auto" and num_tris <= SAH_MAX_TRIS))
        if use_sah:
            self.method = "sah"
            pos = cp.asnumpy(positions_gpu)
            tri = pos[cp.asnumpy(indices_gpu).astype(np.int64)]
            children, leaf_tris, parent = sah_topology(tri.min(axis=1), tri.max(axis=1))
            nodes = np.zeros((num_nodes, 8), dtype=np.int32)
            nodes[: num_tris - 1, 3] = children[:, 0]
            nodes[: num_tris - 1, 7] = -children[:, 1]
            self.nodes = cp.asarray(nodes)
            self.parent_ids = cp.asarray(parent)
            self.visited = cp.zeros((num_tris - 1,), dtype=cp.int32)
            # Leaf k holds triangle leaf_tris[k]; leaf init reads it from the low bits.
            self.sorted_keys = cp.asarray(leaf_tris.astype(np.uint64))
            self.morton_keys = self.sorted_keys
            # Same bound computation as refit: leaves from triangles, then bottom-up.
            k_init_leaves(
                (grid_tris,),
                (block,),
                (np.int32(num_tris), positions_gpu, indices_gpu, self.sorted_keys,
                 self.nodes, self.parent_ids, self.visited),
            )
            k_refit((grid_tris,), (block,), (np.int32(num_tris), self.nodes, self.parent_ids, self.visited))
            return
        self.method = "lbvh"

        self.morton_keys = cp.empty((num_tris,), dtype=cp.uint64)
        k_mortons(
            (grid_tris,),
            (block,),
            (
                np.int32(num_tris),
                positions_gpu,
                indices_gpu,
                np.float32(pmin[0]),
                np.float32(pmin[1]),
                np.float32(pmin[2]),
                np.float32(inv_ext[0]),
                np.float32(inv_ext[1]),
                np.float32(inv_ext[2]),
                self.morton_keys,
            ),
        )

        # GPU radix sort via CuPy/CUB
        self.sorted_keys = cp.sort(self.morton_keys)

        self.nodes = cp.zeros((num_nodes, 8), dtype=cp.int32)
        self.parent_ids = cp.full((num_nodes,), -1, dtype=cp.int32)
        self.visited = cp.zeros((max(num_tris - 1, 1),), dtype=cp.int32)

        k_init_leaves(
            (grid_tris,),
            (block,),
            (
                np.int32(num_tris),
                positions_gpu,
                indices_gpu,
                self.sorted_keys,
                self.nodes,
                self.parent_ids,
                self.visited,
            ),
        )

        if num_tris >= 2:
            grid_int = ((num_tris - 1) + block - 1) // block
            k_karras(
                (grid_int,),
                (block,),
                (
                    np.int32(num_tris),
                    self.sorted_keys,
                    self.nodes,
                    self.parent_ids,
                ),
            )
            k_refit(
                (grid_tris,),
                (block,),
                (
                    np.int32(num_tris),
                    self.nodes,
                    self.parent_ids,
                    self.visited,
                ),
            )

    def refit(self, positions_gpu: cp.ndarray, indices_gpu: cp.ndarray) -> None:
        """Fast bottom-up atomic AABB refit for dynamic vertex deformations/transforms."""
        if self.num_tris == 0 or self.nodes is None or self.sorted_keys is None:
            return
        mod = _get_lbvh_module()
        k_init_leaves = mod.get_function("fl_lbvh_init_leaves_kernel")
        k_refit = mod.get_function("fl_lbvh_refit_kernel")
        block = 256
        grid_tris = (self.num_tris + block - 1) // block
        k_init_leaves(
            (grid_tris,),
            (block,),
            (
                np.int32(self.num_tris),
                positions_gpu,
                indices_gpu,
                self.sorted_keys,
                self.nodes,
                self.parent_ids,
                self.visited,
            ),
        )
        if self.num_tris >= 2:
            k_refit(
                (grid_tris,),
                (block,),
                (
                    np.int32(self.num_tris),
                    self.nodes,
                    self.parent_ids,
                    self.visited,
                ),
            )
