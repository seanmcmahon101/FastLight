"""Blender AgX view transform (sRGB display), from a lookup table baked by Blender.

blender_tools/bake_agx_lut.py pushes a grid of scene-linear Rec.709 colours through
Blender's own OCIO AgX (the transform the Cycles references were saved with) and
stores the display code values in data/agx_lut.npz. The grid is spaced evenly in
log2 per channel; tetrahedral lookup in it matches Blender to ~0.15 of an 8-bit
step on average. fastlight_neural's GPU tonemap reads the same table (agx_lut_float4).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

LUT_PATH = Path(__file__).resolve().parent / "data" / "agx_lut.npz"

# Accepted look names -> table key in agx_lut.npz.
_LOOK_KEYS = {
    "medium high contrast": "mhc",
    "agx - medium high contrast": "mhc",
    "none": "base",
    "base contrast": "base",
    "agx - base contrast": "base",
}


def look_key(look: str) -> str:
    key = _LOOK_KEYS.get(look.strip().lower())
    if key is None:
        raise ValueError(f"Unsupported AgX look: {look!r}")
    return key


@lru_cache(maxsize=None)
def load_agx_lut(look: str = "Medium High Contrast") -> tuple[np.ndarray, float, float]:
    """(table float32[N, N, N, 3] indexed [r, g, b], log2 of node 1's domain start, log2 max).

    Node 0 is black; nodes 1..N-1 sit evenly in log2 between log_min and log_max.
    """
    with np.load(LUT_PATH) as z:
        table = z[look_key(look)].astype(np.float32) / np.float32(65535.0)
        return table, float(z["log_min"]), float(z["log_max"])


def lut_coords(c: np.ndarray, n: int, log_min: float, log_max: float) -> np.ndarray:
    """Continuous grid coordinates in [0, n - 1) for non-negative linear values."""
    v1 = np.float32(2.0 ** (log_min + (log_max - log_min) / (n - 1)))
    u = (np.log2(np.maximum(c, v1)) - np.float32(log_min)) * np.float32((n - 1) / (log_max - log_min))
    u = np.where(c < v1, c / v1, u)  # Between black (node 0) and node 1: linear in value.
    return np.clip(u, 0.0, np.float32(n - 1 - 1e-4))


def agx_tonemap(
    linear_rgb: np.ndarray,
    exposure: float = 0.0,
    look: str = "Medium High Contrast",
    as_uint8: bool = False,
) -> np.ndarray:
    """Apply Blender's AgX view transform with sRGB display encoding.

    Args:
        linear_rgb: Scene-linear Rec.709 RGB array (..., 3).
        exposure: Exposure value in EV stops (scales by 2**exposure).
        look: "None" (or "Base Contrast") or "Medium High Contrast" (or "AgX - Medium High Contrast").
        as_uint8: If True, returns uint8 in [0, 255]; else float32 in [0, 1].
    """
    table, log_min, log_max = load_agx_lut(look)
    n = table.shape[0]
    rgb = np.asarray(linear_rgb, dtype=np.float32)
    shape = rgb.shape
    rgb = np.nan_to_num(rgb, nan=0.0, posinf=65504.0, neginf=0.0).reshape(-1, 3)
    c = np.maximum(rgb * np.float32(2.0 ** float(exposure)), 0.0)

    u = lut_coords(c, n, log_min, log_max)
    i = np.minimum(u.astype(np.int64), n - 2)
    f = (u - i).astype(np.float32)
    # Tetrahedral interpolation (as OCIO does for AgX): walk from the cell's low
    # corner along axes in order of decreasing fraction. Greys stay on the cube
    # diagonal, so they only blend grey nodes and the ramp stays monotonic.
    order = np.argsort(-f, axis=1, kind="stable")
    fs = np.take_along_axis(f, order, axis=1)
    weights = (1.0 - fs[:, 0], fs[:, 0] - fs[:, 1], fs[:, 1] - fs[:, 2], fs[:, 2])
    corner = i.copy()
    rows = np.arange(len(c))
    out = weights[0][:, None] * table[corner[:, 0], corner[:, 1], corner[:, 2]]
    for step in range(3):
        corner[rows, order[:, step]] += 1
        out += weights[step + 1][:, None] * table[corner[:, 0], corner[:, 1], corner[:, 2]]
    srgb = np.clip(out, 0.0, 1.0).reshape(shape)

    if as_uint8:
        return np.rint(srgb * 255.0).astype(np.uint8)
    return srgb.astype(np.float32)


def agx_lut_float4(look: str = "Medium High Contrast") -> tuple[np.ndarray, int, float, float]:
    """The table as float32[N^3, 4] (rgb + pad, index (r * N + g) * N + b) for GPU upload."""
    table, log_min, log_max = load_agx_lut(look)
    n = table.shape[0]
    packed = np.zeros((n * n * n, 4), dtype=np.float32)
    packed[:, :3] = table.reshape(-1, 3)
    return packed, n, log_min, log_max
