"""Bake Blender's AgX view transform into the lookup table fastlight_rt.agx uses.

    blender --background --factory-startup --python blender_tools/bake_agx_lut.py

Samples a LUT_SIZE^3 grid of scene-linear Rec.709 colours, spaced evenly in log2
per channel from LOG_MIN to LOG_MAX (node 0 is black), pushes it through Blender's
OCIO AgX for each look, and writes fastlight_rt/data/agx_lut.npz. Tetrahedral
lookup in this grid (fastlight_rt.agx) stays within ~0.15 of an 8-bit step of
Blender on average on the hero-scene frames.

Above LOG_MAX (about 130 per channel) every AgX inset channel is already past the
white point, so clamping there does not change the output.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from agx_via_blender import display_encode  # noqa: E402

LUT_SIZE = 97
LOG_MIN = math.log2(0.18) - 15.0
LOG_MAX = math.log2(0.18) + 9.5
# npz key -> Blender look name
LOOKS = {"mhc": "AgX - Medium High Contrast", "base": "None"}
OUT = HERE.parent / "fastlight_rt" / "data" / "agx_lut.npz"


def main() -> None:
    n = LUT_SIZE
    v = np.exp2(LOG_MIN + (LOG_MAX - LOG_MIN) * np.arange(n) / (n - 1)).astype(np.float32)
    v[0] = 0.0
    r, g, b = np.meshgrid(v, v, v, indexing="ij")
    # Image row = b index, column = g * n + r, so the grid fits one 2D image.
    img = np.stack([r, g, b], -1).transpose(2, 1, 0, 3).reshape(n, n * n, 3)
    tables = {}
    for key, look in LOOKS.items():
        enc = display_encode(img, look)  # (n, n*n, 3)
        lut = enc.reshape(n, n, n, 3).transpose(2, 1, 0, 3)  # -> [r, g, b, 3]
        tables[key] = np.rint(np.clip(lut, 0.0, 1.0) * 65535.0).astype(np.uint16)
        print(f"[bake_agx_lut] {look}: mid-grey -> {lut[n // 2, n // 2, n // 2]}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT,
        log_min=np.float64(LOG_MIN),
        log_max=np.float64(LOG_MAX),
        blender_version=np.array(bpy.app.version_string),
        **tables,
    )
    print(f"[bake_agx_lut] wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
