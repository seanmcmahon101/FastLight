"""Shared camera sequence for the head-to-head comparison (see HEADTOHEAD.md).

Pure-Python math so it can be imported both from Blender's bundled Python and
from the FastLight venv. World space is Blender's (Z up).

Frames 0..11 use the scene camera unchanged. In frames 12..35 the camera
orbits the point TARGET_DIST m ahead of the scene camera: yaw rises linearly
to MAX_YAW rad about the world Z axis through that point, and height rises
linearly to MAX_RISE m. The camera always looks at that point (world up = +Z).
"""

from __future__ import annotations

import math

NUM_FRAMES = 36
STATIC_FRAMES = 12
TARGET_DIST = 4.0
MAX_YAW = 0.20
MAX_RISE = 0.10
SCORED_MOTION_FRAMES = (19, 27, 35)
STATIC_SCORED_FRAME = 55  # 0-based index of frame 56 in the static regime
STATIC_NUM_FRAMES = 56


def _norm(v):
    n = math.sqrt(sum(c * c for c in v))
    return [c / max(n, 1e-12) for c in v]


def pose(base_pos, base_fwd, frame):
    """Return (position, target) for `frame`, or None if the base camera is used unchanged."""
    if frame < STATIC_FRAMES:
        return None
    fwd = _norm(base_fwd)
    tgt = [base_pos[i] + TARGET_DIST * fwd[i] for i in range(3)]
    u = float(frame - (STATIC_FRAMES - 1)) / float(NUM_FRAMES - STATIC_FRAMES)
    ang = MAX_YAW * u
    ca, sa = math.cos(ang), math.sin(ang)
    off = [base_pos[i] - tgt[i] for i in range(3)]
    pos = [
        tgt[0] + ca * off[0] - sa * off[1],
        tgt[1] + sa * off[0] + ca * off[1],
        tgt[2] + off[2] + MAX_RISE * u,
    ]
    return pos, tgt
