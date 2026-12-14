"""FastLightScene canonical interchange schema (scene.json + 16-byte-aligned scene.bin).

Coordinate convention: Right-handed Z-up (matching Blender world space; meters).
All binary arrays in scene.bin are little-endian and 16-byte aligned so both Python
and the Stage 3 C++ runtime read the exact same binary layout with zero external parsers.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


def _align16(n: int) -> int:
    return (n + 15) & ~15


def _vec3(x: Any, default: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> list[float]:
    if x is None:
        return [float(default[0]), float(default[1]), float(default[2])]
    return [float(x[0]), float(x[1]), float(x[2])]


def _mat4_identity() -> list[float]:
    return [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]


@dataclass
class InstanceDesc:
    object_id: int
    tri_start: int
    tri_count: int
    transform: list[float] = field(default_factory=_mat4_identity)
    prev_transform: list[float] = field(default_factory=_mat4_identity)
    dynamic: bool = False
    name: str = ""


@dataclass
class MaterialDesc:
    name: str = "Default"
    base_color: list[float] = field(default_factory=lambda: [0.8, 0.8, 0.8])
    metallic: float = 0.0
    roughness: float = 0.5
    ior: float = 1.45
    transmission: float = 0.0
    emission: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    emission_strength: float = 0.0
    normal_strength: float = 1.0
    double_sided: bool = True
    base_color_tex: int = -1
    roughness_tex: int = -1
    metallic_tex: int = -1
    metallic_roughness_tex: int = -1
    mr_packed: bool = False
    normal_tex: int = -1
    emission_tex: int = -1

    def __post_init__(self) -> None:
        self.base_color = _vec3(self.base_color, (0.8, 0.8, 0.8))
        self.emission = _vec3(self.emission, (0.0, 0.0, 0.0))
        self.metallic = float(np.clip(self.metallic, 0.0, 1.0))
        self.roughness = float(np.clip(self.roughness, 0.02, 1.0))
        self.ior = float(max(self.ior, 1.0))
        self.transmission = float(np.clip(self.transmission, 0.0, 1.0))
        self.emission_strength = float(max(self.emission_strength, 0.0))
        self.normal_strength = float(max(self.normal_strength, 0.0))


@dataclass
class TextureDesc:
    name: str
    width: int
    height: int
    channels: int = 4
    colorspace: str = "linear"  # "linear" or "srgb" (stored decoded linear float32[H,W,4] in scene.bin)
    data: np.ndarray | None = field(default=None, repr=False)
    buffer_key: str = ""

    def to_meta(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "width": int(self.width),
            "height": int(self.height),
            "channels": int(self.channels),
            "colorspace": self.colorspace,
            "buffer_key": self.buffer_key,
        }


@dataclass
class LightDesc:
    light_type: str  # "AREA" | "SUN" | "POINT"
    position: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    u_axis: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0])
    v_axis: list[float] = field(default_factory=lambda: [0.0, 1.0, 0.0])
    normal: list[float] = field(default_factory=lambda: [0.0, 0.0, -1.0])
    direction: list[float] = field(default_factory=lambda: [0.0, 0.0, -1.0])  # direction TO light for SUN, or emission dir
    size_x: float = 1.0
    size_y: float = 1.0
    angular_diameter_rad: float = 0.009512
    radius: float = 0.1
    color: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    power: float = 100.0
    irradiance: float = 1.0
    two_sided: bool = False
    name: str = ""

    def __post_init__(self) -> None:
        self.light_type = self.light_type.upper()
        if self.light_type not in ("AREA", "SUN", "POINT"):
            raise ValueError(f"Unsupported light_type: {self.light_type}")
        self.position = _vec3(self.position)
        self.u_axis = _vec3(self.u_axis, (1.0, 0.0, 0.0))
        self.v_axis = _vec3(self.v_axis, (0.0, 1.0, 0.0))
        self.normal = _vec3(self.normal, (0.0, 0.0, -1.0))
        self.direction = _vec3(self.direction, (0.0, 0.0, -1.0))
        self.color = _vec3(self.color, (1.0, 1.0, 1.0))
        self.size_x = float(max(self.size_x, 1e-4))
        self.size_y = float(max(self.size_y, 1e-4))
        self.radius = float(max(self.radius, 1e-4))
        self.angular_diameter_rad = float(max(self.angular_diameter_rad, 1e-4))
        self.power = float(max(self.power, 0.0))
        self.irradiance = float(max(self.irradiance, 0.0))


@dataclass
class EnvDesc:
    mode: str = "constant"  # "physical_sky" | "hdri" | "constant"
    color: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    intensity: float = 1.0
    sun_dir: list[float] = field(default_factory=lambda: [0.0, 0.93969, 0.34202])
    sun_elevation_rad: float = math.radians(20.0)
    sun_azimuth_rad: float = 0.0
    turbidity: float = 2.2
    ground_albedo: list[float] = field(default_factory=lambda: [0.3, 0.3, 0.3])
    sky_intensity: float = 1.0
    sun_intensity: float = 1.0
    sun_disc: bool = True
    sun_angular_diameter_rad: float = 0.009512
    zenith_tint: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    horizon_tint: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    hdri_width: int = 0
    hdri_height: int = 0
    env_map: np.ndarray | None = field(default=None, repr=False)
    env_marginal_cdf: np.ndarray | None = field(default=None, repr=False)
    env_cond_cdf: np.ndarray | None = field(default=None, repr=False)
    # Blender's own sky, baked by blender_tools/bake_sky.py: (H, W, 3) radiance per
    # unit intensity without the sun disc, for a sun at sky_bake_sun_dir, plus the
    # disc's measured irradiance per unit intensity and sun_intensity. Renderers
    # use them only while the sun keeps that elevation (sky_bake_usable).
    sky_bake: np.ndarray | None = field(default=None, repr=False)
    sky_bake_sun_dir: list[float] | None = None
    sun_bake_irradiance: list[float] | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("physical_sky", "hdri", "constant"):
            raise ValueError(f"Unsupported env mode: {self.mode}")
        self.color = _vec3(self.color)
        d = np.asarray(self.sun_dir, dtype=np.float64)
        n = np.linalg.norm(d)
        if n > 1e-8:
            d = d / n
        else:
            d = np.array([0.0, math.cos(self.sun_elevation_rad), math.sin(self.sun_elevation_rad)])
        self.sun_dir = [float(d[0]), float(d[1]), float(d[2])]
        self.ground_albedo = _vec3(self.ground_albedo, (0.3, 0.3, 0.3))
        self.zenith_tint = _vec3(self.zenith_tint, (1.0, 1.0, 1.0))
        self.horizon_tint = _vec3(self.horizon_tint, (1.0, 1.0, 1.0))
        if self.sky_bake_sun_dir is not None:
            self.sky_bake_sun_dir = _vec3(self.sky_bake_sun_dir)
        if self.sun_bake_irradiance is not None:
            self.sun_bake_irradiance = _vec3(self.sun_bake_irradiance)

    def sky_bake_usable(self) -> bool:
        """True when the baked sky applies: a physical sky with the sun at the baked elevation."""
        return (
            self.mode == "physical_sky"
            and self.sky_bake is not None
            and self.sky_bake_sun_dir is not None
            and abs(self.sun_dir[2] - self.sky_bake_sun_dir[2]) < 1e-4
        )

    def to_meta(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "color": list(self.color),
            "intensity": float(self.intensity),
            "sun_dir": list(self.sun_dir),
            "sun_elevation_rad": float(self.sun_elevation_rad),
            "sun_azimuth_rad": float(self.sun_azimuth_rad),
            "turbidity": float(self.turbidity),
            "ground_albedo": list(self.ground_albedo),
            "sky_intensity": float(self.sky_intensity),
            "sun_intensity": float(self.sun_intensity),
            "sun_disc": bool(self.sun_disc),
            "sun_angular_diameter_rad": float(self.sun_angular_diameter_rad),
            "zenith_tint": list(self.zenith_tint),
            "horizon_tint": list(self.horizon_tint),
            "hdri_width": int(self.hdri_width),
            "hdri_height": int(self.hdri_height),
            "sky_bake_sun_dir": None if self.sky_bake_sun_dir is None else list(self.sky_bake_sun_dir),
            "sun_bake_irradiance": None if self.sun_bake_irradiance is None else list(self.sun_bake_irradiance),
        }


@dataclass
class CameraDesc:
    position: list[float] = field(default_factory=lambda: [0.0, -4.0, 1.5])
    forward: list[float] = field(default_factory=lambda: [0.0, 1.0, 0.0])
    right: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0])
    up: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0])
    fov_y_rad: float = math.radians(45.0)
    width: int = 1280
    height: int = 720
    near: float = 0.05
    far: float = 1000.0
    exposure: float = 0.0
    view_proj: list[float] = field(default_factory=_mat4_identity)
    prev_view_proj: list[float] = field(default_factory=_mat4_identity)

    def __post_init__(self) -> None:
        self.position = _vec3(self.position, (0.0, -4.0, 1.5))
        self.forward = _vec3(self.forward, (0.0, 1.0, 0.0))
        self.right = _vec3(self.right, (1.0, 0.0, 0.0))
        self.up = _vec3(self.up, (0.0, 0.0, 1.0))
        self.fov_y_rad = float(self.fov_y_rad)
        self.width = int(self.width)
        self.height = int(self.height)
        self.near = float(self.near)
        self.far = float(self.far)
        self.exposure = float(self.exposure)
        if len(self.view_proj) != 16 or self.view_proj == _mat4_identity():
            self.view_proj = self.compute_view_proj()
        if len(self.prev_view_proj) != 16 or self.prev_view_proj == _mat4_identity():
            self.prev_view_proj = list(self.view_proj)

    def compute_view_proj(self) -> list[float]:
        """Compute row-major 4x4 clip-space matrix mapping world (x,y,z,1) -> (cx,cy,cz,cw)
        with x/w in [-1,1] left-to-right, y/w in [-1,1] bottom-to-top, z/w in [0,1] near-to-far."""
        pos = np.asarray(self.position, dtype=np.float64)
        fwd = np.asarray(self.forward, dtype=np.float64)
        fwd = fwd / max(np.linalg.norm(fwd), 1e-12)
        rgt = np.asarray(self.right, dtype=np.float64)
        rgt = rgt / max(np.linalg.norm(rgt), 1e-12)
        up = np.asarray(self.up, dtype=np.float64)
        up = up / max(np.linalg.norm(up), 1e-12)

        # View matrix (camera space: +X right, +Y up, -Z forward)
        view = np.eye(4, dtype=np.float64)
        view[0, :3] = rgt
        view[1, :3] = up
        view[2, :3] = -fwd
        view[0, 3] = -np.dot(rgt, pos)
        view[1, 3] = -np.dot(up, pos)
        view[2, 3] = np.dot(fwd, pos)

        aspect = float(self.width) / max(float(self.height), 1.0)
        f = 1.0 / math.tan(0.5 * self.fov_y_rad)
        n, far = self.near, self.far
        proj = np.zeros((4, 4), dtype=np.float64)
        proj[0, 0] = f / aspect
        proj[1, 1] = f
        proj[2, 2] = far / (n - far)
        proj[2, 3] = (far * n) / (n - far)
        proj[3, 2] = -1.0
        vp = proj @ view
        return [float(v) for v in vp.ravel()]

    @classmethod
    def from_look_at(
        cls,
        position: tuple[float, float, float],
        target: tuple[float, float, float],
        world_up: tuple[float, float, float] = (0.0, 0.0, 1.0),
        fov_y_deg: float = 45.0,
        width: int = 1280,
        height: int = 720,
        exposure: float = 0.0,
    ) -> "CameraDesc":
        pos = np.asarray(position, dtype=np.float64)
        tgt = np.asarray(target, dtype=np.float64)
        up_w = np.asarray(world_up, dtype=np.float64)
        fwd = tgt - pos
        fwd = fwd / max(np.linalg.norm(fwd), 1e-12)
        rgt = np.cross(fwd, up_w)
        if np.linalg.norm(rgt) < 1e-8:
            rgt = np.array([1.0, 0.0, 0.0])
        rgt = rgt / np.linalg.norm(rgt)
        up = np.cross(rgt, fwd)
        up = up / np.linalg.norm(up)
        cam = cls(
            position=pos.tolist(),
            forward=fwd.tolist(),
            right=rgt.tolist(),
            up=up.tolist(),
            fov_y_rad=math.radians(fov_y_deg),
            width=width,
            height=height,
            exposure=exposure,
        )
        cam.view_proj = cam.compute_view_proj()
        cam.prev_view_proj = list(cam.view_proj)
        return cam


@dataclass
class FastLightScene:
    positions: np.ndarray  # float32[V, 3]
    normals: np.ndarray  # float32[V, 3]
    tangents: np.ndarray  # float32[V, 4]
    uvs: np.ndarray  # float32[V, 2]
    indices: np.ndarray  # uint32[T, 3]
    tri_material_ids: np.ndarray  # uint32[T]
    tri_object_ids: np.ndarray  # uint32[T]
    instances: list[InstanceDesc] = field(default_factory=list)
    materials: list[MaterialDesc] = field(default_factory=list)
    textures: list[TextureDesc] = field(default_factory=list)
    lights: list[LightDesc] = field(default_factory=list)
    env: EnvDesc = field(default_factory=EnvDesc)
    camera: CameraDesc = field(default_factory=CameraDesc)
    emissive_tri_indices: np.ndarray = field(
        default_factory=lambda: np.zeros((0,), dtype=np.uint32)
    )
    emissive_tri_cdf: np.ndarray = field(
        default_factory=lambda: np.zeros((0,), dtype=np.float32)
    )
    emissive_total_power: float = 0.0

    def __post_init__(self) -> None:
        self.positions = np.ascontiguousarray(self.positions, dtype=np.float32)
        self.normals = np.ascontiguousarray(self.normals, dtype=np.float32)
        self.tangents = np.ascontiguousarray(self.tangents, dtype=np.float32)
        self.uvs = np.ascontiguousarray(self.uvs, dtype=np.float32)
        self.indices = np.ascontiguousarray(self.indices, dtype=np.uint32)
        self.tri_material_ids = np.ascontiguousarray(self.tri_material_ids, dtype=np.uint32)
        self.tri_object_ids = np.ascontiguousarray(self.tri_object_ids, dtype=np.uint32)
        self.emissive_tri_indices = np.ascontiguousarray(self.emissive_tri_indices, dtype=np.uint32)
        self.emissive_tri_cdf = np.ascontiguousarray(self.emissive_tri_cdf, dtype=np.float32)

        v = self.positions.shape[0]
        t = self.indices.shape[0]
        assert self.positions.shape == (v, 3)
        assert self.normals.shape == (v, 3)
        assert self.tangents.shape == (v, 4)
        assert self.uvs.shape == (v, 2)
        assert self.indices.shape == (t, 3)
        assert self.tri_material_ids.shape == (t,)
        assert self.tri_object_ids.shape == (t,)
        if self.emissive_tri_indices.size == 0 and t > 0 and len(self.materials) > 0:
            self.build_emissive_cdf()
        if self.env.mode == "hdri" and self.env.env_map is not None and self.env.env_marginal_cdf is None:
            self.build_hdri_cdf()

    @property
    def num_vertices(self) -> int:
        return int(self.positions.shape[0])

    @property
    def num_triangles(self) -> int:
        return int(self.indices.shape[0])

    @property
    def scene_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if self.positions.shape[0] == 0:
            return np.zeros(3, dtype=np.float32), np.ones(3, dtype=np.float32)
        return self.positions.min(axis=0), self.positions.max(axis=0)

    def build_emissive_cdf(self) -> None:
        t = self.num_triangles
        if t == 0 or not self.materials:
            self.emissive_tri_indices = np.zeros((0,), dtype=np.uint32)
            self.emissive_tri_cdf = np.zeros((0,), dtype=np.float32)
            self.emissive_total_power = 0.0
            return
        mat_power = np.array(
            [
                m.emission_strength * (0.2126 * m.emission[0] + 0.7152 * m.emission[1] + 0.0722 * m.emission[2])
                if m.emission_tex < 0
                else max(m.emission_strength, 1e-3)
                for m in self.materials
            ],
            dtype=np.float64,
        )
        tri_p = mat_power[self.tri_material_ids]
        em_mask = tri_p > 0.0
        if not em_mask.any():
            self.emissive_tri_indices = np.zeros((0,), dtype=np.uint32)
            self.emissive_tri_cdf = np.zeros((0,), dtype=np.float32)
            self.emissive_total_power = 0.0
            return
        em_idx = np.nonzero(em_mask)[0].astype(np.uint32)
        tri = self.indices[em_idx]
        p0 = self.positions[tri[:, 0]].astype(np.float64)
        p1 = self.positions[tri[:, 1]].astype(np.float64)
        p2 = self.positions[tri[:, 2]].astype(np.float64)
        areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=-1)
        weights = areas * tri_p[em_idx]
        valid = weights > 1e-12
        if not valid.any():
            self.emissive_tri_indices = np.zeros((0,), dtype=np.uint32)
            self.emissive_tri_cdf = np.zeros((0,), dtype=np.float32)
            self.emissive_total_power = 0.0
            return
        em_idx = em_idx[valid]
        weights = weights[valid]
        total = float(weights.sum())
        cdf = np.cumsum(weights) / total
        cdf[-1] = 1.0
        self.emissive_tri_indices = np.ascontiguousarray(em_idx, dtype=np.uint32)
        self.emissive_tri_cdf = np.ascontiguousarray(cdf, dtype=np.float32)
        self.emissive_total_power = total

    def build_hdri_cdf(self) -> None:
        if self.env.env_map is None:
            return
        env = np.ascontiguousarray(self.env.env_map, dtype=np.float32)
        h, w, _ = env.shape
        self.env.hdri_height = int(h)
        self.env.hdri_width = int(w)
        self.env.env_map = env
        lum = 0.2126 * env[..., 0] + 0.7152 * env[..., 1] + 0.0722 * env[..., 2]
        theta = (np.arange(h, dtype=np.float64) + 0.5) / h * np.pi
        sin_t = np.sin(theta)[:, None]
        weights = np.maximum(lum.astype(np.float64), 1e-6) * sin_t
        row_sum = weights.sum(axis=1)
        total = float(row_sum.sum())
        marginal = np.cumsum(row_sum) / max(total, 1e-12)
        marginal[-1] = 1.0
        cond = np.cumsum(weights, axis=1) / np.maximum(row_sum[:, None], 1e-12)
        cond[:, -1] = 1.0
        self.env.env_marginal_cdf = np.ascontiguousarray(marginal, dtype=np.float32)
        self.env.env_cond_cdf = np.ascontiguousarray(cond, dtype=np.float32)

    def save(self, scene_dir: str | Path) -> Path:
        out_dir = Path(scene_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        bin_path = out_dir / "scene.bin"
        json_path = out_dir / "scene.json"

        buffers: dict[str, dict[str, Any]] = {}
        chunks: list[bytes] = []
        offset = 0

        def add_array(key: str, arr: np.ndarray, dtype_str: str) -> None:
            nonlocal offset
            arr_c = np.ascontiguousarray(arr)
            # Force little-endian
            le_dtype = np.dtype(dtype_str).newbyteorder("<")
            if arr_c.dtype != le_dtype:
                arr_c = arr_c.astype(le_dtype)
            raw = arr_c.tobytes()
            byte_length = len(raw)
            pad = _align16(byte_length) - byte_length
            buffers[key] = {
                "offset": offset,
                "byte_length": byte_length,
                "dtype": dtype_str,
                "shape": list(arr_c.shape),
            }
            chunks.append(raw)
            if pad > 0:
                chunks.append(b"\x00" * pad)
            offset += byte_length + pad

        add_array("positions", self.positions, "float32")
        add_array("normals", self.normals, "float32")
        add_array("tangents", self.tangents, "float32")
        add_array("uvs", self.uvs, "float32")
        add_array("indices", self.indices, "uint32")
        add_array("tri_material_ids", self.tri_material_ids, "uint32")
        add_array("tri_object_ids", self.tri_object_ids, "uint32")
        add_array("emissive_tri_indices", self.emissive_tri_indices, "uint32")
        add_array("emissive_tri_cdf", self.emissive_tri_cdf, "float32")

        tex_meta = []
        for idx, tex in enumerate(self.textures):
            key = f"tex_{idx}"
            tex.buffer_key = key
            if tex.data is None:
                data = np.ones((max(tex.height, 1), max(tex.width, 1), 4), dtype=np.float32)
            else:
                data = np.ascontiguousarray(tex.data, dtype=np.float32)
                if data.ndim == 2:
                    data = np.repeat(data[:, :, None], 4, axis=2)
                elif data.shape[2] == 3:
                    alpha = np.ones((*data.shape[:2], 1), dtype=np.float32)
                    data = np.concatenate([data, alpha], axis=2)
            tex.height, tex.width = int(data.shape[0]), int(data.shape[1])
            tex.channels = 4
            add_array(key, data, "float32")
            tex_meta.append(tex.to_meta())

        if self.env.env_map is not None:
            add_array("env_map", self.env.env_map, "float32")
            if self.env.env_marginal_cdf is None:
                self.build_hdri_cdf()
            if self.env.env_marginal_cdf is not None:
                add_array("env_marginal_cdf", self.env.env_marginal_cdf, "float32")
            if self.env.env_cond_cdf is not None:
                add_array("env_cond_cdf", self.env.env_cond_cdf, "float32")

        if self.env.sky_bake is not None:
            add_array("sky_bake", np.ascontiguousarray(self.env.sky_bake, dtype=np.float32), "float32")

        bmin, bmax = self.scene_bounds
        meta = {
            "format": "FastLightScene",
            "version": 1,
            "coordinate_system": "right_handed_z_up",
            "num_vertices": self.num_vertices,
            "num_triangles": self.num_triangles,
            "scene_min": [float(bmin[0]), float(bmin[1]), float(bmin[2])],
            "scene_max": [float(bmax[0]), float(bmax[1]), float(bmax[2])],
            "emissive_total_power": float(self.emissive_total_power),
            "instances": [asdict(inst) for inst in self.instances],
            "materials": [asdict(m) for m in self.materials],
            "textures": tex_meta,
            "lights": [asdict(lt) for lt in self.lights],
            "env": self.env.to_meta(),
            "camera": asdict(self.camera),
            "buffers": buffers,
            "bin_bytes": offset,
        }

        with open(bin_path, "wb") as f:
            for c in chunks:
                f.write(c)
        json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out_dir

    @classmethod
    def load(cls, scene_dir: str | Path) -> "FastLightScene":
        in_dir = Path(scene_dir)
        meta = json.loads((in_dir / "scene.json").read_text(encoding="utf-8"))
        bin_bytes = (in_dir / "scene.bin").read_bytes()
        buffers = meta["buffers"]

        def read_array(key: str) -> np.ndarray:
            info = buffers[key]
            off = int(info["offset"])
            blen = int(info["byte_length"])
            dt = np.dtype(info["dtype"]).newbyteorder("<")
            shape = tuple(int(s) for s in info["shape"])
            if blen == 0:
                return np.zeros(shape, dtype=np.dtype(info["dtype"]))
            arr = np.frombuffer(bin_bytes, dtype=dt, count=blen // dt.itemsize, offset=off)
            return np.ascontiguousarray(arr.reshape(shape), dtype=np.dtype(info["dtype"]))

        textures: list[TextureDesc] = []
        for tinfo in meta.get("textures", []):
            key = tinfo["buffer_key"]
            data = read_array(key) if key in buffers else None
            textures.append(
                TextureDesc(
                    name=tinfo["name"],
                    width=int(tinfo["width"]),
                    height=int(tinfo["height"]),
                    channels=int(tinfo.get("channels", 4)),
                    colorspace=tinfo.get("colorspace", "linear"),
                    data=data,
                    buffer_key=key,
                )
            )

        env_meta = meta["env"]
        env_map = read_array("env_map") if "env_map" in buffers else None
        env_marg = read_array("env_marginal_cdf") if "env_marginal_cdf" in buffers else None
        env_cond = read_array("env_cond_cdf") if "env_cond_cdf" in buffers else None
        env = EnvDesc(
            **env_meta,
            env_map=env_map,
            env_marginal_cdf=env_marg,
            env_cond_cdf=env_cond,
            sky_bake=read_array("sky_bake") if "sky_bake" in buffers else None,
        )

        return cls(
            positions=read_array("positions"),
            normals=read_array("normals"),
            tangents=read_array("tangents"),
            uvs=read_array("uvs"),
            indices=read_array("indices"),
            tri_material_ids=read_array("tri_material_ids"),
            tri_object_ids=read_array("tri_object_ids"),
            instances=[InstanceDesc(**i) for i in meta.get("instances", [])],
            materials=[MaterialDesc(**m) for m in meta.get("materials", [])],
            textures=textures,
            lights=[LightDesc(**lt) for lt in meta.get("lights", [])],
            env=env,
            camera=CameraDesc(**meta["camera"]),
            emissive_tri_indices=read_array("emissive_tri_indices"),
            emissive_tri_cdf=read_array("emissive_tri_cdf"),
            emissive_total_power=float(meta.get("emissive_total_power", 0.0)),
        )
