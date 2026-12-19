"""Cycles-calibrated physical sky & environment evaluation helpers (Python/NumPy)."""

from __future__ import annotations

import math

import numpy as np

from .schema import EnvDesc


def sun_direction_from_blender(sun_elevation_rad: float, sun_rotation_rad: float) -> np.ndarray:
    """Convert Blender ShaderNodeTexSky (sun_elevation, sun_rotation) to Z-up unit vector toward sun."""
    ce = math.cos(sun_elevation_rad)
    se = math.sin(sun_elevation_rad)
    return np.array(
        [math.sin(sun_rotation_rad) * ce, math.cos(sun_rotation_rad) * ce, se],
        dtype=np.float32,
    )


def sky_sun_beam_irradiance(env: EnvDesc) -> np.ndarray:
    """Solar beam irradiance calibrated to Blender 5.3 ShaderNodeTexSky MULTIPLE_SCATTERING."""
    mu_s = max(float(env.sun_dir[2]), 0.0)
    turb = float(np.clip(env.turbidity, 1.0, 10.0))
    turb_m = 0.45 + 0.25 * turb
    m_sun = 1.0 / (mu_s + 0.0137)
    tau = np.array([0.09157, 0.15136, 0.29354], dtype=np.float64) * turb_m
    trans = np.exp(-tau * m_sun)
    toa = np.array([178.118, 163.976, 154.663], dtype=np.float64)
    return (toa * trans * env.sun_intensity * env.intensity).astype(np.float32)


def eval_physical_sky(dirs: np.ndarray, env: EnvDesc, include_sun_disc: bool = True) -> np.ndarray:
    """Evaluate Cycles-calibrated physical sky radiance on (..., 3) unit ray directions."""
    d = np.asarray(dirs, dtype=np.float64)
    norm = np.linalg.norm(d, axis=-1, keepdims=True)
    d = d / np.maximum(norm, 1e-12)

    sdir = np.asarray(env.sun_dir, dtype=np.float64)
    sdir = sdir / max(np.linalg.norm(sdir), 1e-12)

    mu = d[..., 2]
    mu_pos = np.maximum(mu, 0.0)
    mu_s = float(sdir[2])

    turb = float(np.clip(env.turbidity, 1.0, 10.0))
    turb_m = 0.45 + 0.25 * turb
    h_soft = 0.008
    m_view = 1.0 / (mu_pos + h_soft)
    m_sun = 1.0 / (max(mu_s, 0.0) + h_soft)

    cos_g = np.clip(np.sum(d * sdir, axis=-1), -1.0, 1.0)
    g = 0.80557
    phase_r = 0.75 * (1.0 + cos_g * cos_g)
    denom_m = np.maximum(1.0 + g * g - 2.0 * g * cos_g, 1e-4)
    phase_m = (1.0 - g * g) / np.power(denom_m, 1.5)

    r_rgb = np.array([1.05235, 2.25565, 4.79912], dtype=np.float64)
    m_ext = 1.83139 * turb_m
    m_scat = 0.22572 * turb_m
    tau_tot = (r_rgb + m_ext) * 0.03180

    sun_trans = np.exp(-tau_tot * m_sun)
    view_trans = np.exp(-tau_tot * m_view[..., None])
    scat = r_rgb * phase_r[..., None] + m_scat * phase_m[..., None]
    L_ss = sun_trans * scat * (1.0 - view_trans) / np.maximum(tau_tot, 1e-4)

    sun_vis = math.pow(max(mu_s, 0.002), 0.20)
    ms_rgb = np.array([0.23188, 0.81253, 2.64834], dtype=np.float64)
    horiz_fac = 1.0 + 0.57250 * np.power(np.maximum(1.0 - mu_pos, 0.0), 1.5)
    L_ms = ms_rgb * sun_vis * (1.0 - 0.5 * view_trans) * horiz_fac[..., None]

    zt = np.asarray(env.zenith_tint, dtype=np.float64)
    ht = np.asarray(env.horizon_tint, dtype=np.float64)
    t_z = np.power(mu_pos, 0.55)[..., None]
    tint = ht * (1.0 - t_z) + zt * t_z
    L_above = (L_ss + L_ms) * tint

    limb_decay = 1.0 / np.power(1.0 + 91.68959 * np.maximum(-mu[..., None], 0.0), 1.55373)
    g_alb = np.asarray(env.ground_albedo, dtype=np.float64)
    L_ground = g_alb * (np.array([0.04, 0.06, 0.10]) + 0.14 * sun_trans * max(mu_s, 0.0) + 0.02 * ms_rgb * sun_vis)
    L_below = L_above * limb_decay + L_ground * (1.0 - limb_decay)

    L_sky = np.where(mu[..., None] >= 0.0, L_above, L_below) * (env.sky_intensity * env.intensity)

    if include_sun_disc and env.sun_disc:
        half_ang = 0.5 * max(float(env.sun_angular_diameter_rad), 1e-4)
        cos_max = math.cos(half_ang)
        omega = max(2.0 * math.pi * (1.0 - cos_max), 1e-9)
        beam = sky_sun_beam_irradiance(env).astype(np.float64)
        mask = (cos_g >= cos_max) & (mu > -0.02)
        if np.any(mask):
            edge = np.clip((cos_g - cos_max) / max(1.0 - cos_max, 1e-9), 0.0, 1.0)
            limb = 0.85 + 0.225 * np.sqrt(edge)
            L_sky = L_sky + (mask[..., None] * limb[..., None]) * (beam / omega)

    return np.maximum(L_sky, 0.0).astype(np.float32)
