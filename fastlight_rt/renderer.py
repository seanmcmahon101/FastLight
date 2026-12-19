"""GPU path-tracing renderer over FastLightScene using LBVH + GGX + NEE + MIS."""

from __future__ import annotations

import os
import math
import struct
from pathlib import Path

import numpy as np

os.environ.setdefault("CUPY_CACHE_DIR", str(Path(__file__).resolve().parent.parent / ".cuda"))
import cupy as cp  # noqa: E402

from .agx import agx_tonemap
from .bvh import GPUBVH
from .schema import CameraDesc, FastLightScene, LightDesc

_KERNELS_DIR = Path(__file__).resolve().parent / "kernels"

_PT_KERNEL_SRC = r"""
#include "bvh_kernels.cuh"
#include "bsdf_kernels.cuh"
#include "sky_kernels.cuh"

extern "C" __global__ void fl_pathtrace_chunk_kernel(
    int width,
    int height,
    int chunk_spp,
    int sample_offset,
    int max_bounces,
    int use_jitter,
    unsigned long long seed,
    int num_tris,
    const FLBVHNode* __restrict__ nodes,
    const float* __restrict__ positions,
    const float* __restrict__ normals,
    const float* __restrict__ tangents,
    const float* __restrict__ uvs,
    const unsigned int* __restrict__ indices,
    const unsigned int* __restrict__ tri_mat_ids,
    const unsigned int* __restrict__ tri_obj_ids,
    const FLMaterial* __restrict__ materials,
    const float* __restrict__ tex_data,
    const FLTexInfo* __restrict__ tex_info,
    int num_lights,
    const FLLight* __restrict__ lights,
    int num_emissive,
    const unsigned int* __restrict__ em_tri_indices,
    const float* __restrict__ em_tri_cdf,
    const float* __restrict__ tri_em_pmf_per_area,
    const FLEnv env,
    const float* __restrict__ env_map,
    const float* __restrict__ env_marginal_cdf,
    const float* __restrict__ env_cond_cdf,
    const FLCamera cam,
    float* __restrict__ accum_rgb
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int num_pixels = width * height;
    if (pix >= num_pixels) return;

    int px = pix % width;
    int py = pix / width;

    float3 sum_L = make_float3(0.0f, 0.0f, 0.0f);

    for (int s_idx = 0; s_idx < chunk_spp; ++s_idx) {
        int global_s = sample_offset + s_idx;
        FLRNG rng(seed ^ ((unsigned long long)global_s * 0xD1B54A32D192ED03ULL), (unsigned long long)pix);

        float jx = use_jitter ? rng.next_f() : 0.5f;
        float jy = use_jitter ? rng.next_f() : 0.5f;

        float3 orig, dir;
        fl_generate_camera_ray(cam, px, py, jx, jy, orig, dir);

        float3 L = make_float3(0.0f, 0.0f, 0.0f);
        float3 throughput = make_float3(1.0f, 1.0f, 1.0f);
        float last_bsdf_pdf = 1.0f;
        bool last_was_delta = true;

        for (int bounce = 0; bounce <= max_bounces; ++bounce) {
            FLHit hit = fl_bvh_closest_hit(num_tris, nodes, positions, indices, orig, dir, 1e-4f, 1e8f);
            if (!hit.hit) {
                float3 env_L = fl_eval_env(dir, env, env_map, false);
                if (last_was_delta) {
                    L = fl_add3(L, fl_mul3(throughput, fl_eval_env(dir, env, env_map, true)));
                } else {
                    if (env.mode == 1) {
                        // Smooth sky dome MIS against hemisphere sky NEE (pdf = 1/(2*pi) above horizon)
                        float pdf_sky_nee = (dir.z > 0.0f) ? (1.0f / (2.0f * FL_PI)) : 0.0f;
                        float w_sky = (pdf_sky_nee > 0.0f) ? fl_power_heuristic(last_bsdf_pdf, pdf_sky_nee) : 1.0f;
                        L = fl_add3(L, fl_mul3(throughput, fl_scale3(env_L, w_sky)));

                        if (env.sun_disc != 0 && dir.z > -0.02f) {
                            float3 sdir = fl_safe_norm3(make_float3(env.sun_x, env.sun_y, env.sun_z));
                            float half_ang = 0.5f * fmaxf(env.sun_ang_diam, 1e-4f);
                            float cos_max = cosf(half_ang);
                            float cos_g = fl_dot3(dir, sdir);
                            if (cos_g >= cos_max) {
                                float omega = fmaxf(2.0f * FL_PI * (1.0f - cos_max), 1e-9f);
                                float pdf_sun = 1.0f / omega;
                                float w_sun = fl_power_heuristic(last_bsdf_pdf, pdf_sun);
                                float3 beam = fl_sky_sun_beam_irradiance(env);
                                float edge = fl_clampf((cos_g - cos_max) / fmaxf(1.0f - cos_max, 1e-9f), 0.0f, 1.0f);
                                float limb = 0.85f + 0.225f * sqrtf(edge);
                                L = fl_add3(L, fl_mul3(throughput, fl_scale3(beam, (limb / omega) * w_sun)));
                            }
                        }
                    } else if (env.mode == 2 && env_map && env_marginal_cdf && env_cond_cdf) {
                        // HDRI MIS
                        float3 d = fl_safe_norm3(dir);
                        float phi = atan2f(d.x, d.y);
                        float u = (phi / (2.0f * FL_PI)) + 0.5f;
                        u = u - floorf(u);
                        float theta = acosf(fl_clampf(d.z, -1.0f, 1.0f));
                        float v = fl_clampf(theta / FL_PI, 0.0f, 1.0f);
                        int hw = env.hdri_width, hh = env.hdri_height;
                        int row = min(max((int)(v * hh), 0), hh - 1);
                        int col = min(max((int)(u * hw), 0), hw - 1);
                        float m_prev = (row > 0) ? env_marginal_cdf[row - 1] : 0.0f;
                        float pmf_r = fmaxf(env_marginal_cdf[row] - m_prev, 1e-12f);
                        const float* crow = env_cond_cdf + row * hw;
                        float c_prev = (col > 0) ? crow[col - 1] : 0.0f;
                        float pmf_c = fmaxf(crow[col] - c_prev, 1e-12f);
                        float pdf_hdri = (pmf_r * pmf_c * (float)(hw * hh)) / (2.0f * FL_PI * FL_PI * fmaxf(sinf(theta), 1e-6f));
                        float w_h = fl_power_heuristic(last_bsdf_pdf, pdf_hdri);
                        L = fl_add3(L, fl_mul3(throughput, fl_scale3(env_L, w_h)));
                    } else {
                        L = fl_add3(L, fl_mul3(throughput, env_L));
                    }
                }
                break;
            }

            float3 wo = fl_scale3(dir, -1.0f);
            FLSurfaceSample surf = fl_eval_surface(
                hit, wo,
                positions, normals, tangents, uvs, indices,
                tri_mat_ids, tri_obj_ids, materials,
                tex_data, tex_info
            );

            // Emissive surface hit
            if (surf.emission.x > 0.0f || surf.emission.y > 0.0f || surf.emission.z > 0.0f) {
                if (last_was_delta || num_emissive <= 0) {
                    L = fl_add3(L, fl_mul3(throughput, surf.emission));
                } else {
                    float pmf_per_area = tri_em_pmf_per_area[hit.tri_id];
                    if (pmf_per_area > 0.0f) {
                        float cos_l = surf.double_sided ? fabsf(fl_dot3(surf.geom_n, wo)) : fmaxf(fl_dot3(surf.geom_n, wo), 0.0f);
                        float pdf_em_sa = (cos_l > 1e-6f) ? (pmf_per_area * hit.t * hit.t / cos_l) : 0.0f;
                        float w_b = fl_power_heuristic(last_bsdf_pdf, pdf_em_sa);
                        L = fl_add3(L, fl_mul3(throughput, fl_scale3(surf.emission, w_b)));
                    } else {
                        L = fl_add3(L, fl_mul3(throughput, surf.emission));
                    }
                }
            }

            if (bounce == max_bounces) break;

            float3 shadow_orig = fl_offset_ray(surf.pos, surf.geom_n, 1.0f);

            // NEE 1: Analytic lights (loop all lights when <= 4, else random 1 light)
            if (num_lights > 0) {
                int loop_count = (num_lights <= 4) ? num_lights : 1;
                float light_weight = (num_lights <= 4) ? 1.0f : (float)num_lights;
                for (int li_iter = 0; li_iter < loop_count; ++li_iter) {
                    int li = (num_lights <= 4) ? li_iter : min((int)(rng.next_f() * num_lights), num_lights - 1);
                    float3 l_wi, l_rad;
                    float l_dist, l_pdf;
                    bool l_inf = false;
                    fl_sample_analytic_light(lights[li], shadow_orig, rng, l_wi, l_dist, l_rad, l_pdf, l_inf);
                    if (l_pdf > 0.0f && fl_dot3(surf.geom_n, l_wi) > 0.0f && fl_dot3(surf.shading_n, l_wi) > 0.0f) {
                        float3 f_cos = fl_eval_bsdf_cos(surf, wo, l_wi);
                        if (f_cos.x > 0.0f || f_cos.y > 0.0f || f_cos.z > 0.0f) {
                            float tmax = l_inf ? 1e8f : fmaxf(l_dist - 2e-4f, 1e-4f);
                            if (!fl_bvh_any_hit(num_tris, nodes, positions, indices, shadow_orig, l_wi, 1e-4f, tmax)) {
                                float mis_w = l_inf ? 1.0f : 1.0f; // Analytic area/point/sun lights don't appear in BVH
                                L = fl_add3(L, fl_mul3(throughput, fl_scale3(fl_mul3(f_cos, l_rad), (light_weight * mis_w) / l_pdf)));
                            }
                        }
                    }
                }
            }

            // NEE 2: Emissive mesh triangles (MIS with BSDF)
            if (num_emissive > 0) {
                float3 e_wi, e_rad;
                float e_dist, e_pdf;
                fl_sample_emissive_tri(
                    num_emissive, em_tri_indices, em_tri_cdf,
                    positions, indices, tri_mat_ids, materials, uvs, tex_data, tex_info,
                    shadow_orig, rng, e_wi, e_dist, e_rad, e_pdf
                );
                if (e_pdf > 0.0f && fl_dot3(surf.geom_n, e_wi) > 0.0f && fl_dot3(surf.shading_n, e_wi) > 0.0f) {
                    float3 f_cos = fl_eval_bsdf_cos(surf, wo, e_wi);
                    if (f_cos.x > 0.0f || f_cos.y > 0.0f || f_cos.z > 0.0f) {
                        float tmax = fmaxf(e_dist - 2e-4f, 1e-4f);
                        if (!fl_bvh_any_hit(num_tris, nodes, positions, indices, shadow_orig, e_wi, 1e-4f, tmax)) {
                            float pdf_b = fl_pdf_bsdf(surf, wo, e_wi);
                            float mis_w = fl_power_heuristic(e_pdf, pdf_b);
                            L = fl_add3(L, fl_mul3(throughput, fl_scale3(fl_mul3(f_cos, e_rad), mis_w / e_pdf)));
                        }
                    }
                }
            }

            // NEE 3: Physical sky sun disc + sky dome (or HDRI) MIS
            if (env.mode == 1) {
                // Sky dome NEE (uniform upper hemisphere Z-up, pdf = 1/(2*pi))
                float u1 = rng.next_f();
                float u2 = rng.next_f();
                float sin_t = sqrtf(fmaxf(0.0f, 1.0f - u1 * u1));
                float phi = 2.0f * FL_PI * u2;
                float3 sky_wi = make_float3(sin_t * cosf(phi), sin_t * sinf(phi), u1);
                float pdf_sky = 1.0f / (2.0f * FL_PI);
                if (fl_dot3(surf.geom_n, sky_wi) > 0.0f && fl_dot3(surf.shading_n, sky_wi) > 0.0f) {
                    float3 f_cos = fl_eval_bsdf_cos(surf, wo, sky_wi);
                    if (f_cos.x > 0.0f || f_cos.y > 0.0f || f_cos.z > 0.0f) {
                        if (!fl_bvh_any_hit(num_tris, nodes, positions, indices, shadow_orig, sky_wi, 1e-4f, 1e8f)) {
                            float3 sky_L = fl_eval_physical_sky(sky_wi, env, false);
                            float pdf_b = fl_pdf_bsdf(surf, wo, sky_wi);
                            float mis_w = fl_power_heuristic(pdf_sky, pdf_b);
                            L = fl_add3(L, fl_mul3(throughput, fl_scale3(fl_mul3(f_cos, sky_L), mis_w / pdf_sky)));
                        }
                    }
                }
                // Sun disc cone NEE
                if (env.sun_disc != 0 && env.sun_z > -0.02f) {
                    float3 sdir = fl_safe_norm3(make_float3(env.sun_x, env.sun_y, env.sun_z));
                    float half_ang = 0.5f * fmaxf(env.sun_ang_diam, 1e-4f);
                    float cos_max = cosf(half_ang);
                    float omega = fmaxf(2.0f * FL_PI * (1.0f - cos_max), 1e-9f);
                    float su1 = rng.next_f();
                    float su2 = rng.next_f();
                    float cos_t = (1.0f - su1) + su1 * cos_max;
                    float s_sin = sqrtf(fmaxf(0.0f, 1.0f - cos_t * cos_t));
                    float sphi = 2.0f * FL_PI * su2;
                    float3 T_s, B_s;
                    fl_onb(sdir, T_s, B_s);
                    float3 sun_wi = fl_safe_norm3(fl_add3(
                        fl_add3(fl_scale3(T_s, s_sin * cosf(sphi)), fl_scale3(B_s, s_sin * sinf(sphi))),
                        fl_scale3(sdir, cos_t)
                    ));
                    if (fl_dot3(surf.geom_n, sun_wi) > 0.0f && fl_dot3(surf.shading_n, sun_wi) > 0.0f) {
                        float3 f_cos = fl_eval_bsdf_cos(surf, wo, sun_wi);
                        if (f_cos.x > 0.0f || f_cos.y > 0.0f || f_cos.z > 0.0f) {
                            if (!fl_bvh_any_hit(num_tris, nodes, positions, indices, shadow_orig, sun_wi, 1e-4f, 1e8f)) {
                                float pdf_sun = 1.0f / omega;
                                float pdf_b = fl_pdf_bsdf(surf, wo, sun_wi);
                                float mis_w = fl_power_heuristic(pdf_sun, pdf_b);
                                float3 beam = fl_sky_sun_beam_irradiance(env);
                                float edge = fl_clampf((cos_t - cos_max) / fmaxf(1.0f - cos_max, 1e-9f), 0.0f, 1.0f);
                                float limb = 0.85f + 0.225f * sqrtf(edge);
                                float3 sun_rad = fl_scale3(beam, limb / omega);
                                L = fl_add3(L, fl_mul3(throughput, fl_scale3(fl_mul3(f_cos, sun_rad), mis_w / pdf_sun)));
                            }
                        }
                    }
                }
            } else if (env.mode == 2 && env_map && env_marginal_cdf && env_cond_cdf) {
                float3 h_wi, h_rad;
                float h_pdf;
                fl_sample_hdri(env, env_map, env_marginal_cdf, env_cond_cdf, rng, h_wi, h_rad, h_pdf);
                if (h_pdf > 0.0f && fl_dot3(surf.geom_n, h_wi) > 0.0f && fl_dot3(surf.shading_n, h_wi) > 0.0f) {
                    float3 f_cos = fl_eval_bsdf_cos(surf, wo, h_wi);
                    if (f_cos.x > 0.0f || f_cos.y > 0.0f || f_cos.z > 0.0f) {
                        if (!fl_bvh_any_hit(num_tris, nodes, positions, indices, shadow_orig, h_wi, 1e-4f, 1e8f)) {
                            float pdf_b = fl_pdf_bsdf(surf, wo, h_wi);
                            float mis_w = fl_power_heuristic(h_pdf, pdf_b);
                            L = fl_add3(L, fl_mul3(throughput, fl_scale3(fl_mul3(f_cos, h_rad), mis_w / h_pdf)));
                        }
                    }
                }
            }

            // Sample BSDF continuation
            float3 wi, weight;
            float pdf_bsdf;
            bool is_trans = false;
            if (!fl_sample_bsdf(surf, wo, rng, wi, weight, pdf_bsdf, is_trans)) {
                break;
            }
            throughput = fl_mul3(throughput, weight);
            if (!isfinite(throughput.x) || !isfinite(throughput.y) || !isfinite(throughput.z)) break;

            // Russian roulette from bounce >= 2
            if (bounce >= 2) {
                float p_survive = fl_clampf(fmaxf(throughput.x, fmaxf(throughput.y, throughput.z)), 0.05f, 0.95f);
                if (rng.next_f() >= p_survive) break;
                throughput = fl_scale3(throughput, 1.0f / p_survive);
            }

            orig = fl_offset_ray(surf.pos, surf.geom_n, is_trans ? -1.0f : 1.0f);
            dir = wi;
            last_bsdf_pdf = pdf_bsdf;
            last_was_delta = (pdf_bsdf > 1e5f);
        }

        if (isfinite(L.x) && isfinite(L.y) && isfinite(L.z)) {
            sum_L = fl_add3(sum_L, L);
        }
    }

    int idx3 = pix * 3;
    accum_rgb[idx3 + 0] += sum_L.x;
    accum_rgb[idx3 + 1] += sum_L.y;
    accum_rgb[idx3 + 2] += sum_L.z;
}
"""

_PT_MODULE: cp.RawModule | None = None


def _get_pt_module() -> cp.RawModule:
    global _PT_MODULE
    if _PT_MODULE is None:
        import hashlib
        h = hashlib.sha256()
        for fname in ("bvh_kernels.cuh", "bsdf_kernels.cuh", "sky_kernels.cuh", "ggx_ms_table.cuh"):
            h.update((_KERNELS_DIR / fname).read_bytes())
        src = f"// headers_sha256: {h.hexdigest()[:16]}\n" + _PT_KERNEL_SRC
        _PT_MODULE = cp.RawModule(
            code=src,
            options=("-std=c++17", f"-I{_KERNELS_DIR}"),
        )
    return _PT_MODULE


def _pack_materials(scene: FastLightScene) -> cp.ndarray:
    n = max(len(scene.materials), 1)
    buf = bytearray(n * 80)
    for i, m in enumerate(scene.materials):
        struct.pack_into(
            "<12f8i",
            buf,
            i * 80,
            m.base_color[0], m.base_color[1], m.base_color[2], m.metallic,
            m.roughness, m.ior, m.transmission, m.emission_strength,
            m.emission[0], m.emission[1], m.emission[2], m.normal_strength,
            m.base_color_tex, m.roughness_tex, m.metallic_tex, m.metallic_roughness_tex,
            m.normal_tex, m.emission_tex, 1 if m.mr_packed else 0, 1 if m.double_sided else 0,
        )
    if not scene.materials:
        struct.pack_into("<12f8i", buf, 0, 0.8, 0.8, 0.8, 0.0, 0.5, 1.45, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1, -1, -1, -1, -1, -1, 0, 1)
    return cp.asarray(np.frombuffer(bytes(buf), dtype=np.uint8))


def _pack_lights(lights: list[LightDesc]) -> cp.ndarray:
    if not lights:
        return cp.zeros((1, 96), dtype=cp.uint8)
    buf = bytearray(len(lights) * 96)
    type_map = {"AREA": 0, "SUN": 1, "POINT": 2}
    for i, lt in enumerate(lights):
        ltype = type_map[lt.light_type]
        # For SUN: kernel expects direction TO sun in n_x/n_y/n_z
        if ltype == 1:
            d = np.asarray(lt.direction, dtype=np.float32)
            n = float(np.linalg.norm(d))
            d = d / max(n, 1e-8)
            nx, ny, nz = float(d[0]), float(d[1]), float(d[2])
            power_or_irrad = lt.irradiance
        else:
            nx, ny, nz = lt.normal[0], lt.normal[1], lt.normal[2]
            power_or_irrad = lt.power
        struct.pack_into(
            "<4i20f",
            buf,
            i * 96,
            ltype, 1 if lt.two_sided else 0, 0, 0,
            lt.position[0], lt.position[1], lt.position[2], lt.size_x,
            lt.u_axis[0], lt.u_axis[1], lt.u_axis[2], lt.size_y,
            lt.v_axis[0], lt.v_axis[1], lt.v_axis[2], lt.radius,
            nx, ny, nz, lt.angular_diameter_rad,
            lt.color[0], lt.color[1], lt.color[2], power_or_irrad,
        )
    return cp.asarray(np.frombuffer(bytes(buf), dtype=np.uint8))


def _pack_env(scene: FastLightScene, sky_table: cp.ndarray | None = None) -> bytes:
    """FLEnv bytes. sky_table is the GPU copy of env.sky_bake as float4 (H, W, 4)."""
    env = scene.env
    mode_map = {"constant": 0, "physical_sky": 1, "hdri": 2}
    sky_rot, sun_irr, table_ptr, table_w, table_h = 0.0, (0.0, 0.0, 0.0), 0, 0, 0
    if sky_table is not None and env.sky_bake_usable():
        b = env.sky_bake_sun_dir
        sky_rot = math.atan2(env.sun_dir[0], env.sun_dir[1]) - math.atan2(b[0], b[1])
        if env.sun_bake_irradiance is not None:
            sun_irr = tuple(float(c) for c in env.sun_bake_irradiance)
        table_ptr, table_h, table_w = int(sky_table.data.ptr), int(sky_table.shape[0]), int(sky_table.shape[1])
    return struct.pack(
        "<4i24f4fQ2i",
        mode_map[env.mode],
        1 if env.sun_disc else 0,
        int(env.hdri_width),
        int(env.hdri_height),
        env.color[0], env.color[1], env.color[2], env.intensity,
        env.sun_dir[0], env.sun_dir[1], env.sun_dir[2], env.sun_elevation_rad,
        env.turbidity, env.sky_intensity, env.sun_intensity, env.sun_angular_diameter_rad,
        env.ground_albedo[0], env.ground_albedo[1], env.ground_albedo[2], 0.0,
        env.zenith_tint[0], env.zenith_tint[1], env.zenith_tint[2], 0.0,
        env.horizon_tint[0], env.horizon_tint[1], env.horizon_tint[2], 0.0,
        sky_rot, sun_irr[0], sun_irr[1], sun_irr[2],
        table_ptr, table_w, table_h,
    )


def _pack_camera(cam: CameraDesc, width: int | None = None, height: int | None = None) -> bytes:
    w = int(width or cam.width)
    h = int(height or cam.height)
    aspect = float(w) / max(float(h), 1.0)
    return struct.pack(
        "<16f2i2f",
        cam.position[0], cam.position[1], cam.position[2], cam.fov_y_rad,
        cam.forward[0], cam.forward[1], cam.forward[2], aspect,
        cam.right[0], cam.right[1], cam.right[2], cam.exposure,
        cam.up[0], cam.up[1], cam.up[2], cam.near,
        w, h, cam.far, 0.0,
    )


class FastLightRayTracer:
    """GPU path tracer over FastLightScene with dynamic camera and light updates."""

    def __init__(self, scene: FastLightScene) -> None:
        self.scene = scene
        self.bvh = GPUBVH()
        self._upload_scene()

    def _upload_scene(self) -> None:
        s = self.scene
        self.positions_gpu = cp.asarray(s.positions, dtype=cp.float32)
        self.normals_gpu = cp.asarray(s.normals, dtype=cp.float32)
        self.tangents_gpu = cp.asarray(s.tangents, dtype=cp.float32)
        self.uvs_gpu = cp.asarray(s.uvs, dtype=cp.float32)
        self.indices_gpu = cp.asarray(s.indices, dtype=cp.uint32)
        self.tri_mat_ids_gpu = cp.asarray(s.tri_material_ids, dtype=cp.uint32)
        self.tri_obj_ids_gpu = cp.asarray(s.tri_object_ids, dtype=cp.uint32)

        self.bvh.build(self.positions_gpu, self.indices_gpu)
        self.materials_gpu = _pack_materials(s)

        # Pack textures into one contiguous float4 GPU buffer
        if s.textures:
            tex_chunks = []
            info_buf = bytearray(len(s.textures) * 16)
            offset_texels = 0
            for idx, tex in enumerate(s.textures):
                arr = np.ascontiguousarray(tex.data, dtype=np.float32)
                h, w = arr.shape[:2]
                tex_chunks.append(arr.ravel())
                struct.pack_into("<4i", info_buf, idx * 16, offset_texels, w, h, 0)
                offset_texels += w * h
            self.tex_data_gpu = cp.asarray(np.concatenate(tex_chunks), dtype=cp.float32)
            self.tex_info_gpu = cp.asarray(np.frombuffer(bytes(info_buf), dtype=np.uint8))
        else:
            self.tex_data_gpu = cp.zeros((4,), dtype=cp.float32)
            self.tex_info_gpu = cp.zeros((16,), dtype=cp.uint8)

        # Emissive triangle CDF + per-triangle pmf/area lookup for O(1) MIS
        self.num_emissive = int(s.emissive_tri_indices.size)
        tri_pmf_area = np.zeros((max(s.num_triangles, 1),), dtype=np.float32)
        if self.num_emissive > 0:
            self.em_tri_indices_gpu = cp.asarray(s.emissive_tri_indices, dtype=cp.uint32)
            self.em_tri_cdf_gpu = cp.asarray(s.emissive_tri_cdf, dtype=cp.float32)
            cdf = s.emissive_tri_cdf.astype(np.float64)
            pmf = np.empty_like(cdf)
            pmf[0] = cdf[0]
            if len(cdf) > 1:
                pmf[1:] = cdf[1:] - cdf[:-1]
            tri = s.indices[s.emissive_tri_indices]
            p0 = s.positions[tri[:, 0]].astype(np.float64)
            p1 = s.positions[tri[:, 1]].astype(np.float64)
            p2 = s.positions[tri[:, 2]].astype(np.float64)
            areas = np.maximum(0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=-1), 1e-12)
            tri_pmf_area[s.emissive_tri_indices] = (pmf / areas).astype(np.float32)
        else:
            self.em_tri_indices_gpu = cp.zeros((1,), dtype=cp.uint32)
            self.em_tri_cdf_gpu = cp.zeros((1,), dtype=cp.float32)
        self.tri_em_pmf_area_gpu = cp.asarray(tri_pmf_area, dtype=cp.float32)

        # Environment HDRI buffers
        if s.env.mode == "hdri" and s.env.env_map is not None:
            self.env_map_gpu = cp.asarray(s.env.env_map, dtype=cp.float32)
            self.env_marg_gpu = cp.asarray(s.env.env_marginal_cdf, dtype=cp.float32)
            self.env_cond_gpu = cp.asarray(s.env.env_cond_cdf, dtype=cp.float32)
        else:
            self.env_map_gpu = cp.zeros((3,), dtype=cp.float32)
            self.env_marg_gpu = cp.zeros((1,), dtype=cp.float32)
            self.env_cond_gpu = cp.zeros((1,), dtype=cp.float32)
        self._sky_table_src: np.ndarray | None = None
        self.sky_table_gpu: cp.ndarray | None = None

        self.update_lights(s.lights)

    def pack_env(self) -> bytes:
        """FLEnv bytes for the scene's current environment, uploading its baked sky if new."""
        bake = self.scene.env.sky_bake
        if bake is not self._sky_table_src:
            self._sky_table_src = bake
            self.sky_table_gpu = None
            if bake is not None:
                table = np.zeros((*bake.shape[:2], 4), np.float32)
                table[..., :3] = bake
                self.sky_table_gpu = cp.asarray(table)
        return _pack_env(self.scene, self.sky_table_gpu)

    def update_camera(self, camera: CameraDesc) -> None:
        """Update camera parameters with zero BVH rebuild."""
        self.scene.camera = camera

    def update_lights(self, lights: list[LightDesc]) -> None:
        """Re-upload analytic light buffer with zero BVH rebuild."""
        self.scene.lights = lights
        self.num_lights = len(lights)
        self.lights_gpu = _pack_lights(lights)

    def refit_positions(self, new_positions: np.ndarray) -> None:
        """Update vertex positions and run fast bottom-up LBVH refit."""
        self.scene.positions = np.ascontiguousarray(new_positions, dtype=np.float32)
        self.positions_gpu = cp.asarray(self.scene.positions, dtype=cp.float32)
        self.bvh.refit(self.positions_gpu, self.indices_gpu)

    def render(
        self,
        spp: int = 64,
        max_bounces: int = 6,
        seed: int = 12345,
        width: int | None = None,
        height: int | None = None,
        return_agx: bool = False,
        look: str = "Medium High Contrast",
        jitter: bool = True,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Render scene-linear RGB float32[H, W, 3] (and optionally AgX sRGB uint8/float32)."""
        w = int(width or self.scene.camera.width)
        h = int(height or self.scene.camera.height)
        num_pixels = w * h

        mod = _get_pt_module()
        k_pt = mod.get_function("fl_pathtrace_chunk_kernel")

        accum_gpu = cp.zeros((h, w, 3), dtype=cp.float32)

        env_bytes = self.pack_env()
        cam_bytes = _pack_camera(self.scene.camera, width=w, height=h)
        env_arg = np.void(env_bytes)
        cam_arg = np.void(cam_bytes)

        # Chunk SPP to avoid Windows WDDM TDR timeouts on high-spp 720p/1080p renders
        target_rays_per_launch = 2_000_000
        chunk_max = max(1, min(spp, target_rays_per_launch // max(num_pixels, 1)))
        block = 128
        grid = (num_pixels + block - 1) // block

        done = 0
        while done < spp:
            c_spp = min(chunk_max, spp - done)
            k_pt(
                (grid,),
                (block,),
                (
                    np.int32(w),
                    np.int32(h),
                    np.int32(c_spp),
                    np.int32(done),
                    np.int32(max_bounces),
                    np.int32(1 if jitter else 0),
                    np.uint64(seed),
                    np.int32(self.scene.num_triangles),
                    self.bvh.nodes,
                    self.positions_gpu,
                    self.normals_gpu,
                    self.tangents_gpu,
                    self.uvs_gpu,
                    self.indices_gpu,
                    self.tri_mat_ids_gpu,
                    self.tri_obj_ids_gpu,
                    self.materials_gpu,
                    self.tex_data_gpu,
                    self.tex_info_gpu,
                    np.int32(self.num_lights),
                    self.lights_gpu,
                    np.int32(self.num_emissive),
                    self.em_tri_indices_gpu,
                    self.em_tri_cdf_gpu,
                    self.tri_em_pmf_area_gpu,
                    env_arg,
                    self.env_map_gpu if self.scene.env.mode == "hdri" and self.scene.env.env_map is not None else np.uint64(0),
                    self.env_marg_gpu if self.scene.env.mode == "hdri" and self.scene.env.env_map is not None else np.uint64(0),
                    self.env_cond_gpu if self.scene.env.mode == "hdri" and self.scene.env.env_map is not None else np.uint64(0),
                    cam_arg,
                    accum_gpu,
                ),
            )
            done += c_spp
            if done % (chunk_max * 4) == 0 or done == spp:
                cp.cuda.Stream.null.synchronize()

        linear = cp.asnumpy(accum_gpu) / float(spp)
        if return_agx:
            srgb = agx_tonemap(linear, exposure=self.scene.camera.exposure, look=look, as_uint8=False)
            return linear, srgb
        return linear
