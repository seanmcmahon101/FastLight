#ifndef FASTLIGHT_NEURAL_RESTIR_KERNELS_CUH
#define FASTLIGHT_NEURAL_RESTIR_KERNELS_CUH

#include "bvh_kernels.cuh"
#include "bsdf_kernels.cuh"
#include "sky_kernels.cuh"
#include "sky_v2.cuh"
#include "nirc_kernels.cuh"

// Compact ReSTIR DI Reservoir (48 bytes)
struct FLDIReservoir {
    int kind;        // -1 = empty, 0 = analytic light, 1 = emissive tri, 2 = sky dome, 3 = hdri
    int idx;         // light index or em_tri_id
    float px, py, pz; // world light point (finite) or wi (infinite)
    float rx, ry, rz; // unshadowed radiance (or pre-divided rad/pdf? stores L_rad)
    float w_sum;
    float W;
    float target_pdf;
    int M;
};

// Compact ReSTIR GI Reservoir (64 bytes)
struct FLGIReservoir {
    float x1_x, x1_y, x1_z; // bounce hit pos (or dir if miss)
    float n1_x, n1_y, n1_z; // bounce geom/shading normal (0 if miss)
    float lo_x, lo_y, lo_z; // outgoing radiance at x1 (clamped indirect)
    float w_sum;
    float W;
    float target_pdf;
    int M;
    int valid; // 0 = invalid, 1 = finite hit, 2 = env miss
    int pad0, pad1;
};

static_assert(sizeof(FLDIReservoir) == 48, "FLDIReservoir must be 48 bytes");
static_assert(sizeof(FLGIReservoir) == 64, "FLGIReservoir must be 64 bytes");

// Cache-training paths also sample the physical sky's sun disc at every vertex (NeuralConfig.replay_sun).
// 0, the default, leaves the disc out of those paths entirely (their sky misses exclude it as well).
__constant__ int fl_replay_sun_enable = 0;
// NeuralConfig.clamp_px_sample_only: clamp_indirect_px applies to the traced samples only (as Cycles clamps each light
// contribution), not again to the ReSTIR GI output after reuse. 0, the default, clamps both.
__constant__ int fl_clamp_px_sample_only = 0;
// NeuralConfig.smooth_diff_frac: > 0, smooth dark dielectrics (the spec_only_smooth case of the GI trace) sample the diffuse
// lobe with this probability (mixture pdf) instead of never, so their diffuse is cache + sampled residual. 0 keeps spec only.
__constant__ float fl_smooth_diff_frac = 0.0f;

FL_DEVICE float3 fl_schlick_approx_nv(float3 f0, float NdotV) {
    return fl_fresnel_schlick(f0, fmaxf(NdotV, 0.05f));
}

// Cycles-style indirect clamp: scale L so that the pixel contribution (kd*w_diff + F*w_spec)*L has an
// RGB sum of at most clamp_px (Cycles' film_clamp_light uses reduce_add(|L|) on the contribution).
FL_DEVICE float3 fl_clamp_pixel_contrib(float3 L, float3 w_diff, float3 w_spec, float3 kd, float3 Fv, float clamp_px) {
    if (clamp_px <= 0.0f) return L;
    float3 wp = fl_add3(fl_mul3(kd, w_diff), fl_mul3(Fv, w_spec));
    float sum = fabsf(wp.x * L.x) + fabsf(wp.y * L.y) + fabsf(wp.z * L.z);
    if (!isfinite(sum)) return make_float3(0.0f, 0.0f, 0.0f);
    return (sum > clamp_px) ? fl_scale3(L, clamp_px / sum) : L;
}

FL_DEVICE void fl_eval_demod_weights(
    float3 shading_n, float3 wo, float3 wi,
    float3 f0, float alpha,
    float3& out_diff_demod, float3& out_spec_demod
) {
    float NdotL = fl_dot3(shading_n, wi);
    float NdotV = fl_dot3(shading_n, wo);
    if (NdotL <= 0.0f || NdotV <= 0.0f) {
        out_diff_demod = make_float3(0.0f, 0.0f, 0.0f);
        out_spec_demod = make_float3(0.0f, 0.0f, 0.0f);
        return;
    }
    float3 h = fl_safe_norm3(fl_add3(wo, wi));
    float NdotH = fmaxf(fl_dot3(shading_n, h), 0.0f);
    float VdotH = fmaxf(fl_dot3(wo, h), 0.0f);
    float D = fl_ggx_D(NdotH, alpha);
    float G2 = fl_ggx_G2(NdotV, NdotL, alpha);
    float3 F = fl_fresnel_schlick(f0, VdotH);
    float3 F_approx = fl_schlick_approx_nv(f0, NdotV);

    float spec_raw = (D * G2) / fmaxf(4.0f * NdotV, 1e-6f);
    out_spec_demod = make_float3(
        (F.x / fmaxf(F_approx.x, 0.02f)) * spec_raw,
        (F.y / fmaxf(F_approx.y, 0.02f)) * spec_raw,
        (F.z / fmaxf(F_approx.z, 0.02f)) * spec_raw
    );
    if (fl_diel_diff_enable) F = fl_fresnel_schlick(fl_diffuse_f0(f0), VdotH);
    if (fl_diel_layer_enable) F = fl_diel_layer_E(fl_diffuse_f0(f0), sqrtf(fmaxf(alpha, 0.0f)), NdotV);
    out_diff_demod = fl_scale3(make_float3(1.0f - F.x, 1.0f - F.y, 1.0f - F.z), NdotL / FL_PI);
}

FL_DEVICE float3 fl_eval_bsdf_total_from_gbuf(
    float3 shading_n, float3 kd, float3 f0, float alpha, float3 wo, float3 wi
) {
    float3 d_dem, s_dem;
    fl_eval_demod_weights(shading_n, wo, wi, f0, alpha, d_dem, s_dem);
    float3 F_approx = fl_schlick_approx_nv(f0, fl_dot3(shading_n, wo));
    if (fl_ms_enable) F_approx = fl_mul3(F_approx, fl_ggx_ms_scale(fl_dot3(shading_n, wo), alpha, f0));
    return fl_add3(fl_mul3(kd, d_dem), fl_mul3(F_approx, s_dem));
}

FL_DEVICE float fl_pdf_bsdf_gbuf(
    float3 shading_n, float3 kd, float3 f0, float alpha, float metallic, float3 wo, float3 wi
) {
    float NdotL = fl_dot3(shading_n, wi);
    float NdotV = fl_dot3(shading_n, wo);
    if (NdotL <= 0.0f || NdotV <= 0.0f) return 0.0f;
    float lum_d = fl_luminance(kd);
    float lum_s = fl_luminance(f0) + 0.04f;
    float tot = lum_d + lum_s;
    float p_diff = (tot <= 1e-6f) ? 0.5f : fl_clampf(lum_d / tot, 0.05f, 0.95f);
    if (metallic > 0.99f || lum_d < 1e-5f) p_diff = 0.0f;
    float p_spec = 1.0f - p_diff;

    float pdf_d = NdotL / FL_PI;
    float3 h = fl_safe_norm3(fl_add3(wo, wi));
    float NdotH = fmaxf(fl_dot3(shading_n, h), 0.0f);
    float D = fl_ggx_D(NdotH, alpha);
    float G1 = fl_ggx_G1(NdotV, alpha);
    float pdf_s = (D * G1) / fmaxf(4.0f * NdotV, 1e-8f);
    return p_diff * pdf_d + p_spec * pdf_s;
}

FL_DEVICE float2 fl_project_world_to_uv(float3 p, const float* __restrict__ vp16) {
    float cx = vp16[0] * p.x + vp16[1] * p.y + vp16[2] * p.z + vp16[3];
    float cy = vp16[4] * p.x + vp16[5] * p.y + vp16[6] * p.z + vp16[7];
    float cw = vp16[12] * p.x + vp16[13] * p.y + vp16[14] * p.z + vp16[15];
    if (fabsf(cw) < 1e-6f) return make_float2(-10.0f, -10.0f);
    float inv_w = 1.0f / cw;
    float ndc_x = cx * inv_w;
    float ndc_y = cy * inv_w;
    return make_float2(0.5f * (ndc_x + 1.0f), 0.5f * (1.0f - ndc_y));
}

FL_DEVICE float3 fl_sanitize3(float3 v, float clamp_max) {
    float x = isfinite(v.x) ? fl_clampf(v.x, 0.0f, clamp_max) : 0.0f;
    float y = isfinite(v.y) ? fl_clampf(v.y, 0.0f, clamp_max) : 0.0f;
    float z = isfinite(v.z) ? fl_clampf(v.z, 0.0f, clamp_max) : 0.0f;
    return make_float3(x, y, z);
}

#ifdef __CUDACC__

// ---------------------------------------------------------------------------
// 1. Primary G-Buffer Kernel
// ---------------------------------------------------------------------------
extern "C" __global__ void fl_primary_gbuffer_kernel(
    int width,
    int height,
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
    const FLEnv env,
    const float* __restrict__ env_map,
    const FLCamera cam,
    const float* __restrict__ prev_vp16,
    float4* __restrict__ out_pos_depth,
    float4* __restrict__ out_gnorm_obj,
    float4* __restrict__ out_snorm_rough,
    half* __restrict__ out_kd_metal,    // [N, 4] half
    half* __restrict__ out_f0_trans,    // [N, 4] half
    float4* __restrict__ out_emit_hit,  // [N, 4] float
    float2* __restrict__ out_motion_uv
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int num_pixels = width * height;
    if (pix >= num_pixels) return;

    int px = pix % width;
    int py = pix / width;

    FLRNG rng(seed ^ 0xA24BAED4963EE407ULL, (unsigned long long)pix);
    // use_jitter bit flags: 1 = jitter, 2 = motion measured at the jittered sample (so a static
    // camera gives zero motion), 4 = Blackman-Harris 1.5 px pixel filter (Cycles' default film filter).
    const int jit_on = use_jitter & 1;
    const int mv_at_sample = (use_jitter >> 1) & 1;
    const int jit_bh = (use_jitter >> 2) & 1;
    float jx = jit_on ? rng.next_f() : 0.5f;
    float jy = jit_on ? rng.next_f() : 0.5f;
    if (jit_on && jit_bh) {
        // Gaussian with the per-axis std of Blackman-Harris over 1.5 px (0.208 px), truncated to its support.
        float r = sqrtf(-2.0f * logf(fmaxf(jx, 1e-7f))) * 0.2078f;
        float a = 2.0f * FL_PI * jy;
        jx = 0.5f + fl_clampf(r * cosf(a), -0.75f, 0.75f);
        jy = 0.5f + fl_clampf(r * sinf(a), -0.75f, 0.75f);
    }

    float3 orig, dir;
    fl_generate_camera_ray(cam, px, py, jx, jy, orig, dir);

    FLHit hit = fl_bvh_closest_hit(num_tris, nodes, positions, indices, orig, dir, 1e-4f, 1e8f);

    float curr_u = ((float)px + (mv_at_sample ? jx : 0.5f)) / (float)width;
    float curr_v = ((float)py + (mv_at_sample ? jy : 0.5f)) / (float)height;

    if (!hit.hit) {
        float3 env_L = fl_sanitize3(fl_eval_env_v2(dir, env, env_map, true), 1e7f);
        float3 far_p = fl_add3(orig, fl_scale3(dir, 500.0f));
        float2 prev_uv = fl_project_world_to_uv(far_p, prev_vp16);

        out_pos_depth[pix] = make_float4(far_p.x, far_p.y, far_p.z, -1.0f);
        out_gnorm_obj[pix] = make_float4(0.0f, 0.0f, 1.0f, __int_as_float(-1));
        out_snorm_rough[pix] = make_float4(0.0f, 0.0f, 1.0f, 1.0f);
        half* kdm = out_kd_metal + (size_t)pix * 4;
        half* f0t = out_f0_trans + (size_t)pix * 4;
        for (int k = 0; k < 4; ++k) { kdm[k] = __float2half(0.0f); f0t[k] = __float2half(0.0f); }
        out_emit_hit[pix] = make_float4(env_L.x, env_L.y, env_L.z, 0.0f);
        out_motion_uv[pix] = make_float2(curr_u - prev_uv.x, curr_v - prev_uv.y);
        return;
    }

    float3 wo = fl_scale3(dir, -1.0f);
    FLSurfaceSample surf = fl_eval_surface(
        hit, wo,
        positions, normals, tangents, uvs, indices,
        tri_mat_ids, tri_obj_ids, materials,
        tex_data, tex_info
    );

    float2 prev_uv = fl_project_world_to_uv(surf.pos, prev_vp16);

    out_pos_depth[pix] = make_float4(surf.pos.x, surf.pos.y, surf.pos.z, hit.t);
    out_gnorm_obj[pix] = make_float4(surf.geom_n.x, surf.geom_n.y, surf.geom_n.z, __int_as_float(surf.object_id));
    out_snorm_rough[pix] = make_float4(surf.shading_n.x, surf.shading_n.y, surf.shading_n.z, surf.roughness);

    half* kdm = out_kd_metal + (size_t)pix * 4;
    kdm[0] = __float2half(surf.kd.x);
    kdm[1] = __float2half(surf.kd.y);
    kdm[2] = __float2half(surf.kd.z);
    kdm[3] = __float2half(surf.metallic);

    half* f0t = out_f0_trans + (size_t)pix * 4;
    f0t[0] = __float2half(surf.f0.x);
    f0t[1] = __float2half(surf.f0.y);
    f0t[2] = __float2half(surf.f0.z);
    f0t[3] = __float2half(surf.transmission);

    float3 em = fl_sanitize3(surf.emission, 1e6f);
    out_emit_hit[pix] = make_float4(em.x, em.y, em.z, 1.0f);
    out_motion_uv[pix] = make_float2(curr_u - prev_uv.x, curr_v - prev_uv.y);
}

// ---------------------------------------------------------------------------
// 2. ReSTIR DI Initial Candidate Sampling + Visibility Validation
// ---------------------------------------------------------------------------
extern "C" __global__ void fl_restir_di_initial_kernel(
    int width,
    int height,
    int num_candidates,
    unsigned long long seed,
    int num_tris,
    const FLBVHNode* __restrict__ nodes,
    const float* __restrict__ positions,
    const unsigned int* __restrict__ indices,
    const unsigned int* __restrict__ tri_mat_ids,
    const FLMaterial* __restrict__ materials,
    const float* __restrict__ uvs,
    const float* __restrict__ tex_data,
    const FLTexInfo* __restrict__ tex_info,
    int num_lights,
    const FLLight* __restrict__ lights,
    int num_emissive,
    const unsigned int* __restrict__ em_tri_indices,
    const float* __restrict__ em_tri_cdf,
    const FLEnv env,
    const float* __restrict__ env_map,
    const float* __restrict__ env_marginal_cdf,
    const float* __restrict__ env_cond_cdf,
    const FLCamera cam,
    const float4* __restrict__ pos_depth,
    const float4* __restrict__ gnorm_obj,
    const float4* __restrict__ snorm_rough,
    const half* __restrict__ kd_metal,
    const half* __restrict__ f0_trans,
    FLDIReservoir* __restrict__ out_res,
    float4* __restrict__ out_sun_diff,
    float4* __restrict__ out_sun_spec,
    float4* __restrict__ out_lamp_diff,    // non-null: diffuse from non-sun analytic lamps goes here (filtered path)
    int defer_vis                          // 1: keep the initial reservoir unshadowed; visibility is tested once at shading
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int num_pixels = width * height;
    if (pix >= num_pixels) return;
    if (out_lamp_diff) out_lamp_diff[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    FLDIReservoir r;
    r.kind = -1; r.idx = -1;
    r.px = r.py = r.pz = 0.0f;
    r.rx = r.ry = r.rz = 0.0f;
    r.w_sum = 0.0f; r.W = 0.0f; r.target_pdf = 0.0f; r.M = 0;

    float4 pd = pos_depth[pix];
    if (pd.w <= 0.0f || pd.w > 1e5f) {
        out_res[pix] = r;
        out_sun_diff[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        out_sun_spec[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float3 pos = make_float3(pd.x, pd.y, pd.z);
    float4 gn4 = gnorm_obj[pix];
    float3 gn = make_float3(gn4.x, gn4.y, gn4.z);
    float4 nr4 = snorm_rough[pix];
    float3 sn = make_float3(nr4.x, nr4.y, nr4.z);
    float rough = nr4.w;
    float alpha = rough * rough;

    const half* kdm = kd_metal + (size_t)pix * 4;
    const half* f0t = f0_trans + (size_t)pix * 4;
    float3 kd = make_float3(__half2float(kdm[0]), __half2float(kdm[1]), __half2float(kdm[2]));
    float metallic = __half2float(kdm[3]);
    float3 f0 = make_float3(__half2float(f0t[0]), __half2float(f0t[1]), __half2float(f0t[2]));

    float3 wo = fl_safe_norm3(make_float3(cam.pos_x - pos.x, cam.pos_y - pos.y, cam.pos_z - pos.z));
    float3 shadow_orig = fl_offset_ray(pos, gn, 1.0f);
    FLRNG rng(seed ^ 0x94D049BB133111EBULL, (unsigned long long)pix);

    // 1. Deterministic evaluation of SUN lights, small analytic light sets (<= 3), and Physical Sky sun disc
    //    (prevents high-radiance lights from starving sky/other lamps in unshadowed RIS)
    float3 sun_d = make_float3(0.0f, 0.0f, 0.0f);
    float3 sun_s = make_float3(0.0f, 0.0f, 0.0f);
    float3 lamp_d = make_float3(0.0f, 0.0f, 0.0f);
    bool eval_all_analytic = (num_lights <= 3) && (num_pixels <= 1200000);

    for (int li = 0; li < num_lights; ++li) {
        if (lights[li].type == 1 || eval_all_analytic) {
            float3 l_wi, l_rad;
            float l_dist, l_pdf;
            bool l_inf = false;
            fl_sample_analytic_light(lights[li], shadow_orig, rng, l_wi, l_dist, l_rad, l_pdf, l_inf);
            if (l_pdf > 0.0f && fl_dot3(gn, l_wi) > 0.0f && fl_dot3(sn, l_wi) > 0.0f) {
                float3 dd, sd;
                fl_eval_demod_weights(sn, wo, l_wi, f0, alpha, dd, sd);
                float tmax = l_inf ? 1e8f : fmaxf(l_dist - 3e-4f, 1e-4f);
                if (!fl_bvh_any_hit(num_tris, nodes, positions, indices, shadow_orig, l_wi, 1e-4f, tmax)) {
                    if (out_lamp_diff && lights[li].type != 1) lamp_d = fl_add3(lamp_d, fl_scale3(fl_mul3(dd, l_rad), 1.0f / l_pdf));
                    else sun_d = fl_add3(sun_d, fl_scale3(fl_mul3(dd, l_rad), 1.0f / l_pdf));
                    sun_s = fl_add3(sun_s, fl_scale3(fl_mul3(sd, l_rad), 1.0f / l_pdf));
                }
            }
        }
    }

    if (env.mode == 1 && env.sun_disc != 0 && env.sun_z > -0.02f) {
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
        if (fl_dot3(gn, sun_wi) > 0.0f && fl_dot3(sn, sun_wi) > 0.0f) {
            if (!fl_bvh_any_hit(num_tris, nodes, positions, indices, shadow_orig, sun_wi, 1e-4f, 1e8f)) {
                float pdf_sun = 1.0f / omega;
                float pdf_b = fl_pdf_bsdf_gbuf(sn, kd, f0, alpha, metallic, wo, sun_wi);
                float mis_w = fl_power_heuristic(pdf_sun, pdf_b);
                float3 beam = fl_sky_sun_beam_irradiance(env);
                float edge = fl_clampf((cos_t - cos_max) / fmaxf(1.0f - cos_max, 1e-9f), 0.0f, 1.0f);
                float limb = 0.85f + 0.225f * sqrtf(edge);
                float3 sun_rad = fl_scale3(beam, limb / omega);
                float3 dd, sd;
                fl_eval_demod_weights(sn, wo, sun_wi, f0, alpha, dd, sd);
                sun_d = fl_add3(sun_d, fl_scale3(fl_mul3(dd, sun_rad), mis_w / pdf_sun));
                sun_s = fl_add3(sun_s, fl_scale3(fl_mul3(sd, sun_rad), mis_w / pdf_sun));
            }
        }
    }

    out_sun_diff[pix] = make_float4(sun_d.x, sun_d.y, sun_d.z, 0.0f);
    out_sun_spec[pix] = make_float4(sun_s.x, sun_s.y, sun_s.z, 0.0f);
    if (out_lamp_diff) out_lamp_diff[pix] = make_float4(lamp_d.x, lamp_d.y, lamp_d.z, 0.0f);

    // 2. Count remaining analytic lights (if > 3) + emissive + sky/HDRI categories for ReSTIR DI
    int num_local_lights = 0;
    if (!eval_all_analytic) {
        for (int li = 0; li < num_lights; ++li) {
            if (lights[li].type != 1) num_local_lights++;
        }
    }
    int has_local = (num_local_lights > 0) ? 1 : 0;
    int has_em = (num_emissive > 0) ? 1 : 0;
    // Skip uniform sky dome in ReSTIR DI for near-mirror surfaces (handled cleanly by BSDF VNDF MIS)
    bool allow_sky_di = (rough >= 0.14f);
    int has_env = (allow_sky_di && (env.mode == 1 || (env.mode == 2 && env_map != nullptr))) ? 1 : 0;
    int n_cats = has_local + has_em + has_env;
    if (n_cats == 0) {
        out_res[pix] = r;
        return;
    }
    int eff_cands = (!has_local && !has_em) ? min(num_candidates, 4) : num_candidates;

    // Weight categories so finite lamps/emissives and sky all get good initial candidates
    float w_local = has_local ? 1.0f : 0.0f;
    float w_em = has_em ? 1.0f : 0.0f;
    float w_env = has_env ? 0.6f : 0.0f;
    float w_tot = w_local + w_em + w_env;
    float p_local = w_local / w_tot;
    float p_em = w_em / w_tot;
    float p_env = w_env / w_tot;

    float best_dist = 1e8f;
    float3 best_wi = make_float3(0.0f, 0.0f, 1.0f);
    int best_is_inf = 1;

    for (int c = 0; c < eff_cands; ++c) {
        float u_cat = ((float)c + rng.next_f()) / (float)eff_cands;
        int kind = -1;
        int idx = -1;
        float3 cand_wi = make_float3(0.0f, 0.0f, 1.0f);
        float cand_dist = 1e8f;
        float3 cand_rad = make_float3(0.0f, 0.0f, 0.0f);
        float cand_pdf = 0.0f;
        float3 cand_pos_or_dir = make_float3(0.0f, 0.0f, 1.0f);
        int is_inf = 1;

        if (u_cat < p_local && has_local) {
            int pick = min((int)(rng.next_f() * num_local_lights), num_local_lights - 1);
            int li = -1, seen = 0;
            for (int k = 0; k < num_lights; ++k) {
                if (lights[k].type != 1) {
                    if (seen == pick) { li = k; break; }
                    seen++;
                }
            }
            if (li >= 0) {
                bool inf_flag = false;
                fl_sample_analytic_light(lights[li], shadow_orig, rng, cand_wi, cand_dist, cand_rad, cand_pdf, inf_flag);
                cand_pdf *= (p_local / (float)num_local_lights);
                kind = 0;
                idx = li;
                is_inf = inf_flag ? 1 : 0;
                cand_pos_or_dir = inf_flag ? cand_wi : fl_add3(shadow_orig, fl_scale3(cand_wi, cand_dist));
            }
        } else if (u_cat < p_local + p_em && has_em) {
            fl_sample_emissive_tri(
                num_emissive, em_tri_indices, em_tri_cdf,
                positions, indices, tri_mat_ids, materials, uvs, tex_data, tex_info,
                shadow_orig, rng, cand_wi, cand_dist, cand_rad, cand_pdf
            );
            // MIS weight with BSDF for emissive mesh triangles (no double-counting)
            if (cand_pdf > 0.0f) {
                float pdf_b = fl_pdf_bsdf_gbuf(sn, kd, f0, alpha, metallic, wo, cand_wi);
                float mis_w = fl_power_heuristic(cand_pdf, pdf_b);
                cand_rad = fl_scale3(cand_rad, mis_w);
            }
            cand_pdf *= p_em;
            kind = 1;
            idx = 0;
            is_inf = 0;
            cand_pos_or_dir = fl_add3(shadow_orig, fl_scale3(cand_wi, cand_dist));
        } else if (has_env) {
            if (env.mode == 1) {
                float u1 = rng.next_f();
                float u2 = rng.next_f();
                float sin_t = sqrtf(fmaxf(0.0f, 1.0f - u1 * u1));
                float phi = 2.0f * FL_PI * u2;
                cand_wi = make_float3(sin_t * cosf(phi), sin_t * sinf(phi), u1);
                float pdf_sky = 1.0f / (2.0f * FL_PI);
                float3 sky_L = fl_eval_physical_sky_v2(cand_wi, env, false);
                float pdf_b = fl_pdf_bsdf_gbuf(sn, kd, f0, alpha, metallic, wo, cand_wi);
                float mis_w = fl_power_heuristic(pdf_sky, pdf_b);
                cand_rad = fl_scale3(sky_L, mis_w);
                cand_pdf = pdf_sky * p_env;
                cand_dist = 1e8f;
                kind = 2;
                cand_pos_or_dir = cand_wi;
                is_inf = 1;
            } else if (env.mode == 2 && env_map && env_marginal_cdf && env_cond_cdf) {
                fl_sample_hdri(env, env_map, env_marginal_cdf, env_cond_cdf, rng, cand_wi, cand_rad, cand_pdf);
                if (cand_pdf > 0.0f) {
                    float pdf_b = fl_pdf_bsdf_gbuf(sn, kd, f0, alpha, metallic, wo, cand_wi);
                    float mis_w = fl_power_heuristic(cand_pdf, pdf_b);
                    cand_rad = fl_scale3(cand_rad, mis_w);
                }
                cand_pdf *= p_env;
                cand_dist = 1e8f;
                kind = 3;
                cand_pos_or_dir = cand_wi;
                is_inf = 1;
            }
        }

        r.M += 1;
        if (cand_pdf <= 1e-12f || fl_dot3(gn, cand_wi) <= 0.0f || fl_dot3(sn, cand_wi) <= 0.0f) {
            continue;
        }

        float3 f_cos = fl_eval_bsdf_total_from_gbuf(sn, kd, f0, alpha, wo, cand_wi);
        float p_hat = fl_luminance(fl_mul3(f_cos, cand_rad));
        if (!isfinite(p_hat) || p_hat <= 0.0f) continue;

        float w_i = p_hat / cand_pdf;
        r.w_sum += w_i;
        if (rng.next_f() * r.w_sum < w_i) {
            r.kind = kind;
            r.idx = idx;
            r.px = cand_pos_or_dir.x;
            r.py = cand_pos_or_dir.y;
            r.pz = cand_pos_or_dir.z;
            r.rx = cand_rad.x;
            r.ry = cand_rad.y;
            r.rz = cand_rad.z;
            r.target_pdf = p_hat;
            best_dist = cand_dist;
            best_wi = cand_wi;
            best_is_inf = is_inf;
        }
    }

    if (r.kind >= 0 && r.target_pdf > 1e-12f) {
        r.W = r.w_sum / (fmaxf((float)r.M, 1.0f) * r.target_pdf);
        // Validate visibility for the 1 winning candidate
        float tmax = best_is_inf ? 1e8f : fmaxf(best_dist - 3e-4f, 1e-4f);
        if (!defer_vis && fl_bvh_any_hit(num_tris, nodes, positions, indices, shadow_orig, best_wi, 1e-4f, tmax)) {
            r.W = 0.0f;
            r.w_sum = 0.0f;
        }
    }
    out_res[pix] = r;
}

// ---------------------------------------------------------------------------
// 3. ReSTIR DI Temporal + Spatial Reuse & Demodulated Shading
// ---------------------------------------------------------------------------
FL_DEVICE bool fl_di_sample_dir_and_phat(
    const FLDIReservoir& s,
    float3 shadow_orig,
    float3 gn, float3 sn, float3 kd, float3 f0, float alpha, float3 wo,
    float3& out_wi, float& out_dist, int& out_is_inf, float& out_phat
) {
    out_phat = 0.0f;
    if (s.kind < 0 || s.W <= 0.0f) return false;
    if (s.kind >= 2) {
        out_wi = fl_safe_norm3(make_float3(s.px, s.py, s.pz));
        out_dist = 1e8f;
        out_is_inf = 1;
    } else {
        float3 to_l = make_float3(s.px - shadow_orig.x, s.py - shadow_orig.y, s.pz - shadow_orig.z);
        float d2 = fl_dot3(to_l, to_l);
        if (d2 <= 1e-10f) return false;
        out_dist = sqrtf(d2);
        out_wi = fl_scale3(to_l, 1.0f / out_dist);
        out_is_inf = 0;
    }
    if (fl_dot3(gn, out_wi) <= 0.0f || fl_dot3(sn, out_wi) <= 0.0f) return false;
    float3 f_cos = fl_eval_bsdf_total_from_gbuf(sn, kd, f0, alpha, wo, out_wi);
    float3 rad = make_float3(s.rx, s.ry, s.rz);
    out_phat = fl_luminance(fl_mul3(f_cos, rad));
    return isfinite(out_phat) && out_phat > 0.0f;
}

// Reconnection Jacobian for reusing a finite-lamp sample (kind 0: point/area lamp point x_l) from a reservoir made at
// src_pos at dst_pos, in solid angle: |x_l - src|^2 / |x_l - dst|^2 (the emitter cosine ratio is taken as 1: point
// lamps are small disks facing the shading point). Other kinds (sky, emissive triangles) return 1, as before.
FL_DEVICE float fl_di_reuse_jac(const FLDIReservoir& s, float3 src_pos, float3 dst_pos) {
    if (s.kind != 0) return 1.0f;
    float3 a = make_float3(s.px - src_pos.x, s.py - src_pos.y, s.pz - src_pos.z);
    float3 b = make_float3(s.px - dst_pos.x, s.py - dst_pos.y, s.pz - dst_pos.z);
    float db = fl_dot3(b, b);
    if (db <= 1e-10f) return 0.0f;
    return fl_dot3(a, a) / db;
}

extern "C" __global__ void fl_restir_di_reuse_shade_kernel(
    int width,
    int height,
    int enable_temporal,
    int enable_spatial,
    unsigned long long seed,
    int num_tris,
    const FLBVHNode* __restrict__ nodes,
    const float* __restrict__ positions,
    const unsigned int* __restrict__ indices,
    const FLCamera cam,
    const float4* __restrict__ pos_depth,
    const float4* __restrict__ gnorm_obj,
    const float4* __restrict__ snorm_rough,
    const half* __restrict__ kd_metal,
    const half* __restrict__ f0_trans,
    const float2* __restrict__ motion_uv,
    const float4* __restrict__ prev_pos_depth,
    const float4* __restrict__ prev_gnorm_obj,
    const float4* __restrict__ prev_snorm_rough,
    const FLDIReservoir* __restrict__ curr_res,
    const FLDIReservoir* __restrict__ prev_res,
    const float4* __restrict__ sun_diff,
    const float4* __restrict__ sun_spec,
    FLDIReservoir* __restrict__ out_res,
    float4* __restrict__ out_diff_di,
    float4* __restrict__ out_spec_di,
    int defer_vis,                         // 1: test visibility of the final winner only; stored history stays unshadowed
    int sky_gate,                          // 1 (match_sky_mis): pixels that skip sky DI (rough < 0.14) take no reused sky samples
    int di_jac                             // 1 (di_jacobian): reused finite-lamp samples get the distance Jacobian
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int num_pixels = width * height;
    if (pix >= num_pixels) return;

    float4 pd = pos_depth[pix];
    if (pd.w <= 0.0f || pd.w > 1e5f) {
        out_res[pix] = curr_res[pix];
        out_diff_di[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        out_spec_di[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    int px = pix % width;
    int py = pix / width;
    float3 pos = make_float3(pd.x, pd.y, pd.z);
    float4 gn4 = gnorm_obj[pix];
    float3 gn = make_float3(gn4.x, gn4.y, gn4.z);
    int obj_id = __float_as_int(gn4.w);
    float4 nr4 = snorm_rough[pix];
    float3 sn = make_float3(nr4.x, nr4.y, nr4.z);
    float alpha = nr4.w * nr4.w;

    const half* kdm = kd_metal + (size_t)pix * 4;
    const half* f0t = f0_trans + (size_t)pix * 4;
    float3 kd = make_float3(__half2float(kdm[0]), __half2float(kdm[1]), __half2float(kdm[2]));
    float3 f0 = make_float3(__half2float(f0t[0]), __half2float(f0t[1]), __half2float(f0t[2]));
    float3 wo = fl_safe_norm3(make_float3(cam.pos_x - pos.x, cam.pos_y - pos.y, cam.pos_z - pos.z));
    float3 shadow_orig = fl_offset_ray(pos, gn, 1.0f);

    FLRNG rng(seed ^ 0xBF58476D1CE4E5B9ULL, (unsigned long long)pix);

    FLDIReservoir r = curr_res[pix];
    r.w_sum = r.target_pdf * r.W * (float)max(r.M, 1);

    // Temporal reuse
    if (enable_temporal && prev_res != nullptr) {
        float2 mv = motion_uv[pix];
        float prev_u = ((float)px + 0.5f) / (float)width - mv.x;
        float prev_v = ((float)py + 0.5f) / (float)height - mv.y;
        int qx = (int)floorf(prev_u * (float)width);
        int qy = (int)floorf(prev_v * (float)height);
        if (qx >= 0 && qx < width && qy >= 0 && qy < height) {
            int qpix = qy * width + qx;
            float4 qpd = prev_pos_depth[qpix];
            float4 qgn = prev_gnorm_obj[qpix];
            float4 qnr = prev_snorm_rough[qpix];
            int qobj = __float_as_int(qgn.w);
            float d_rel = fabsf(qpd.w - pd.w) / fmaxf(pd.w, 1e-3f);
            float n_dot = sn.x * qnr.x + sn.y * qnr.y + sn.z * qnr.z;
            if (qpd.w > 0.0f && d_rel < 0.05f && n_dot > 0.90f && qobj == obj_id) {
                FLDIReservoir pr = prev_res[qpix];
                if (pr.M > 0) {
                    int m_clamped = min(pr.M, 16);
                    r.M += m_clamped;
                    if (pr.kind >= 0 && pr.W > 0.0f && !(sky_gate && nr4.w < 0.14f && pr.kind == 2)) {
                        float3 twi; float tdist; int tinf; float p_hat;
                        if (fl_di_sample_dir_and_phat(pr, shadow_orig, gn, sn, kd, f0, alpha, wo, twi, tdist, tinf, p_hat)) {
                            float w_prev = p_hat * pr.W * (float)m_clamped;
                            if (di_jac) w_prev *= fl_di_reuse_jac(pr, make_float3(qpd.x, qpd.y, qpd.z), pos);
                            r.w_sum += w_prev;
                            if (rng.next_f() * r.w_sum < w_prev) {
                                r.kind = pr.kind;
                                r.idx = pr.idx;
                                r.px = pr.px; r.py = pr.py; r.pz = pr.pz;
                                r.rx = pr.rx; r.ry = pr.ry; r.rz = pr.rz;
                                r.target_pdf = p_hat;
                            }
                        }
                    }
                }
            }
        }
    }

    // Spatial reuse (2 neighbors with pairwise MIS + roughness match + visibility check)
    int adopted_neighbor = 0;
    if (enable_spatial) {
        const float radius = 10.0f;
        for (int s_idx = 0; s_idx < 2; ++s_idx) {
            float ang = 2.0f * FL_PI * rng.next_f();
            float rad_s = radius * sqrtf(rng.next_f());
            int nx = px + (int)rintf(cosf(ang) * rad_s);
            int ny = py + (int)rintf(sinf(ang) * rad_s);
            if (nx < 0 || nx >= width || ny < 0 || ny >= height || (nx == px && ny == py)) continue;
            int npix = ny * width + nx;
            float4 npd = pos_depth[npix];
            float4 ngn = gnorm_obj[npix];
            float4 nnr = snorm_rough[npix];
            int nobj = __float_as_int(ngn.w);
            float d_rel = fabsf(npd.w - pd.w) / fmaxf(pd.w, 1e-3f);
            float n_dot = sn.x * nnr.x + sn.y * nnr.y + sn.z * nnr.z;
            if (npd.w <= 0.0f || d_rel >= 0.08f || n_dot <= 0.90f || nobj != obj_id || fabsf(nr4.w - nnr.w) >= 0.10f) continue;

            FLDIReservoir nr = curr_res[npix];
            if (nr.M <= 0) continue;

            int m_n = min(nr.M, 8);
            r.M += m_n;
            if (nr.kind >= 0 && nr.W > 0.0f && !(sky_gate && nr4.w < 0.14f && nr.kind == 2)) {
                float3 nwi; float ndist; int ninf; float p_hat;
                if (fl_di_sample_dir_and_phat(nr, shadow_orig, gn, sn, kd, f0, alpha, wo, nwi, ndist, ninf, p_hat)) {
                    float w_n = p_hat * nr.W * (float)m_n;
                    if (di_jac) w_n *= fl_di_reuse_jac(nr, make_float3(npd.x, npd.y, npd.z), pos);
                    r.w_sum += w_n;
                    if (rng.next_f() * r.w_sum < w_n) {
                        r.kind = nr.kind;
                        r.idx = nr.idx;
                        r.px = nr.px; r.py = nr.py; r.pz = nr.pz;
                        r.rx = nr.rx; r.ry = nr.ry; r.rz = nr.rz;
                        r.target_pdf = p_hat;
                        adopted_neighbor = 1;
                    }
                }
            }
        }
    }

    if (r.kind >= 0 && r.target_pdf > 1e-12f && r.M > 0) {
        r.W = r.w_sum / ((float)r.M * r.target_pdf);
    } else {
        r.W = 0.0f;
    }

    // Clamp history M to prevent stale unbounded dominance
    if (r.M > 20) {
        r.M = 20;
        r.w_sum = r.target_pdf * r.W * (float)r.M;
    }

    // Keep deterministic sun_diff separate so direct sun shadows stay razor-sharp without À-Trous blur
    float3 di_d = make_float3(0.0f, 0.0f, 0.0f);
    float3 di_s = make_float3(sun_spec[pix].x, sun_spec[pix].y, sun_spec[pix].z);

    if (r.kind >= 0 && r.W > 0.0f) {
        float3 wi; float dist; int is_inf; float p_hat;
        if (fl_di_sample_dir_and_phat(r, shadow_orig, gn, sn, kd, f0, alpha, wo, wi, dist, is_inf, p_hat)) {
            bool visible = true;
            if (defer_vis || adopted_neighbor) {
                float tmax = is_inf ? 1e8f : fmaxf(dist - 3e-4f, 1e-4f);
                if (fl_bvh_any_hit(num_tris, nodes, positions, indices, shadow_orig, wi, 1e-4f, tmax)) {
                    visible = false;
                    if (!defer_vis) {
                        r.W = 0.0f;
                        r.w_sum = 0.0f;
                    }
                }
            }
            if (visible) {
                float3 dd, sd;
                fl_eval_demod_weights(sn, wo, wi, f0, alpha, dd, sd);
                float3 rad = make_float3(r.rx, r.ry, r.rz);
                di_d = fl_add3(di_d, fl_scale3(fl_mul3(dd, rad), r.W));
                di_s = fl_add3(di_s, fl_scale3(fl_mul3(sd, rad), r.W));
            }
        }
    }

    // Do not artificially clamp direct specular/diffuse highlights (Cycles sample_clamp_direct=0)
    di_s = fl_sanitize3(di_s, 1e5f);
    di_d = fl_sanitize3(di_d, 1e5f);
    out_res[pix] = r;
    out_diff_di[pix] = make_float4(di_d.x, di_d.y, di_d.z, 0.0f);
    out_spec_di[pix] = make_float4(di_s.x, di_s.y, di_s.z, 0.0f);
}

// ---------------------------------------------------------------------------
// 4. GI 1st-Bounce Trace + Secondary Hit NEE (Outputs x1 G-buf for NIRC)
// ---------------------------------------------------------------------------
// One-sample NEE at a secondary vertex: one light category picked uniformly, MIS against
// the vertex BSDF (as at x1 of the GI trace). Returns the MIS-weighted direct radiance.
FL_DEVICE float3 fl_gi_vertex_nee(
    const FLSurfaceSample& s1, float3 wo1, FLRNG& rng,
    int num_tris, const FLBVHNode* __restrict__ nodes, const float* __restrict__ positions,
    const float* __restrict__ uvs, const unsigned int* __restrict__ indices,
    const unsigned int* __restrict__ tri_mat_ids, const FLMaterial* __restrict__ materials,
    const float* __restrict__ tex_data, const FLTexInfo* __restrict__ tex_info,
    int num_lights, const FLLight* __restrict__ lights,
    int num_emissive, const unsigned int* __restrict__ em_tri_indices, const float* __restrict__ em_tri_cdf,
    const FLEnv& env, const float* __restrict__ env_map,
    const float* __restrict__ env_marginal_cdf, const float* __restrict__ env_cond_cdf
) {
    float3 L1 = make_float3(0.0f, 0.0f, 0.0f);
    float3 sh_orig1 = fl_offset_ray(s1.pos, s1.geom_n, 1.0f);
    int has_l1 = (num_lights > 0) ? 1 : 0;
    int has_e1 = (num_emissive > 0) ? 1 : 0;
    int has_env1 = (env.mode == 1 || (env.mode == 2 && env_map && env_marginal_cdf && env_cond_cdf)) ? 1 : 0;
    int n_cats1 = has_l1 + has_e1 + has_env1;

    if (n_cats1 > 0) {
        int pick_cat = min((int)(rng.next_f() * n_cats1), n_cats1 - 1);
        float cat_w = (float)n_cats1;
        int cur_cat = 0;

        if (has_l1 && pick_cat == cur_cat++) {
            int li = (num_lights == 1) ? 0 : min((int)(rng.next_f() * num_lights), num_lights - 1);
            float light_w = cat_w * (float)num_lights;
            float3 l_wi, l_rad; float l_dist, l_pdf; bool l_inf = false;
            fl_sample_analytic_light(lights[li], sh_orig1, rng, l_wi, l_dist, l_rad, l_pdf, l_inf);
            if (l_pdf > 0.0f && fl_dot3(s1.geom_n, l_wi) > 0.0f && fl_dot3(s1.shading_n, l_wi) > 0.0f) {
                float3 f_cos = fl_eval_bsdf_cos(s1, wo1, l_wi);
                if (f_cos.x > 0.0f || f_cos.y > 0.0f || f_cos.z > 0.0f) {
                    float tmax = l_inf ? 1e8f : fmaxf(l_dist - 3e-4f, 1e-4f);
                    if (!fl_bvh_any_hit(num_tris, nodes, positions, indices, sh_orig1, l_wi, 1e-4f, tmax)) {
                        L1 = fl_add3(L1, fl_scale3(fl_mul3(f_cos, l_rad), light_w / l_pdf));
                    }
                }
            }
        } else if (has_e1 && pick_cat == cur_cat++) {
            float3 e_wi, e_rad; float e_dist, e_pdf;
            fl_sample_emissive_tri(
                num_emissive, em_tri_indices, em_tri_cdf,
                positions, indices, tri_mat_ids, materials, uvs, tex_data, tex_info,
                sh_orig1, rng, e_wi, e_dist, e_rad, e_pdf
            );
            if (e_pdf > 0.0f && fl_dot3(s1.geom_n, e_wi) > 0.0f && fl_dot3(s1.shading_n, e_wi) > 0.0f) {
                float3 f_cos = fl_eval_bsdf_cos(s1, wo1, e_wi);
                if (f_cos.x > 0.0f || f_cos.y > 0.0f || f_cos.z > 0.0f) {
                    float tmax = fmaxf(e_dist - 3e-4f, 1e-4f);
                    if (!fl_bvh_any_hit(num_tris, nodes, positions, indices, sh_orig1, e_wi, 1e-4f, tmax)) {
                        float pdf_b1 = fl_pdf_bsdf(s1, wo1, e_wi);
                        float mis_w = fl_power_heuristic(e_pdf, pdf_b1);
                        L1 = fl_add3(L1, fl_scale3(fl_mul3(f_cos, e_rad), (cat_w * mis_w) / e_pdf));
                    }
                }
            }
        } else if (has_env1) {
            if (env.mode == 1) {
                // Sample either sky dome or sun disc if enabled
                bool sample_sun = (env.sun_disc != 0 && env.sun_z > -0.02f && rng.next_f() < 0.5f);
                if (!sample_sun) {
                    float w_sun_split = (env.sun_disc != 0 && env.sun_z > -0.02f) ? 2.0f : 1.0f;
                    float u_s1 = rng.next_f(), u_s2 = rng.next_f();
                    float sin_t = sqrtf(fmaxf(0.0f, 1.0f - u_s1 * u_s1));
                    float phi = 2.0f * FL_PI * u_s2;
                    float3 sky_wi = make_float3(sin_t * cosf(phi), sin_t * sinf(phi), u_s1);
                    float pdf_sky = 1.0f / (2.0f * FL_PI);
                    if (fl_dot3(s1.geom_n, sky_wi) > 0.0f && fl_dot3(s1.shading_n, sky_wi) > 0.0f) {
                        float3 f_cos = fl_eval_bsdf_cos(s1, wo1, sky_wi);
                        if (f_cos.x > 0.0f || f_cos.y > 0.0f || f_cos.z > 0.0f) {
                            if (!fl_bvh_any_hit(num_tris, nodes, positions, indices, sh_orig1, sky_wi, 1e-4f, 1e8f)) {
                                float3 sky_L = fl_eval_physical_sky_v2(sky_wi, env, false);
                                float pdf_b1 = fl_pdf_bsdf(s1, wo1, sky_wi);
                                L1 = fl_add3(L1, fl_scale3(fl_mul3(f_cos, sky_L), (cat_w * w_sun_split * fl_power_heuristic(pdf_sky, pdf_b1)) / pdf_sky));
                            }
                        }
                    }
                } else {
                    float3 sdir = fl_safe_norm3(make_float3(env.sun_x, env.sun_y, env.sun_z));
                    float half_ang = 0.5f * fmaxf(env.sun_ang_diam, 1e-4f);
                    float cos_max = cosf(half_ang);
                    float omega = fmaxf(2.0f * FL_PI * (1.0f - cos_max), 1e-9f);
                    float su1 = rng.next_f(), su2 = rng.next_f();
                    float cos_t = (1.0f - su1) + su1 * cos_max;
                    float s_sin = sqrtf(fmaxf(0.0f, 1.0f - cos_t * cos_t));
                    float sphi = 2.0f * FL_PI * su2;
                    float3 Ts, Bs; fl_onb(sdir, Ts, Bs);
                    float3 sun_wi = fl_safe_norm3(fl_add3(fl_add3(fl_scale3(Ts, s_sin * cosf(sphi)), fl_scale3(Bs, s_sin * sinf(sphi))), fl_scale3(sdir, cos_t)));
                    if (fl_dot3(s1.geom_n, sun_wi) > 0.0f && fl_dot3(s1.shading_n, sun_wi) > 0.0f) {
                        float3 f_cos = fl_eval_bsdf_cos(s1, wo1, sun_wi);
                        if (f_cos.x > 0.0f || f_cos.y > 0.0f || f_cos.z > 0.0f) {
                            if (!fl_bvh_any_hit(num_tris, nodes, positions, indices, sh_orig1, sun_wi, 1e-4f, 1e8f)) {
                                float pdf_sun = 1.0f / omega;
                                float pdf_b1 = fl_pdf_bsdf(s1, wo1, sun_wi);
                                float3 beam = fl_sky_sun_beam_irradiance(env);
                                float edge = fl_clampf((cos_t - cos_max) / fmaxf(1.0f - cos_max, 1e-9f), 0.0f, 1.0f);
                                float limb = 0.85f + 0.225f * sqrtf(edge);
                                float3 sun_rad = fl_scale3(beam, limb / omega);
                                L1 = fl_add3(L1, fl_scale3(fl_mul3(f_cos, sun_rad), (cat_w * 2.0f * fl_power_heuristic(pdf_sun, pdf_b1)) / pdf_sun));
                            }
                        }
                    }
                }
            } else if (env.mode == 2 && env_map && env_marginal_cdf && env_cond_cdf) {
                float3 h_wi, h_rad; float h_pdf;
                fl_sample_hdri(env, env_map, env_marginal_cdf, env_cond_cdf, rng, h_wi, h_rad, h_pdf);
                if (h_pdf > 0.0f && fl_dot3(s1.geom_n, h_wi) > 0.0f && fl_dot3(s1.shading_n, h_wi) > 0.0f) {
                    float3 f_cos = fl_eval_bsdf_cos(s1, wo1, h_wi);
                    if (f_cos.x > 0.0f || f_cos.y > 0.0f || f_cos.z > 0.0f) {
                        if (!fl_bvh_any_hit(num_tris, nodes, positions, indices, sh_orig1, h_wi, 1e-4f, 1e8f)) {
                            float pdf_b1 = fl_pdf_bsdf(s1, wo1, h_wi);
                            L1 = fl_add3(L1, fl_scale3(fl_mul3(f_cos, h_rad), (cat_w * fl_power_heuristic(h_pdf, pdf_b1)) / h_pdf));
                        }
                    }
                }
            }
        }
    }
    return L1;
}

// Environment radiance for a BSDF-sampled ray that escaped, MIS-weighted against the
// environment NEE used at the vertex it left (same weights as the primary GI miss).
FL_DEVICE float3 fl_gi_env_miss_mis(
    float3 wi, float bsdf_pdf, const FLEnv& env, const float* __restrict__ env_map,
    const float* __restrict__ env_marginal_cdf, const float* __restrict__ env_cond_cdf
) {
    float3 env_L = fl_eval_env_v2(wi, env, env_map, false);
    float3 L_miss = env_L;
    if (env.mode == 1) {
        float pdf_sky_nee = (wi.z > 0.0f) ? (1.0f / (2.0f * FL_PI)) : 0.0f;
        float w_sky = (pdf_sky_nee > 0.0f) ? fl_power_heuristic(bsdf_pdf, pdf_sky_nee) : 1.0f;
        L_miss = fl_scale3(env_L, w_sky);
        if (env.sun_disc != 0 && wi.z > -0.02f) {
            float3 sdir = fl_safe_norm3(make_float3(env.sun_x, env.sun_y, env.sun_z));
            float half_ang = 0.5f * fmaxf(env.sun_ang_diam, 1e-4f);
            float cos_max = cosf(half_ang);
            float cos_g = fl_dot3(wi, sdir);
            if (cos_g >= cos_max) {
                float omega = fmaxf(2.0f * FL_PI * (1.0f - cos_max), 1e-9f);
                float w_sun = fl_power_heuristic(bsdf_pdf, 1.0f / omega);
                float3 beam = fl_sky_sun_beam_irradiance(env);
                float edge = fl_clampf((cos_g - cos_max) / fmaxf(1.0f - cos_max, 1e-9f), 0.0f, 1.0f);
                float limb = 0.85f + 0.225f * sqrtf(edge);
                L_miss = fl_add3(L_miss, fl_scale3(beam, (limb / omega) * w_sun));
            }
        }
    } else if (env.mode == 2 && env_map && env_marginal_cdf && env_cond_cdf) {
        float3 d = fl_safe_norm3(wi);
        float phi = atan2f(d.x, d.y);
        float u = (phi / (2.0f * FL_PI)) + 0.5f; u -= floorf(u);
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
        L_miss = fl_scale3(env_L, fl_power_heuristic(bsdf_pdf, pdf_hdri));
    }
    return L_miss;
}

extern "C" __global__ void fl_gi_trace_and_nee_kernel(
    int width,
    int height,
    int enable_nirc,
    float guide_strength,
    float sample_clamp_indirect,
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
    const float4* __restrict__ pos_depth,
    const float4* __restrict__ gnorm_obj,
    const float4* __restrict__ snorm_rough,
    const half* __restrict__ kd_metal,
    const half* __restrict__ f0_trans,
    const half* __restrict__ nirc_q0_cells, // [N_pad, 64] or null
    float4* __restrict__ out_x1_pos_depth,
    float4* __restrict__ out_x1_snorm_rough,
    float4* __restrict__ out_x1_wo,
    float4* __restrict__ out_x1_direct,      // L_emit1 + D(x1) (or env if miss)
    half* __restrict__ out_x1_kd_f0_pack,    // [N, 8] half: kd(3), metal(1), f0(3), rough(1)
    float4* __restrict__ out_gi_wi_pdf,      // wi.xyz, pdf_wi
    float4* __restrict__ out_gi_w_diff,      // W_diff_demod.xyz, bin_0
    float4* __restrict__ out_gi_w_spec,      // W_spec_demod.xyz, inv_guide
    int extra_bounce,                        // 1: trace x1 -> x2 and query the cache at x2
    float4* __restrict__ out_x2_pos_depth,
    float4* __restrict__ out_x2_snorm_rough,
    float4* __restrict__ out_x2_wo,
    half* __restrict__ out_x2_kd_f0_pack,
    float4* __restrict__ out_x1_beta,        // BSDF weight x1 -> x2 (multiplies the cache term at x2)
    float clamp_px,                          // > 0: Cycles-style clamp of the pixel contribution (see fl_clamp_pixel_contrib)
    int match_sky_mis,                       // 1: no MIS down-weighting of sky misses where sky DI is off (rough < 0.14)
    int match_guide_mis                      // 1: MIS weights use the unguided BSDF pdf, as DI does (throughput keeps the guided pdf)
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int num_pixels = width * height;
    if (pix >= num_pixels) return;
    if (extra_bounce) {
        out_x2_pos_depth[pix] = make_float4(0.0f, 0.0f, 0.0f, -1.0f);
        out_x1_beta[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float4 pd = pos_depth[pix];
    if (pd.w <= 0.0f || pd.w > 1e5f) {
        out_x1_pos_depth[pix] = make_float4(0.0f, 0.0f, 0.0f, -1.0f);
        out_x1_snorm_rough[pix] = make_float4(0.0f, 0.0f, 1.0f, 0.5f);
        out_x1_wo[pix] = make_float4(0.0f, 0.0f, 1.0f, 0.0f);
        out_x1_direct[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        out_gi_wi_pdf[pix] = make_float4(0.0f, 0.0f, 1.0f, 0.0f);
        out_gi_w_diff[pix] = make_float4(0.0f, 0.0f, 0.0f, -1.0f);
        out_gi_w_spec[pix] = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
        return;
    }

    float3 pos = make_float3(pd.x, pd.y, pd.z);
    float4 gn4 = gnorm_obj[pix];
    float3 gn = make_float3(gn4.x, gn4.y, gn4.z);
    float4 nr4 = snorm_rough[pix];
    float3 sn = make_float3(nr4.x, nr4.y, nr4.z);
    float rough = nr4.w;
    float alpha = rough * rough;

    const half* kdm = kd_metal + (size_t)pix * 4;
    const half* f0t = f0_trans + (size_t)pix * 4;
    float3 kd = make_float3(__half2float(kdm[0]), __half2float(kdm[1]), __half2float(kdm[2]));
    float metallic = __half2float(kdm[3]);
    float3 f0 = make_float3(__half2float(f0t[0]), __half2float(f0t[1]), __half2float(f0t[2]));
    float3 wo = fl_safe_norm3(make_float3(cam.pos_x - pos.x, cam.pos_y - pos.y, cam.pos_z - pos.z));

    FLRNG rng(seed ^ 0x517CC1B727220A95ULL, (unsigned long long)pix);

    float lum_d = fl_luminance(kd);
    float lum_s = fl_luminance(f0) + 0.04f;
    float tot = lum_d + lum_s;
    float p_diff = (tot <= 1e-6f) ? 0.5f : fl_clampf(lum_d / tot, 0.05f, 0.95f);
    if (metallic > 0.99f || lum_d < 1e-5f) p_diff = 0.0f;
    bool spec_only_smooth = (enable_nirc != 0) && (rough < 0.14f) && (lum_d < 0.12f);
    if (spec_only_smooth) p_diff = 0.0f;
    // smooth_diff_frac: keep a small diffuse share on these surfaces (explicit mixture pdf below)
    const bool smooth_mix = spec_only_smooth && fl_smooth_diff_frac > 0.0f && metallic <= 0.99f && lum_d >= 1e-5f;
    if (smooth_mix) { p_diff = fminf(fl_smooth_diff_frac, 0.95f); spec_only_smooth = false; }

    float3 T, B;
    fl_onb(sn, T, B);

    float u0 = rng.next_f();
    float u1 = rng.next_f();
    float u2 = rng.next_f();

    float3 wi;
    float inv_guide = 1.0f;
    if (u0 < p_diff) {
        // Diffuse lobe: cosine-weighted hemisphere (optionally guided by NIRC 16-cell logits)
        if (enable_nirc && nirc_q0_cells != nullptr && guide_strength > 0.0f) {
            const FLNircCell* cells = (const FLNircCell*)(nirc_q0_cells + (size_t)pix * 64);
            float cdf[16];
            float total_m = 0.0f;
            #pragma unroll
            for (int b = 0; b < 16; ++b) {
                float logit = fl_clampf(__half2float(cells[b].logit), -6.0f, 6.0f);
                total_m += 0.01f + expf(logit);
                cdf[b] = total_m;
            }
            float s_g = fl_clampf(guide_strength, 0.0f, 0.85f);
            int bin = 0;
            float prev_c = 0.0f, curr_c = 1.0f;
            #pragma unroll
            for (int b = 0; b < 16; ++b) {
                float c_val = (1.0f - s_g) * ((float)(b + 1) * (1.0f / 16.0f)) + s_g * (cdf[b] / total_m);
                if (u1 >= c_val && b < 15) {
                    bin = b + 1;
                    prev_c = c_val;
                } else if (b == bin) {
                    curr_c = (b == 15) ? 1.0f : c_val;
                }
            }
            float span = fmaxf(curr_c - prev_c, 1e-4f);
            inv_guide = 1.0f / (16.0f * span);
            float uc = ((float)(bin >> 2) + fl_clampf((u1 - prev_c) / span, 0.0f, 0.9999f)) * 0.25f;
            float vc = ((float)(bin & 3) + u2) * 0.25f;
            float cos_t = sqrtf(fl_clampf(uc, 0.0f, 1.0f));
            float sin_t = sqrtf(fmaxf(0.0f, 1.0f - uc));
            float phi = 2.0f * FL_PI * vc;
            wi = fl_safe_norm3(fl_add3(fl_add3(fl_scale3(T, sin_t * cosf(phi)), fl_scale3(B, sin_t * sinf(phi))), fl_scale3(sn, cos_t)));
        } else {
            float r_c = sqrtf(u1);
            float phi = 2.0f * FL_PI * u2;
            float lx = r_c * cosf(phi);
            float ly = r_c * sinf(phi);
            float lz = sqrtf(fmaxf(0.0f, 1.0f - u1));
            wi = fl_safe_norm3(fl_add3(fl_add3(fl_scale3(T, lx), fl_scale3(B, ly)), fl_scale3(sn, lz)));
        }
    } else {
        // Specular GGX VNDF
        float3 wo_loc = make_float3(fl_dot3(wo, T), fl_dot3(wo, B), fl_dot3(wo, sn));
        float3 h_loc = fl_sample_ggx_vndf_local(wo_loc, alpha, u1, u2);
        float3 h = fl_safe_norm3(fl_add3(fl_add3(fl_scale3(T, h_loc.x), fl_scale3(B, h_loc.y)), fl_scale3(sn, h_loc.z)));
        wi = fl_safe_norm3(fl_sub3(fl_scale3(h, 2.0f * fl_dot3(wo, h)), wo));
    }

    if (fl_dot3(sn, wi) <= 0.0f || fl_dot3(gn, wi) <= 0.0f) {
        out_x1_pos_depth[pix] = make_float4(0.0f, 0.0f, 0.0f, -1.0f);
        out_x1_snorm_rough[pix] = make_float4(0.0f, 0.0f, 1.0f, 0.5f);
        out_x1_wo[pix] = make_float4(0.0f, 0.0f, 1.0f, 0.0f);
        out_x1_direct[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        out_gi_wi_pdf[pix] = make_float4(wi.x, wi.y, wi.z, 0.0f);
        out_gi_w_diff[pix] = make_float4(0.0f, 0.0f, 0.0f, -1.0f);
        out_gi_w_spec[pix] = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
        return;
    }

    float pdf_b = spec_only_smooth
        ? fl_pdf_bsdf_gbuf(sn, make_float3(0.0f, 0.0f, 0.0f), f0, alpha, 1.0f, wo, wi)
        : fl_pdf_bsdf_gbuf(sn, kd, f0, alpha, metallic, wo, wi);
    if (smooth_mix) {
        // the lobe probabilities above are not fl_pdf_bsdf_gbuf's, so form the mixture explicitly
        float pdf_vndf = fl_pdf_bsdf_gbuf(sn, make_float3(0.0f, 0.0f, 0.0f), f0, alpha, 1.0f, wo, wi);
        pdf_b = p_diff * (fmaxf(fl_dot3(sn, wi), 0.0f) / FL_PI) + (1.0f - p_diff) * pdf_vndf;
    }
    if (pdf_b <= 1e-10f) {
        out_x1_pos_depth[pix] = make_float4(0.0f, 0.0f, 0.0f, -1.0f);
        out_x1_snorm_rough[pix] = make_float4(0.0f, 0.0f, 1.0f, 0.5f);
        out_x1_wo[pix] = make_float4(0.0f, 0.0f, 1.0f, 0.0f);
        out_x1_direct[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        out_gi_wi_pdf[pix] = make_float4(wi.x, wi.y, wi.z, 0.0f);
        out_gi_w_diff[pix] = make_float4(0.0f, 0.0f, 0.0f, -1.0f);
        out_gi_w_spec[pix] = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
        return;
    }

    int bin_0 = fl_nirc_dir_to_cell(wi, T, B, sn);
    float guide_scale = 1.0f / fmaxf(inv_guide, 1e-4f);
    if (u0 >= p_diff && enable_nirc && nirc_q0_cells != nullptr && guide_strength > 0.0f && p_diff > 0.0f) {
        const FLNircCell* cells = (const FLNircCell*)(nirc_q0_cells + (size_t)pix * 64);
        float total_m = 0.0f;
        float bin_m = 0.0f;
        #pragma unroll
        for (int b = 0; b < 16; ++b) {
            float logit = fl_clampf(__half2float(cells[b].logit), -6.0f, 6.0f);
            float mv = 0.01f + expf(logit);
            total_m += mv;
            if (b == bin_0) bin_m = mv;
        }
        float s_g = fl_clampf(guide_strength, 0.0f, 0.85f);
        float p_bin = (1.0f - s_g) * (1.0f / 16.0f) + s_g * (bin_m / fmaxf(total_m, 1e-6f));
        guide_scale = 16.0f * p_bin;
    }
    float pdf_d_part = (spec_only_smooth || metallic > 0.99f || lum_d < 1e-5f) ? 0.0f : (p_diff * (fl_dot3(sn, wi) / FL_PI) * guide_scale);
    float pdf_s_part = spec_only_smooth ? pdf_b : fmaxf(pdf_b - p_diff * (fl_dot3(sn, wi) / FL_PI), 0.0f);
    float eff_pdf = pdf_d_part + pdf_s_part;
    // pdf the light-sampling side assumes for this technique; any shared value keeps the MIS weights a partition of unity
    float mis_pdf = (smooth_mix || (match_guide_mis && spec_only_smooth)) ? fl_pdf_bsdf_gbuf(sn, kd, f0, alpha, metallic, wo, wi)
                  : (match_guide_mis ? pdf_b : eff_pdf);  // smooth_mix: DI's MIS assumes the unmodified lobe mix
    float3 dd, sd;
    fl_eval_demod_weights(sn, wo, wi, f0, alpha, dd, sd);
    float3 w_diff = spec_only_smooth ? make_float3(0.0f, 0.0f, 0.0f) : fl_scale3(dd, 1.0f / fmaxf(eff_pdf, 1e-8f));
    float3 w_spec = fl_scale3(sd, 1.0f / fmaxf(eff_pdf, 1e-8f));

    out_gi_wi_pdf[pix] = make_float4(wi.x, wi.y, wi.z, eff_pdf);
    out_gi_w_diff[pix] = make_float4(w_diff.x, w_diff.y, w_diff.z, (float)bin_0);
    out_gi_w_spec[pix] = make_float4(w_spec.x, w_spec.y, w_spec.z, inv_guide);

    // Trace indirect bounce ray
    float3 bounce_orig = fl_offset_ray(pos, gn, 1.0f);
    FLHit hit1 = fl_bvh_closest_hit(num_tris, nodes, positions, indices, bounce_orig, wi, 1e-4f, 1e8f);

    if (!hit1.hit) {
        // Environment miss: apply MIS with NEE (except near-mirror where pdf_b is huge)
        float3 env_L = fl_eval_env_v2(wi, env, env_map, false);
        float3 L_miss = env_L;
        if (env.mode == 1) {
            float pdf_sky_nee = (wi.z > 0.0f) ? (1.0f / (2.0f * FL_PI)) : 0.0f;
            float w_sky = (pdf_sky_nee > 0.0f) ? fl_power_heuristic(mis_pdf, pdf_sky_nee) : 1.0f;
            if (match_sky_mis && rough < 0.14f) w_sky = 1.0f;   // DI skips the sky here, so the BSDF sample is the only technique
            L_miss = fl_scale3(env_L, w_sky);
            if (env.sun_disc != 0 && wi.z > -0.02f) {
                float3 sdir = fl_safe_norm3(make_float3(env.sun_x, env.sun_y, env.sun_z));
                float half_ang = 0.5f * fmaxf(env.sun_ang_diam, 1e-4f);
                float cos_max = cosf(half_ang);
                float cos_g = fl_dot3(wi, sdir);
                if (cos_g >= cos_max) {
                    float omega = fmaxf(2.0f * FL_PI * (1.0f - cos_max), 1e-9f);
                    float pdf_sun = 1.0f / omega;
                    float w_sun = fl_power_heuristic(mis_pdf, pdf_sun);
                    float3 beam = fl_sky_sun_beam_irradiance(env);
                    float edge = fl_clampf((cos_g - cos_max) / fmaxf(1.0f - cos_max, 1e-9f), 0.0f, 1.0f);
                    float limb = 0.85f + 0.225f * sqrtf(edge);
                    L_miss = fl_add3(L_miss, fl_scale3(beam, (limb / omega) * w_sun));
                }
            }
        } else if (env.mode == 2 && env_map && env_marginal_cdf && env_cond_cdf) {
            float3 d = fl_safe_norm3(wi);
            float phi = atan2f(d.x, d.y);
            float u = (phi / (2.0f * FL_PI)) + 0.5f; u -= floorf(u);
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
            L_miss = fl_scale3(env_L, (match_sky_mis && rough < 0.14f) ? 1.0f : fl_power_heuristic(mis_pdf, pdf_hdri));
        }
        L_miss = fl_sanitize3(L_miss, sample_clamp_indirect);
        L_miss = fl_clamp_pixel_contrib(L_miss, w_diff, w_spec, kd, fl_schlick_approx_nv(f0, fl_dot3(sn, wo)), clamp_px);
        out_x1_pos_depth[pix] = make_float4(wi.x, wi.y, wi.z, -2.0f); // -2 marks env miss
        out_x1_snorm_rough[pix] = make_float4(0.0f, 0.0f, 1.0f, 0.5f);
        out_x1_wo[pix] = make_float4(-wi.x, -wi.y, -wi.z, 0.0f);
        out_x1_direct[pix] = make_float4(L_miss.x, L_miss.y, L_miss.z, 0.0f);
        return;
    }

    float3 wo1 = fl_scale3(wi, -1.0f);
    FLSurfaceSample s1 = fl_eval_surface(
        hit1, wo1,
        positions, normals, tangents, uvs, indices,
        tri_mat_ids, tri_obj_ids, materials,
        tex_data, tex_info
    );
    fl_blur_glossy(s1, pdf_b);  // no-op unless filter_glossy (Cycles tracks the unguided BSDF pdf)

    float3 L1 = make_float3(0.0f, 0.0f, 0.0f);
    if (s1.emission.x > 0.0f || s1.emission.y > 0.0f || s1.emission.z > 0.0f) {
        if (num_emissive <= 0) {
            L1 = s1.emission;
        } else {
            float pmf_per_area = tri_em_pmf_per_area[hit1.tri_id];
            if (pmf_per_area > 0.0f) {
                float cos_l = s1.double_sided ? fabsf(fl_dot3(s1.geom_n, wo1)) : fmaxf(fl_dot3(s1.geom_n, wo1), 0.0f);
                float pdf_em_sa = (cos_l > 1e-6f) ? (pmf_per_area * hit1.t * hit1.t / cos_l) : 0.0f;
                float w_b = fl_power_heuristic(mis_pdf, pdf_em_sa);
                L1 = fl_scale3(s1.emission, w_b);
            } else {
                L1 = s1.emission;
            }
        }
    }

    // Direct NEE at secondary hit x1 (sample 1 active category to keep trace fast at 1080p)
    L1 = fl_add3(L1, fl_gi_vertex_nee(s1, wo1, rng, num_tris, nodes, positions, uvs, indices, tri_mat_ids, materials,
                                      tex_data, tex_info, num_lights, lights, num_emissive, em_tri_indices, em_tri_cdf,
                                      env, env_map, env_marginal_cdf, env_cond_cdf));

    // Optional explicit second bounce: continue x1 -> x2 by BSDF sampling, add what it finds
    // (MIS-weighted emission / environment, NEE at x2) and leave the NIRC query to x2, so the
    // cache's error reaches the image attenuated by x1's reflectance.
    if (extra_bounce) {
        float3 wi2, w2; float pdf2; bool tr2 = false;
        if (fl_sample_bsdf(s1, wo1, rng, wi2, w2, pdf2, tr2) && isfinite(w2.x) && isfinite(w2.y) && isfinite(w2.z)) {
            float3 orig2 = fl_offset_ray(s1.pos, s1.geom_n, tr2 ? -1.0f : 1.0f);
            FLHit hit2 = fl_bvh_closest_hit(num_tris, nodes, positions, indices, orig2, wi2, 1e-4f, 1e8f);
            if (!hit2.hit) {
                L1 = fl_add3(L1, fl_mul3(w2, fl_gi_env_miss_mis(wi2, pdf2, env, env_map, env_marginal_cdf, env_cond_cdf)));
            } else {
                float3 wo2 = fl_scale3(wi2, -1.0f);
                FLSurfaceSample s2 = fl_eval_surface(hit2, wo2, positions, normals, tangents, uvs, indices, tri_mat_ids, tri_obj_ids, materials, tex_data, tex_info);
                fl_blur_glossy(s2, fminf(pdf_b, pdf2));
                float3 L2 = make_float3(0.0f, 0.0f, 0.0f);
                if (s2.emission.x > 0.0f || s2.emission.y > 0.0f || s2.emission.z > 0.0f) {
                    float pmf_a = (num_emissive > 0) ? tri_em_pmf_per_area[hit2.tri_id] : 0.0f;
                    if (pmf_a > 0.0f) {
                        float cos_l = s2.double_sided ? fabsf(fl_dot3(s2.geom_n, wo2)) : fmaxf(fl_dot3(s2.geom_n, wo2), 0.0f);
                        float pdf_em = (cos_l > 1e-6f) ? (pmf_a * hit2.t * hit2.t / cos_l) : 0.0f;
                        L2 = fl_scale3(s2.emission, fl_power_heuristic(pdf2, pdf_em));
                    } else {
                        L2 = s2.emission;
                    }
                }
                L2 = fl_add3(L2, fl_gi_vertex_nee(s2, wo2, rng, num_tris, nodes, positions, uvs, indices, tri_mat_ids, materials,
                                                  tex_data, tex_info, num_lights, lights, num_emissive, em_tri_indices, em_tri_cdf,
                                                  env, env_map, env_marginal_cdf, env_cond_cdf));
                L1 = fl_add3(L1, fl_mul3(w2, L2));
                out_x2_pos_depth[pix] = make_float4(s2.pos.x, s2.pos.y, s2.pos.z, hit2.t);
                out_x2_snorm_rough[pix] = make_float4(s2.shading_n.x, s2.shading_n.y, s2.shading_n.z, s2.roughness);
                out_x2_wo[pix] = make_float4(wo2.x, wo2.y, wo2.z, 0.0f);
                half* pk2 = out_x2_kd_f0_pack + (size_t)pix * 8;
                pk2[0] = __float2half(s2.kd.x); pk2[1] = __float2half(s2.kd.y); pk2[2] = __float2half(s2.kd.z);
                pk2[3] = __float2half(s2.metallic);
                pk2[4] = __float2half(s2.f0.x); pk2[5] = __float2half(s2.f0.y); pk2[6] = __float2half(s2.f0.z);
                pk2[7] = __float2half(s2.roughness);
                out_x1_beta[pix] = make_float4(fminf(w2.x, 4.0f), fminf(w2.y, 4.0f), fminf(w2.z, 4.0f), 0.0f);
            }
        }
    }

    // Fast 1-bounce mirror/glossy continuation when both primary and secondary are low-roughness
    // (preserves sharp reflections-in-reflections on chrome/gold/water)
    if (!extra_bounce && rough < 0.18f && s1.roughness < 0.22f) {
        float3 wi2, w2; float pdf2; bool tr2 = false;
        if (fl_sample_bsdf(s1, wo1, rng, wi2, w2, pdf2, tr2)) {
            float3 orig2 = fl_offset_ray(s1.pos, s1.geom_n, tr2 ? -1.0f : 1.0f);
            FLHit hit2 = fl_bvh_closest_hit(num_tris, nodes, positions, indices, orig2, wi2, 1e-4f, 1e8f);
            if (!hit2.hit) {
                L1 = fl_add3(L1, fl_mul3(w2, fl_eval_env_v2(wi2, env, env_map, true)));
            } else {
                FLSurfaceSample s2 = fl_eval_surface(hit2, fl_scale3(wi2, -1.0f), positions, normals, tangents, uvs, indices, tri_mat_ids, tri_obj_ids, materials, tex_data, tex_info);
                L1 = fl_add3(L1, fl_mul3(w2, s2.emission));
                // Quick NEE at x2
                if (num_lights > 0 && lights[0].type == 1) {
                    float3 l_wi, l_rad; float l_dist, l_pdf; bool l_inf = false;
                    fl_sample_analytic_light(lights[0], fl_offset_ray(s2.pos, s2.geom_n, 1.0f), rng, l_wi, l_dist, l_rad, l_pdf, l_inf);
                    if (l_pdf > 0.0f && fl_dot3(s2.geom_n, l_wi) > 0.0f) {
                        float3 fc2 = fl_eval_bsdf_cos(s2, fl_scale3(wi2, -1.0f), l_wi);
                        if (!fl_bvh_any_hit(num_tris, nodes, positions, indices, fl_offset_ray(s2.pos, s2.geom_n, 1.0f), l_wi, 1e-4f, 1e8f)) {
                            L1 = fl_add3(L1, fl_mul3(w2, fl_scale3(fl_mul3(fc2, l_rad), 1.0f / l_pdf)));
                        }
                    }
                }
            }
        }
    }

    L1 = fl_sanitize3(L1, sample_clamp_indirect);
    L1 = fl_clamp_pixel_contrib(L1, w_diff, w_spec, kd, fl_schlick_approx_nv(f0, fl_dot3(sn, wo)), clamp_px);

    out_x1_pos_depth[pix] = make_float4(s1.pos.x, s1.pos.y, s1.pos.z, hit1.t);
    out_x1_snorm_rough[pix] = make_float4(s1.shading_n.x, s1.shading_n.y, s1.shading_n.z, s1.roughness);
    out_x1_wo[pix] = make_float4(wo1.x, wo1.y, wo1.z, 0.0f);
    out_x1_direct[pix] = make_float4(L1.x, L1.y, L1.z, 0.0f);

    half* pk = out_x1_kd_f0_pack + (size_t)pix * 8;
    pk[0] = __float2half(s1.kd.x);
    pk[1] = __float2half(s1.kd.y);
    pk[2] = __float2half(s1.kd.z);
    pk[3] = __float2half(s1.metallic);
    pk[4] = __float2half(s1.f0.x);
    pk[5] = __float2half(s1.f0.y);
    pk[6] = __float2half(s1.f0.z);
    pk[7] = __float2half(s1.roughness);
}

// ---------------------------------------------------------------------------
// 5. ReSTIR GI Reuse + NIRC Two-Level Control Variate + Two-Stream Spatial Control
// ---------------------------------------------------------------------------
// Multi-bounce radiance leaving the GI hit x1 towards x0, integrated from the 16
// NIRC incident-radiance cells against x1's BSDF (diffuse + clamped GGX). Lanes
// p and p + 16 of a warp share pixel p, eight cells each, so every lane calls it.
struct FLNircBounceEpilogue {
    const float4* __restrict__ x1_pos_depth;
    const float4* __restrict__ x1_snorm_rough;
    const float4* __restrict__ x1_wo;
    const half* __restrict__ x1_kd_f0_pack;  // [N, 8] kd(3), metal(1), f0(3), rough(1)
    float4* __restrict__ out_bounce;

    __device__ __forceinline__ void operator()(const half* rows, int base, int lane, int n_valid) const {
        const int local_pix = lane & 15;
        const int group = lane >> 4;
        const int pix = base + local_pix;
        const bool live = pix < n_valid && x1_pos_depth[pix].w > 0.0f;
        float3 irrad_d = make_float3(0.0f, 0.0f, 0.0f);
        float3 irrad_s = make_float3(0.0f, 0.0f, 0.0f);
        float3 kd1 = make_float3(0.0f, 0.0f, 0.0f);
        if (live) {
            const FLNircCell* q1 = (const FLNircCell*)(rows + local_pix * 64);
            float4 x1nr = x1_snorm_rough[pix];
            float3 n1 = make_float3(x1nr.x, x1nr.y, x1nr.z);
            float3 wo1 = make_float3(x1_wo[pix].x, x1_wo[pix].y, x1_wo[pix].z);
            const half* pk = x1_kd_f0_pack + (size_t)pix * 8;
            kd1 = make_float3(__half2float(pk[0]), __half2float(pk[1]), __half2float(pk[2]));
            float3 f01 = make_float3(__half2float(pk[4]), __half2float(pk[5]), __half2float(pk[6]));
            float r1 = __half2float(pk[7]);
            float a1 = r1 * r1;
            float3 T1, B1;
            fl_onb(n1, T1, B1);
            float NdotV1 = fmaxf(fl_dot3(n1, wo1), 1e-4f);
            if (fl_diel_layer_enable) {  // diffuse under the dielectric layer, as in the explicit evaluation
                float3 E1 = fl_diel_layer_E(fl_diffuse_f0(f01), r1, NdotV1);
                kd1 = fl_mul3(kd1, make_float3(1.0f - E1.x, 1.0f - E1.y, 1.0f - E1.z));
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int b = group * 8 + k;
                float3 qc = fl_nirc_cell_to_linear(q1[b]);
                irrad_d = fl_add3(irrad_d, qc);
                float3 db = fl_nirc_cell_to_dir(b, T1, B1, n1);
                float NdotL1 = fmaxf(fl_dot3(n1, db), 0.0f);
                float3 h1 = fl_safe_norm3(fl_add3(wo1, db));
                float NdotH1 = fmaxf(fl_dot3(n1, h1), 0.0f);
                float VdotH1 = fmaxf(fl_dot3(wo1, h1), 0.0f);
                float D1 = fl_ggx_D(NdotH1, a1);
                float G1 = fl_ggx_G2(NdotV1, NdotL1, a1);
                float3 F1 = fl_fresnel_schlick(f01, VdotH1);
                if (fl_ms_enable) F1 = fl_mul3(F1, fl_ggx_ms_scale(NdotV1, a1, f01));
                float spec_w = (D1 * G1) / fmaxf(4.0f * NdotV1 * fmaxf(NdotL1 / FL_PI, 1e-4f), 1e-4f);
                spec_w = fminf(spec_w, 4.0f);
                irrad_s = fl_add3(irrad_s, fl_scale3(fl_mul3(F1, qc), spec_w));
            }
        }
        irrad_d.x += __shfl_xor_sync(0xffffffffu, irrad_d.x, 16);
        irrad_d.y += __shfl_xor_sync(0xffffffffu, irrad_d.y, 16);
        irrad_d.z += __shfl_xor_sync(0xffffffffu, irrad_d.z, 16);
        irrad_s.x += __shfl_xor_sync(0xffffffffu, irrad_s.x, 16);
        irrad_s.y += __shfl_xor_sync(0xffffffffu, irrad_s.y, 16);
        irrad_s.z += __shfl_xor_sync(0xffffffffu, irrad_s.z, 16);
        if (group == 0 && pix < n_valid) {
            float3 bounce = fl_add3(fl_mul3(kd1, fl_scale3(irrad_d, 1.0f / 16.0f)), fl_scale3(irrad_s, 1.0f / 16.0f));
            out_bounce[pix] = live ? make_float4(bounce.x, bounce.y, bounce.z, 0.0f) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
};

// Q1 inference fused with the BSDF integration above: writes 16 bytes per pixel
// instead of the 128 bytes of raw cells that GI combine would read back.
// Launch exactly like fl_nirc_fused_infer_kernel (same dynamic shared memory).
extern "C" __global__ void fl_nirc_fused_infer_bounce_kernel(
    int n_valid,
    const float4* __restrict__ x1_pos_depth,
    const float4* __restrict__ x1_snorm_rough,
    const float4* __restrict__ x1_wo,
    FLNircBounds bounds,
    const half* __restrict__ hash_table,
    const half* __restrict__ w1,
    const half* __restrict__ w2,
    const half* __restrict__ w3,
    int layout_mode,
    const half* __restrict__ x1_kd_f0_pack,
    float4* __restrict__ out_bounce
) {
    fl_nirc_fused_infer_tiles(
        n_valid, x1_pos_depth, x1_snorm_rough, x1_wo, make_float3(0.0f, 0.0f, 0.0f), 0, bounds,
        hash_table, w1, w2, w3, layout_mode,
        FLNircBounceEpilogue{x1_pos_depth, x1_snorm_rough, x1_wo, x1_kd_f0_pack, out_bounce});
}

extern "C" __global__ void fl_gi_combine_and_reuse_kernel(
    int width,
    int height,
    int enable_nirc,
    int enable_restir_gi,
    int enable_two_stream,
    float sample_clamp_indirect,
    unsigned long long seed,
    const FLCamera cam,
    const float4* __restrict__ pos_depth,
    const float4* __restrict__ gnorm_obj,
    const float4* __restrict__ snorm_rough,
    const half* __restrict__ kd_metal,
    const half* __restrict__ f0_trans,
    const float2* __restrict__ motion_uv,
    const float4* __restrict__ prev_pos_depth,
    const float4* __restrict__ prev_gnorm_obj,
    const float4* __restrict__ prev_snorm_rough,
    const float4* __restrict__ x1_pos_depth,
    const float4* __restrict__ x1_snorm_rough,
    const float4* __restrict__ x1_wo,
    const float4* __restrict__ x1_direct,
    const float4* __restrict__ gi_wi_pdf,
    const float4* __restrict__ gi_w_diff,
    const float4* __restrict__ gi_w_spec,
    const half* __restrict__ nirc_q0_cells,
    const float4* __restrict__ nirc_q1_bounce, // fl_nirc_fused_infer_bounce_kernel output
    const FLGIReservoir* __restrict__ prev_gi_res,
    FLGIReservoir* __restrict__ out_gi_res,
    float4* __restrict__ out_diff_gi,
    float4* __restrict__ out_spec_gi,
    float4* __restrict__ out_lo_x1, // full L_o(x1) for training replay
    const float4* __restrict__ x1_beta, // extra bounce: cache term is at x2, weighted by this (or null)
    int gi_reuse_flags,                 // bit 1: a reused sample rejected by the normal/direction tests adds no M;
                                        // bit 2: likewise for one rejected by the Jacobian test
    float clamp_px,                     // > 0: Cycles-style clamp of the pixel contribution
    int gi_cap_t,                       // > 0: cap on the temporal reservoir's M (camera moving)
    int gi_cap_s                        // > 0: cap on each spatial neighbour's M (camera moving)
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int num_pixels = width * height;
    if (pix >= num_pixels) return;

    FLGIReservoir r;
    r.x1_x = r.x1_y = r.x1_z = 0.0f;
    r.n1_x = r.n1_y = r.n1_z = 0.0f;
    r.lo_x = r.lo_y = r.lo_z = 0.0f;
    r.w_sum = 0.0f; r.W = 0.0f; r.target_pdf = 0.0f; r.M = 0; r.valid = 0;

    float4 pd = pos_depth[pix];
    if (pd.w <= 0.0f || pd.w > 1e5f) {
        out_gi_res[pix] = r;
        out_diff_gi[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        out_spec_gi[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        out_lo_x1[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float3 pos = make_float3(pd.x, pd.y, pd.z);
    float4 gn4 = gnorm_obj[pix];
    float3 gn = make_float3(gn4.x, gn4.y, gn4.z);
    int obj_id = __float_as_int(gn4.w);
    float4 nr4 = snorm_rough[pix];
    float3 sn = make_float3(nr4.x, nr4.y, nr4.z);
    float rough = nr4.w;
    float alpha = rough * rough;

    const half* kdm = kd_metal + (size_t)pix * 4;
    const half* f0t = f0_trans + (size_t)pix * 4;
    float3 kd = make_float3(__half2float(kdm[0]), __half2float(kdm[1]), __half2float(kdm[2]));
    float3 f0 = make_float3(__half2float(f0t[0]), __half2float(f0t[1]), __half2float(f0t[2]));
    float3 wo = fl_safe_norm3(make_float3(cam.pos_x - pos.x, cam.pos_y - pos.y, cam.pos_z - pos.z));

    // Compute L_o(x1) = L_direct(x1) + multi-bounce NIRC(x1)
    float4 x1pd = x1_pos_depth[pix];
    float3 L_x1 = make_float3(x1_direct[pix].x, x1_direct[pix].y, x1_direct[pix].z);

    if (enable_nirc && x1pd.w > 0.0f && nirc_q1_bounce != nullptr) {
        float4 nb = nirc_q1_bounce[pix];
        float3 qb = make_float3(nb.x, nb.y, nb.z);
        if (x1_beta != nullptr) {
            float4 bt = x1_beta[pix];
            qb = fl_mul3(qb, make_float3(bt.x, bt.y, bt.z));
        }
        L_x1 = fl_add3(L_x1, qb);
    }

    L_x1 = fl_sanitize3(L_x1, sample_clamp_indirect * 2.0f);

    float4 wip = gi_wi_pdf[pix];
    float3 wi = make_float3(wip.x, wip.y, wip.z);
    float eff_pdf = wip.w;
    float4 wd4 = gi_w_diff[pix];
    float4 ws4 = gi_w_spec[pix];
    float3 w_diff = make_float3(wd4.x, wd4.y, wd4.z);
    float3 w_spec = make_float3(ws4.x, ws4.y, ws4.z);
    float3 Fv_px = fl_schlick_approx_nv(f0, fl_dot3(sn, wo));
    L_x1 = fl_clamp_pixel_contrib(L_x1, w_diff, w_spec, kd, Fv_px, clamp_px);
    out_lo_x1[pix] = make_float4(L_x1.x, L_x1.y, L_x1.z, 0.0f);
    int bin_0 = (int)wd4.w;

    // Raw 1-bounce demodulated GI estimate
    float3 raw_d = fl_mul3(w_diff, L_x1);
    float3 raw_s = fl_mul3(w_spec, L_x1);

    // Primary NIRC control variate (F - Q_0[bin]) + E[Q_0] on diffuse indirect
    float3 ctrl_d = raw_d;
    if (enable_nirc && nirc_q0_cells != nullptr && eff_pdf > 0.0f && bin_0 >= 0 && bin_0 < 16) {
        const FLNircCell* q0 = (const FLNircCell*)(nirc_q0_cells + (size_t)pix * 64);
        float3 T0, B0;
        fl_onb(sn, T0, B0);
        float3 e_q = make_float3(0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int b = 0; b < 16; ++b) {
            float3 qc = fl_nirc_cell_to_linear(q0[b]);
            float3 db = fl_nirc_cell_to_dir(b, T0, B0, sn);
            float3 h0 = fl_safe_norm3(fl_add3(wo, db));
            float3 F0 = fl_fresnel_schlick(fl_diffuse_f0(f0), fmaxf(fl_dot3(wo, h0), 0.0f));
            if (fl_diel_layer_enable) F0 = fl_diel_layer_E(fl_diffuse_f0(f0), rough, fl_dot3(sn, wo));
            e_q = fl_add3(e_q, fl_mul3(make_float3(1.0f - F0.x, 1.0f - F0.y, 1.0f - F0.z), qc));
        }
        e_q = fl_scale3(e_q, 1.0f / 16.0f);
        float3 q_hit = fl_nirc_cell_to_linear(q0[bin_0]);
        float3 res_d = fl_mul3(w_diff, fl_sub3(L_x1, q_hit));
        // Unbiased two-level control variate
        ctrl_d = fl_add3(e_q, res_d);
    }

    // Build current-frame GI reservoir
    if (eff_pdf > 1e-10f && (x1pd.w > 0.0f || x1pd.w == -2.0f)) {
        float3 f_cos = fl_eval_bsdf_total_from_gbuf(sn, kd, f0, alpha, wo, wi);
        float p_hat = fl_luminance(fl_mul3(f_cos, L_x1));
        if (x1pd.w > 0.0f) {
            r.x1_x = x1pd.x; r.x1_y = x1pd.y; r.x1_z = x1pd.z;
            float4 x1nr = x1_snorm_rough[pix];
            r.n1_x = x1nr.x; r.n1_y = x1nr.y; r.n1_z = x1nr.z;
            r.valid = 1;
        } else {
            r.x1_x = wi.x; r.x1_y = wi.y; r.x1_z = wi.z;
            r.n1_x = 0.0f; r.n1_y = 0.0f; r.n1_z = 0.0f;
            r.valid = 2;
        }
        r.lo_x = L_x1.x; r.lo_y = L_x1.y; r.lo_z = L_x1.z;
        r.M = 1;
        r.target_pdf = isfinite(p_hat) ? p_hat : 0.0f;
        r.W = (r.target_pdf > 1e-12f) ? (1.0f / eff_pdf) : 0.0f;
        r.w_sum = r.target_pdf * r.W;
    } else {
        r.M = 1;
        r.W = 0.0f;
        r.w_sum = 0.0f;
    }

    // Temporal ReSTIR GI reuse with Jacobian clamping & disocclusion rejection
    // (Skipped on mirror-like surfaces rough < 0.14 so specular reflections stay unbiased and firefly-free)
    float3 gi_d = raw_d;
    float3 gi_s = raw_s;

    if (enable_restir_gi && prev_gi_res != nullptr && rough >= 0.14f) {
        int px = pix % width;
        int py = pix / width;
        float2 mv = motion_uv[pix];
        float prev_u = ((float)px + 0.5f) / (float)width - mv.x;
        float prev_v = ((float)py + 0.5f) / (float)height - mv.y;
        int qx = (int)floorf(prev_u * (float)width);
        int qy = (int)floorf(prev_v * (float)height);
        FLRNG rng(seed ^ 0xD1B54A32D192ED03ULL, (unsigned long long)pix);

        if (qx >= 0 && qx < width && qy >= 0 && qy < height) {
            int qpix = qy * width + qx;
            float4 qpd = prev_pos_depth[qpix];
            float4 qgn = prev_gnorm_obj[qpix];
            float4 qnr = prev_snorm_rough[qpix];
            int qobj = __float_as_int(qgn.w);
            float d_rel = fabsf(qpd.w - pd.w) / fmaxf(pd.w, 1e-3f);
            float n_dot = sn.x * qnr.x + sn.y * qnr.y + sn.z * qnr.z;
            // For low-roughness surfaces, only reuse if camera barely moved / roughness match
            bool rough_ok = (rough >= 0.15f) || (fabsf(qnr.w - rough) < 0.04f);

            if (qpd.w > 0.0f && d_rel < 0.05f && n_dot > 0.90f && qobj == obj_id && rough_ok) {
                FLGIReservoir pr = prev_gi_res[qpix];
                if (pr.M > 0) {
                    int m_clamped = min(pr.M, (rough < 0.15f) ? 4 : 12);
                    if (gi_cap_t > 0) m_clamped = min(m_clamped, gi_cap_t);
                    r.M += m_clamped;
                    if (pr.valid > 0 && pr.W > 0.0f) {
                        float3 pwi;
                        float jac = 1.0f;
                        bool ok = true;
                        if (pr.valid == 1) {
                            float3 x1p = make_float3(pr.x1_x, pr.x1_y, pr.x1_z);
                            float3 to_r = fl_sub3(x1p, pos);
                            float r_curr2 = fl_dot3(to_r, to_r);
                            float3 qpos = make_float3(qpd.x, qpd.y, qpd.z);
                            float3 to_q = fl_sub3(x1p, qpos);
                            float r_prev2 = fl_dot3(to_q, to_q);
                            if (r_curr2 < 1e-6f || r_prev2 < 1e-6f) {
                                ok = false;
                            } else {
                                pwi = fl_scale3(to_r, rsqrtf(r_curr2));
                                float3 n1p = make_float3(pr.n1_x, pr.n1_y, pr.n1_z);
                                float cos_curr = fabsf(fl_dot3(n1p, fl_scale3(pwi, -1.0f)));
                                float cos_prev = fabsf(fl_dot3(n1p, fl_scale3(fl_safe_norm3(to_q), -1.0f)));
                                if (cos_prev < 1e-4f || cos_curr < 1e-4f) {
                                    ok = false;
                                } else {
                                    jac = (cos_curr * r_prev2) / (cos_prev * r_curr2);
                                    if (jac > 4.0f || jac < 0.1f) ok = false;
                                    jac = fl_clampf(jac, 0.2f, 3.0f);
                                }
                            }
                        } else {
                            pwi = fl_safe_norm3(make_float3(pr.x1_x, pr.x1_y, pr.x1_z));
                        }

                        bool counted = false;
                        if (ok && fl_dot3(gn, pwi) > 0.0f && fl_dot3(sn, pwi) > 0.0f) {
                            if (rough >= 0.15f || fl_dot3(pwi, wi) > 0.94f) {
                                counted = true;
                                float3 lo_p = make_float3(pr.lo_x, pr.lo_y, pr.lo_z);
                                float3 f_cos = fl_eval_bsdf_total_from_gbuf(sn, kd, f0, alpha, wo, pwi);
                                float p_hat = fl_luminance(fl_mul3(f_cos, lo_p));
                                if (isfinite(p_hat) && p_hat > 0.0f) {
                                    float w_prev = p_hat * pr.W * jac * (float)m_clamped;
                                    r.w_sum += w_prev;
                                    if (rng.next_f() * r.w_sum < w_prev) {
                                        r.x1_x = pr.x1_x; r.x1_y = pr.x1_y; r.x1_z = pr.x1_z;
                                        r.n1_x = pr.n1_x; r.n1_y = pr.n1_y; r.n1_z = pr.n1_z;
                                        r.lo_x = pr.lo_x; r.lo_y = pr.lo_y; r.lo_z = pr.lo_z;
                                        r.valid = pr.valid;
                                        r.target_pdf = p_hat;
                                    }
                                }
                            }
                        }
                        if (!counted && (gi_reuse_flags & (ok ? 1 : 2))) r.M -= m_clamped;
                    }
                }
            }
            // Spatiotemporal GI neighbor reuse from prev_gi_res (diffuse & rough surfaces)
            if (rough >= 0.20f) {
                for (int sp = 0; sp < 2; ++sp) {
                    float ang = 2.0f * FL_PI * rng.next_f();
                    float rad = 5.0f * sqrtf(rng.next_f());
                    int nx = qx + (int)rintf(cosf(ang) * rad);
                    int ny = qy + (int)rintf(sinf(ang) * rad);
                    if (nx < 0 || nx >= width || ny < 0 || ny >= height || (nx == qx && ny == qy)) continue;
                    int npix = ny * width + nx;
                    float4 npd = prev_pos_depth[npix];
                    float4 ngn = prev_gnorm_obj[npix];
                    float4 nnr = prev_snorm_rough[npix];
                    if (npd.w <= 0.0f || __float_as_int(ngn.w) != obj_id) continue;
                    if (fabsf(npd.w - pd.w) / fmaxf(pd.w, 1e-3f) >= 0.06f) continue;
                    if (sn.x * nnr.x + sn.y * nnr.y + sn.z * nnr.z <= 0.90f) continue;
                    FLGIReservoir pr = prev_gi_res[npix];
                    if (pr.M <= 0) continue;
                    int m_n = min(pr.M, (gi_cap_s > 0) ? gi_cap_s : 4);
                    r.M += m_n;
                    if (pr.valid <= 0 || pr.W <= 0.0f) continue;
                    float3 pwi; float jac = 1.0f; bool ok = true;
                    if (pr.valid == 1) {
                        float3 x1p = make_float3(pr.x1_x, pr.x1_y, pr.x1_z);
                        float3 to_r = fl_sub3(x1p, pos);
                        float r_curr2 = fl_dot3(to_r, to_r);
                        float3 qpos = make_float3(npd.x, npd.y, npd.z);
                        float3 to_q = fl_sub3(x1p, qpos);
                        float r_prev2 = fl_dot3(to_q, to_q);
                        if (r_curr2 < 1e-6f || r_prev2 < 1e-6f) ok = false;
                        else {
                            pwi = fl_scale3(to_r, rsqrtf(r_curr2));
                            float3 n1p = make_float3(pr.n1_x, pr.n1_y, pr.n1_z);
                            float cos_curr = fabsf(fl_dot3(n1p, fl_scale3(pwi, -1.0f)));
                            float cos_prev = fabsf(fl_dot3(n1p, fl_scale3(fl_safe_norm3(to_q), -1.0f)));
                            if (cos_prev < 1e-4f || cos_curr < 1e-4f) ok = false;
                            else {
                                jac = (cos_curr * r_prev2) / (cos_prev * r_curr2);
                                if (jac > 3.5f || jac < 0.15f) ok = false;
                                jac = fl_clampf(jac, 0.25f, 2.5f);
                            }
                        }
                    } else {
                        pwi = fl_safe_norm3(make_float3(pr.x1_x, pr.x1_y, pr.x1_z));
                    }
                    bool counted = false;
                    if (ok && fl_dot3(gn, pwi) > 0.0f && fl_dot3(sn, pwi) > 0.0f) {
                        counted = true;
                        float3 lo_p = make_float3(pr.lo_x, pr.lo_y, pr.lo_z);
                        float3 f_cos = fl_eval_bsdf_total_from_gbuf(sn, kd, f0, alpha, wo, pwi);
                        float p_hat = fl_luminance(fl_mul3(f_cos, lo_p));
                        if (isfinite(p_hat) && p_hat > 0.0f) {
                            float w_n = p_hat * pr.W * jac * (float)m_n;
                            r.w_sum += w_n;
                            if (rng.next_f() * r.w_sum < w_n) {
                                r.x1_x = pr.x1_x; r.x1_y = pr.x1_y; r.x1_z = pr.x1_z;
                                r.n1_x = pr.n1_x; r.n1_y = pr.n1_y; r.n1_z = pr.n1_z;
                                r.lo_x = pr.lo_x; r.lo_y = pr.lo_y; r.lo_z = pr.lo_z;
                                r.valid = pr.valid;
                                r.target_pdf = p_hat;
                            }
                        }
                    }
                    if (!counted && (gi_reuse_flags & (ok ? 1 : 2))) r.M -= m_n;
                }
            }
        }

        if (r.valid > 0 && r.target_pdf > 1e-12f && r.M > 0) {
            r.W = r.w_sum / ((float)r.M * r.target_pdf);
            float3 rwi = (r.valid == 1)
                ? fl_safe_norm3(make_float3(r.x1_x - pos.x, r.x1_y - pos.y, r.x1_z - pos.z))
                : fl_safe_norm3(make_float3(r.x1_x, r.x1_y, r.x1_z));
            float3 dd, sd;
            fl_eval_demod_weights(sn, wo, rwi, f0, alpha, dd, sd);
            float3 rlo = make_float3(r.lo_x, r.lo_y, r.lo_z);
            gi_d = fl_scale3(fl_mul3(dd, rlo), r.W);
            gi_s = fl_scale3(fl_mul3(sd, rlo), r.W);
        }
        if (r.M > 16) {
            r.M = 16;
            r.w_sum = r.target_pdf * r.W * (float)r.M;
        }
    }

    // Two-stream blend between ReSTIR GI (A) and NIRC control variate (B)
    // On smooth low-kd surfaces (e.g. water/chrome), rely on NIRC diffuse + direct VNDF specular
    bool smooth_low_kd = (rough < 0.14f) && (fl_luminance(kd) < 0.12f);
    float3 final_d = smooth_low_kd ? ctrl_d : (enable_two_stream ? fl_lerp3(ctrl_d, gi_d, 0.70f) : gi_d);
    float3 final_s = gi_s;

    final_d = fl_sanitize3(final_d, sample_clamp_indirect * 2.0f);
    final_s = fl_sanitize3(final_s, sample_clamp_indirect * 2.0f);
    if (clamp_px > 0.0f && !fl_clamp_px_sample_only) {
        float3 cp = fl_add3(fl_mul3(kd, final_d), fl_mul3(Fv_px, final_s));
        float csum = cp.x + cp.y + cp.z;
        if (csum > clamp_px) {
            float k = clamp_px / csum;
            final_d = fl_scale3(final_d, k);
            final_s = fl_scale3(final_s, k);
        }
    }

    out_gi_res[pix] = r;
    out_diff_gi[pix] = make_float4(final_d.x, final_d.y, final_d.z, 0.0f);
    out_spec_gi[pix] = make_float4(final_s.x, final_s.y, final_s.z, 0.0f);
}

// ---------------------------------------------------------------------------
// 6. Fast Multi-Bounce NIRC Replay Batch Tracer (batch_paths ~ 512 paths/frame -> 3*batch samples)
//    Emits training samples at bounce vertices b=0,1,2 so ceiling/hidden walls train immediately!
// ---------------------------------------------------------------------------
extern "C" __global__ void fl_nirc_trace_multibounce_replay_kernel(
    int batch_paths,
    int width,
    int height,
    int max_bounces,
    float sample_clamp_indirect,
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
    const float4* __restrict__ pos_depth,
    const float4* __restrict__ gnorm_obj,
    const float4* __restrict__ snorm_rough,
    float* __restrict__ out_pos,        // [3*B, 3]
    float* __restrict__ out_wo,         // [3*B, 3]
    float* __restrict__ out_ns,         // [3*B, 3]
    float* __restrict__ out_rough,      // [3*B]
    int* __restrict__ out_bin,          // [3*B]
    float* __restrict__ out_tgt,        // [3*B, 3]
    float* __restrict__ out_next_pos,   // [3*B, 3]
    float* __restrict__ out_next_wo,    // [3*B, 3]
    float* __restrict__ out_next_ns,    // [3*B, 3]
    float* __restrict__ out_next_rough, // [3*B]
    float* __restrict__ out_imm,        // [3*B, 3]
    float* __restrict__ out_beta,       // [3*B, 3]
    int* __restrict__ out_next_valid,   // [3*B]
    int* __restrict__ out_valid         // [3*B]
,
    int fixed_depth,                    // > 0: every cache target covers exactly this many further vertices (match the reference's bounce limit)
    int terminal_le,                    // 1: a depth-limited target also gets the next vertex's MIS-weighted emission (no NEE), as Cycles' last bounce
    float depth_frac                    // > 0: target = T(fixed_depth) + depth_frac * (T(fixed_depth + 1) - T(fixed_depth))
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_paths) return;

    for (int k = 0; k < 3; ++k) out_valid[idx * 3 + k] = 0;

    FLRNG rng(seed ^ 0x243F6A8885A308D3ULL, (unsigned long long)idx);
    int num_pixels = width * height;
    int pix = (int)(rng.next_f() * (float)num_pixels) % num_pixels;

    float4 pd = pos_depth[pix];
    if (pd.w <= 0.0f || pd.w > 1e5f) return;

    float3 pos0 = make_float3(pd.x, pd.y, pd.z);
    float4 gn4 = gnorm_obj[pix];
    float3 gn0 = make_float3(gn4.x, gn4.y, gn4.z);
    float4 nr4 = snorm_rough[pix];
    float3 sn0 = make_float3(nr4.x, nr4.y, nr4.z);
    float rough0 = nr4.w;
    float3 wo0 = fl_safe_norm3(make_float3(cam.pos_x - pos0.x, cam.pos_y - pos0.y, cam.pos_z - pos0.z));

    float3 T0, B0;
    fl_onb(sn0, T0, B0);
    float u1 = rng.next_f(), u2 = rng.next_f();
    float r_c = sqrtf(u1);
    float phi = 2.0f * FL_PI * u2;
    float3 wi0 = fl_safe_norm3(fl_add3(
        fl_add3(fl_scale3(T0, r_c * cosf(phi)), fl_scale3(B0, r_c * sinf(phi))),
        fl_scale3(sn0, sqrtf(fmaxf(0.0f, 1.0f - u1)))
    ));
    if (fl_dot3(gn0, wi0) <= 0.0f || fl_dot3(sn0, wi0) <= 0.0f) return;

    // Local per-bounce trace arrays (up to 6 bounces)
    float3 v_pos[4], v_wo[4], v_ns[4];
    float v_rough[4];
    int v_bin[4];
    v_pos[0] = pos0; v_wo[0] = wo0; v_ns[0] = sn0; v_rough[0] = rough0;
    v_bin[0] = fl_nirc_dir_to_cell(wi0, T0, B0, sn0);

    float3 L_b_arr[7];
    float3 Le_arr[7];   // emission / environment part of L_b_arr (no NEE)
    float3 w_b_arr[7];
    int v_hit[7];
    for (int k = 0; k < 7; ++k) {
        L_b_arr[k] = make_float3(0.0f, 0.0f, 0.0f);
        Le_arr[k] = make_float3(0.0f, 0.0f, 0.0f);
        w_b_arr[k] = make_float3(0.0f, 0.0f, 0.0f);
        v_hit[k] = 0;
    }

    float3 orig = fl_offset_ray(pos0, gn0, 1.0f);
    float3 dir = wi0;
    float last_pdf = fmaxf(fl_dot3(sn0, wi0) / FL_PI, 1e-4f);
    float min_ray_pdf = last_pdf;  // filter_glossy: smallest sampling pdf along the replay path
    int max_b = min(max_bounces, 6);
    int steps_done = 0;

    for (int b = 1; b <= max_b; ++b) {
        steps_done = b;
        FLHit hit = fl_bvh_closest_hit(num_tris, nodes, positions, indices, orig, dir, 1e-4f, 1e8f);
        if (!hit.hit) {
            float3 env_L = fl_eval_env_v2(dir, env, env_map, false);
            float3 add_L = env_L;
            if (env.mode == 1) {
                float pdf_sky = (dir.z > 0.0f) ? (1.0f / (2.0f * FL_PI)) : 0.0f;
                float w_s = (pdf_sky > 0.0f) ? fl_power_heuristic(last_pdf, pdf_sky) : 1.0f;
                add_L = fl_scale3(env_L, w_s);
            }
            L_b_arr[b] = fl_sanitize3(add_L, sample_clamp_indirect);
            Le_arr[b] = L_b_arr[b];
            v_hit[b] = 0;
            break;
        }

        float3 wo_b = fl_scale3(dir, -1.0f);
        FLSurfaceSample sb = fl_eval_surface(
            hit, wo_b,
            positions, normals, tangents, uvs, indices,
            tri_mat_ids, tri_obj_ids, materials,
            tex_data, tex_info
        );
        fl_blur_glossy(sb, min_ray_pdf);

        float3 L_b = make_float3(0.0f, 0.0f, 0.0f);
        if (sb.emission.x > 0.0f || sb.emission.y > 0.0f || sb.emission.z > 0.0f) {
            if (num_emissive <= 0) L_b = sb.emission;
            else {
                float pmf_a = tri_em_pmf_per_area[hit.tri_id];
                if (pmf_a > 0.0f) {
                    float cos_l = sb.double_sided ? fabsf(fl_dot3(sb.geom_n, wo_b)) : fmaxf(fl_dot3(sb.geom_n, wo_b), 0.0f);
                    float pdf_em = (cos_l > 1e-6f) ? (pmf_a * hit.t * hit.t / cos_l) : 0.0f;
                    L_b = fl_scale3(sb.emission, fl_power_heuristic(last_pdf, pdf_em));
                } else {
                    L_b = sb.emission;
                }
            }
        }

        Le_arr[b] = fl_sanitize3(L_b, sample_clamp_indirect);
        float3 sh_o = fl_offset_ray(sb.pos, sb.geom_n, 1.0f);
        if (num_lights > 0) {
            int li = (num_lights == 1) ? 0 : min((int)(rng.next_f() * num_lights), num_lights - 1);
            float3 l_wi, l_rad; float l_dist, l_pdf; bool l_inf = false;
            fl_sample_analytic_light(lights[li], sh_o, rng, l_wi, l_dist, l_rad, l_pdf, l_inf);
            if (l_pdf > 0.0f && fl_dot3(sb.geom_n, l_wi) > 0.0f && fl_dot3(sb.shading_n, l_wi) > 0.0f) {
                float3 fc = fl_eval_bsdf_cos(sb, wo_b, l_wi);
                if (!fl_bvh_any_hit(num_tris, nodes, positions, indices, sh_o, l_wi, 1e-4f, l_inf ? 1e8f : fmaxf(l_dist - 3e-4f, 1e-4f))) {
                    L_b = fl_add3(L_b, fl_scale3(fl_mul3(fc, l_rad), (float)num_lights / l_pdf));
                }
            }
        }
        if (num_emissive > 0) {
            float3 e_wi, e_rad; float e_dist, e_pdf;
            fl_sample_emissive_tri(num_emissive, em_tri_indices, em_tri_cdf, positions, indices, tri_mat_ids, materials, uvs, tex_data, tex_info, sh_o, rng, e_wi, e_dist, e_rad, e_pdf);
            if (e_pdf > 0.0f && fl_dot3(sb.geom_n, e_wi) > 0.0f && fl_dot3(sb.shading_n, e_wi) > 0.0f) {
                float3 fc = fl_eval_bsdf_cos(sb, wo_b, e_wi);
                if (!fl_bvh_any_hit(num_tris, nodes, positions, indices, sh_o, e_wi, 1e-4f, fmaxf(e_dist - 3e-4f, 1e-4f))) {
                    L_b = fl_add3(L_b, fl_scale3(fl_mul3(fc, e_rad), fl_power_heuristic(e_pdf, fl_pdf_bsdf(sb, wo_b, e_wi)) / e_pdf));
                }
            }
        }
        if (env.mode == 1) {
            float us1 = rng.next_f(), us2 = rng.next_f();
            float st = sqrtf(fmaxf(0.0f, 1.0f - us1 * us1)), ph = 2.0f * FL_PI * us2;
            float3 swi = make_float3(st * cosf(ph), st * sinf(ph), us1);
            float p_sky = 1.0f / (2.0f * FL_PI);
            if (fl_dot3(sb.geom_n, swi) > 0.0f && fl_dot3(sb.shading_n, swi) > 0.0f) {
                float3 fc = fl_eval_bsdf_cos(sb, wo_b, swi);
                if (!fl_bvh_any_hit(num_tris, nodes, positions, indices, sh_o, swi, 1e-4f, 1e8f)) {
                    L_b = fl_add3(L_b, fl_scale3(fl_mul3(fc, fl_eval_physical_sky_v2(swi, env, false)), fl_power_heuristic(p_sky, fl_pdf_bsdf(sb, wo_b, swi)) / p_sky));
                }
            }
            // Sun disc by light sampling alone (no MIS): this path's sky misses never include the disc.
            if (fl_replay_sun_enable && env.sun_disc != 0 && env.sun_z > -0.02f) {
                float3 sdir = fl_safe_norm3(make_float3(env.sun_x, env.sun_y, env.sun_z));
                float cos_max = cosf(0.5f * fmaxf(env.sun_ang_diam, 1e-4f));
                float omega = fmaxf(2.0f * FL_PI * (1.0f - cos_max), 1e-9f);
                float su1 = rng.next_f(), su2 = rng.next_f();
                float cos_t = (1.0f - su1) + su1 * cos_max;
                float s_sin = sqrtf(fmaxf(0.0f, 1.0f - cos_t * cos_t));
                float sphi = 2.0f * FL_PI * su2;
                float3 Ts, Bs; fl_onb(sdir, Ts, Bs);
                float3 sun_wi = fl_safe_norm3(fl_add3(fl_add3(fl_scale3(Ts, s_sin * cosf(sphi)), fl_scale3(Bs, s_sin * sinf(sphi))), fl_scale3(sdir, cos_t)));
                if (fl_dot3(sb.geom_n, sun_wi) > 0.0f && fl_dot3(sb.shading_n, sun_wi) > 0.0f) {
                    float3 fc = fl_eval_bsdf_cos(sb, wo_b, sun_wi);
                    if ((fc.x > 0.0f || fc.y > 0.0f || fc.z > 0.0f) && !fl_bvh_any_hit(num_tris, nodes, positions, indices, sh_o, sun_wi, 1e-4f, 1e8f)) {
                        float edge = fl_clampf((cos_t - cos_max) / fmaxf(1.0f - cos_max, 1e-9f), 0.0f, 1.0f);
                        float3 sun_rad = fl_scale3(fl_sky_sun_beam_irradiance(env), (0.85f + 0.225f * sqrtf(edge)) / omega);
                        L_b = fl_add3(L_b, fl_scale3(fl_mul3(fc, sun_rad), omega));
                    }
                }
            }
        }

        L_b_arr[b] = fl_sanitize3(L_b, sample_clamp_indirect);
        v_hit[b] = 1;
        if (b <= 3) {
            v_pos[b] = sb.pos; v_wo[b] = wo_b; v_ns[b] = sb.shading_n; v_rough[b] = sb.roughness;
        }

        float3 wi_n, w_n; float pdf_n; bool tr_n = false;
        if (!fl_sample_bsdf(sb, wo_b, rng, wi_n, w_n, pdf_n, tr_n)) break;
        if (!isfinite(w_n.x) || !isfinite(w_n.y) || !isfinite(w_n.z)) break;

        if (b <= 2) {
            float3 Tb, Bb;
            fl_onb(sb.shading_n, Tb, Bb);
            v_bin[b] = fl_nirc_dir_to_cell(wi_n, Tb, Bb, sb.shading_n);
        }

        if (b >= 2) {
            float p_surv = fl_clampf(fmaxf(w_n.x, fmaxf(w_n.y, w_n.z)), 0.05f, 0.95f);
            if (rng.next_f() >= p_surv) break;
            w_n = fl_scale3(w_n, 1.0f / p_surv);
        }
        w_b_arr[b] = make_float3(fminf(w_n.x, 4.0f), fminf(w_n.y, 4.0f), fminf(w_n.z, 4.0f));
        orig = fl_offset_ray(sb.pos, sb.geom_n, tr_n ? -1.0f : 1.0f);
        dir = wi_n;
        last_pdf = pdf_n;
        min_ray_pdf = fminf(min_ray_pdf, pdf_n);
    }

    // Backward suffix accumulation: tail_in[b] = radiance arriving at vertex b from wi_b
    float3 tail_in[7];
    tail_in[steps_done] = make_float3(0.0f, 0.0f, 0.0f); // nothing beyond the last vertex (was an out-of-bounds read at steps_done == 6)
    float3 cur_tail = make_float3(0.0f, 0.0f, 0.0f);
    for (int b = steps_done; b >= 1; --b) {
        float3 L_out_b = fl_add3(L_b_arr[b], fl_mul3(w_b_arr[b], cur_tail));
        L_out_b = fl_sanitize3(L_out_b, sample_clamp_indirect);
        tail_in[b - 1] = L_out_b;
        cur_tail = L_out_b;
    }

    int emit_cnt = min(steps_done, 3);
    for (int b = 0; b < emit_cnt; ++b) {
        if (b > 0 && v_hit[b] == 0) break;
        int s_id = idx * 3 + b;
        out_pos[s_id * 3 + 0] = v_pos[b].x; out_pos[s_id * 3 + 1] = v_pos[b].y; out_pos[s_id * 3 + 2] = v_pos[b].z;
        out_wo[s_id * 3 + 0] = v_wo[b].x;   out_wo[s_id * 3 + 1] = v_wo[b].y;   out_wo[s_id * 3 + 2] = v_wo[b].z;
        out_ns[s_id * 3 + 0] = v_ns[b].x;   out_ns[s_id * 3 + 1] = v_ns[b].y;   out_ns[s_id * 3 + 2] = v_ns[b].z;
        out_rough[s_id] = v_rough[b];
        out_bin[s_id] = v_bin[b];
        float3 tgt = tail_in[b];
        if (fixed_depth > 0) {
            float3 tD[2];
            int n_d = (depth_frac > 0.0f) ? 2 : 1;
            for (int di = 0; di < n_d; ++di) {
                int last = min(steps_done, b + fixed_depth + di);
                float3 t = make_float3(0.0f, 0.0f, 0.0f);
                // Cycles' last bounce: the next vertex contributes its MIS-weighted emission only
                if (terminal_le && last < steps_done && last + 1 <= 6) t = Le_arr[last + 1];
                for (int k = last; k >= b + 1; --k) {
                    float3 Lo = L_b_arr[k];
                    if (k < last || (terminal_le && last < steps_done)) Lo = fl_add3(Lo, fl_mul3(w_b_arr[k], t));
                    t = fl_sanitize3(Lo, sample_clamp_indirect);
                }
                tD[di] = t;
            }
            tgt = (n_d == 2) ? fl_add3(tD[0], fl_scale3(fl_sub3(tD[1], tD[0]), depth_frac)) : tD[0];
        }
        out_tgt[s_id * 3 + 0] = tgt.x; out_tgt[s_id * 3 + 1] = tgt.y; out_tgt[s_id * 3 + 2] = tgt.z;

        int nv = (v_hit[b + 1] != 0) ? 1 : 0;
        out_next_valid[s_id] = nv;
        if (nv && (b + 1) <= 3) {
            out_next_pos[s_id * 3 + 0] = v_pos[b + 1].x; out_next_pos[s_id * 3 + 1] = v_pos[b + 1].y; out_next_pos[s_id * 3 + 2] = v_pos[b + 1].z;
            out_next_wo[s_id * 3 + 0] = v_wo[b + 1].x;   out_next_wo[s_id * 3 + 1] = v_wo[b + 1].y;   out_next_wo[s_id * 3 + 2] = v_wo[b + 1].z;
            out_next_ns[s_id * 3 + 0] = v_ns[b + 1].x;   out_next_ns[s_id * 3 + 1] = v_ns[b + 1].y;   out_next_ns[s_id * 3 + 2] = v_ns[b + 1].z;
            out_next_rough[s_id] = v_rough[b + 1];
            out_beta[s_id * 3 + 0] = w_b_arr[b + 1].x; out_beta[s_id * 3 + 1] = w_b_arr[b + 1].y; out_beta[s_id * 3 + 2] = w_b_arr[b + 1].z;
        } else {
            out_next_pos[s_id * 3 + 0] = v_pos[b].x; out_next_pos[s_id * 3 + 1] = v_pos[b].y; out_next_pos[s_id * 3 + 2] = v_pos[b].z;
            out_next_wo[s_id * 3 + 0] = v_wo[b].x;   out_next_wo[s_id * 3 + 1] = v_wo[b].y;   out_next_wo[s_id * 3 + 2] = v_wo[b].z;
            out_next_ns[s_id * 3 + 0] = v_ns[b].x;   out_next_ns[s_id * 3 + 1] = v_ns[b].y;   out_next_ns[s_id * 3 + 2] = v_ns[b].z;
            out_next_rough[s_id] = v_rough[b];
            out_beta[s_id * 3 + 0] = 0.0f; out_beta[s_id * 3 + 1] = 0.0f; out_beta[s_id * 3 + 2] = 0.0f;
        }
        out_imm[s_id * 3 + 0] = L_b_arr[b + 1].x; out_imm[s_id * 3 + 1] = L_b_arr[b + 1].y; out_imm[s_id * 3 + 2] = L_b_arr[b + 1].z;
        out_valid[s_id] = 1;
    }
}

#endif // __CUDACC__
#endif // FASTLIGHT_NEURAL_RESTIR_KERNELS_CUH
