#ifndef FASTLIGHT_NEURAL_TEMPORAL_KERNELS_CUH
#define FASTLIGHT_NEURAL_TEMPORAL_KERNELS_CUH

#include <cuda_fp16.h>
#include "sky_kernels.cuh"
#include "bsdf_kernels.cuh"

#ifndef FL_DEVICE
#ifdef __CUDACC__
#define FL_DEVICE __device__ __forceinline__
#else
#define FL_DEVICE inline
#endif
#endif

FL_DEVICE float fl_temp_lum(float3 c) {
    return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}

FL_DEVICE float3 fl_temp_sanitize(float3 v, float hi) {
    return make_float3(
        isfinite(v.x) ? fminf(fmaxf(v.x, 0.0f), hi) : 0.0f,
        isfinite(v.y) ? fminf(fmaxf(v.y, 0.0f), hi) : 0.0f,
        isfinite(v.z) ? fminf(fmaxf(v.z, 0.0f), hi) : 0.0f
    );
}

FL_DEVICE float3 fl_temp_clamp3(float3 v, float3 lo, float3 hi) {
    return make_float3(
        fminf(fmaxf(v.x, lo.x), hi.x),
        fminf(fmaxf(v.y, lo.y), hi.y),
        fminf(fmaxf(v.z, lo.z), hi.z)
    );
}

#ifdef __CUDACC__

// ---------------------------------------------------------------------------
// 1. Temporal Reprojection + Neighborhood Variance Clamping + Firefly Suppression
// ---------------------------------------------------------------------------
extern "C" __global__ void fl_temporal_reproject_kernel(
    int width,
    int height,
    int enable_temporal,
    int frame_idx,
    float max_hist_diff,
    float max_hist_spec,
    const float4* __restrict__ pos_depth,
    const float4* __restrict__ gnorm_obj,
    const float4* __restrict__ snorm_rough,
    const float4* __restrict__ emit_hit,
    const float2* __restrict__ motion_uv,
    const float4* __restrict__ prev_pos_depth,
    const float4* __restrict__ prev_gnorm_obj,
    const float4* __restrict__ prev_snorm_rough,
    const float4* __restrict__ sun_diff,
    const float4* __restrict__ diff_di,
    const float4* __restrict__ spec_di,
    const float4* __restrict__ diff_gi,
    const float4* __restrict__ spec_gi,
    const float4* __restrict__ prev_di_accum,
    const float4* __restrict__ prev_diff_accum,
    const float4* __restrict__ prev_spec_accum,
    const float4* __restrict__ prev_moments,
    const float* __restrict__ prev_hist_len,
    float4* __restrict__ out_di_accum,
    float4* __restrict__ out_diff_accum,
    float4* __restrict__ out_spec_accum,
    float4* __restrict__ out_moments,
    float* __restrict__ out_hist_len,
    float2* __restrict__ out_variance // (var_diff, var_spec)
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int num_pixels = width * height;
    if (pix >= num_pixels) return;

    float4 eh = emit_hit[pix];
    if (eh.w < 0.5f) {
        out_di_accum[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        out_diff_accum[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        out_spec_accum[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        out_moments[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        out_hist_len[pix] = 0.0f;
        out_variance[pix] = make_float2(0.0f, 0.0f);
        return;
    }

    int px = pix % width;
    int py = pix / width;
    float4 pd = pos_depth[pix];
    float4 gn4 = gnorm_obj[pix];
    int obj_id = __float_as_int(gn4.w);
    float4 nr4 = snorm_rough[pix];
    float3 sn = make_float3(nr4.x, nr4.y, nr4.z);
    float rough = nr4.w;

    // Crisp deterministic sun_diff kept sharp (temporally accumulated only, never blurred by À-Trous)
    float3 cur_di = fl_temp_sanitize(make_float3(sun_diff[pix].x, sun_diff[pix].y, sun_diff[pix].z), 1e5f);
    // ReSTIR DI (local/sky) + Indirect GI go through temporal + edge-stopping À-Trous
    float3 cur_d = fl_temp_sanitize(make_float3(
        diff_di[pix].x + diff_gi[pix].x,
        diff_di[pix].y + diff_gi[pix].y,
        diff_di[pix].z + diff_gi[pix].z
    ), 1e5f);
    float3 cur_sdi = fl_temp_sanitize(make_float3(spec_di[pix].x, spec_di[pix].y, spec_di[pix].z), 1e5f);
    float3 cur_sgi = fl_temp_sanitize(make_float3(spec_gi[pix].x, spec_gi[pix].y, spec_gi[pix].z), 150.0f);

    // 3x3 neighborhood stats + O(9) variance-based firefly outlier suppression (clamps GI fireflies, preserves direct specular highlights)
    float3 sum_d = make_float3(0.0f, 0.0f, 0.0f);
    float3 sum_d2 = make_float3(0.0f, 0.0f, 0.0f);
    float3 sum_s = make_float3(0.0f, 0.0f, 0.0f);
    float3 sum_s2 = make_float3(0.0f, 0.0f, 0.0f);
    float3 sum_sgi = make_float3(0.0f, 0.0f, 0.0f);
    float3 sum_sgi2 = make_float3(0.0f, 0.0f, 0.0f);
    int n_cnt = 0;

    for (int dy = -1; dy <= 1; ++dy) {
        int qy = py + dy;
        if (qy < 0 || qy >= height) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            int qx = px + dx;
            if (qx < 0 || qx >= width) continue;
            int qpix = qy * width + qx;
            if (emit_hit[qpix].w < 0.5f) continue;
            float3 nd = fl_temp_sanitize(make_float3(
                diff_di[qpix].x + diff_gi[qpix].x,
                diff_di[qpix].y + diff_gi[qpix].y,
                diff_di[qpix].z + diff_gi[qpix].z
            ), 1e5f);
            float3 ns_gi = fl_temp_sanitize(make_float3(spec_gi[qpix].x, spec_gi[qpix].y, spec_gi[qpix].z), 150.0f);
            float3 ns_v = fl_add3(fl_temp_sanitize(make_float3(spec_di[qpix].x, spec_di[qpix].y, spec_di[qpix].z), 1e5f), ns_gi);
            sum_d = fl_add3(sum_d, nd);
            sum_d2 = fl_add3(sum_d2, fl_mul3(nd, nd));
            sum_s = fl_add3(sum_s, ns_v);
            sum_s2 = fl_add3(sum_s2, fl_mul3(ns_v, ns_v));
            sum_sgi = fl_add3(sum_sgi, ns_gi);
            sum_sgi2 = fl_add3(sum_sgi2, fl_mul3(ns_gi, ns_gi));
            n_cnt++;
        }
    }

    float inv_n = 1.0f / (float)max(n_cnt, 1);
    float3 mu_d = fl_scale3(sum_d, inv_n);
    float3 mu_s = fl_scale3(sum_s, inv_n);
    float3 mu_sgi = fl_scale3(sum_sgi, inv_n);
    float3 var_d3 = fl_max3(fl_sub3(fl_scale3(sum_d2, inv_n), fl_mul3(mu_d, mu_d)), 0.0f);
    float3 var_s3 = fl_max3(fl_sub3(fl_scale3(sum_s2, inv_n), fl_mul3(mu_s, mu_s)), 0.0f);
    float3 var_sgi3 = fl_max3(fl_sub3(fl_scale3(sum_sgi2, inv_n), fl_mul3(mu_sgi, mu_sgi)), 0.0f);
    float3 sig_d = make_float3(sqrtf(var_d3.x), sqrtf(var_d3.y), sqrtf(var_d3.z));
    float3 sig_s = make_float3(sqrtf(var_s3.x), sqrtf(var_s3.y), sqrtf(var_s3.z));
    float3 sig_sgi = make_float3(sqrtf(var_sgi3.x), sqrtf(var_sgi3.y), sqrtf(var_sgi3.z));

    // Clamp isolated single-pixel indirect fireflies relative to 3x3 neighborhood stats
    float ld_c = fl_temp_lum(cur_d);
    float max_d = fmaxf(fl_temp_lum(mu_d) + 5.0f * fl_temp_lum(sig_d), 8.0f);
    if (ld_c > max_d) cur_d = fl_scale3(cur_d, max_d / ld_c);

    float ls_gi = fl_temp_lum(cur_sgi);
    float s_mult = (rough > 0.14f) ? 5.0f : 7.0f;
    float s_floor = (rough > 0.14f) ? 8.0f : 20.0f;
    float max_sgi = fmaxf(fl_temp_lum(mu_sgi) + s_mult * fl_temp_lum(sig_sgi), s_floor);
    if (ls_gi > max_sgi) cur_sgi = fl_scale3(cur_sgi, max_sgi / ls_gi);
    float3 cur_s = fl_add3(cur_sdi, cur_sgi);

    float3 out_di = cur_di;
    float3 out_d = cur_d;
    float3 out_s = cur_s;
    float ld = fl_temp_lum(cur_d);
    float ls = fl_temp_lum(cur_s);
    float4 mom = make_float4(ld, ld * ld, ls, ls * ls);
    float h_len = 1.0f;

    if (enable_temporal && frame_idx > 0) {
        float2 mv = motion_uv[pix];
        float prev_u = ((float)px + 0.5f) / (float)width - mv.x;
        float prev_v = ((float)py + 0.5f) / (float)height - mv.y;
        float fx = prev_u * (float)width - 0.5f;
        float fy = prev_v * (float)height - 0.5f;
        int x0 = (int)floorf(fx);
        int y0 = (int)floorf(fy);
        float tx = fx - (float)x0;
        float ty = fy - (float)y0;

        float3 hist_di = make_float3(0.0f, 0.0f, 0.0f);
        float3 hist_d = make_float3(0.0f, 0.0f, 0.0f);
        float3 hist_s = make_float3(0.0f, 0.0f, 0.0f);
        float4 hist_mom = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float hist_l_acc = 0.0f;
        float w_tot = 0.0f;

        float bw[4] = { (1.0f - tx) * (1.0f - ty), tx * (1.0f - ty), (1.0f - tx) * ty, tx * ty };
        int ox[4] = { 0, 1, 0, 1 };
        int oy[4] = { 0, 0, 1, 1 };

        for (int k = 0; k < 4; ++k) {
            int nx = x0 + ox[k];
            int ny = y0 + oy[k];
            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
            int qpix = ny * width + nx;
            float4 qpd = prev_pos_depth[qpix];
            float4 qgn = prev_gnorm_obj[qpix];
            float4 qnr = prev_snorm_rough[qpix];
            int qobj = __float_as_int(qgn.w);
            float d_rel = fabsf(qpd.w - pd.w) / fmaxf(pd.w, 1e-3f);
            float n_dot = sn.x * qnr.x + sn.y * qnr.y + sn.z * qnr.z;
            if (qpd.w > 0.0f && d_rel < 0.05f && n_dot > 0.90f && qobj == obj_id) {
                float w = fmaxf(bw[k], 1e-4f);
                float4 pdi_h = prev_di_accum[qpix];
                float4 pd_h = prev_diff_accum[qpix];
                float4 ps_h = prev_spec_accum[qpix];
                float4 pm_h = prev_moments[qpix];
                if (isfinite(pdi_h.x) && isfinite(pdi_h.y) && isfinite(pdi_h.z) &&
                    isfinite(pd_h.x) && isfinite(pd_h.y) && isfinite(pd_h.z) &&
                    isfinite(ps_h.x) && isfinite(ps_h.y) && isfinite(ps_h.z)) {
                    hist_di = fl_add3(hist_di, fl_scale3(make_float3(pdi_h.x, pdi_h.y, pdi_h.z), w));
                    hist_d = fl_add3(hist_d, fl_scale3(make_float3(pd_h.x, pd_h.y, pd_h.z), w));
                    hist_s = fl_add3(hist_s, fl_scale3(make_float3(ps_h.x, ps_h.y, ps_h.z), w));
                    hist_mom.x += pm_h.x * w; hist_mom.y += pm_h.y * w;
                    hist_mom.z += pm_h.z * w; hist_mom.w += pm_h.w * w;
                    hist_l_acc += prev_hist_len[qpix] * w;
                    w_tot += w;
                }
            }
        }

        if (w_tot > 1e-4f) {
            float inv_w = 1.0f / w_tot;
            hist_di = fl_scale3(hist_di, inv_w);
            hist_d = fl_scale3(hist_d, inv_w);
            hist_s = fl_scale3(hist_s, inv_w);
            hist_mom.x *= inv_w; hist_mom.y *= inv_w; hist_mom.z *= inv_w; hist_mom.w *= inv_w;
            float prev_hl = hist_l_acc * inv_w;

            bool low_motion = (fabsf(mv.x) + fabsf(mv.y)) < 0.002f;
            float shift_d = fabsf(fl_temp_lum(mu_d) - fl_temp_lum(hist_d)) / fmaxf(fl_temp_lum(hist_d) + fl_temp_lum(mu_d), 0.05f);
            float shift_di = fabsf(fl_temp_lum(cur_di) - fl_temp_lum(hist_di)) / fmaxf(fl_temp_lum(hist_di) + fl_temp_lum(cur_di), 0.05f);
            if (shift_d > 0.45f || shift_di > 0.45f) {
                prev_hl = fminf(prev_hl, 2.0f);
            }

            // Use wide 2.75*sigma clamp when static so skewed 1-spp noise doesn't bias converged GI downward
            float sig_mult_d = (low_motion && shift_d < 0.35f) ? 2.85f : 1.75f;
            float3 d_pad = fl_add3(fl_scale3(sig_d, sig_mult_d), make_float3(0.025f, 0.025f, 0.025f));
            float3 s_pad = fl_add3(fl_scale3(sig_s, 2.40f), make_float3(0.025f, 0.025f, 0.025f));
            float3 clamp_d_lo = fl_max3(fl_sub3(mu_d, d_pad), 0.0f);
            float3 clamp_d_hi = fl_add3(mu_d, d_pad);
            float3 clamp_s_lo = fl_max3(fl_sub3(mu_s, s_pad), 0.0f);
            float3 clamp_s_hi = fl_add3(mu_s, s_pad);

            float3 hist_d_c = fl_temp_clamp3(hist_d, clamp_d_lo, clamp_d_hi);
            float3 hist_s_c = (rough < 0.15f) ? hist_s : fl_temp_clamp3(hist_s, clamp_s_lo, clamp_s_hi);

            h_len = fminf(prev_hl + 1.0f, fmaxf(max_hist_diff, max_hist_spec));
            float alpha_d = fmaxf(1.0f / fminf(h_len, max_hist_diff), 0.05f);
            float alpha_di = (shift_di > 0.30f) ? fmaxf(alpha_d, 0.35f) : alpha_d;
            float eff_max_s = (rough < 0.15f) ? (low_motion ? fminf(max_hist_spec, 24.0f) : fminf(max_hist_spec, 5.0f)) : max_hist_spec;
            float alpha_s = fmaxf(1.0f / fminf(h_len, eff_max_s), 0.04f);

            out_di = fl_lerp3(hist_di, cur_di, alpha_di);
            out_d = fl_lerp3(hist_d_c, cur_d, alpha_d);
            out_s = fl_lerp3(hist_s_c, cur_s, alpha_s);
            mom.x = hist_mom.x + alpha_d * (ld - hist_mom.x);
            mom.y = hist_mom.y + alpha_d * (ld * ld - hist_mom.y);
            mom.z = hist_mom.z + alpha_s * (ls - hist_mom.z);
            mom.w = hist_mom.w + alpha_s * (ls * ls - hist_mom.w);
        }
    }

    float v_d = fmaxf(mom.y - mom.x * mom.x, 0.0f);
    float v_s = fmaxf(mom.w - mom.z * mom.z, 0.0f);
    // Boost variance estimate on low-history pixels so À-Trous denoises frame 1 strongly
    float hist_boost = (h_len < 4.0f) ? (4.0f / h_len) : 1.0f;

    out_di_accum[pix] = make_float4(out_di.x, out_di.y, out_di.z, 0.0f);
    out_diff_accum[pix] = make_float4(out_d.x, out_d.y, out_d.z, 0.0f);
    out_spec_accum[pix] = make_float4(out_s.x, out_s.y, out_s.z, 0.0f);
    out_moments[pix] = mom;
    out_hist_len[pix] = h_len;
    out_variance[pix] = make_float2(v_d * hist_boost + 1e-4f, v_s * hist_boost + 1e-4f);
}

// ---------------------------------------------------------------------------
// 2. Edge-Stopping 5x5 À-Trous Wavelet Denoiser (Over Demodulated I_diff & I_spec)
// ---------------------------------------------------------------------------
extern "C" __global__ void fl_atrous_denoise_kernel(
    int width,
    int height,
    int step_size,
    float phi_lum_diff,
    float phi_lum_spec,
    const float4* __restrict__ pos_depth,
    const float4* __restrict__ gnorm_obj,
    const float4* __restrict__ snorm_rough,
    const float4* __restrict__ emit_hit,
    const float2* __restrict__ variance,
    const float4* __restrict__ in_diff,
    const float4* __restrict__ in_spec,
    float4* __restrict__ out_diff,
    float4* __restrict__ out_spec
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int num_pixels = width * height;
    if (pix >= num_pixels) return;

    if (emit_hit[pix].w < 0.5f) {
        out_diff[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        out_spec[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    int px = pix % width;
    int py = pix / width;

    float4 pd_p = pos_depth[pix];
    float3 p_p = make_float3(pd_p.x, pd_p.y, pd_p.z);
    float depth_p = pd_p.w;
    float4 gn_p4 = gnorm_obj[pix];
    float3 gn_p = make_float3(gn_p4.x, gn_p4.y, gn_p4.z);
    int obj_p = __float_as_int(gn_p4.w);
    float4 nr_p = snorm_rough[pix];
    float3 n_p = make_float3(nr_p.x, nr_p.y, nr_p.z);
    float rough_p = nr_p.w;

    float3 d_p = make_float3(in_diff[pix].x, in_diff[pix].y, in_diff[pix].z);
    float3 s_p = make_float3(in_spec[pix].x, in_spec[pix].y, in_spec[pix].z);
    float ld_p = fl_temp_lum(d_p);
    float ls_p = fl_temp_lum(s_p);

    float2 var_p = variance[pix];
    float inv_sig_d = 1.0f / (phi_lum_diff * sqrtf(fmaxf(var_p.x, 1e-5f)) + 0.06f * ld_p + 0.03f);
    float inv_sig_s = 1.0f / (phi_lum_spec * sqrtf(fmaxf(var_p.y, 1e-5f)) + 0.03f * ls_p + 0.03f);

    // Smoothly attenuate spatial specular filtering on near-mirror surfaces (rough < 0.16)
    float t_r = fl_clampf((rough_p - 0.04f) / (0.18f - 0.04f), 0.0f, 1.0f);
    float spec_spatial_scale = t_r * t_r * (3.0f - 2.0f * t_r);

    static const float h_k[3] = { 0.25f, 0.50f, 0.25f };

    float3 sum_d = fl_scale3(d_p, 0.25f);
    float3 sum_s = fl_scale3(s_p, 0.25f);
    float w_sum_d = 0.25f;
    float w_sum_s = 0.25f;

    float inv_depth_tol = 1.0f / fmaxf(0.035f * depth_p, 1e-3f);

    #pragma unroll
    for (int j = -1; j <= 1; ++j) {
        int qy = py + j * step_size;
        if (qy < 0 || qy >= height) continue;
        float hy = h_k[j + 1];
        #pragma unroll
        for (int i = -1; i <= 1; ++i) {
            if (i == 0 && j == 0) continue;
            int qx = px + i * step_size;
            if (qx < 0 || qx >= width) continue;
            int qpix = qy * width + qx;
            float4 eh_q = __ldg(emit_hit + qpix);
            if (eh_q.w < 0.5f) continue;

            float4 pd_q = __ldg(pos_depth + qpix);
            float4 gn_q4 = __ldg(gnorm_obj + qpix);
            int obj_q = __float_as_int(gn_q4.w);
            float4 nr_q = __ldg(snorm_rough + qpix);
            float3 n_q = make_float3(nr_q.x, nr_q.y, nr_q.z);

            float ndot = fmaxf(n_p.x * n_q.x + n_p.y * n_q.y + n_p.z * n_q.z, 0.0f);
            if (ndot < 0.70f) continue;

            float3 dp = make_float3(pd_q.x - p_p.x, pd_q.y - p_p.y, pd_q.z - p_p.z);
            float plane_dist = fabsf(dp.x * gn_p.x + dp.y * gn_p.y + dp.z * gn_p.z);

            float w_n = powf(ndot, 32.0f);
            float w_z = expf(-plane_dist * inv_depth_tol);
            float w_obj = (obj_p == obj_q) ? 1.0f : 0.05f;
            float w_geom = h_k[i + 1] * hy * w_n * w_z * w_obj;

            float4 d_q4 = __ldg(in_diff + qpix);
            float4 s_q4 = __ldg(in_spec + qpix);
            float3 d_q = make_float3(d_q4.x, d_q4.y, d_q4.z);
            float3 s_q = make_float3(s_q4.x, s_q4.y, s_q4.z);
            float ld_q = fl_temp_lum(d_q);
            float ls_q = fl_temp_lum(s_q);

            float w_d = w_geom * expf(-fabsf(ld_p - ld_q) * inv_sig_d);
            float r_diff = fabsf(rough_p - nr_q.w);
            float w_r = expf(-r_diff * 12.0f);
            float w_s = w_geom * spec_spatial_scale * w_r * expf(-fabsf(ls_p - ls_q) * inv_sig_s);

            if (isfinite(d_q.x) && isfinite(d_q.y) && isfinite(d_q.z)) {
                sum_d = fl_add3(sum_d, fl_scale3(d_q, w_d));
                w_sum_d += w_d;
            }
            if (isfinite(s_q.x) && isfinite(s_q.y) && isfinite(s_q.z)) {
                sum_s = fl_add3(sum_s, fl_scale3(s_q, w_s));
                w_sum_s += w_s;
            }
        }
    }

    float3 od = fl_temp_sanitize(fl_scale3(sum_d, 1.0f / fmaxf(w_sum_d, 1e-6f)), 1e5f);
    float3 os = fl_temp_sanitize(fl_scale3(sum_s, 1.0f / fmaxf(w_sum_s, 1e-6f)), 1e5f);

    out_diff[pix] = make_float4(od.x, od.y, od.z, 0.0f);
    out_spec[pix] = make_float4(os.x, os.y, os.z, 0.0f);
}

// Blender 5.3 OCIO AgX - Medium High Contrast (AgX Log GradingPrimary + AgX_Base_sRGB)
FL_DEVICE float3 fl_agx_tonemap_v2_mhc(float3 rgb, float exposure) {
    float exp_scale = exp2f(exposure);
    float xr = fmaxf(rgb.x * exp_scale, 0.0f);
    float xg = fmaxf(rgb.y * exp_scale, 0.0f);
    float xb = fmaxf(rgb.z * exp_scale, 0.0f);

    float vr = fmaxf(0.8755381f * xr + 0.1818284f * xg + 0.2525042f * xb, 1e-10f);
    float vg = fmaxf(-0.0297250f * xr + 1.0989709f * xg + 0.2474679f * xb, 1e-10f);
    float vb = fmaxf(0.1444070f * xr + 0.1460317f * xg + 1.0223724f * xb, 1e-10f);

    static const float lut33[33] = {
        -0.056212f, -0.038111f, -0.020035f, -0.002000f, 0.016020f, 0.033711f,
         0.047349f,  0.063406f,  0.082348f,  0.105208f, 0.134451f, 0.169071f,
         0.213902f,  0.269510f,  0.340264f,  0.427286f, 0.525859f, 0.618750f,
         0.699031f,  0.767237f,  0.823994f,  0.871083f, 0.910438f, 0.943471f,
         0.970997f,  0.992845f,  1.013329f,  1.033280f, 1.052769f, 1.071917f,
         1.090809f,  1.109610f,  1.128381f
    };
    const float pivot = 0.216771f;
    const float contrast = 1.362693f;

    auto eval_c = [&](float v) -> float {
        float t = (log2f(v) + 12.47393f) * (1.0f / 25.0f);
        t = pivot + contrast * (t - pivot);
        t = fminf(fmaxf(t, 0.0f), 1.0f) * 32.0f;
        int i0 = min(max((int)floorf(t), 0), 31);
        float f = t - (float)i0;
        float s = lut33[i0] * (1.0f - f) + lut33[i0 + 1] * f;
        s = fminf(fmaxf(s, 0.0f), 1.0f);
        return powf(s, 2.4f);
    };

    float lr = eval_c(vr);
    float lg = eval_c(vg);
    float lb = eval_c(vb);

    float r_lin = fminf(fmaxf( 1.4787886f * lr - 0.0896051f * lg - 0.3789714f * lb, 0.0f), 1.0f);
    float g_lin = fminf(fmaxf( 0.0827445f * lr + 1.0350438f * lg - 0.1085842f * lb, 0.0f), 1.0f);
    float b_lin = fminf(fmaxf(-0.2375347f * lr - 0.1084908f * lg + 1.3580278f * lb, 0.0f), 1.0f);

    auto lin_to_srgb = [](float c) -> float {
        return (c <= 0.0031308f) ? (12.92f * c) : (1.055f * powf(fmaxf(c, 1e-7f), 1.0f / 2.4f) - 0.055f);
    };
    return make_float3(
        fminf(fmaxf(lin_to_srgb(r_lin), 0.0f), 1.0f),
        fminf(fmaxf(lin_to_srgb(g_lin), 0.0f), 1.0f),
        fminf(fmaxf(lin_to_srgb(b_lin), 0.0f), 1.0f)
    );
}

// ---------------------------------------------------------------------------
// 3. Re-modulation (Crisp Albedo/F0 + Emission) & Optional AgX Tonemap
// ---------------------------------------------------------------------------
// Tetrahedral lookup in the Blender-baked AgX table (fastlight_rt/agx.py, same math
// as agx_tonemap): float4 entries indexed (r * n + g) * n + b; node 0 is black and
// nodes 1..n-1 sit evenly in log2 between log_min and log_max. Input is exposure-scaled.
FL_DEVICE float fl_agx_lut_coord(float c, float n_minus_1, float log_min, float scale, float v1) {
    c = fmaxf(c, 0.0f);
    float u = (c < v1) ? c / v1 : (log2f(c) - log_min) * scale;
    return fminf(fmaxf(u, 0.0f), n_minus_1 - 1e-4f);
}

FL_DEVICE float3 fl_agx_lut_eval(const float4* __restrict__ lut, int n, float log_min, float log_max, float3 c) {
    const float n1 = (float)(n - 1);
    const float scale = n1 / (log_max - log_min);
    const float v1 = exp2f(log_min + (log_max - log_min) / n1);
    const float ur = fl_agx_lut_coord(c.x, n1, log_min, scale, v1);
    const float ug = fl_agx_lut_coord(c.y, n1, log_min, scale, v1);
    const float ub = fl_agx_lut_coord(c.z, n1, log_min, scale, v1);
    const int ir = min((int)ur, n - 2), ig = min((int)ug, n - 2), ib = min((int)ub, n - 2);
    // Axes sorted by decreasing fraction (ties keep r, g, b order, as agx.py's stable sort).
    float f0 = ur - (float)ir, f1 = ug - (float)ig, f2 = ub - (float)ib;
    int a0 = 0, a1 = 1, a2 = 2;
    if (f1 > f0) { float t = f0; f0 = f1; f1 = t; int k = a0; a0 = a1; a1 = k; }
    if (f2 > f1) { float t = f1; f1 = f2; f2 = t; int k = a1; a1 = a2; a2 = k; }
    if (f1 > f0) { float t = f0; f0 = f1; f1 = t; int k = a0; a0 = a1; a1 = k; }
    const int stride[3] = {n * n, n, 1};
    size_t idx = ((size_t)ir * n + ig) * n + ib;
    float4 e = __ldg(lut + idx);
    float w = 1.0f - f0;
    float3 out = make_float3(w * e.x, w * e.y, w * e.z);
    idx += stride[a0]; e = __ldg(lut + idx); w = f0 - f1;
    out.x += w * e.x; out.y += w * e.y; out.z += w * e.z;
    idx += stride[a1]; e = __ldg(lut + idx); w = f1 - f2;
    out.x += w * e.x; out.y += w * e.y; out.z += w * e.z;
    idx += stride[a2]; e = __ldg(lut + idx); w = f2;
    out.x += w * e.x; out.y += w * e.y; out.z += w * e.z;
    return out;
}

extern "C" __global__ void fl_remodulate_and_tonemap_kernel(
    int width,
    int height,
    float exposure,
    int look_mode,
    const FLCamera cam,
    const float4* __restrict__ pos_depth,
    const float4* __restrict__ snorm_rough,
    const half* __restrict__ kd_metal,
    const half* __restrict__ f0_trans,
    const float4* __restrict__ emit_hit,
    const float4* __restrict__ denoised_di_diff,
    const float4* __restrict__ denoised_diff,
    const float4* __restrict__ denoised_spec,
    float* __restrict__ out_linear_rgb,   // [H*W*3] float32 (optional)
    float* __restrict__ out_agx_f32,      // [H*W*3] float32 (optional)
    unsigned char* __restrict__ out_agx_u8, // [H*W*3] uint8 (optional)
    const float4* __restrict__ agx_lut,    // Blender-baked table for the look, or null for the analytic fit
    int agx_lut_n,
    float agx_log_min,
    float agx_log_max
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int num_pixels = width * height;
    if (pix >= num_pixels) return;

    float4 eh = emit_hit[pix];
    float3 L_lin = make_float3(eh.x, eh.y, eh.z);

    if (eh.w >= 0.5f) {
        float4 pd = pos_depth[pix];
        float4 nr = snorm_rough[pix];
        float3 pos = make_float3(pd.x, pd.y, pd.z);
        float3 sn = make_float3(nr.x, nr.y, nr.z);
        float3 wo = fl_safe_norm3(make_float3(cam.pos_x - pos.x, cam.pos_y - pos.y, cam.pos_z - pos.z));
        float NdotV = fmaxf(fl_dot3(sn, wo), 0.05f);

        const half* kdm = kd_metal + (size_t)pix * 4;
        const half* f0t = f0_trans + (size_t)pix * 4;
        float3 kd = make_float3(__half2float(kdm[0]), __half2float(kdm[1]), __half2float(kdm[2]));
        float3 f0 = make_float3(__half2float(f0t[0]), __half2float(f0t[1]), __half2float(f0t[2]));
        float3 F_approx = fl_fresnel_schlick(f0, NdotV);

        float3 di = make_float3(denoised_di_diff[pix].x, denoised_di_diff[pix].y, denoised_di_diff[pix].z);
        float3 id = make_float3(denoised_diff[pix].x, denoised_diff[pix].y, denoised_diff[pix].z);
        float3 is = make_float3(denoised_spec[pix].x, denoised_spec[pix].y, denoised_spec[pix].z);

        L_lin = fl_add3(L_lin, fl_add3(fl_mul3(kd, fl_add3(di, id)), fl_mul3(F_approx, is)));
    }

    L_lin = fl_temp_sanitize(L_lin, 1e7f);
    int idx3 = pix * 3;
    if (out_linear_rgb != nullptr) {
        out_linear_rgb[idx3 + 0] = L_lin.x;
        out_linear_rgb[idx3 + 1] = L_lin.y;
        out_linear_rgb[idx3 + 2] = L_lin.z;
    }
    if (out_agx_f32 != nullptr || out_agx_u8 != nullptr) {
        float3 agx;
        if (agx_lut != nullptr) {
            agx = fl_agx_lut_eval(agx_lut, agx_lut_n, agx_log_min, agx_log_max, fl_scale3(L_lin, exp2f(exposure)));
        } else {
            agx = (look_mode == 1)
                ? fl_agx_tonemap_v2_mhc(L_lin, exposure)
                : fl_agx_tonemap_pixel(L_lin, exposure, look_mode);
        }
        agx = make_float3(
            isfinite(agx.x) ? fl_clampf(agx.x, 0.0f, 1.0f) : 0.0f,
            isfinite(agx.y) ? fl_clampf(agx.y, 0.0f, 1.0f) : 0.0f,
            isfinite(agx.z) ? fl_clampf(agx.z, 0.0f, 1.0f) : 0.0f
        );
        if (out_agx_f32 != nullptr) {
            out_agx_f32[idx3 + 0] = agx.x;
            out_agx_f32[idx3 + 1] = agx.y;
            out_agx_f32[idx3 + 2] = agx.z;
        }
        if (out_agx_u8 != nullptr) {
            out_agx_u8[idx3 + 0] = (unsigned char)lrintf(agx.x * 255.0f);
            out_agx_u8[idx3 + 1] = (unsigned char)lrintf(agx.y * 255.0f);
            out_agx_u8[idx3 + 2] = (unsigned char)lrintf(agx.z * 255.0f);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Lightweight Subpixel TAA Resolve (Anti-aliases jittered kd/f0/sun_diff edges)
// ---------------------------------------------------------------------------
extern "C" __global__ void fl_taa_resolve_kernel(
    int width,
    int height,
    int enable_taa,
    int frame_idx,
    const float2* __restrict__ motion_uv,
    const float4* __restrict__ pos_depth,
    const float4* __restrict__ prev_pos_depth,
    const float* __restrict__ curr_agx, // [H*W*3]
    const float* __restrict__ prev_taa, // [H*W*3]
    float* __restrict__ out_taa         // [H*W*3]
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int num_pixels = width * height;
    if (pix >= num_pixels) return;

    int i3 = pix * 3;
    float3 cur = make_float3(curr_agx[i3 + 0], curr_agx[i3 + 1], curr_agx[i3 + 2]);
    if (!enable_taa || frame_idx == 0) {
        out_taa[i3 + 0] = cur.x; out_taa[i3 + 1] = cur.y; out_taa[i3 + 2] = cur.z;
        return;
    }

    int px = pix % width;
    int py = pix / width;
    float2 mv = motion_uv[pix];
    float prev_u = ((float)px + 0.5f) / (float)width - mv.x;
    float prev_v = ((float)py + 0.5f) / (float)height - mv.y;

    if (prev_u < 0.0f || prev_u > 1.0f || prev_v < 0.0f || prev_v > 1.0f) {
        out_taa[i3 + 0] = cur.x; out_taa[i3 + 1] = cur.y; out_taa[i3 + 2] = cur.z;
        return;
    }

    // 3x3 neighborhood stats on curr_agx
    float3 m1 = make_float3(0.0f, 0.0f, 0.0f);
    float3 m2 = make_float3(0.0f, 0.0f, 0.0f);
    float3 n_lo = cur, n_hi = cur;
    int cnt = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        int qy = py + dy;
        if (qy < 0 || qy >= height) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            int qx = px + dx;
            if (qx < 0 || qx >= width) continue;
            int q3 = (qy * width + qx) * 3;
            float3 c = make_float3(curr_agx[q3 + 0], curr_agx[q3 + 1], curr_agx[q3 + 2]);
            m1 = fl_add3(m1, c);
            m2 = fl_add3(m2, fl_mul3(c, c));
            n_lo = make_float3(fminf(n_lo.x, c.x), fminf(n_lo.y, c.y), fminf(n_lo.z, c.z));
            n_hi = make_float3(fmaxf(n_hi.x, c.x), fmaxf(n_hi.y, c.y), fmaxf(n_hi.z, c.z));
            cnt++;
        }
    }
    float inv_c = 1.0f / (float)max(cnt, 1);
    float3 mu = fl_scale3(m1, inv_c);
    float3 var = fl_max3(fl_sub3(fl_scale3(m2, inv_c), fl_mul3(mu, mu)), 0.0f);
    float3 sig = make_float3(sqrtf(var.x), sqrtf(var.y), sqrtf(var.z));

    // Bilinear sample prev_taa
    float fx = fminf(fmaxf(prev_u * (float)width - 0.5f, 0.0f), (float)(width - 1));
    float fy = fminf(fmaxf(prev_v * (float)height - 0.5f, 0.0f), (float)(height - 1));
    int x0 = min((int)floorf(fx), width - 1);
    int y0 = min((int)floorf(fy), height - 1);
    int x1 = min(x0 + 1, width - 1);
    int y1 = min(y0 + 1, height - 1);
    float tx = fx - (float)x0;
    float ty = fy - (float)y0;

    auto read_prev = [&](int x, int y) -> float3 {
        int idx = (y * width + x) * 3;
        return make_float3(prev_taa[idx + 0], prev_taa[idx + 1], prev_taa[idx + 2]);
    };
    float3 h00 = read_prev(x0, y0), h10 = read_prev(x1, y0);
    float3 h01 = read_prev(x0, y1), h11 = read_prev(x1, y1);
    float3 hist = fl_lerp3(fl_lerp3(h00, h10, tx), fl_lerp3(h01, h11, tx), ty);

    bool low_motion = (fabsf(mv.x) + fabsf(mv.y)) < 0.0015f;
    float d_cur = pos_depth[pix].w;
    float d_prv = prev_pos_depth[y0 * width + x0].w;
    bool depth_ok = (d_cur <= 0.0f && d_prv <= 0.0f) || (d_cur > 0.0f && d_prv > 0.0f && fabsf(d_cur - d_prv) / fmaxf(d_cur, 1e-3f) < 0.05f);

    float k_sig = (low_motion && depth_ok) ? 2.25f : 1.25f;
    float3 pad = fl_add3(fl_scale3(sig, k_sig), make_float3(0.01f, 0.01f, 0.01f));
    float3 lo = fl_max3(fl_sub3(mu, pad), 0.0f);
    float3 hi = fl_add3(mu, pad);
    if (!depth_ok) {
        lo = n_lo; hi = n_hi;
    }
    hist = fl_temp_clamp3(hist, lo, hi);

    float lum_diff = fabsf(fl_temp_lum(hist) - fl_temp_lum(mu));
    float alpha = (low_motion && depth_ok && lum_diff < 0.08f) ? 0.125f : 0.28f;
    float3 resolved = fl_lerp3(hist, cur, alpha);
    resolved = make_float3(
        isfinite(resolved.x) ? fminf(fmaxf(resolved.x, 0.0f), 1.0f) : cur.x,
        isfinite(resolved.y) ? fminf(fmaxf(resolved.y, 0.0f), 1.0f) : cur.y,
        isfinite(resolved.z) ? fminf(fmaxf(resolved.z, 0.0f), 1.0f) : cur.z
    );
    out_taa[i3 + 0] = resolved.x;
    out_taa[i3 + 1] = resolved.y;
    out_taa[i3 + 2] = resolved.z;
}

#endif // __CUDACC__
#endif // FASTLIGHT_NEURAL_TEMPORAL_KERNELS_CUH
