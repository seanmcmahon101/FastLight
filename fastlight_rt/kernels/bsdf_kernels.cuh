#ifndef FASTLIGHT_RT_BSDF_KERNELS_CUH
#define FASTLIGHT_RT_BSDF_KERNELS_CUH

#include "bvh_kernels.cuh"
#include "sky_kernels.cuh"
#include "ggx_ms_table.cuh"

// Optional multiple-scattering compensation for the GGX specular lobe, set per module from the host
// (NeuralConfig.ms_ggx, headtohead/pt_cycles.py --ms). 0, the default, keeps single-scatter GGX.
__constant__ int fl_ms_enable = 0;
// Optional Principled-style diffuse attenuation (NeuralConfig.diel_diffuse, pt_cycles.py --dd). Cycles attenuates
// the diffuse base under the dielectric specular layer only (svm closure.h: closure_layering_weight); the
// metallic part of a mixed material has no diffuse. 0, the default, attenuates diffuse by the
// metallic-mixed Fresnel. 1 uses min(f0, 0.04) per channel: unchanged for dielectrics with IOR up to 1.5,
// and the dielectric layer's F0 (IOR 1.5) for partly metallic materials.
__constant__ int fl_diel_diff_enable = 0;
// Optional Cycles soft-falloff point lamps (NeuralConfig.soft_falloff, pt_cycles.py --sf). Blender 4+/5 point
// lamps default to "Soft Falloff" (LA_USE_SOFT_FALLOFF), for which Cycles sets is_sphere = false and samples a disk
// of the lamp's radius facing the shading point (kernel/light/point.h), with the sphere's radiance
// P / (4 pi^2 r^2) and no emitter cosine. 0, the default, samples a sphere of that radius.
__constant__ int fl_soft_falloff_enable = 0;
// Optional Cycles "Filter Glossy" (NeuralConfig.filter_glossy, pt_cycles.py --fg): Cycles' default blur_glossy = 1.0
// (kernel filter_glossy = 1/1.0) widens every microfacet closure at a vertex reached by a ray whose smallest
// sampling pdf so far, min_ray_pdf, is below 1: alpha = max(alpha, 0.5 sqrt(1 - min_ray_pdf))
// (integrator/surface_shader.h, bsdf_microfacet_blur). Camera rays do not count. 0, the default, never blurs.
__constant__ int fl_filter_glossy_enable = 0;

FL_DEVICE float3 fl_diffuse_f0(float3 f0) {
    if (!fl_diel_diff_enable) return f0;
    return make_float3(fminf(f0.x, 0.04f), fminf(f0.y, 0.04f), fminf(f0.z, 0.04f));
}

// Optional Principled-style layering weight (NeuralConfig.diel_layer, pt_cycles.py --dl). Cycles scales the diffuse
// base by 1 - E_spec(mu_o), the directional albedo of the dielectric specular layer at the view direction
// (svm closure.h: closure_layering_weight), so a glossy dielectric seen at a grazing angle has much less diffuse.
// 0, the default, attenuates the diffuse lobe per light direction by 1 - F(v.h) instead, which stays near 1 at grazing
// view for most light directions (r02's pool: about 1.5x too much diffuse at 80 degrees).
__constant__ int fl_diel_layer_enable = 0;

// Directional albedo of a GGX layer with Schlick Fresnel, Karis' analytic fit of the split-sum table
// (perceptual roughness, as Blender's). Returned per channel, to be used as F in (1 - F) * diffuse.
FL_DEVICE float3 fl_diel_layer_E(float3 f0, float roughness, float NdotV) {
    float r = fminf(fmaxf(roughness, 0.0f), 1.0f);
    float rx = 1.0f - r, ry = 0.0425f - 0.0275f * r, rz = 1.04f - 0.572f * r, rw = -0.04f + 0.022f * r;
    float a004 = fminf(rx * rx, exp2f(-9.28f * fmaxf(NdotV, 0.0f))) * rx + ry;
    float A = -1.04f * a004 + rz, B = 1.04f * a004 + rw;
    return make_float3(fminf(fmaxf(f0.x * A + B, 0.0f), 1.0f), fminf(fmaxf(f0.y * A + B, 0.0f), 1.0f),
                       fminf(fmaxf(f0.z * A + B, 0.0f), 1.0f));
}

struct FLMaterial {
    float base_r, base_g, base_b, metallic;
    float roughness, ior, transmission, emission_strength;
    float emit_r, emit_g, emit_b, normal_strength;
    int base_color_tex, roughness_tex, metallic_tex, mr_tex;
    int normal_tex, emission_tex, mr_packed, double_sided;
};

struct FLLight {
    int type;       // 0 = AREA, 1 = SUN, 2 = POINT
    int two_sided, pad0, pad1;
    float pos_x, pos_y, pos_z, size_x;
    float u_x, u_y, u_z, size_y;
    float v_x, v_y, v_z, radius;
    float n_x, n_y, n_z, angular_diameter;
    float col_r, col_g, col_b, power_or_irrad;
};

struct FLSurfaceSample {
    float3 pos;
    float3 geom_n;
    float3 shading_n;
    float3 base_color;
    float3 kd;
    float3 f0;
    float3 emission;
    float metallic;
    float roughness;
    float alpha;
    float ior;
    float transmission;
    float u, v;
    int material_id;
    int object_id;
    int double_sided;
};

FL_DEVICE void fl_blur_glossy(FLSurfaceSample& s, float min_ray_pdf) {
    if (!fl_filter_glossy_enable || !(min_ray_pdf < 1.0f)) return;
    float blur_alpha = 0.5f * sqrtf(1.0f - fmaxf(min_ray_pdf, 0.0f));
    if (s.alpha < blur_alpha) {
        s.alpha = blur_alpha;
        s.roughness = sqrtf(blur_alpha);
    }
}

FL_DEVICE float3 fl_offset_ray(float3 p, float3 n, float sign_dir) {
    float scale = 1e-4f * fmaxf(1.0f, fmaxf(fabsf(p.x), fmaxf(fabsf(p.y), fabsf(p.z))));
    return make_float3(p.x + n.x * scale * sign_dir, p.y + n.y * scale * sign_dir, p.z + n.z * scale * sign_dir);
}

FL_DEVICE float fl_luminance(float3 c) {
    return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}

FL_DEVICE float fl_power_heuristic(float pdf_a, float pdf_b) {
    float a2 = pdf_a * pdf_a;
    float b2 = pdf_b * pdf_b;
    float denom = a2 + b2;
    return denom > 1e-24f ? (a2 / denom) : 0.0f;
}

FL_DEVICE FLSurfaceSample fl_eval_surface(
    const FLHit& hit,
    float3 wo,
    const float* __restrict__ positions,
    const float* __restrict__ normals,
    const float* __restrict__ tangents,
    const float* __restrict__ uvs,
    const unsigned int* __restrict__ indices,
    const unsigned int* __restrict__ tri_mat_ids,
    const unsigned int* __restrict__ tri_obj_ids,
    const FLMaterial* __restrict__ materials,
    const float* __restrict__ tex_data,
    const FLTexInfo* __restrict__ tex_info
) {
    FLSurfaceSample s;
    int tid = hit.tri_id;
    unsigned int i0 = indices[tid * 3 + 0];
    unsigned int i1 = indices[tid * 3 + 1];
    unsigned int i2 = indices[tid * 3 + 2];

    float b1 = hit.u;
    float b2 = hit.v;
    float b0 = 1.0f - b1 - b2;

    s.pos = make_float3(
        positions[i0 * 3 + 0] * b0 + positions[i1 * 3 + 0] * b1 + positions[i2 * 3 + 0] * b2,
        positions[i0 * 3 + 1] * b0 + positions[i1 * 3 + 1] * b1 + positions[i2 * 3 + 1] * b2,
        positions[i0 * 3 + 2] * b0 + positions[i1 * 3 + 2] * b1 + positions[i2 * 3 + 2] * b2
    );

    float3 ng = make_float3(hit.geom_nx, hit.geom_ny, hit.geom_nz);
    float3 ns = fl_safe_norm3(make_float3(
        normals[i0 * 3 + 0] * b0 + normals[i1 * 3 + 0] * b1 + normals[i2 * 3 + 0] * b2,
        normals[i0 * 3 + 1] * b0 + normals[i1 * 3 + 1] * b1 + normals[i2 * 3 + 1] * b2,
        normals[i0 * 3 + 2] * b0 + normals[i1 * 3 + 2] * b1 + normals[i2 * 3 + 2] * b2
    ));

    float u_coord = uvs[i0 * 2 + 0] * b0 + uvs[i1 * 2 + 0] * b1 + uvs[i2 * 2 + 0] * b2;
    float v_coord = uvs[i0 * 2 + 1] * b0 + uvs[i1 * 2 + 1] * b1 + uvs[i2 * 2 + 1] * b2;
    s.u = u_coord;
    s.v = v_coord;

    s.material_id = (int)tri_mat_ids[tid];
    s.object_id = (int)tri_obj_ids[tid];
    FLMaterial mat = materials[s.material_id];
    s.double_sided = mat.double_sided;

    if (mat.double_sided) {
        if (fl_dot3(ng, wo) < 0.0f) ng = fl_scale3(ng, -1.0f);
        if (fl_dot3(ns, ng) < 0.0f) ns = fl_scale3(ns, -1.0f);
    }

    // Normal mapping with Gram-Schmidt orthonormalization
    if (mat.normal_tex >= 0 && mat.normal_strength > 0.0f) {
        float4 t4 = make_float4(
            tangents[i0 * 4 + 0] * b0 + tangents[i1 * 4 + 0] * b1 + tangents[i2 * 4 + 0] * b2,
            tangents[i0 * 4 + 1] * b0 + tangents[i1 * 4 + 1] * b1 + tangents[i2 * 4 + 1] * b2,
            tangents[i0 * 4 + 2] * b0 + tangents[i1 * 4 + 2] * b1 + tangents[i2 * 4 + 2] * b2,
            tangents[i0 * 4 + 3]
        );
        float3 tang = make_float3(t4.x, t4.y, t4.z);
        // Gram-Schmidt orthogonalize tangent against shading normal
        tang = fl_sub3(tang, fl_scale3(ns, fl_dot3(tang, ns)));
        if (fl_dot3(tang, tang) < 1e-8f) {
            float3 bit_tmp;
            fl_onb(ns, tang, bit_tmp);
        } else {
            tang = fl_safe_norm3(tang);
        }
        float b_sign = (t4.w < 0.0f) ? -1.0f : 1.0f;
        float3 bitang = fl_scale3(fl_cross3(ns, tang), b_sign);

        float4 nmap = fl_sample_tex2d(tex_data, tex_info, mat.normal_tex, u_coord, v_coord);
        float3 n_ts = make_float3(
            (nmap.x * 2.0f - 1.0f) * mat.normal_strength,
            (nmap.y * 2.0f - 1.0f) * mat.normal_strength,
            fmaxf(nmap.z * 2.0f - 1.0f, 1e-3f)
        );
        float3 np = fl_safe_norm3(fl_add3(fl_add3(fl_scale3(tang, n_ts.x), fl_scale3(bitang, n_ts.y)), fl_scale3(ns, n_ts.z)));
        if (fl_dot3(np, ng) > 0.02f) {
            ns = np;
        }
    }

    // Ensure shading normal keeps positive dot with wo on visible hemisphere
    if (fl_dot3(ns, wo) < 1e-4f && fl_dot3(ng, wo) > 0.0f) {
        ns = fl_safe_norm3(fl_add3(ns, fl_scale3(ng, 0.25f)));
    }

    s.geom_n = ng;
    s.shading_n = ns;

    float3 base_col = make_float3(mat.base_r, mat.base_g, mat.base_b);
    if (mat.base_color_tex >= 0) {
        float4 tc = fl_sample_tex2d(tex_data, tex_info, mat.base_color_tex, u_coord, v_coord);
        base_col = make_float3(base_col.x * tc.x, base_col.y * tc.y, base_col.z * tc.z);
    }

    float rough = mat.roughness;
    float metal = mat.metallic;
    if (mat.mr_tex >= 0) {
        float4 mr = fl_sample_tex2d(tex_data, tex_info, mat.mr_tex, u_coord, v_coord);
        if (mat.mr_packed) {
            rough = mr.y;
            metal = mr.z;
        } else {
            rough = mr.y;
            metal = mr.z;
        }
    }
    if (mat.roughness_tex >= 0) {
        float4 rt = fl_sample_tex2d(tex_data, tex_info, mat.roughness_tex, u_coord, v_coord);
        rough = rt.x;
    }
    if (mat.metallic_tex >= 0) {
        float4 mt = fl_sample_tex2d(tex_data, tex_info, mat.metallic_tex, u_coord, v_coord);
        metal = mt.x;
    }

    s.base_color = fl_max3(base_col, 0.0f);
    s.metallic = fl_clampf(metal, 0.0f, 1.0f);
    s.roughness = fl_clampf(rough, 0.02f, 1.0f);
    s.alpha = s.roughness * s.roughness;
    s.ior = fmaxf(mat.ior, 1.0f);
    s.transmission = fl_clampf(mat.transmission, 0.0f, 1.0f);

    float f0_diel = (s.ior - 1.0f) / (s.ior + 1.0f);
    f0_diel = f0_diel * f0_diel;
    s.f0 = fl_lerp3(make_float3(f0_diel, f0_diel, f0_diel), s.base_color, s.metallic);
    s.kd = fl_scale3(s.base_color, (1.0f - s.metallic) * (1.0f - s.transmission));

    float3 em = make_float3(mat.emit_r, mat.emit_g, mat.emit_b);
    if (mat.emission_tex >= 0) {
        float4 et = fl_sample_tex2d(tex_data, tex_info, mat.emission_tex, u_coord, v_coord);
        em = make_float3(em.x * et.x, em.y * et.y, em.z * et.z);
    }
    s.emission = fl_scale3(fl_max3(em, 0.0f), mat.emission_strength);
    return s;
}

FL_DEVICE float3 fl_fresnel_schlick(float3 f0, float cos_theta) {
    float m = fl_clampf(1.0f - cos_theta, 0.0f, 1.0f);
    float m2 = m * m;
    float m5 = m2 * m2 * m;
    return make_float3(
        f0.x + (1.0f - f0.x) * m5,
        f0.y + (1.0f - f0.y) * m5,
        f0.z + (1.0f - f0.z) * m5
    );
}

FL_DEVICE float fl_fresnel_dielectric(float cos_i, float eta_i, float eta_t) {
    float cos_t_i = fl_clampf(cos_i, -1.0f, 1.0f);
    if (cos_t_i < 0.0f) {
        float tmp = eta_i; eta_i = eta_t; eta_t = tmp;
        cos_t_i = -cos_t_i;
    }
    float sin_i = sqrtf(fmaxf(0.0f, 1.0f - cos_t_i * cos_t_i));
    float sin_t = (eta_i / eta_t) * sin_i;
    if (sin_t >= 1.0f) return 1.0f;
    float cos_t = sqrtf(fmaxf(0.0f, 1.0f - sin_t * sin_t));
    float rs = ((eta_i * cos_t_i) - (eta_t * cos_t)) / fmaxf((eta_i * cos_t_i) + (eta_t * cos_t), 1e-6f);
    float rp = ((eta_t * cos_t_i) - (eta_i * cos_t)) / fmaxf((eta_t * cos_t_i) + (eta_i * cos_t), 1e-6f);
    return 0.5f * (rs * rs + rp * rp);
}

FL_DEVICE float fl_ggx_D(float NdotH, float alpha) {
    float a2 = alpha * alpha;
    float d = (NdotH * NdotH) * (a2 - 1.0f) + 1.0f;
    return a2 / fmaxf(FL_PI * d * d, 1e-12f);
}

FL_DEVICE float fl_ggx_G1(float NdotV, float alpha) {
    if (NdotV <= 0.0f) return 0.0f;
    float a2 = alpha * alpha;
    return 2.0f * NdotV / (NdotV + sqrtf(a2 + (1.0f - a2) * NdotV * NdotV));
}

FL_DEVICE float fl_ggx_G2(float NdotV, float NdotL, float alpha) {
    if (NdotV <= 0.0f || NdotL <= 0.0f) return 0.0f;
    float a2 = alpha * alpha;
    float gv = NdotL * sqrtf(a2 + (1.0f - a2) * NdotV * NdotV);
    float gl = NdotV * sqrtf(a2 + (1.0f - a2) * NdotL * NdotL);
    return 2.0f * NdotV * NdotL / fmaxf(gv + gl, 1e-12f);
}

// Dupuy & Benyoub (2023) spherical cap GGX VNDF sampling in local normal-Z frame
FL_DEVICE float3 fl_sample_ggx_vndf_local(float3 wi_local, float alpha, float u1, float u2) {
    float3 v = fl_safe_norm3(make_float3(alpha * wi_local.x, alpha * wi_local.y, wi_local.z));
    float phi = 2.0f * FL_PI * u1;
    float z = (1.0f - u2) * (1.0f + v.z) - v.z;
    float sin_theta = sqrtf(fmaxf(0.0f, 1.0f - z * z));
    float x = sin_theta * cosf(phi);
    float y = sin_theta * sinf(phi);
    float3 c = make_float3(x, y, z);
    float3 h = fl_add3(c, v);
    return fl_safe_norm3(make_float3(alpha * h.x, alpha * h.y, fmaxf(0.0f, h.z)));
}

FL_DEVICE void fl_bsdf_probs(const FLSurfaceSample& s, float& p_diff, float& p_spec) {
    float lum_d = fl_luminance(s.kd);
    float lum_s = fl_luminance(s.f0) + 0.04f;
    float tot = lum_d + lum_s;
    if (tot <= 1e-6f) {
        p_diff = 0.5f; p_spec = 0.5f;
    } else {
        p_diff = fl_clampf(lum_d / tot, 0.05f, 0.95f);
        if (s.metallic > 0.99f || lum_d < 1e-5f) p_diff = 0.0f;
        p_spec = 1.0f - p_diff;
    }
}

// Evaluate f(wo, wi) * max(dot(N, wi), 0)
// Albedo-scaling multiple-scattering compensation, as Cycles' multiscatter GGX
// (bsdf_microfacet.h: microfacet_ggx_preserve_energy): scale the single-scatter lobe by
// 1 + Fms (1 - E) / E, with E the lobe's directional albedo at mu_o (ggx_ms_table.cuh),
// Fss the hemispherical average of Schlick's Fresnel and Fms = Fss Eavg / (1 - Fss (1 - Eavg)).
FL_DEVICE float3 fl_ggx_ms_scale(float NdotV, float alpha, float3 f0) {
    if (!fl_ms_enable) return make_float3(1.0f, 1.0f, 1.0f);
    const int n = FL_GGX_MS_N;
    float x = fl_clampf(sqrtf(fmaxf(alpha, 0.0f)), 0.0f, 1.0f) * (float)(n - 1);
    float y = fl_clampf(NdotV, 0.0f, 1.0f) * (float)(n - 1);
    int x0 = min((int)x, n - 2), y0 = min((int)y, n - 2);
    float fx = x - (float)x0, fy = y - (float)y0;
    float e00 = fl_ggx_E_tab[x0 * n + y0], e01 = fl_ggx_E_tab[x0 * n + y0 + 1];
    float e10 = fl_ggx_E_tab[(x0 + 1) * n + y0], e11 = fl_ggx_E_tab[(x0 + 1) * n + y0 + 1];
    float E = fmaxf((e00 * (1.0f - fy) + e01 * fy) * (1.0f - fx) + (e10 * (1.0f - fy) + e11 * fy) * fx, 1e-3f);
    float Eavg = fl_ggx_Eavg_tab[x0] * (1.0f - fx) + fl_ggx_Eavg_tab[x0 + 1] * fx;
    float missing = (1.0f - E) / E;
    float3 Fss = make_float3(f0.x + (1.0f - f0.x) / 21.0f, f0.y + (1.0f - f0.y) / 21.0f, f0.z + (1.0f - f0.z) / 21.0f);
    return make_float3(
        1.0f + missing * Fss.x * Eavg / (1.0f - Fss.x * (1.0f - Eavg)),
        1.0f + missing * Fss.y * Eavg / (1.0f - Fss.y * (1.0f - Eavg)),
        1.0f + missing * Fss.z * Eavg / (1.0f - Fss.z * (1.0f - Eavg)));
}

FL_DEVICE float3 fl_eval_bsdf_cos(const FLSurfaceSample& s, float3 wo, float3 wi) {
    float NdotL = fl_dot3(s.shading_n, wi);
    float NdotV = fl_dot3(s.shading_n, wo);
    if (NdotL <= 0.0f || NdotV <= 0.0f) return make_float3(0.0f, 0.0f, 0.0f);

    float3 h = fl_safe_norm3(fl_add3(wo, wi));
    float NdotH = fmaxf(fl_dot3(s.shading_n, h), 0.0f);
    float VdotH = fmaxf(fl_dot3(wo, h), 0.0f);

    float D = fl_ggx_D(NdotH, s.alpha);
    float G2 = fl_ggx_G2(NdotV, NdotL, s.alpha);
    float3 F = fl_fresnel_schlick(s.f0, VdotH);

    // Energy-compensated diffuse attenuation by (1 - F_avg) on dielectric part
    float3 spec = fl_scale3(F, (D * G2) / fmaxf(4.0f * NdotV, 1e-8f));
    if (fl_ms_enable) spec = fl_mul3(spec, fl_ggx_ms_scale(NdotV, s.alpha, s.f0));
    if (fl_diel_diff_enable) F = fl_fresnel_schlick(fl_diffuse_f0(s.f0), VdotH);
    if (fl_diel_layer_enable) F = fl_diel_layer_E(fl_diffuse_f0(s.f0), s.roughness, NdotV);
    float3 diff = fl_scale3(fl_mul3(s.kd, make_float3(1.0f - F.x, 1.0f - F.y, 1.0f - F.z)), NdotL / FL_PI);
    return fl_add3(diff, spec);
}

// Evaluate split diffuse & specular f(wo, wi) * NdotL (used for demodulated NEE in Stage 2/3)
FL_DEVICE void fl_eval_bsdf_split_cos(
    const FLSurfaceSample& s, float3 wo, float3 wi,
    float3& out_diff_cos, float3& out_spec_cos
) {
    float NdotL = fl_dot3(s.shading_n, wi);
    float NdotV = fl_dot3(s.shading_n, wo);
    if (NdotL <= 0.0f || NdotV <= 0.0f) {
        out_diff_cos = make_float3(0.0f, 0.0f, 0.0f);
        out_spec_cos = make_float3(0.0f, 0.0f, 0.0f);
        return;
    }
    float3 h = fl_safe_norm3(fl_add3(wo, wi));
    float NdotH = fmaxf(fl_dot3(s.shading_n, h), 0.0f);
    float VdotH = fmaxf(fl_dot3(wo, h), 0.0f);
    float D = fl_ggx_D(NdotH, s.alpha);
    float G2 = fl_ggx_G2(NdotV, NdotL, s.alpha);
    float3 F = fl_fresnel_schlick(s.f0, VdotH);
    out_spec_cos = fl_scale3(F, (D * G2) / fmaxf(4.0f * NdotV, 1e-8f));
    if (fl_ms_enable) out_spec_cos = fl_mul3(out_spec_cos, fl_ggx_ms_scale(NdotV, s.alpha, s.f0));
    if (fl_diel_diff_enable) F = fl_fresnel_schlick(fl_diffuse_f0(s.f0), VdotH);
    if (fl_diel_layer_enable) F = fl_diel_layer_E(fl_diffuse_f0(s.f0), s.roughness, NdotV);
    out_diff_cos = fl_scale3(fl_mul3(s.kd, make_float3(1.0f - F.x, 1.0f - F.y, 1.0f - F.z)), NdotL / FL_PI);
}

FL_DEVICE float fl_pdf_bsdf(const FLSurfaceSample& s, float3 wo, float3 wi) {
    float NdotL = fl_dot3(s.shading_n, wi);
    float NdotV = fl_dot3(s.shading_n, wo);
    if (NdotL <= 0.0f || NdotV <= 0.0f) return 0.0f;

    float p_diff, p_spec;
    fl_bsdf_probs(s, p_diff, p_spec);

    float pdf_d = NdotL / FL_PI;
    float3 h = fl_safe_norm3(fl_add3(wo, wi));
    float NdotH = fmaxf(fl_dot3(s.shading_n, h), 0.0f);
    float D = fl_ggx_D(NdotH, s.alpha);
    float G1 = fl_ggx_G1(NdotV, s.alpha);
    float pdf_s = (D * G1) / fmaxf(4.0f * NdotV, 1e-8f);
    return p_diff * pdf_d + p_spec * pdf_s;
}

FL_DEVICE bool fl_sample_bsdf(
    const FLSurfaceSample& s,
    float3 wo,
    FLRNG& rng,
    float3& out_wi,
    float3& out_weight,
    float& out_pdf,
    bool& out_is_transmitted
) {
    out_is_transmitted = false;
    float NdotV = fl_dot3(s.shading_n, wo);
    if (NdotV <= 0.0f) return false;

    // Simple Fresnel-weighted transmission fallback when transmission > 0
    if (s.transmission > 0.01f && rng.next_f() < s.transmission) {
        float3 n_eff = s.shading_n;
        bool entering = fl_dot3(s.geom_n, wo) > 0.0f;
        float eta = entering ? (1.0f / s.ior) : s.ior;
        float cos_i = fl_clampf(fl_dot3(n_eff, wo), 0.0f, 1.0f);
        float F_diel = fl_fresnel_dielectric(cos_i, 1.0f, s.ior);
        if (rng.next_f() < F_diel) {
            out_wi = fl_safe_norm3(fl_sub3(fl_scale3(n_eff, 2.0f * cos_i), wo));
            out_weight = make_float3(1.0f, 1.0f, 1.0f);
            out_pdf = 1e6f;
            return fl_dot3(s.geom_n, out_wi) > 0.0f;
        } else {
            float k = 1.0f - eta * eta * (1.0f - cos_i * cos_i);
            if (k < 0.0f) {
                out_wi = fl_safe_norm3(fl_sub3(fl_scale3(n_eff, 2.0f * cos_i), wo));
                out_weight = make_float3(1.0f, 1.0f, 1.0f);
                out_pdf = 1e6f;
                return true;
            }
            out_wi = fl_safe_norm3(fl_sub3(fl_scale3(wo, -eta), fl_scale3(n_eff, sqrtf(k) - eta * cos_i)));
            out_weight = s.base_color;
            out_pdf = 1e6f;
            out_is_transmitted = true;
            return true;
        }
    }

    float3 T, B;
    fl_onb(s.shading_n, T, B);

    float p_diff, p_spec;
    fl_bsdf_probs(s, p_diff, p_spec);

    float u0 = rng.next_f();
    float u1 = rng.next_f();
    float u2 = rng.next_f();

    if (u0 < p_diff) {
        // Cosine-weighted hemisphere
        float r = sqrtf(u1);
        float phi = 2.0f * FL_PI * u2;
        float lx = r * cosf(phi);
        float ly = r * sinf(phi);
        float lz = sqrtf(fmaxf(0.0f, 1.0f - u1));
        out_wi = fl_safe_norm3(fl_add3(fl_add3(fl_scale3(T, lx), fl_scale3(B, ly)), fl_scale3(s.shading_n, lz)));
    } else {
        // GGX VNDF
        float3 wo_loc = make_float3(fl_dot3(wo, T), fl_dot3(wo, B), fl_dot3(wo, s.shading_n));
        float3 h_loc = fl_sample_ggx_vndf_local(wo_loc, s.alpha, u1, u2);
        float3 h = fl_safe_norm3(fl_add3(fl_add3(fl_scale3(T, h_loc.x), fl_scale3(B, h_loc.y)), fl_scale3(s.shading_n, h_loc.z)));
        out_wi = fl_safe_norm3(fl_sub3(fl_scale3(h, 2.0f * fl_dot3(wo, h)), wo));
    }

    if (fl_dot3(s.shading_n, out_wi) <= 0.0f || fl_dot3(s.geom_n, out_wi) <= 0.0f) {
        return false;
    }

    float pdf = fl_pdf_bsdf(s, wo, out_wi);
    if (pdf <= 1e-12f) return false;
    float3 f_cos = fl_eval_bsdf_cos(s, wo, out_wi);
    out_weight = fl_scale3(f_cos, 1.0f / pdf);
    out_pdf = pdf;
    return true;
}

// Sample a uniform point on triangle & return solid angle PDF
FL_DEVICE void fl_sample_emissive_tri(
    int num_emissive,
    const unsigned int* __restrict__ em_tri_indices,
    const float* __restrict__ em_tri_cdf,
    const float* __restrict__ positions,
    const unsigned int* __restrict__ indices,
    const unsigned int* __restrict__ tri_mat_ids,
    const FLMaterial* __restrict__ materials,
    const float* __restrict__ uvs,
    const float* __restrict__ tex_data,
    const FLTexInfo* __restrict__ tex_info,
    float3 ref_pos,
    FLRNG& rng,
    float3& out_wi,
    float& out_dist,
    float3& out_radiance,
    float& out_pdf_sa
) {
    out_pdf_sa = 0.0f;
    out_radiance = make_float3(0.0f, 0.0f, 0.0f);
    if (num_emissive <= 0) return;

    float u_sel = rng.next_f();
    int lo = 0, hi = num_emissive - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (em_tri_cdf[mid] < u_sel) lo = mid + 1;
        else hi = mid;
    }
    float prev_cdf = (lo > 0) ? em_tri_cdf[lo - 1] : 0.0f;
    float pmf_tri = fmaxf(em_tri_cdf[lo] - prev_cdf, 1e-12f);

    unsigned int tri_id = em_tri_indices[lo];
    unsigned int i0 = indices[tri_id * 3 + 0];
    unsigned int i1 = indices[tri_id * 3 + 1];
    unsigned int i2 = indices[tri_id * 3 + 2];

    float3 v0 = make_float3(positions[i0 * 3 + 0], positions[i0 * 3 + 1], positions[i0 * 3 + 2]);
    float3 v1 = make_float3(positions[i1 * 3 + 0], positions[i1 * 3 + 1], positions[i1 * 3 + 2]);
    float3 v2 = make_float3(positions[i2 * 3 + 0], positions[i2 * 3 + 1], positions[i2 * 3 + 2]);

    float r1 = rng.next_f();
    float r2 = rng.next_f();
    float sr1 = sqrtf(r1);
    float b0 = 1.0f - sr1;
    float b1 = r2 * sr1;
    float b2 = 1.0f - b0 - b1;

    float3 lp = make_float3(
        v0.x * b0 + v1.x * b1 + v2.x * b2,
        v0.y * b0 + v1.y * b1 + v2.y * b2,
        v0.z * b0 + v1.z * b1 + v2.z * b2
    );

    float3 cross_e = fl_cross3(fl_sub3(v1, v0), fl_sub3(v2, v0));
    float area = 0.5f * fl_len3(cross_e);
    if (area <= 1e-12f) return;
    float3 ln = fl_safe_norm3(cross_e);

    float3 to_l = fl_sub3(lp, ref_pos);
    float dist2 = fl_dot3(to_l, to_l);
    if (dist2 <= 1e-12f) return;
    float dist = sqrtf(dist2);
    float3 wi = fl_scale3(to_l, 1.0f / dist);

    FLMaterial mat = materials[tri_mat_ids[tri_id]];
    float cos_l = mat.double_sided ? fabsf(fl_dot3(ln, fl_scale3(wi, -1.0f))) : fl_dot3(ln, fl_scale3(wi, -1.0f));
    if (cos_l <= 1e-6f) return;

    float3 em = make_float3(mat.emit_r, mat.emit_g, mat.emit_b);
    if (mat.emission_tex >= 0) {
        float uu = uvs[i0 * 2 + 0] * b0 + uvs[i1 * 2 + 0] * b1 + uvs[i2 * 2 + 0] * b2;
        float vv = uvs[i0 * 2 + 1] * b0 + uvs[i1 * 2 + 1] * b1 + uvs[i2 * 2 + 1] * b2;
        float4 et = fl_sample_tex2d(tex_data, tex_info, mat.emission_tex, uu, vv);
        em = make_float3(em.x * et.x, em.y * et.y, em.z * et.z);
    }

    out_wi = wi;
    out_dist = dist;
    out_radiance = fl_scale3(fl_max3(em, 0.0f), mat.emission_strength);
    out_pdf_sa = (pmf_tri / area) * (dist2 / cos_l);
}

FL_DEVICE void fl_sample_analytic_light(
    const FLLight& lt,
    float3 ref_pos,
    FLRNG& rng,
    float3& out_wi,
    float& out_dist,
    float3& out_radiance,
    float& out_pdf_sa,
    bool& out_is_delta_or_infinite
) {
    out_pdf_sa = 0.0f;
    out_radiance = make_float3(0.0f, 0.0f, 0.0f);
    out_is_delta_or_infinite = false;
    float3 lcol = make_float3(lt.col_r, lt.col_g, lt.col_b);

    if (lt.type == 0) {
        // AREA light
        float rx = (rng.next_f() - 0.5f) * lt.size_x;
        float ry = (rng.next_f() - 0.5f) * lt.size_y;
        float3 lp = make_float3(
            lt.pos_x + lt.u_x * rx + lt.v_x * ry,
            lt.pos_y + lt.u_y * rx + lt.v_y * ry,
            lt.pos_z + lt.u_z * rx + lt.v_z * ry
        );
        float3 ln = fl_safe_norm3(make_float3(lt.n_x, lt.n_y, lt.n_z));
        float3 to_l = fl_sub3(lp, ref_pos);
        float dist2 = fl_dot3(to_l, to_l);
        if (dist2 <= 1e-12f) return;
        float dist = sqrtf(dist2);
        float3 wi = fl_scale3(to_l, 1.0f / dist);

        float cos_l = fl_dot3(ln, fl_scale3(wi, -1.0f));
        if (lt.two_sided) cos_l = fabsf(cos_l);
        if (cos_l <= 1e-6f) return;

        float area = fmaxf(lt.size_x * lt.size_y, 1e-8f);
        out_wi = wi;
        out_dist = dist;
        out_radiance = fl_scale3(lcol, lt.power_or_irrad / (area * FL_PI));
        out_pdf_sa = dist2 / (cos_l * area);
    } else if (lt.type == 1) {
        // SUN light (n_x/y/z stores direction TO sun)
        float3 sdir = fl_safe_norm3(make_float3(lt.n_x, lt.n_y, lt.n_z));
        float half_ang = 0.5f * fmaxf(lt.angular_diameter, 1e-4f);
        float cos_max = cosf(half_ang);
        float omega = fmaxf(2.0f * FL_PI * (1.0f - cos_max), 1e-9f);

        float u1 = rng.next_f();
        float u2 = rng.next_f();
        float cos_t = (1.0f - u1) + u1 * cos_max;
        float sin_t = sqrtf(fmaxf(0.0f, 1.0f - cos_t * cos_t));
        float phi = 2.0f * FL_PI * u2;
        float3 T, B;
        fl_onb(sdir, T, B);
        out_wi = fl_safe_norm3(fl_add3(
            fl_add3(fl_scale3(T, sin_t * cosf(phi)), fl_scale3(B, sin_t * sinf(phi))),
            fl_scale3(sdir, cos_t)
        ));
        out_dist = 1e6f;
        out_radiance = fl_scale3(lcol, lt.power_or_irrad / omega);
        out_pdf_sa = 1.0f / omega;
        out_is_delta_or_infinite = true;
    } else {
        // POINT light (sphere of radius lt.radius)
        float3 c = make_float3(lt.pos_x, lt.pos_y, lt.pos_z);
        float3 to_c = fl_sub3(c, ref_pos);
        float dist2 = fl_dot3(to_c, to_c);
        if (dist2 <= 1e-12f) return;
        float dist = sqrtf(dist2);
        float3 dir_c = fl_scale3(to_c, 1.0f / dist);

        if (fl_soft_falloff_enable) {
            // Cycles soft falloff: disk of radius r through the centre, facing ref_pos (lightN = -dir_c).
            float r = fmaxf(lt.radius, 1e-4f);
            float3 T, B;
            fl_onb(dir_c, T, B);
            float rho = r * sqrtf(rng.next_f());
            float phi = 2.0f * FL_PI * rng.next_f();
            float3 lp = fl_add3(c, fl_add3(fl_scale3(T, rho * cosf(phi)), fl_scale3(B, rho * sinf(phi))));
            float3 to_l = fl_sub3(lp, ref_pos);
            float d2 = fl_dot3(to_l, to_l);
            if (d2 <= 1e-12f) return;
            float d = sqrtf(d2);
            float3 wi = fl_scale3(to_l, 1.0f / d);
            float cos_l = fl_dot3(dir_c, wi);  // dot(lightN, -D)
            if (cos_l <= 1e-6f) return;
            out_wi = wi;
            out_dist = d;
            out_radiance = fl_scale3(lcol, lt.power_or_irrad / (4.0f * FL_PI * FL_PI * r * r));
            out_pdf_sa = d2 / (cos_l * FL_PI * r * r);
            return;
        }

        // Sample visible hemisphere of sphere facing ref_pos
        float3 T, B;
        fl_onb(fl_scale3(dir_c, -1.0f), T, B);
        float u1 = rng.next_f();
        float u2 = rng.next_f();
        float phi = 2.0f * FL_PI * u2;
        float sin_t = sqrtf(fmaxf(0.0f, 1.0f - u1 * u1));
        float3 n_sph = fl_safe_norm3(fl_add3(
            fl_add3(fl_scale3(T, sin_t * cosf(phi)), fl_scale3(B, sin_t * sinf(phi))),
            fl_scale3(dir_c, -u1)
        ));
        float r = fmaxf(lt.radius, 1e-4f);
        float3 lp = fl_add3(c, fl_scale3(n_sph, r));
        float3 to_l = fl_sub3(lp, ref_pos);
        float d2 = fl_dot3(to_l, to_l);
        if (d2 <= 1e-12f) return;
        float d = sqrtf(d2);
        float3 wi = fl_scale3(to_l, 1.0f / d);
        float cos_l = fmaxf(fl_dot3(n_sph, fl_scale3(wi, -1.0f)), 1e-5f);

        out_wi = wi;
        out_dist = d;
        // Radiance = power / (4 * pi^2 * r^2)
        out_radiance = fl_scale3(lcol, lt.power_or_irrad / (4.0f * FL_PI * FL_PI * r * r));
        // Hemispherical area PDF = 1 / (2 * pi * r^2) => solid angle PDF = d2 / (cos_l * 2 * pi * r^2)
        out_pdf_sa = d2 / (cos_l * 2.0f * FL_PI * r * r);
    }
}

FL_DEVICE void fl_sample_hdri(
    const FLEnv& env,
    const float* __restrict__ env_map,
    const float* __restrict__ env_marginal_cdf,
    const float* __restrict__ env_cond_cdf,
    FLRNG& rng,
    float3& out_wi,
    float3& out_radiance,
    float& out_pdf_sa
) {
    out_pdf_sa = 0.0f;
    out_radiance = make_float3(0.0f, 0.0f, 0.0f);
    int w = env.hdri_width;
    int h = env.hdri_height;
    if (!env_map || !env_marginal_cdf || !env_cond_cdf || w <= 0 || h <= 0) return;

    float u1 = rng.next_f();
    float u2 = rng.next_f();

    int lo = 0, hi = h - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (env_marginal_cdf[mid] < u1) lo = mid + 1;
        else hi = mid;
    }
    int row = lo;
    float m_prev = (row > 0) ? env_marginal_cdf[row - 1] : 0.0f;
    float pmf_row = fmaxf(env_marginal_cdf[row] - m_prev, 1e-12f);

    const float* cond_row = env_cond_cdf + row * w;
    lo = 0; hi = w - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (cond_row[mid] < u2) lo = mid + 1;
        else hi = mid;
    }
    int col = lo;
    float c_prev = (col > 0) ? cond_row[col - 1] : 0.0f;
    float pmf_col = fmaxf(cond_row[col] - c_prev, 1e-12f);

    float v = ((float)row + rng.next_f()) / (float)h;
    float u = ((float)col + rng.next_f()) / (float)w;

    float theta = v * FL_PI;
    float phi = (u - 0.5f) * 2.0f * FL_PI;
    float sin_t = fmaxf(sinf(theta), 1e-6f);
    out_wi = fl_safe_norm3(make_float3(sin_t * sinf(phi), sin_t * cosf(phi), cosf(theta)));

    float pdf_uv = pmf_row * pmf_col * (float)(w * h);
    out_pdf_sa = pdf_uv / (2.0f * FL_PI * FL_PI * sin_t);
    out_radiance = fl_eval_hdri(out_wi, env_map, w, h, env.intensity);
}

#endif // FASTLIGHT_RT_BSDF_KERNELS_CUH
