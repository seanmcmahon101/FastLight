#ifndef FASTLIGHT_RT_SKY_KERNELS_CUH
#define FASTLIGHT_RT_SKY_KERNELS_CUH

#ifndef FL_DEVICE
#ifdef __CUDACC__
#define FL_DEVICE __device__ __forceinline__
#define FL_HD __host__ __device__ __forceinline__
#else
#define FL_DEVICE inline
#define FL_HD inline
#endif
#endif

#ifndef FL_PI
#define FL_PI 3.14159265358979323846f
#endif

struct FLEnv {
    int mode;        // 0 = constant, 1 = physical_sky, 2 = hdri
    int sun_disc;    // 0/1
    int hdri_width;
    int hdri_height;
    float col_r, col_g, col_b, intensity;
    float sun_x, sun_y, sun_z, sun_elevation;
    float turbidity, sky_intensity, sun_intensity, sun_ang_diam;
    float ground_r, ground_g, ground_b, pad0;
    float zenith_r, zenith_g, zenith_b, pad1;
    float horiz_r, horiz_g, horiz_b, pad2;
    // Optional Blender-baked sky (blender_tools/bake_sky.py), set only while the
    // sun is at the elevation it was baked at. sky_table holds radiance per unit
    // intensity without the sun disc, equirectangular as fl_eval_hdri, for a sun
    // at azimuth atan2(x, y) - sky_rot. sun_irr_* (per unit intensity and
    // sun_intensity) replaces the analytic sun model when nonzero.
    float sky_rot, sun_irr_r, sun_irr_g, sun_irr_b;
    const float4* sky_table;
    int sky_w, sky_h;
};

FL_HD float3 fl_v3(float x, float y, float z) {
    return make_float3(x, y, z);
}

FL_HD float fl_clampf(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

FL_HD float fl_dot3(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

FL_HD float3 fl_add3(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

FL_HD float3 fl_sub3(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

FL_HD float3 fl_mul3(float3 a, float3 b) {
    return make_float3(a.x * b.x, a.y * b.y, a.z * b.z);
}

FL_HD float3 fl_scale3(float3 a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}

FL_HD float3 fl_lerp3(float3 a, float3 b, float t) {
    return make_float3(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t);
}

FL_HD float3 fl_max3(float3 a, float v) {
    return make_float3(fmaxf(a.x, v), fmaxf(a.y, v), fmaxf(a.z, v));
}

FL_HD float3 fl_norm3(float3 a) {
    float d = fl_dot3(a, a);
    if (d <= 1e-24f) return make_float3(0.0f, 0.0f, 1.0f);
    float inv = 1.0f / sqrtf(d);
    return make_float3(a.x * inv, a.y * inv, a.z * inv);
}

// Compute Cycles-calibrated solar beam irradiance (above ground, W/m^2 scaled to Blender units)
FL_HD float3 fl_sky_sun_beam_irradiance(const FLEnv& env) {
    if (env.sun_irr_r + env.sun_irr_g + env.sun_irr_b > 0.0f) {
        return fl_scale3(fl_v3(env.sun_irr_r, env.sun_irr_g, env.sun_irr_b), env.sun_intensity * env.intensity);
    }
    float mu_s = fmaxf(env.sun_z, 0.0f);
    float turb = fl_clampf(env.turbidity, 1.0f, 10.0f);
    float turb_m = 0.45f + 0.25f * turb; // 1.0 at turbidity=2.2
    float m_sun = 1.0f / (mu_s + 0.0137f);

    float3 tau = fl_v3(0.09157f * turb_m, 0.15136f * turb_m, 0.29354f * turb_m);
    float3 trans = fl_v3(
        expf(-tau.x * m_sun),
        expf(-tau.y * m_sun),
        expf(-tau.z * m_sun)
    );
    // Calibrated to Blender 5.3 ShaderNodeTexSky MULTIPLE_SCATTERING beam irradiance
    float3 toa = fl_v3(178.118f, 163.976f, 154.663f);
    return fl_scale3(fl_mul3(toa, trans), env.sun_intensity * env.intensity);
}

// Bilinear lookup in the baked sky table (env.sky_table must be set).
FL_HD float3 fl_eval_sky_table(float3 d, const FLEnv& env) {
    const int w = env.sky_w, h = env.sky_h;
    float u = (atan2f(d.x, d.y) - env.sky_rot) * (0.5f / FL_PI) + 0.5f;
    u -= floorf(u);
    float v = acosf(fl_clampf(d.z, -1.0f, 1.0f)) * (1.0f / FL_PI);
    float fx = u * (float)w - 0.5f;
    float fy = v * (float)h - 0.5f;
    int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
    float tx = fx - (float)x0, ty = fy - (float)y0;
    int x1 = (x0 + 1) % w;
    x0 = (x0 + w) % w;
    int y1 = min(max(y0 + 1, 0), h - 1);
    y0 = min(max(y0, 0), h - 1);
    float4 c00 = env.sky_table[y0 * w + x0], c10 = env.sky_table[y0 * w + x1];
    float4 c01 = env.sky_table[y1 * w + x0], c11 = env.sky_table[y1 * w + x1];
    float3 c0 = fl_lerp3(fl_v3(c00.x, c00.y, c00.z), fl_v3(c10.x, c10.y, c10.z), tx);
    float3 c1 = fl_lerp3(fl_v3(c01.x, c01.y, c01.z), fl_v3(c11.x, c11.y, c11.z), tx);
    return fl_lerp3(c0, c1, ty);
}

// Radiance of the visible sun disc (zero outside it), as both sky models draw it.
FL_HD float3 fl_sky_sun_disc_radiance(float3 d, const FLEnv& env) {
    float3 sdir = fl_norm3(fl_v3(env.sun_x, env.sun_y, env.sun_z));
    float cos_g = fl_clampf(fl_dot3(d, sdir), -1.0f, 1.0f);
    float cos_max = cosf(0.5f * fmaxf(env.sun_ang_diam, 1e-4f));
    if (env.sun_disc == 0 || d.z <= -0.02f || cos_g < cos_max) return fl_v3(0.0f, 0.0f, 0.0f);
    float omega = fmaxf(2.0f * FL_PI * (1.0f - cos_max), 1e-9f);
    float3 beam = fl_sky_sun_beam_irradiance(env);
    // Smooth limb darkening near sun edge
    float edge = fl_clampf((cos_g - cos_max) / fmaxf(1.0f - cos_max, 1e-9f), 0.0f, 1.0f);
    float limb = 0.85f + 0.225f * sqrtf(edge);
    return fl_scale3(beam, limb / omega);
}

// Sky radiance from the baked table when present, else from the analytic model passed in.
#define FL_SKY_FROM_TABLE_OR(model_call)                                                          \
    if (env.sky_table != nullptr) {                                                               \
        float3 d_ = fl_norm3(dir);                                                                \
        float3 L_ = fl_scale3(fl_eval_sky_table(d_, env), env.sky_intensity * env.intensity);     \
        if (include_sun_disc) L_ = fl_add3(L_, fl_sky_sun_disc_radiance(d_, env));                \
        return fl_max3(L_, 0.0f);                                                                 \
    }                                                                                             \
    return model_call;

FL_HD float3 fl_eval_physical_sky_model(float3 dir, const FLEnv& env, bool include_sun_disc);

// Evaluate physical sky radiance (excluding sun disc if include_sun_disc == false)
FL_HD float3 fl_eval_physical_sky(float3 dir, const FLEnv& env, bool include_sun_disc) {
    FL_SKY_FROM_TABLE_OR(fl_eval_physical_sky_model(dir, env, include_sun_disc))
}

// Analytic fit to Blender's sky, used when no baked table applies.
FL_HD float3 fl_eval_physical_sky_model(float3 dir, const FLEnv& env, bool include_sun_disc) {
    float3 d = fl_norm3(dir);
    float3 sdir = fl_norm3(fl_v3(env.sun_x, env.sun_y, env.sun_z));
    float mu = d.z;
    float mu_pos = fmaxf(mu, 0.0f);
    float mu_s = sdir.z;

    float turb = fl_clampf(env.turbidity, 1.0f, 10.0f);
    float turb_m = 0.45f + 0.25f * turb; // ~1.0 at turbidity=2.2
    float h_soft = 0.008f;
    float m_view = 1.0f / (mu_pos + h_soft);
    float m_sun = 1.0f / (fmaxf(mu_s, 0.0f) + h_soft);

    float cos_g = fl_clampf(fl_dot3(d, sdir), -1.0f, 1.0f);
    float g = 0.80557f;
    float phase_r = 0.75f * (1.0f + cos_g * cos_g);
    float denom_m = fmaxf(1.0f + g * g - 2.0f * g * cos_g, 1e-4f);
    float phase_m = (1.0f - g * g) / (denom_m * sqrtf(denom_m));

    float3 r_rgb = fl_v3(1.05235f, 2.25565f, 4.79912f);
    float m_ext = 1.83139f * turb_m;
    float m_scat = 0.22572f * turb_m;
    float tau_s = 0.03180f;

    float3 tau_tot = fl_v3(
        (r_rgb.x + m_ext) * tau_s,
        (r_rgb.y + m_ext) * tau_s,
        (r_rgb.z + m_ext) * tau_s
    );
    float3 sun_trans = fl_v3(
        expf(-tau_tot.x * m_sun),
        expf(-tau_tot.y * m_sun),
        expf(-tau_tot.z * m_sun)
    );
    float3 view_trans = fl_v3(
        expf(-tau_tot.x * m_view),
        expf(-tau_tot.y * m_view),
        expf(-tau_tot.z * m_view)
    );

    float3 scat = fl_v3(
        r_rgb.x * phase_r + m_scat * phase_m,
        r_rgb.y * phase_r + m_scat * phase_m,
        r_rgb.z * phase_r + m_scat * phase_m
    );
    float3 L_ss = fl_v3(
        sun_trans.x * scat.x * (1.0f - view_trans.x) / fmaxf(tau_tot.x, 1e-4f),
        sun_trans.y * scat.y * (1.0f - view_trans.y) / fmaxf(tau_tot.y, 1e-4f),
        sun_trans.z * scat.z * (1.0f - view_trans.z) / fmaxf(tau_tot.z, 1e-4f)
    );

    float sun_vis = powf(fmaxf(mu_s, 0.002f), 0.20f);
    float3 ms_rgb = fl_v3(0.23188f, 0.81253f, 2.64834f);
    float horiz_fac = 1.0f + 0.57250f * powf(fmaxf(1.0f - mu_pos, 0.0f), 1.5f);
    float3 L_ms = fl_v3(
        ms_rgb.x * sun_vis * (1.0f - 0.5f * view_trans.x) * horiz_fac,
        ms_rgb.y * sun_vis * (1.0f - 0.5f * view_trans.y) * horiz_fac,
        ms_rgb.z * sun_vis * (1.0f - 0.5f * view_trans.z) * horiz_fac
    );

    float3 tint = fl_lerp3(
        fl_v3(env.horiz_r, env.horiz_g, env.horiz_b),
        fl_v3(env.zenith_r, env.zenith_g, env.zenith_b),
        powf(mu_pos, 0.55f)
    );
    float3 L_above = fl_mul3(fl_add3(L_ss, L_ms), tint);

    float3 L_sky = L_above;
    if (mu < 0.0f) {
        // Atmospheric limb radiance decays with rational power law below horizon
        float limb_decay = 1.0f / powf(1.0f + 91.68959f * (-mu), 1.55373f);
        float3 g_alb = fl_v3(env.ground_r, env.ground_g, env.ground_b);
        float3 L_ground = fl_v3(
            g_alb.x * (0.04f + 0.14f * sun_trans.x * fmaxf(mu_s, 0.0f) + 0.02f * ms_rgb.x * sun_vis),
            g_alb.y * (0.06f + 0.14f * sun_trans.y * fmaxf(mu_s, 0.0f) + 0.02f * ms_rgb.y * sun_vis),
            g_alb.z * (0.10f + 0.14f * sun_trans.z * fmaxf(mu_s, 0.0f) + 0.02f * ms_rgb.z * sun_vis)
        );
        L_sky = fl_lerp3(L_ground, L_above, limb_decay);
    }

    L_sky = fl_scale3(L_sky, env.sky_intensity * env.intensity);

    if (include_sun_disc && env.sun_disc != 0 && mu > -0.02f) {
        float half_ang = 0.5f * fmaxf(env.sun_ang_diam, 1e-4f);
        float cos_max = cosf(half_ang);
        if (cos_g >= cos_max) {
            float omega = fmaxf(2.0f * FL_PI * (1.0f - cos_max), 1e-9f);
            float3 beam = fl_sky_sun_beam_irradiance(env);
            // Smooth limb darkening near sun edge
            float edge = fl_clampf((cos_g - cos_max) / fmaxf(1.0f - cos_max, 1e-9f), 0.0f, 1.0f);
            float limb = 0.85f + 0.225f * sqrtf(edge);
            L_sky = fl_add3(L_sky, fl_scale3(beam, limb / omega));
        }
    }
    return fl_max3(L_sky, 0.0f);
}

FL_HD float3 fl_eval_hdri(float3 dir, const float* env_map, int w, int h, float intensity) {
    if (!env_map || w <= 0 || h <= 0) return fl_v3(0.0f, 0.0f, 0.0f);
    float3 d = fl_norm3(dir);
    // Standard equirectangular Z-up: phi = atan2(y, x), theta = acos(z)
    // Match Blender equirectangular orientation: u in [0,1), v=0 at zenith (+Z)
    float phi = atan2f(d.x, d.y); // 0 at +Y, +pi/2 at +X
    float u = (phi / (2.0f * FL_PI)) + 0.5f;
    u = u - floorf(u);
    float theta = acosf(fl_clampf(d.z, -1.0f, 1.0f));
    float v = fl_clampf(theta / FL_PI, 0.0f, 1.0f);

    float fx = u * w - 0.5f;
    float fy = v * h - 0.5f;
    int x0 = (int)floorf(fx);
    int y0 = (int)floorf(fy);
    float tx = fx - x0;
    float ty = fy - y0;
    int x1 = (x0 + 1) % w;
    x0 = ((x0 % w) + w) % w;
    if (x1 < 0) x1 += w;
    y0 = y0 < 0 ? 0 : (y0 >= h ? h - 1 : y0);
    int y1 = y0 + 1 >= h ? h - 1 : y0 + 1;

    int i00 = (y0 * w + x0) * 3;
    int i10 = (y0 * w + x1) * 3;
    int i01 = (y1 * w + x0) * 3;
    int i11 = (y1 * w + x1) * 3;

    float3 c00 = fl_v3(env_map[i00], env_map[i00 + 1], env_map[i00 + 2]);
    float3 c10 = fl_v3(env_map[i10], env_map[i10 + 1], env_map[i10 + 2]);
    float3 c01 = fl_v3(env_map[i01], env_map[i01 + 1], env_map[i01 + 2]);
    float3 c11 = fl_v3(env_map[i11], env_map[i11 + 1], env_map[i11 + 2]);
    float3 c0 = fl_lerp3(c00, c10, tx);
    float3 c1 = fl_lerp3(c01, c11, tx);
    return fl_scale3(fl_lerp3(c0, c1, ty), intensity);
}

FL_HD float3 fl_eval_env(float3 dir, const FLEnv& env, const float* env_map, bool include_sun_disc) {
    if (env.mode == 1) {
        return fl_eval_physical_sky(dir, env, include_sun_disc);
    } else if (env.mode == 2) {
        return fl_eval_hdri(dir, env_map, env.hdri_width, env.hdri_height, env.intensity);
    } else {
        return fl_scale3(fl_v3(env.col_r, env.col_g, env.col_b), env.intensity);
    }
}

// Blender 5.3-calibrated AgX tonemapper (analytic curve + inset/outset + MHC look)
// look_mode: 0 = "None", 1 = "Medium High Contrast"
FL_HD float fl_agx_curve_1d(float x) {
    // 38-knot piecewise linear interpolation of Blender 5.3 AgX Base neutral tone curve
    // over normalized log2 range [0, 37/56] (above 37/56 is 1.0)
    static const float knots[38] = {
        0.00000f, 0.00446f, 0.00936f, 0.01475f, 0.02071f, 0.02730f, 0.03464f, 0.04282f,
        0.05200f, 0.06232f, 0.07399f, 0.08724f, 0.10235f, 0.11967f, 0.13960f, 0.16263f,
        0.18935f, 0.22041f, 0.25656f, 0.29855f, 0.34701f, 0.40224f, 0.46363f, 0.52807f,
        0.58967f, 0.64648f, 0.69797f, 0.74415f, 0.78531f, 0.82186f, 0.85428f, 0.88304f,
        0.90859f, 0.93131f, 0.95158f, 0.96970f, 0.98595f, 1.00000f
    };
    float u = fl_clampf(x, 0.0f, 1.0f) * 56.0f;
    if (u >= 37.0f) return 1.0f;
    int i = (int)u;
    if (i < 0) i = 0;
    if (i >= 37) return 1.0f;
    float f = u - (float)i;
    return knots[i] + f * (knots[i + 1] - knots[i]);
}

FL_HD float fl_linear_to_srgb_ch(float c) {
    c = fmaxf(c, 0.0f);
    if (c <= 0.0031308f) return 12.92f * c;
    return 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}

FL_HD float3 fl_agx_tonemap_pixel(float3 linear_rgb, float exposure, int look_mode) {
    float exp_scale = exp2f(exposure);
    float3 c = fl_v3(
        fmaxf(linear_rgb.x * exp_scale, 0.0f),
        fmaxf(linear_rgb.y * exp_scale, 0.0f),
        fmaxf(linear_rgb.z * exp_scale, 0.0f)
    );

    // Optional AgX - Medium High Contrast look in AgX Log space
    if (look_mode == 1) {
        // Linear Rec.709 -> AgX Log (Rec.2020 + AgX Log inset)
        float3 log_in = fl_v3(
            0.6656455f * c.x + 0.2564112f * c.y + 0.0779433f * c.z,
            0.1436830f * c.x + 0.7615226f * c.y + 0.0947944f * c.z,
            0.0928034f * c.x + 0.1636869f * c.y + 0.7435097f * c.z
        );
        float3 lg = fl_v3(
            (log2f(fmaxf(log_in.x, 1e-10f)) + 12.47393f) / 25.0f,
            (log2f(fmaxf(log_in.y, 1e-10f)) + 12.47393f) / 25.0f,
            (log2f(fmaxf(log_in.z, 1e-10f)) + 12.47393f) / 25.0f
        );
        // Contrast 1.2 around mid-grey pivot 0.40 (0.18 linear)
        lg.x = 0.40f + 1.2f * (lg.x - 0.40f);
        lg.y = 0.40f + 1.2f * (lg.y - 0.40f);
        lg.z = 0.40f + 1.2f * (lg.z - 0.40f);
        float3 g_lin = fl_v3(
            exp2f(lg.x * 25.0f - 12.47393f),
            exp2f(lg.y * 25.0f - 12.47393f),
            exp2f(lg.z * 25.0f - 12.47393f)
        );
        // Inverse back to Linear Rec.709
        c = fl_v3(
             1.6223828f * g_lin.x - 0.5171342f * g_lin.y - 0.1052486f * g_lin.z,
            -0.2899194f * g_lin.x + 1.4414928f * g_lin.y - 0.1515734f * g_lin.z,
            -0.1386617f * g_lin.x - 0.2528558f * g_lin.y + 1.3915175f * g_lin.z
        );
        c = fl_max3(c, 0.0f);
    }

    // Rec.709 -> AgX Inset matrix (row-sum 1, calibrated to Blender 5.3 AgX)
    float3 inset = fl_v3(
        0.7076634f * c.x + 0.1994569f * c.y + 0.0928797f * c.z,
        0.1191592f * c.x + 0.8244793f * c.y + 0.0563615f * c.z,
        0.0758593f * c.x + 0.1292691f * c.y + 0.7948716f * c.z
    );

    float3 lg_in = fl_v3(
        (log2f(fmaxf(inset.x, 1e-10f)) + 12.47393f) / 25.0f,
        (log2f(fmaxf(inset.y, 1e-10f)) + 12.47393f) / 25.0f,
        (log2f(fmaxf(inset.z, 1e-10f)) + 12.47393f) / 25.0f
    );
    float3 curved = fl_v3(
        fl_agx_curve_1d(lg_in.x),
        fl_agx_curve_1d(lg_in.y),
        fl_agx_curve_1d(lg_in.z)
    );

    // Outset matrix in Rec.1886 encoded space
    float3 out_1886 = fl_v3(
        fl_clampf( 1.3408395f * curved.x - 0.1712275f * curved.y - 0.1696120f * curved.z, 0.0f, 1.0f),
        fl_clampf(-0.1543307f * curved.x + 1.1440646f * curved.y + 0.0102661f * curved.z, 0.0f, 1.0f),
        fl_clampf(-0.1416967f * curved.x - 0.1086588f * curved.y + 1.2503555f * curved.z, 0.0f, 1.0f)
    );

    // Rec.1886 (gamma 2.4) -> linear -> sRGB transfer
    float3 out_lin = fl_v3(
        powf(out_1886.x, 2.4f),
        powf(out_1886.y, 2.4f),
        powf(out_1886.z, 2.4f)
    );
    return fl_v3(
        fl_clampf(fl_linear_to_srgb_ch(out_lin.x), 0.0f, 1.0f),
        fl_clampf(fl_linear_to_srgb_ch(out_lin.y), 0.0f, 1.0f),
        fl_clampf(fl_linear_to_srgb_ch(out_lin.z), 0.0f, 1.0f)
    );
}

#endif // FASTLIGHT_RT_SKY_KERNELS_CUH
