#ifndef FASTLIGHT_NEURAL_SKY_V2_CUH
#define FASTLIGHT_NEURAL_SKY_V2_CUH

#include "sky_kernels.cuh"

FL_HD float3 fl_eval_physical_sky_v2_model(float3 dir, const FLEnv& env, bool include_sun_disc);

// Physical sky for the real-time pipeline: the Blender-baked table when the env
// carries one (exact), else the analytic fit below.
FL_HD float3 fl_eval_physical_sky_v2(float3 dir, const FLEnv& env, bool include_sun_disc) {
    FL_SKY_FROM_TABLE_OR(fl_eval_physical_sky_v2_model(dir, env, include_sun_disc))
}

// Blender 5.3 ShaderNodeTexSky (MULTIPLE_SCATTERING) calibrated Rayleigh + Mie + Ozone + MS sky model
FL_HD float3 fl_eval_physical_sky_v2_model(float3 dir, const FLEnv& env, bool include_sun_disc) {
    float3 d = fl_norm3(dir);
    float3 sdir = fl_norm3(fl_v3(env.sun_x, env.sun_y, env.sun_z));
    float mu = d.z;
    float mu_pos = fmaxf(mu, 0.0f);
    float mu_s = sdir.z;

    float turb = fl_clampf(env.turbidity, 1.0f, 10.0f);
    float turb_m = 0.45f + 0.25f * turb;

    float m_view = 1.0f / (mu_pos + 0.00306f);
    float m_sun = 1.0f / (fmaxf(mu_s, 0.0f) + 0.03571f);

    float cos_g = fl_clampf(fl_dot3(d, sdir), -1.0f, 1.0f);
    float g = 0.79038f;
    float phase_r = 0.75f * (1.0f + cos_g * cos_g);
    float denom_m = fmaxf(1.0f + g * g - 2.0f * g * cos_g, 1e-4f);
    float phase_m = (1.0f - g * g) / (denom_m * sqrtf(denom_m));

    float3 r_rgb = fl_v3(0.06987f, 0.10501f, 0.21740f);
    float3 oz_rgb = fl_v3(0.21591f, 0.17971f, 0.00010f);
    float m_ext = 0.14823f * turb_m;
    float m_scat = 0.17386f * turb_m;
    float tau_s = 0.02077f;

    float3 tau_view = fl_v3(
        (r_rgb.x + m_ext + oz_rgb.x) * tau_s,
        (r_rgb.y + m_ext + oz_rgb.y) * tau_s,
        (r_rgb.z + m_ext + oz_rgb.z) * tau_s
    );
    float3 tau_sun = fl_v3(
        (r_rgb.x * 59.98490f + m_ext * 0.00019f + oz_rgb.x) * tau_s,
        (r_rgb.y * 59.98490f + m_ext * 0.00019f + oz_rgb.y) * tau_s,
        (r_rgb.z * 59.98490f + m_ext * 0.00019f + oz_rgb.z) * tau_s
    );

    float3 sun_trans = fl_v3(
        expf(-tau_sun.x * m_sun),
        expf(-tau_sun.y * m_sun),
        expf(-tau_sun.z * m_sun)
    );
    float3 view_trans = fl_v3(
        expf(-tau_view.x * m_view),
        expf(-tau_view.y * m_view),
        expf(-tau_view.z * m_view)
    );

    float3 scat = fl_v3(
        r_rgb.x * phase_r + m_scat * phase_m,
        r_rgb.y * phase_r + m_scat * phase_m,
        r_rgb.z * phase_r + m_scat * phase_m
    );
    float3 L_ss = fl_v3(
        sun_trans.x * scat.x * (1.0f - view_trans.x) / fmaxf(tau_view.x, 1e-4f),
        sun_trans.y * scat.y * (1.0f - view_trans.y) / fmaxf(tau_view.y, 1e-4f),
        sun_trans.z * scat.z * (1.0f - view_trans.z) / fmaxf(tau_view.z, 1e-4f)
    );

    float sun_vis = powf(fmaxf(mu_s, 0.005f), 0.62593f);
    float tw_exp = expf(-0.77930f * fmaxf(mu_s, 0.0f));
    float horiz_fac = 1.0f + 4.05978f * powf(fmaxf(1.0f - mu_pos, 0.0f), 1.53570f);
    float3 ms_col = fl_v3(
        (2.02073f * sun_vis + 0.26684f * tw_exp) * horiz_fac,
        (3.72597f * sun_vis + 0.04919f * tw_exp) * horiz_fac,
        (5.25763f * sun_vis + 0.00010f * tw_exp) * horiz_fac
    );

    float3 tint = fl_lerp3(
        fl_v3(env.horiz_r, env.horiz_g, env.horiz_b),
        fl_v3(env.zenith_r, env.zenith_g, env.zenith_b),
        powf(mu_pos, 0.55f)
    );
    float3 L_above = fl_mul3(fl_add3(L_ss, ms_col), tint);

    float3 L_sky = L_above;
    if (mu < 0.0f) {
        float limb_decay = 1.0f / powf(1.0f + 599.92473f * (-mu), 1.02797f);
        float3 g_alb = fl_v3(env.ground_r, env.ground_g, env.ground_b);
        float3 L_ground = fl_v3(
            g_alb.x * (0.04f + 0.14f * sun_trans.x * fmaxf(mu_s, 0.0f) + 0.02f * 0.23f * sun_vis),
            g_alb.y * (0.06f + 0.14f * sun_trans.y * fmaxf(mu_s, 0.0f) + 0.02f * 0.81f * sun_vis),
            g_alb.z * (0.10f + 0.14f * sun_trans.z * fmaxf(mu_s, 0.0f) + 0.02f * 2.65f * sun_vis)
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
            float edge = fl_clampf((cos_g - cos_max) / fmaxf(1.0f - cos_max, 1e-9f), 0.0f, 1.0f);
            float limb = 0.85f + 0.225f * sqrtf(edge);
            L_sky = fl_add3(L_sky, fl_scale3(beam, limb / omega));
        }
    }
    return fl_max3(L_sky, 0.0f);
}

FL_HD float3 fl_eval_env_v2(float3 dir, const FLEnv& env, const float* env_map, bool include_sun_disc) {
    if (env.mode == 1) {
        return fl_eval_physical_sky_v2(dir, env, include_sun_disc);
    } else if (env.mode == 2) {
        return fl_eval_hdri(dir, env_map, env.hdri_width, env.hdri_height, env.intensity);
    } else {
        return fl_scale3(fl_v3(env.col_r, env.col_g, env.col_b), env.intensity);
    }
}

#endif // FASTLIGHT_NEURAL_SKY_V2_CUH
