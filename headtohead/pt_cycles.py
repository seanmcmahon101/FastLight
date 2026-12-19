"""Diagnostics: FastLight's offline path tracer with the reference's Cycles light-path rules.

pt_floor.py runs FastLight's path tracer with a plain total-bounce cap. The Cycles
reference (blender_common.py) uses max_bounces 8, diffuse_bounces 4, glossy_bounces 4 and
sample_clamp_indirect 20. Cycles adds 1 to each bounce limit and multiplies the indirect
clamp by 3 internally (Integrator::device_update). A path that has made max_diffuse (5)
diffuse scatters, max_glossy (5) glossy scatters or max_bounce (9) scatters in all still
collects emission at its next vertex, then ends. Every light contribution found after at
least one scatter is scaled so its RGB sum is at most 60 (film_clamp_light).

This script patches those rules into a copy of the path-tracer kernel source at import
time (FastLight's own files are not changed) and renders the static view, to check that
FastLight's scene model plus these rules reproduces the reference. Not part of any scored
run.

Usage: python headtohead/pt_cycles.py --scenes t01 t06 --out C:/FastLightRef/h2h/diag [--spp 1024] [--ms] [--dd] [--sf] [--fg]
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fastlight_rt.renderer as R  # noqa: E402

MAX_DIFFUSE = 5  # diffuse_bounces 4, +1 inside Cycles
MAX_GLOSSY = 5  # glossy_bounces 4, +1
MAX_TRANSMISSION = 7  # transmission_bounces 6, +1
MAX_BOUNCE = 9  # max_bounces 8, +1
CLAMP_INDIRECT = 60.0  # sample_clamp_indirect 20, x3 (RGB sum)


def _patch(src: str) -> str:
    def rep(old: str, new: str) -> None:
        nonlocal src
        assert src.count(old) == 1, old[:60]
        src = src.replace(old, new)

    # Clamp as film_clamp_light does: light sampling (film_write_direct_light, shadow_path.bounce) from
    # vertex x1 on; emission and background hits (film_write_surface_emission/background, path.bounce - 1)
    # from vertex x2 on, so a BSDF-sampled lamp hit from the primary vertex counts as direct light.
    rep(
        "extern \"C\" __global__ void fl_pathtrace_chunk_kernel(",
        "#define FL_CY_ADD(Lacc, c, first) do { float3 _c = (c); if (bounce >= (first)) { float _s = fabsf(_c.x) + fabsf(_c.y) + fabsf(_c.z); "
        f"if (_s > {CLAMP_INDIRECT:.1f}f) _c = fl_scale3(_c, {CLAMP_INDIRECT:.1f}f / _s); }} Lacc = fl_add3(Lacc, _c); }} while (0)\n"
        "extern \"C\" __global__ void fl_pathtrace_chunk_kernel(",
    )
    body_start = src.index("for (int bounce = 0; bounce <= max_bounces; ++bounce) {")
    head, body = src[:body_start], src[body_start:]
    # Route every `L = fl_add3(L, X);` inside the bounce loop through the clamp.
    import re

    n = 0
    nee_start = body.index("if (bounce == max_bounces) break;")

    def sub(m: re.Match) -> str:
        nonlocal n
        n += 1
        first = 2 if m.start() < nee_start else 1
        return f"FL_CY_ADD(L, {m.group(1)}, {first});"

    body = re.sub(r"L = fl_add3\(L, (fl_mul3\(throughput, .*?\))\);(?=\s*\n)", sub, body)
    assert n >= 8, n
    src = head + body
    rep(
        "        bool last_was_delta = true;\n",
        "        bool last_was_delta = true;\n        int n_diff = 0, n_gloss = 0, n_trans = 0; bool term_next = false;\n",
    )
    rep("            if (bounce == max_bounces) break;", "            if (bounce == max_bounces || term_next) break;")
    # Filter Glossy (no-op unless fl_filter_glossy_enable, --fg): blur closures by the path's min_ray_pdf.
    rep("        bool last_was_delta = true;\n        int n_diff", "        bool last_was_delta = true;\n        float cy_min_pdf = 1e30f;\n        int n_diff")
    rep(
        "            float3 shadow_orig = fl_offset_ray(surf.pos, surf.geom_n, 1.0f);\n",
        "            fl_blur_glossy(surf, cy_min_pdf);\n            float3 shadow_orig = fl_offset_ray(surf.pos, surf.geom_n, 1.0f);\n",
    )
    rep(
        "            orig = fl_offset_ray(surf.pos, surf.geom_n, is_trans ? -1.0f : 1.0f);\n",
        "            cy_min_pdf = fminf(cy_min_pdf, pdf_bsdf);\n            orig = fl_offset_ray(surf.pos, surf.geom_n, is_trans ? -1.0f : 1.0f);\n",
    )
    rep(
        "            if (!fl_sample_bsdf(surf, wo, rng, wi, weight, pdf_bsdf, is_trans)) {",
        "            int cy_lobe = 2;  // 0 diffuse, 1 glossy, 2 transmission (a Fresnel reflection off glass counts as glossy below)\n"
        "            if (surf.transmission <= 0.01f) { FLRNG rng_peek = rng; float pd_, ps_; fl_bsdf_probs(surf, pd_, ps_);\n"
        "                cy_lobe = (rng_peek.next_f() < pd_) ? 0 : 1; }\n"
        "            if (!fl_sample_bsdf(surf, wo, rng, wi, weight, pdf_bsdf, is_trans)) {",
    )
    rep(
        "            throughput = fl_mul3(throughput, weight);\n",
        "            throughput = fl_mul3(throughput, weight);\n"
        f"            if (cy_lobe == 0 && ++n_diff >= {MAX_DIFFUSE}) term_next = true;\n"
        f"            if (cy_lobe == 2 && !is_trans) cy_lobe = 1;\n"
        f"            if (cy_lobe == 1 && ++n_gloss >= {MAX_GLOSSY}) term_next = true;\n"
        f"            if (cy_lobe == 2 && ++n_trans >= {MAX_TRANSMISSION}) term_next = true;\n",
    )
    return src


R._PT_KERNEL_SRC = _patch(R._PT_KERNEL_SRC)
R._PT_MODULE = None

if __name__ == "__main__":
    import pt_floor

    argv = sys.argv[1:]
    import numpy as np

    one = np.array([1], np.int32)  # kept alive until the copies have completed
    tag = ""
    for opt, name in (("--ms", "fl_ms_enable"), ("--dd", "fl_diel_diff_enable"), ("--sf", "fl_soft_falloff_enable"), ("--fg", "fl_filter_glossy_enable"), ("--dl", "fl_diel_layer_enable")):
        if opt in argv:  # bsdf_kernels.cuh switches: multiscatter GGX, dielectric-only diffuse attenuation
            argv.remove(opt)
            R._get_pt_module().get_global(name).copy_from_host(one.ctypes.data, 4)
            tag += "_" + opt[2:]
    if "--variant" not in argv:
        argv += ["--variant", "pt_cycles" + tag]
    if "--bounces" not in argv:
        argv += ["--bounces", str(MAX_BOUNCE)]
    if "--variant" not in argv:
        argv += ["--variant", "pt_cycles"]
    sys.argv = [sys.argv[0]] + argv
    pt_floor.main()
