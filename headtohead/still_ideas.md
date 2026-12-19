# A new piece for the still camera: ideas, ceiling test, verdict

2026-12-16, round 5, development scenes only (27 scenes, 720p static). No test scene was rendered or inspected.

**Target.** B1 (Cycles + OptiX) at 720p static scores 0.0435 FLIP; FastLight scores 0.0810. This is the only cell where B1 fits the 33.3 ms budget and wins.

**Rules for the idea.** Anything learned must be learned live, per scene, from scratch. It must fit the budget on the RTX 4060 and must not weaken FastLight with a moving camera.

## Five ideas

**1. A self-taught still mode: the renderer trains its own denoiser while the camera is still.**
- *Insight.* A still camera produces an unlimited stream of statistically independent renders of one image. That is exactly the assumption of Noise2Noise, so the renderer can learn a denoiser for this scene and this view while it is being looked at, with no clean data. In still mode FastLight would switch to progressive, unbiased path tracing. A small network would be trained each frame to map one half of the samples to the other half.
- *Ingredient not found in prior work.* Guide buffers (albedo, normal) show geometry and texture but not lighting, so denoisers blur shadows and glossy detail. Choi et al. name this as the weakness. FastLight already learns a radiance field live, and querying it at the first hit would give a noise-free lighting guide. The training target stays an unbiased half-buffer, so the guide's bias cannot leak into the result.
- *Why it should close the gap.* B1 wins by converging. FastLight's own path tracer fits about 64 samples per pixel into the budget, against B1's 15–48.
- *Cost.* About 8 ms per frame for training and inference; the rest goes to path samples.
- *Prior work.* Noise2Noise (Lehtinen et al. 2018). Self-supervised post-correction (Back et al. 2022), which is per image and offline. Online neural denoising with cross-regression (Choi et al., SIGGRAPH Asia 2024), which trains online with no pretraining. The live self-supervised denoiser itself is therefore not new; the cache guide is.
- *Failure modes.*
  - A network trained from scratch over 56 frames may underfit.
  - The cache guide may be too blurry to help.
  - Motion history is cold when the camera starts moving.

**2. Live correction of the real-time image.**
- *Insight.* FastLight has two estimators with complementary errors: the real-time image (low variance, biased) and its path tracer (unbiased, noisy). A network trained live on sparse path-traced targets would learn, per scene, where to trust which. The same network could keep running in motion.
- *Prior work.* Back et al. 2022 does this per image, offline. Deep Combiner (Back et al. 2020) is pretrained.
- *Failure mode.* If the real-time image's errors are structured rather than noise, a learned corrector cannot see them.

**3. A world-space denoising field.** Accumulate what the still view learns in a hash grid over surfaces, so it survives into motion.
- *Prior work.* Neural radiance caching (Müller et al. 2021).
- *Failure mode.* The result blurs at the grid's resolution.

**4. Error-driven ray budgeting.** Learn, live, where visible error sits and spend rays there.
- *Prior work.* Adaptive sampling; NTAS (pretrained).
- *Failure mode.* A modest ceiling.

**5. Neural control variates.** Use the cache as a control variate with a learned integral.
- *Prior work.* Müller et al. 2020.
- *Failure mode.* High cost per frame.

**Chosen: idea 1.**

## Ceiling test

- FastLight's own path tracer was run with Cycles' path rules, the round-4 model flags and Cycles' Blackman-Harris 1.5 px film filter.
- The number of samples per pixel came from each scene's measured time per sample on the RTX 4060, with 8 ms per frame reserved for the network.
- Intel OIDN 2.5 (high quality, with albedo and normal) stood in for a perfect learned denoiser. It is pretrained, so it is used only as a measuring instrument, never as the method.
- Everything was tone-mapped with FastLight's AgX and scored against the references (Cycles at 512 spp with OIDN).

| 27 development scenes, 720p static | FLIP |
|---|---|
| FastLight today | 0.0810 |
| Idea 2 ceiling: perfect denoiser on today's real-time image | 0.0809 |
| Idea 1 ceiling: path tracing at budget (29–139 spp, mean 64) + perfect denoiser | 0.0564 |
| FastLight's converged image (512 spp + OIDN) | 0.0534 |
| **B1, the target** | **0.0435** |
| Cycles' own converged image, same denoiser, same guides | 0.0222 |

**Verdict: drop idea 1 as a route to beating B1.**
- Its ceiling (0.0564) is above the target.
- It would still beat today's FastLight in 25 of 27 scenes and cut static error by 30%.
- Idea 2 has no headroom: denoising today's output changes almost nothing (0.0843 → 0.0809 on the linear image), so its errors are structured, not noise.
- Ideas 3–5 also render FastLight's scene model. They converge to the same image, so their ceiling is 0.0534 at best.

## What actually limits FastLight

Under identical processing, FastLight's converged image scores 0.0534 and Cycles' scores 0.0222. That 0.031 FLIP gap is larger than the whole noise and estimator part of FastLight's error (0.081 → 0.053). It is also nearly as large as B1's total error.

The gap is not a few bad scenes. It appears in all 27:
- median 0.028, minimum 0.011 (u04), maximum 0.088 (t06);
- largest in t06, t04, r06, scene1 and r07.

Three things it is not:
- **A camera offset:** phase correlation puts FastLight's camera within 0.02 px of Cycles'.
- **Film sharpness:** blurring FastLight's image by 0.4–0.8 px does not lower its error.
- **Cycles' indirect clamp:** with clamping removed from FastLight's tracer, the big-gap scenes (scene1, t04, r06) do not change, and the mean gets worse (0.0564 → 0.0610, mostly fireflies in t06).

What it is: smooth, spatially varying brightness bias.
- Averaged over the whole image, brightness matches Cycles within 1–2% on scene1, t08 and u02.
- Locally it does not. Codex measured 40×40-pixel blocks; the 10th–90th percentile of FastLight/Cycles is 1.00–1.06 on scene1, 1.02–1.11 on t04, 0.86–1.00 on t06 and 1.01–1.09 on r06.
- **Oracle test.** I rescaled FastLight's denoised budget image by the reference's blurred brightness over its own (σ = 24 px, so only regional brightness changes). That alone takes it from 0.0564 to 0.0407, below B1's 0.0435, and it then beats B1 in 16 of 27 scenes. At σ = 12 px it scores 0.0365.
- The oracle reads the reference, so it is a diagnostic only. It says the missing piece is regional brightness, not detail.
- Codex's ranked suspects, from reading the code:
  1. The structure of the Principled BSDF: FastLight blends metallic and dielectric F0 before Schlick and uses a fitted directional albedo, while Cycles builds separate closures (`bsdf_kernels.cuh:42–49, 88–95, 239–242, 358–367`).
  2. Normal-map handling at grazing angles: on t06 the shading normals disagree by more than 3° on about 11% of pixels (`bsdf_kernels.cuh:185–200, 480–482`).

So the premise that "lighting and materials are already close" is true on average across the image, but not region by region at the precision B1's score demands.

Independent review: Codex (`gpt-6.3-astra`, read-only) found no implementation error that would make FastLight's ceiling look worse than it is. It re-derived the path-tracer patch, the film filter (σ 0.4188 px per axis against 0.4155 analytic) and the static camera. It noted:
- OIDN's `cleanAux` setting with unfiltered guides; tested, and it makes no difference (0.0564 against 0.0566).
- That 0.031 is a difference between two scores, not an additive error term.

Its advice was to set the live denoiser aside until the bias is addressed, not to declare the idea dead.

## What it would take

To beat B1, two pieces are needed together:
1. **Removing the regional brightness bias.** This is engineering: the BSDF's structure and normal-map handling, checked against Cycles' passes, which are already rendered for all 27 scenes, and FastLight's per-light splits for 11 of them. It is not a new idea, but the oracle says it is worth about 0.016 FLIP.
2. **Idea 1.** Once the bias is gone, its ceiling is about 0.041 or lower, below B1. It would win if the denoiser trained live gets close to OIDN.

Neither piece is enough alone: idea 1 by itself tops out at 0.0564, and the bias fix alone leaves today's real-time estimator, whose own error is about 0.025 above path tracing plus a good denoiser.

Scripts: `C:/FastLightRef/h2h/r5/tools/ptdn_test.py`, `ceiling.py`, `cyfloor.py`; OIDN binding `fastlight_rt/oidn.py`. Logs: `C:/FastLightRef/h2h/r5/ceiling/`.
