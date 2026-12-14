# FastLight results · 14 December 2026

**H1 was not supported in this build.** The physics cache reduced noise relative to ordinary path tracing at the same primary sample count in the diffuse room. Charging for all rays and network work removed the advantage. The standard cache was cheaper, and the plain path tracer could afford many more samples in the same time. This does not settle whether another architecture or implementation could meet H1.

[Browse the renders](outputs/bench/index.html) · [Full grid](outputs/bench/results.csv) · [Calibration and timing](outputs/matched/results.csv) · [Bias](outputs/bias/summary.json)

## What was measured

Windows, RTX 4060 8 GB, PyTorch 2.14.1+cu130, CUDA kernels compiled through CuPy, 128 × 128 pixel centres. All primary trials began with random weights. All scenes used 65,536 spp path-traced references. The lighting change switches from the diffuse reference to a displaced, cooler light at zero-based frame 12.

The provisional targets were relMSE ≤ 0.02, LDR-FLIP ≤ 0.10 and mean frame time ≤ 33.33 ms. The ray goal was a 30% reduction against the standard cache. These are engineering thresholds, not a preregistered protocol. Network size was 3 × 64. A [one-factor sweep](outputs/sweep/results.csv) used two seeds on the diffuse room. The primary benchmark kept the original default settings. These comparisons are exploratory and the selected settings are not claimed to be optimal.

## Cost at the same primary sample count

The [grid](outputs/bench/config.json) covered four scenes, four methods and 1, 4, 16 and 64 primary spp. Each cell used three independent 24-frame runs. The last four frames per run were scored individually and averaged. On the diffuse room at 16 spp the measurements were

| Method | Total rays/px | Frame ms | relMSE | FLIP |
| --- | ---: | ---: | ---: | ---: |
| A · Path tracing | 108.2 | 2.38 | 0.02676 | 0.0633 |
| B · Standard cache | 92.6 | 30.62 | 0.00872 | 0.0752 |
| Corrected cache | 173.3 | 35.29 | 0.01533 | 0.0526 |
| Physics cache | 175.8 | 37.91 | 0.01526 | 0.0525 |

The physics cache spent 25.13 ms on inference and 8.67 ms on training here. Its four independent integral samples per correction cost extra rays and network evaluations. The [budget comparison](outputs/bench/budget.json) reports the lowest measured qualifying ray count in each arm. A missing value means the grid found no qualifying setting. It cannot be interpreted as a saving.

## Near-equal frame time

A [separate calibration](outputs/matched/calibration.csv) chose per-method spp from timing alone, targeting 33.33 ms. Subsequent measurement used three fresh seeds and the last eight frames of each run. The diffuse pair was closely matched to each other, although both exceeded the strict time budget.

| Diffuse room | spp | Mean ms | Rays/px | relMSE | FLIP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard cache | 18 | 35.35 | 103.95 | 0.01019 | 0.0813 |
| Physics cache | 14 | 36.44 | 154.32 | 0.01786 | 0.0556 |

Both cleared the image thresholds. The physics method used about 48% **more** rays at these operating points. The exact minimum spp remains unknown. The plain path tracer reached relMSE 0.00079 and FLIP 0.0174 in 30.62 ms using 550 spp. Actual timings drifted from calibration. Five of the 16 measurements were outside ±10% of the time target. The [raw data](outputs/matched/results.csv) flags them. No exact equal-time claim is made.

## What the physics loss bought

The [paired comparison](outputs/bias/paired.json) reran the 100 seeds per scene at 2 spp with the physics probes disabled. Both arms corrected the cache. The table gives the change when adding the physics term. The intervals use paired differences in relMSE at frame 16, with no adjustment for multiple comparisons.

| Scene | Change in relMSE | 95% interval for absolute difference | Change in total rays |
| --- | ---: | ---: | ---: |
| Diffuse | −1.36% | [−0.00228, −0.00119] | +10.78% |
| Light change | −1.06% | [−0.00142, −0.00100] | +10.79% |
| Glossy | −0.49% | [−0.00701, −0.00367] | +10.51% |
| Hidden light | −0.70% | [−0.03818, −0.00476] | +10.57% |

The loss produced small, measurable improvements. The extra probes cost more rays in every scene. This experiment holds primary sample count fixed, so it does not establish a gain at equal cost.

## Independent error checks

The 2D [Flatland trial](outputs/flatland/summary.json) used an exact discrete reference and 100 starts. Variance fell from 0.28841 for ordinary Monte Carlo to 0.13936 for the corrected cache and 0.13916 with the physics term. The paired 95% interval for the last change was [−0.000246, −0.000163]. The signed bias interval was [−0.00122, 0.00035]. Most of the variance reduction came from using the control.

The 3D bias experiment used 100 independent initialisations per scene, 16 frames each, 2 spp, and the light switch at frame 8. The last individual frame was compared to four independent 65,536 spp reference replicates. The intervals are two-sided Welch intervals for the difference in image-wide mean linear RGB, using renders as the observations and including reference uncertainty. Variance is the mean of per-channel pixel variances across runs.

| Scene | Signed bias | 95% interval | Variance |
| --- | ---: | ---: | ---: |
| Diffuse | +0.000055 | [−0.000041, +0.000150] | 0.00541 |
| Light change | +0.000019 | [−0.000078, +0.000117] | 0.00483 |
| Glossy | +0.000015 | [−0.000224, +0.000254] | 0.03311 |
| Hidden light | −0.000136 | [−0.000797, +0.000525] | 0.21913 |

All four intervals include zero. Opposite errors in different pixels or colours can cancel. This check cannot prove pixelwise unbiasedness. The CUDA reference and estimator share geometry and transport code. As a separate check, a [Mitsuba 3 render](outputs/mitsuba/check.json) of the diffuse room at 4,096 spp gave 0.00153 relMSE and 0.01365 FLIP over the full image. Excluding the two pixel diagonals where rays can hit two walls simultaneously reduced relMSE to 0.000215. The primary metrics include all pixels.

## Secondary observations

- **H2** · After the light changed at 16 spp, the physics cache took 4.33 frames on average to recover, the corrected cache 4.33 and the standard cache 9.33. Recovery means the first of two consecutive frames with both errors within 10% above the method's final four-frame average. Only three repeats were used. Correction itself appears important. This test did not isolate a recovery benefit of the extra loss.
- **H3** · At 16 spp the physics cache had lower relMSE than plain tracing by about 43% in diffuse and 6% in glossy. Against the standard cache its relMSE was higher in all four scenes. The baffle and glossy materials remained difficult. None of this establishes the proposed ray savings across scene types.
- **H4** · [Separate pretraining](outputs/pretrain/results.csv) used 32 two-sphere rooms with varied radius, depth, gloss and lighting, four passes and about 9.17 million offline rays. The test rooms have three spheres and were excluded. Eight paired starts per test room used 2 spp. Warm-up used a common threshold of 110% of the random-start final four-frame mean in each metric, held for two consecutive frames. Dynamic was evaluated with the cool light from frame one. Average frames from random versus pretrained starts were 11.25 vs 1.13 for diffuse, 9.25 vs 1.00 for cool light, 4.75 vs 2.13 for glossy and 10.00 vs 3.88 for hidden light. All runs reached the threshold. One pretrained checkpoint and related rooms limit generalisation.

## Limits

This is a research prototype on one consumer GPU with simple analytic scenes, a centre-sampled camera and a compact ReSTIR DI implementation. Baseline B truncates the path at a neural prediction and can be biased. Physics and corrected runs use stochastic continuation. The PyTorch implementation is inference-bound in many cells. Tiny-cuda-nn, a production renderer, arbitrary meshes, L4/T4 proxies and other consumer cards were not benchmarked. None of the Colab allowance was used.

The offline training variants were added after the primary benchmark. Re-rendering all 16 reference images after the change gave identical diffuse, dynamic and hidden images. The largest glossy-channel difference was 4.77 × 10⁻⁷. Timings should be measured again when changing kernels, hardware or drivers.
