# FastLight 2 · Neural GI research preview

[Launch on Windows](FastLight.cmd) · [Explore the experiments](outputs/research/index.html) · [Original study](RESULTS.md)

**FastLight 2 is much faster than our first implementation. A state-of-the-art ranking remains unverified.** The largest quality improvements came from combining light paths and camera paths and sharing information between pixels. The learned combination improved error at the same ray count on three static scenes. A fixed spatial filter remained competitive, especially when it could afford more samples.

## Use the preview

Double-click **FastLight.cmd** on the configured machine. First launch compiles CUDA code and captures a training graph. Let the first image appear before changing modes. On a fresh Windows installation follow [setup](README.md). The new Tensor Core kernel needs the CUDA Toolkit headers in `CUDA_PATH/include`. The tested system used Windows, CUDA Toolkit 13.2, PyTorch 2.14.1+cu130 and an 8 GB RTX 4060. All work ran locally.

- **Research preview** uses the full neural mixture, camera and light connections and direct light sampling. Start at 512 × 512, 4 samples per pixel. Increase to 8 for glossy surfaces. One sample per pixel disables the two-stream spatial stage.
- **Current frame** shows a single estimate. At low sample counts, correlated paths can cause arcs, streaks and negative values near visibility edges. **Progressive** averages signed radiance before display mapping. It is a different measurement from a single frame.
- **Independent weight** maps one of eight neural weights, from blue at zero to gold at one. This is the weight on the independent image alone. The other seven components also contain independent and/or correlated samples. The first frame uses uniform weights. Saving here includes a separate weight PNG.
- **Move light** retains training state and clears the displayed accumulation. **Restart** resets the optimizer, sampling streams and scene history. The new model always starts from random weights. Original pretrained weights are only compatible with the older network.
- **Fixed spatial filter** removes the network while keeping identical ray generation. **Preview + ReSTIR DI** uses the original direct-light reservoir pass separately. **Incident cache** isolates the directional estimator without light connections, a spatial mixture or a physics penalty. **Sobol path tracing** is the corresponding non-neural sampler.
- The [offline report](outputs/research/index.html) includes three experiments, draggable comparisons, per-pixel relative RMS error, raw measurements, confidence intervals and sustained frame times. Select the 512 px experiment and use **Compare with** to see the separate 512 spp progressive capture or weight map.

## Measurements

### Original vs preview, 128 × 128

[Same-machine rerun](outputs/research/comparison/results.csv) at 8 primary spp, three seeds per method and 24 frames per run. Entries average the last four **individual** frames. Timings include training and inference. Cost includes all camera, light, shadow, bounce and dedicated training rays.

| Scene | Original → preview ms | Original → preview rays/px | Original → preview relMSE | Original → preview FLIP |
| --- | ---: | ---: | ---: | ---: |
| Diffuse | 26.06 → 4.42 | 90.1 → 74.6 | 0.03070 → 0.00569 | 0.06735 → 0.05636 |
| Light change | 25.53 → 3.66 | 90.1 → 74.7 | 0.02776 → 0.00465 | 0.06475 → 0.05333 |
| Glossy | 25.25 → 4.26 | 92.6 → 78.3 | 0.27189 → 0.01846 | 0.10224 → 0.07726 |
| Hidden light | 25.48 → 3.46 | 91.2 → 67.6 | 0.77265 → 0.08910 | 0.19382 → 0.14980 |

This is a whole-renderer speedup of 5.9–7.4× at fixed primary spp. Multiple techniques changed together. The original used a separate training pass, secondary-hit network queries and ReSTIR DI. The preview uses last-frame paths, first-hit inference and fresh randomized direct light samples. The [sampling sweep](outputs/research/grid/results.csv) includes a separate ReSTIR DI variant.

**The original 30% criterion is still unmet.** At the provisional targets of relMSE ≤ 0.02, FLIP ≤ 0.10 and mean frame time ≤ 33.33 ms, the comparison grid of 4, 8 and 16 spp gave the following lowest qualifying ray counts. These are discrete observations. The optimum between settings is unknown.

| Scene | Standard cache B | FastLight 2 |
| --- | ---: | ---: |
| Diffuse | 47.19 | 40.72 |
| Light change | 24.49 | 40.72 |
| Glossy | 92.25 | 78.30 |
| Hidden light | No hit | No hit |

The expanded sweep reaches the hidden-light target at 32 spp. There is no corresponding qualifying B measurement in the comparison grid. Baseline B truncates paths and may exhibit bias. The preview is designed to retain the expected value under the implemented transport model.

### What learning contributed

[100 paired starts per scene](outputs/research/validation/summary.json), 128 × 128, 8 spp, frame 16, light change after frame 8. Four arms use the same camera, light and continuation seeds. The controls use no extra rays. Negative changes indicate lower relMSE in the preview.

| Scene | vs fixed filter | vs uniform mixture | vs no physics loss | Preview signed bias and 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Diffuse | −2.75% | −4.86% | −0.28% | +0.000039 [−0.000066, +0.000145] |
| Light change | +2.10% | −0.57% | −0.05% | +0.000071 [−0.000099, +0.000242] |
| Glossy | −5.85% | −6.17% | −0.13% | −0.000038 [−0.000151, +0.000076] |
| Hidden light | −6.01% | −7.41% | −0.50% | −0.000114 [−0.000326, +0.000098] |

The static-scene improvements over the fixed filter have paired 95% intervals excluding zero. The dynamic result is inconclusive. The extra rendering-equation loss has a small effect. Intervals use whole runs, with no correction for multiple comparisons. Bias uses Welch intervals against four independent 65,536 spp reference replicates. All four intervals include zero. Global signed averages can hide opposing local errors. Neither this test nor an algebraic argument guarantees a numerically perfect implementation.

### Adapting to a light change (`change_reset`, opt-in)

The light-change lag above has a concrete cause. The mixture's variance baseline and the path-variance history are running means at rate `1/min(frame + 1, 32)`, so seven frames after the switch they still mostly describe the old light. On the switch frame, Adam's moments and the cached control variate also still reflect the old light. `Settings(change_reset=True)` acts when the lighting state changes (the scheduled switch or the live **Move light** button). It restarts both running means, zeroes Adam's moments and step counts while keeping the weights, and scales the control-variate coefficient by 0 on the switch frame and 0.5 on the next. Each action depends only on earlier frames. A per-frame constant coefficient keeps `E[ctrl]` equal to its analytic integral, so the estimator stays unbiased. The flag costs no rays and is off by default, so every frozen protocol above reproduces bit-for-bit.

[Light-change study](outputs/research/relight/summary.json) ([per-frame CSV](outputs/research/relight/frames.csv), [`relight_study.py`](relight_study.py)): 100 paired seeds, 128 × 128, 8 spp, light change after frame 8, 24 frames. The ramp values were chosen once, before any search, on exploration seeds 519040–519069. This run uses held-out seeds 730000–730099. Cells show paired relMSE change with 95% intervals. Negative means lower error than the second arm.

| Frames after switch | Preview vs fixed | `change_reset` vs fixed | `change_reset` vs preview |
| ---: | ---: | ---: | ---: |
| +0 | +3.07% [+1.98, +4.16] | −1.14% [−1.86, −0.43] | −4.09% [−4.61, −3.57] |
| +1 | +1.74% [+0.81, +2.67] | −0.77% [−1.54, −0.00] | −2.47% [−2.87, −2.06] |
| +2 | +1.14% [+0.09, +2.20] | +0.97% [−0.14, +2.08] | −0.17% [−0.59, +0.24] |
| +4 | +1.70% [−0.50, +3.90] | +0.35% [−0.69, +1.38] | −1.33% [−2.65, −0.02] |
| +7 (validation frame) | +1.02% [−0.26, +2.31] | −0.80% [−1.32, −0.28] | −1.81% [−2.91, −0.71] |
| +10 | +0.22% [−0.97, +1.41] | −2.34% [−2.81, −1.87] | −2.55% [−3.66, −1.44] |
| +15 | −1.35% [−1.98, −0.72] | −3.79% [−4.21, −3.37] | −2.47% [−3.07, −1.87] |

![Paired relMSE change against the fixed filter after a light switch](outputs/research/relight/relight.svg)

Without the flag, the preview is significantly worse than the fixed filter for the first three frames after the switch. With it, no frame is significantly worse. It is better on the switch frame and from frame +7 on, and it beats the plain preview at every frame except +2 and +3, where the intervals include zero. Signed-bias Welch intervals for all three arms include zero at +0 and +7 (`plus0` and `plus7` in the summary). Caveats: this is one dynamic room with one kind of change (emitter color and position). The change is signalled by the renderer, not detected from the image. Only equal-ray quality was measured; the flag adds no rays, and its only extra work is a few in-place tensor resets.

### Sustained performance at 512 × 512

[Sustained results](outputs/research/sustained/results.csv) · [calibration](outputs/research/sustained/calibration.csv) · [first timing run](outputs/research/timed/results.csv) · [fixed 8 spp](outputs/research/detail/results.csv)

Per-method calibration used timing alone and different seeds from evaluation. The first protocol interleaved image scoring and rendering, and most jobs exceeded the requested time. The sustained protocol warmed for 16 frames per calibration step, used the 75th percentile of 12 timings, and scored after each group of trials. Each measured setting used three fresh 24-frame runs, averaging frames 17–24. Both protocols are retained. GPU scheduling and power states can change times substantially. A mean below budget is not a guarantee on p95 or a desktop FPS claim.

| Scene | Preview spp | ms | rays/px | relMSE | FLIP | Both image targets |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Diffuse | 8 | 29.69 | 74.55 | 0.00282 | 0.0495 | Yes |
| Light change | 12 | 32.87 | 109.80 | 0.00146 | 0.0403 | Yes |
| Glossy | 6 | 30.30 | 60.31 | 0.01073 | 0.0750 | Yes |
| Hidden light | 8 | 29.53 | 67.25 | 0.04606 | 0.1356 | No |

The preview beat ordinary path tracing on both image metrics in these four selected settings. The non-neural fixed filter had lower relMSE in three of four rooms at its own calibrated sample counts. At a fixed 8 spp, the preview took 36.5–44.3 ms in the interleaved run. The [progressive examples](outputs/research/progressive/metrics.json) average 64 subsequent frames at 8 spp after 32 discarded frames. Their error scores should only be compared at that total work.

## Estimator

1. **Trace and connect.** In addition to camera continuations, trace a pool of light vertices from a uniformly sampled emitter with cosine emission. At a camera vertex consider 12 candidates on the first edge and four on deeper edges. A weighted reservoir selects one connection for a visibility ray. The camera and light proposals use complementary balance weights in surface area measure. For camera density pC and light density pL, the camera weight is pC/(pC + M pL). The M proposals share the other weight. The pool, shadow tests and continuations count toward the ray total. Reuse correlates estimates.
2. **Integrate a directional control.** A single neural query at a camera hit produces 16 RGB control values and 16 scalar outputs. Each RGB value covers an equal-area cell in the two uniform *sampling coordinates* of the first BRDF draw, with the lobe choice marginalized. For this piecewise constant learned approximation its integral is the exact arithmetic mean of the cells. The path contribution F is corrected by subtracting 0.85 times the sampled control and adding 0.85 times its integral. No separate cache-integral rays are needed. At some Sobol counts every cell is hit equally and this control cancels exactly.
3. **Combine two fresh streams.** Stream A has independent pixel scrambles. Stream B shares the scramble and continuation random numbers across pixels. Both target the same image. For any geometry-dependent linear filter K, the estimator B + K(A−B) therefore has the same expectation conditional on previous frames. Six kernels of different extent or orientation join A and B to give eight estimators. The network combines them by softmax using only primary geometry, material, scene features and weights from previous frames. ReSTIR DI, when enabled, is added after this stage because past reservoirs can correlate with the learned weights.
4. **Train from the preceding frame.** The first independent path at each pixel supplies a full target and a one-step transport transition. The loss combines path regression, a stopped-gradient rendering-equation residual and an objective for the eight mixture weights. The last term measures normalized squared error against the running mean available *before* the training image. This target affects later weights only. There is no blurring of past radiance into the current output. Three Adam updates of 2,048 examples run in a CUDA graph. Network depth is two hidden layers of 64, with 9,216 weights and no biases. Fused FP16 WMMA inference evaluates 16 pixels per warp. Frame one has no training data and uses a uniform mixture.

The timing split uses synchronized wall time and CUDA events. Cache inference includes the fused network and directional reduction. Spatial reconstruction and application of learned weights are counted under tracing and overhead. Setup, compilation, graph capture, CPU readback, scoring, disk and GUI work are excluded. All images are signed linear RGB before display mapping. See [the original metrics](README.md) for the relMSE denominator and FLIP transfer function.

## Scope and prior work

This is a small, fixed-camera research renderer with one rectangular emitter and four related rooms. The lighting change uses two static light states. The kernels use single-precision intersections, finite visibility tolerances, mixed-precision neural arithmetic and randomized samples. Geometry and reference rendering share transport code. The [independent Mitsuba check](outputs/mitsuba/check.json) covers the diffuse reference only. No claims about arbitrary meshes, real production games, multi-light scenes or independent reproduction of a published renderer follow from these runs.

Relevant research includes [Neural Two-Level Monte Carlo Real-Time Rendering](https://www.mishok43.com/nirc/), [Imperfect Image-Space Control Variates](https://cglab.gist.ac.kr/siga25iicv/), [Neural Radiosity](https://doi.org/10.1145/3478513.3480569) and [ReSTIR BDPT](https://research.nvidia.com/labs/rtr/publication/hedstrom2025restir/). The local incident-cache experiment uses a 16-cell representation and exact integration. The authors' [Falcor implementation](https://github.com/Mishok43/NIRCPython) uses a different renderer and network pipeline. No direct benchmark against their code was run. A defensible SOTA comparison still needs published implementations on shared independent scenes, matched hardware and timing, and temporal artifact evaluation.

## Reproduction

Run from the project root. Commands using existing experiment names replace their generated files. Use a separate copy to preserve this recorded release.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pytest -q
& $py study.py validation
& $py study.py grid
& $py study.py grid --name comparison --arms preview original nrc pt fixed --grid 4 8 16
& $py study.py grid --name detail --size 512 --arms preview fixed pt qmc --grid 8 --repeats 2
& $py time_study.py
& $py time_study.py --sustained --name sustained
& $py showcase.py
& $py research_report.py
```

The distribution includes the report, PNGs, settings, trial CSVs and summary statistics. The workstation also retains the raw linear arrays. Running the measurements regenerates the arrays needed to rebuild the viewer. The development sampler in [probe.py](probe.py) also supports directional guiding and adaptive allocation. These sometimes increased error, so the measured preview leaves them disabled. [study.py](study.py) defines the frozen preview configuration and controls. [probe.cu](probe.cu), [connections.cuh](connections.cuh) and [mixture.cuh](mixture.cuh) contain the new GPU kernels.
