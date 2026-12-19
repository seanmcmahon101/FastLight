# FastLight 3 · frozen evaluation plan

This is a prospective local evaluation. It is not an independently registered trial. This file defines the test before scoring the held-out gallery. The split, recipe, checkpoint rule, methods, metrics and example selection are fixed here. All results, including regressions, belong in the release.

## Question

Can a single-frame reconstruction from two RGB path ensembles reduce relative squared error compared with the official SIGGRAPH Asia 2025 [IICV implementation](https://github.com/CGLab-GIST/imperfect-cv/tree/7db1b4a9fd9d84706b92309c20de848ccb5bfa4f) on the very same paths? No normals, depth, albedo, temporal history or per-scene optimization are supplied to the gallery models. A lower relative error is not by itself evidence for perceptual superiority, absence of bias or an overall state-of-the-art ranking.

## Split

All archives come from the [Mitsuba 3 gallery](https://mitsuba.readthedocs.io/en/latest/src/gallery.html). Archive hashes are in gallery.json. Names refer to the archives, not a collection of random crops of a single room.

* Fit on bathroom, classroom, cornell-box, veach-mis, house, lamp, glass-of-water, lego and coffee.
* Develop on staircase2 and living-room-3. Use the built-in analytic rooms for preview engineering only.
* Test on veach-bidir, veach-ajar, bathroom2, bedroom, dining-room, kitchen, living-room, living-room-2 and staircase. Report all nine.
* Early experiments also used teapot-full. An archive audit found that its Mesh003.obj and veach-ajar's Mesh000.obj were identical. Every evaluated model is retrained from scratch without teapot-full. No gallery test images or scores were used to select a checkpoint. Pretraining of third-party products is outside this audit.

## Data

Use the GPU surface tracer in capture.py. It uses Mitsuba for geometry, emitters, sampling, BSDFs and intersections. Pinhole sampling with uniform jitter and a box pixel response, RGB, no participating media, next-event estimation and power MIS. Limit path depth to the smaller of eight and the XML default. The long image side is 512. Round dimensions to a multiple of four. Record nonfinite paths and replace them with zero. Stop on a large invalid count. Retain the same light-transport target for every method and reference. This is a surface rendering study, not an attempt to reproduce the gallery thumbnails.

**Primary** · 12 trials per test scene. Master seed 20261219. A is a mean over 96 independent paths, stored as four 24-sample subimages. Each of twelve B images averages eight paths with random dimensions shared across pixels. C is a further independent 96 paths used only in the full independent-path controls. A and B together cost 192 camera samples per pixel. Each reference is the average of two separately seeded 16,384 spp buffers. Generate in blocks of eight.

**Secondary** · Repeat the protocol at 48 spp with six new trials per scene, 24 independent and twelve pairs of shared paths, master seed 20261220. Use the same 32,768 spp references. Preserve the 192-trained model without tuning it to this sampling budget. Report the compact, mixed-budget model as a separate method at both budgets.

**Runtime** · Benchmark device-resident post-processing at 1280 × 720 on the two public IICV input sets as a systems check. Time each method with its required GPU-ready buffers, a warmed device, repeated synchronized calls and shuffled order. Report median and p95. Include model and logging conventions. Do not include scene rendering, CPU readback or compilation. The IICV examples have no supplied clean linear reference in the repository. Their training-scene names overlap with this project's training scenes. They do not enter the accuracy results.

## Locked contenders

1. FastLight 3 Quality, final 10,000-step refinement after 12,000 initial steps. No checkpoint or per-scene selection. fit_quality.py, seed 97031.
2. [IICV](https://cglab.gist.ac.kr/siga25iicv/) on A, B mean and the twelve B groups, original 7db1b4a CUDA kernels.
3. [IDUW](https://cglab.gist.ac.kr/siga23iduw/) in CRN mode on the four A groups and four groups made by averaging each consecutive triplet of B. Original 7a04d92 CUDA kernels, 15 × 15 window and automatic parameter search.
4. Intel Open Image Denoise, RT CUDA high quality, HDR color only. Separately evaluate the identical two-stream mean and the equal-budget fully independent estimate (A+C)/2. No auxiliary images. Include both corresponding unfiltered means.
5. Two controls trained on the same schedule as Quality. The moments control removes group-to-group alignment between neighbors by zeroing centered signatures, retaining all marginal statistics. The means control uses only A and the B mean with 5 × 5 and 11 × 11 box averages. These are mechanism tests. They are not additional candidates for the primary comparison.
6. FastLight 3 Live, final step 14,000, mixed 8, 48 and 192 spp development data, seed 97031. Exclude the analytic-room smoothing pass.

## Analysis

For each frame measure the project's relative MSE, the mean over all pixel channels of (output − reference)² / (reference² + 0.01) in linear RGB. No clipping at scoring. Average trials within scene first. The primary statistic is the geometric mean of nine paired ratios, Quality divided by IICV. Report the reduction as 100 × (1 − ratio). Give the individual scene scores, number of wins, and 2.5% and 97.5% percentiles of 20,000 paired scene resamples with replacement using NumPy generator seed 93071. This interval describes variation across these scenes. Do not count pixels as independent trials. The preregistered success criterion for this local comparison is an upper endpoint below one.

Use the same summaries for secondary comparisons, including OIDN on full independent PT. Secondary endpoints are exploratory without multiplicity correction. Include LDR-FLIP via metrics.display and metrics.compare, absolute and squared error, mean signed RGB error and the noise floor implied by the two reference halves. Signed error can hide cancellation. Show the first trial of every scene rather than a visually selected seed. Inspect the stability of the main conclusion using each reference half. Keep the two budgets separate.
