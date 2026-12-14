# FastLight 2

**[Interactive Research Viewer](outputs/research/index.html)** · **[Research Preview Findings](PREVIEW.md)** · **[Original Study (v1)](RESULTS.md)** · **[Windows Launcher](FastLight.cmd)**

An interactive, unbiased-by-construction **neural global illumination** research renderer built from scratch for Windows and NVIDIA CUDA. FastLight 2 combines custom NVRTC CUDA path-tracing kernels, warp-level FP16 Tensor Core (`wmma`) MLP inference, CUDA-graphed online training, bidirectional light-vertex connections, and a learned two-stream spatial control-variate mixture — running locally with reproducible benchmarks, statistical bias tests, and offline comparison viewers.

---

## Visual Showcase

### Four Benchmark Rooms (512 × 512, 64-frame progressive capture)

| Diffuse | Cool Light (Dynamic) | Glossy | Hidden Light (Baffle) |
| :---: | :---: | :---: | :---: |
| ![Diffuse progressive render](outputs/research/progressive/diffuse.png) | ![Dynamic cool-light progressive render](outputs/research/progressive/dynamic.png) | ![Glossy progressive render](outputs/research/progressive/glossy.png) | ![Hidden-light progressive render](outputs/research/progressive/hidden.png) |
| `relMSE 4.75e-5 · FLIP 0.0108` | `relMSE 3.68e-5 · FLIP 0.0101` | `relMSE 1.54e-4 · FLIP 0.0163` | `relMSE 7.59e-4 · FLIP 0.0338` |

### Single-Frame Quality at 512 × 512, 8 spp (Glossy Room)

| Path Tracing (`pt`, 8 spp) | FastLight 2 (`preview`, 8 spp) | Learned Independent Weight | 65,536 spp Reference |
| :---: | :---: | :---: | :---: |
| ![Glossy path tracing 8 spp](outputs/research/detail/glossy/pt-8/last.png) | ![Glossy FastLight 2 preview 8 spp](outputs/research/detail/glossy/preview-8/last.png) | ![Glossy learned independent weight map](outputs/research/progressive/glossy-weight.png) | ![Glossy 65536 spp reference](outputs/research/detail/glossy/reference.png) |
| `relMSE 0.2805 · FLIP 0.1074` | `relMSE 0.00745 · FLIP 0.0675` | `Blue = 0 (filtered) → Gold = 1 (raw)` | Ground truth |

---

## Headline Results

All measurements ran locally on an **8 GB NVIDIA RTX 4060** (Windows, CUDA Toolkit 13.2, PyTorch 2.14.1+cu130) with all camera, light, shadow, bounce, and training rays counted. Full methodology, confidence intervals, and caveats are documented in [PREVIEW.md](PREVIEW.md) and [RESULTS.md](RESULTS.md).

### FastLight 1 → FastLight 2 (128 × 128, 8 spp, single-frame averages)

FastLight 2 delivers a **5.9–7.4× whole-renderer speedup** and **5–15× lower relMSE** than the original FastLight 1 prototype at fixed primary sample count ([full comparison CSV](outputs/research/comparison/results.csv)):

| Scene | Frame Time (v1 → v2) | Rays / px (v1 → v2) | relMSE (v1 → v2) | LDR-FLIP (v1 → v2) |
| --- | ---: | ---: | ---: | ---: |
| Diffuse | 26.06 → **4.42 ms** | 90.1 → **74.6** | 0.03070 → **0.00569** | 0.06735 → **0.05636** |
| Light change | 25.53 → **3.66 ms** | 90.1 → **74.7** | 0.02776 → **0.00465** | 0.06475 → **0.05333** |
| Glossy | 25.25 → **4.26 ms** | 92.6 → **78.3** | 0.27189 → **0.01846** | 0.10224 → **0.07726** |
| Hidden light | 25.48 → **3.46 ms** | 91.2 → **67.6** | 0.77265 → **0.08910** | 0.19382 → **0.14980** |

### Sustained 512 × 512 Performance (~30 ms Frame Budget)

Measured under the sustained timing protocol ([sustained CSV](outputs/research/sustained/results.csv), 3 fresh runs, frames 17–24 averaged, targets `relMSE ≤ 0.02`, `FLIP ≤ 0.10`, `mean ≤ 33.33 ms`):

| Scene | Preview spp | Mean ms | Rays / px | relMSE | FLIP | Meets Both Image Targets |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| Diffuse | 8 | 29.69 | 74.55 | 0.00282 | 0.0495 | Yes |
| Light change | 12 | 32.87 | 109.80 | 0.00146 | 0.0403 | Yes |
| Glossy | 6 | 30.30 | 60.31 | 0.01073 | 0.0750 | Yes |
| Hidden light | 8 | 29.53 | 67.25 | 0.04606 | 0.1356 | No |

### What Learning Contributed (100 Paired Seeds per Scene)

Holding camera, light, and continuation random streams identical at 128 × 128, 8 spp ([validation summary](outputs/research/validation/summary.json)):

| Scene | vs Fixed Spatial Filter | vs Uniform Mixture | vs No Physics Loss | Signed Bias (95% Welch CI) |
| --- | ---: | ---: | ---: | ---: |
| Diffuse | **−2.75%** | **−4.86%** | −0.28% | `+0.000039 [−0.000066, +0.000145]` |
| Light change | +2.10% | −0.57% | −0.05% | `+0.000071 [−0.000099, +0.000242]` |
| Glossy | **−5.85%** | **−6.17%** | −0.13% | `−0.000038 [−0.000151, +0.000076]` |
| Hidden light | **−6.01%** | **−7.41%** | −0.50% | `−0.000114 [−0.000326, +0.000098]` |

**Honest takeaways:**
- All four global signed-bias intervals include zero against four independent 65,536 spp reference replicates.
- The largest error reductions come from **bidirectional light-vertex connections** and **two-stream spatial difference sharing**.
- Learned per-pixel mixture weights significantly improve relMSE on all three static rooms at equal ray count, while a **non-neural fixed spatial filter remains very competitive** at equal wall time (where avoiding neural overhead buys extra samples) and immediately after sudden lighting changes.
- A state-of-the-art ranking against external production renderers remains unverified; see [PREVIEW.md](PREVIEW.md) for full caveats.

---

## Architecture

### FastLight 2 Pipeline (`probe.cu`, `connections.cuh`, `mixture.cuh`, `probe.py`)

1. **Bidirectional Light-Vertex Pool & MIS Connections ([connections.cuh](connections.cuh))**
   Traces a pool of cosine-emitted light vertices from the area emitter and connects camera vertices using weighted reservoir sampling (12 candidates on the first bounce, 4 on deeper bounces) with complementary surface-area balance MIS weights `pC / (pC + M · pL)`.
2. **Warp-Fused FP16 Tensor Core MLP & Exact Directional Control ([probe.cu](probe.cu))**
   A compact 2-hidden-layer (`16 → 64 → 64 → 64`, 9,216 weights, bias-free) MLP executes inline on Tensor Cores via `nvcuda::wmma` (16 pixels per warp). Each primary-hit query outputs 16 RGB values over equal-area cells of the first BRDF draw's uniform sampling square; its exact analytical integral is their arithmetic mean, eliminating separate integral rays.
3. **Unbiased Two-Stream Spatial Mixture ([mixture.cuh](mixture.cuh))**
   Generates two fresh streams targeting the same image: independent scrambles (`A`) and cross-pixel shared random numbers (`B`). For any geometry-dependent spatial kernel `K`, `B + K(A − B)` preserves expectation conditional on previous frames. Six spatial kernels of varying radius/orientation plus raw `A` and `B` form 8 candidates blended by neural softmax weights using only primary geometry and previous-frame weights — zero radiance history is blurred into the output.
4. **Previous-Frame-Only CUDA-Graphed Online Training ([probe.py](probe.py))**
   Reuses the first independent path from the *preceding* frame (zero extra training rays) to run three fused Adam updates (`batch = 2,048`) inside a captured CUDA graph, combining path regression, a stopped-gradient rendering-equation residual, and normalized variance minimization across the 8 mixture candidates.

### Original FastLight 1 Estimator (`transport.cu`, `engine.py`, `flatland.py`)

Preserved in full for direct comparison and ablation:
- **2D Flatland ([flatland.py](flatland.py)):** 64 diffuse boundary segments, exact crossed-string form factors, and linear radiosity reference to isolate exact control-variate variance reduction.
- **3D Analytic Renderer ([transport.cu](transport.cu), [engine.py](engine.py)):** Open room, three spheres, optional baffle, Lambertian + normalized Phong BSDFs, Russian roulette (`0.75` after bounce 3), and simplified spatiotemporal ReSTIR DI at primary hits.
- **Four Baseline Arms:**

| Method | Indirect Transport |
| --- | --- |
| `pt` · Baseline A | Full Monte Carlo path continuations |
| `nrc` · Baseline B | Path tail replaced by self-trained neural cache (biased) |
| `cv` | Control-variate corrected cache (`direct + mean_A(W Q) + mean_B(W (F − Q))`), no physics loss |
| `physics` | Corrected cache + stochastic semi-gradient rendering-equation residual loss |

---

## Quick Start

### Prerequisites

- **OS:** Windows 10/11
- **GPU:** NVIDIA CUDA-capable GPU (tested on 8 GB RTX 4060)
- **Toolchain:** NVIDIA driver, **CUDA Toolkit 13.x** (including NVRTC and headers under `CUDA_PATH/include`), and [uv](https://docs.astral.sh/uv/)
- No Visual Studio C++ build tools, Blender, or external cloud accounts are required for the default backend. `flatland.py` alone runs on CPU PyTorch, NumPy, and SciPy.

### Setup & Interactive Desktop Preview

```powershell
# 1. Create the project-local Python 3.12 environment (.venv) and verify CUDA
./setup.ps1

# 2. Launch the interactive GPU preview (or double-click FastLight.cmd)
./FastLight.cmd
```

- **First launch** compiles the CUDA kernels via CuPy/NVRTC and captures the training CUDA graph before displaying the first frame.
- Default mode is **Research preview** at 512 × 512, 4 spp from random weights.
- Switch between **Progressive** (averages signed linear frames), **Current frame** (single unaveraged estimate), and **Independent weight** (visualizes the learned weight on the unshared stream from blue `0` to gold `1`).
- **Move light** toggles warm/cool emitters while retaining network weights and optimizer state; **Restart** resets seeds and training state; **Use pretrained weights** loads the H4 checkpoint (`outputs/pretrain/pretrained.pt`) for the v1 neural methods.
- **Save PNG and linear RGB** exports tone-mapped previews, signed float arrays, and metadata to `outputs/captures`.
- Open the offline comparison viewers directly in any browser: [FastLight 2 Research Viewer](outputs/research/index.html) or [Original v1 Benchmark Viewer](outputs/bench/index.html).

---

## Repository Structure

| Area | Files | Purpose |
| --- | --- | --- |
| **CUDA Kernels** | [transport.cu](transport.cu), [connections.cuh](connections.cuh), [probe.cu](probe.cu), [mixture.cuh](mixture.cuh) | Scene intersection, BSDFs, ReSTIR DI, light-vertex pool & MIS connections, FP16 WMMA MLP, and 8-candidate spatial mixture |
| **Core Renderers** | [probe.py](probe.py), [engine.py](engine.py), [metrics.py](metrics.py), [flatland.py](flatland.py) | FastLight 2 CUDA-graphed learner/renderer, v1 PyTorch/CuPy renderer, relMSE/FLIP/bias metrics, and 2D exact radiosity testbed |
| **Interactive UI & Reports** | [live.py](live.py), [FastLight.cmd](FastLight.cmd), [research.html](research.html), [viewer.html](viewer.html), [research_report.py](research_report.py), [report.py](report.py) | Tkinter GPU desktop preview and self-contained offline HTML comparison viewers |
| **FastLight 2 Studies** | [study.py](study.py), [time_study.py](time_study.py), [showcase.py](showcase.py), [explore.py](explore.py), [relight_study.py](relight_study.py) | Frozen ablation/validation protocols, sustained equal-time calibration, progressive renders, architecture sweeps, and the paired light-change study |
| **Original v1 Studies** | [fastlight.py](fastlight.py), [matched.py](matched.py), [bias.py](bias.py), [paired.py](paired.py), [pretrain.py](pretrain.py), [validate_mitsuba.py](validate_mitsuba.py) | Grid benchmarks, equal-time calibration, 100-seed bias/paired tests, H4 pretraining, and independent Mitsuba 3 cross-check |
| **Tests & Verification** | [test_preview.py](test_preview.py), [test_fastlight.py](test_fastlight.py), [test_relight.py](test_relight.py), [check_live.py](check_live.py), [check_research.py](check_research.py), [check_viewer.py](check_viewer.py), [package_preview.py](package_preview.py) | Tensor Core numerical agreement, unbiasedness, state isolation, UI smoke tests, and release verification |
| **Curated Results** | [PREVIEW.md](PREVIEW.md), [RESULTS.md](RESULTS.md), `outputs/research/`, `outputs/bench/`, `outputs/mitsuba/` | Full write-ups, interactive HTML viewers, renders, trial CSVs, summary JSONs, and H4 pretrained weights (raw `.npy`/`.npz` buffers excluded from git) |

---

## Reproducing the Benchmarks

All commands run from the repository root using `.venv`. Commands reuse output directories by name, so pass a new `--name` to preserve recorded results.

### FastLight 2 Research Preview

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
& $py relight_study.py
```

### Original v1 Study

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py flatland.py
& $py fastlight.py render --scenes dynamic --spp 4 --save-frames --name light-test
& $py fastlight.py reference
& $py validate_mitsuba.py --spp 4096
& $py fastlight.py sweep --repeats 2
& $py fastlight.py bench --repeats 3 --name bench-repeat
& $py matched.py --name matched-repeat
& $py bias.py --runs 100 --name bias-repeat
& $py bias.py --method cv --runs 100 --name ablation-repeat
& $py paired.py --physics outputs/bias-repeat --cv outputs/ablation-repeat
& $py pretrain.py --runs 8 --name pretrain-repeat
```

**Measurement conventions:**
- **Ray accounting:** Every camera, light-pool, shadow, continuation, and training ray is counted. `spp` is primary samples per pixel, not total work.
- **Timing:** Synchronized GPU wall time covering tracing, connections, inference (CUDA events), training updates, and reductions; excludes compilation, graph capture, CPU readback, scoring, disk I/O, and GUI work.
- **Metrics:** `relMSE = mean((I − R)² / (R² + 0.01))` on unclipped signed linear RGB. LDR-FLIP and PNG exports clip negative values before Reinhard tone mapping and sRGB transfer.
- **Scope:** Fixed-camera procedural Cornell-style rooms with one rectangular emitter; Mitsuba 3 cross-check ([outputs/mitsuba/check.json](outputs/mitsuba/check.json)) validates the diffuse reference independently (`relMSE 0.000215` excluding exact wall-junction diagonals).

---

## What's Next (Looking at SOTA)

FastLight 2's controlled ablations reveal exactly where the current architecture already wins — and where the gap to modern real-time neural rendering SOTA (2025–2026) lives. Each direction below directly targets an empirically measured bottleneck in this repo:

### 1. Multi-Bounce Neural Two-Level Monte Carlo & Richer Encodings (NIRC)
- **Current bottleneck:** FastLight 2's 16-cell piecewise-constant directional control operates only at the primary hit and uses a tiny 16-input MLP (`16 → 64 → 64 → 64`). At aligned Sobol counts every cell is hit equally (so the control cancels), and 16 flat cells cannot resolve sharp glossy highlights or multi-bounce indirect lighting.
- **SOTA direction:** Follow [Neural Two-Level Monte Carlo Real-Time Rendering (NIRC, Eurographics 2025)](https://www.mishok43.com/nirc/) by splitting the shading integral into a fast neural incident radiance cache integral plus an unbiased residual error integral across deeper bounces. Pair multi-resolution hash encodings (à la Instant-NGP / `tiny-cuda-nn`) with directional encodings (spherical harmonics, spherical Gaussians, or parametric lobe mixtures) so the cache resolves glossy transport and indirect occlusion without introducing NRC-style truncation bias.

### 2. Noise-Aware Image-Space Control Variates (IICV)
- **Current bottleneck:** In the 100-seed paired validation, learned softmax weights over 8 fixed-footprint difference filters beat the non-neural fixed filter by 2.8–6.0% on static rooms at equal ray count, yet the fixed filter still wins on 3 of 4 rooms at equal 30 ms wall time because it spends zero compute on neural inference/training.
- **SOTA direction:** Adopt [Imperfect Image-Space Control Variates (IICV, SIGGRAPH Asia 2025)](https://cglab.gist.ac.kr/siga25iicv/), which treats neighboring pixel estimates as noisy control variates and analytically accounts for uncertainty in their estimated expectations when solving for per-pixel control coefficients. Combining variance-aware closed-form / lightweight adaptive weights with two-stream spatial sharing could capture or exceed the current neural mixture gains at a fraction of the compute cost.

### 3. Spatiotemporal Bidirectional Resampling & Closed-Loop Path Guiding (ReSTIR BDPT / ReSTIR-PG)
- **Current bottleneck:** The **hidden-light baffle room** remains the hardest failure case (`relMSE 0.046` at ~30 ms, missing the `0.02` target), because single-vertex light-pool connections (`connections.cuh`) lack temporal reuse and multi-bounce light-subpath resampling. Meanwhile, our experimental directional guiding head in [probe.py](probe.py) sometimes increased variance and had to be disabled.
- **SOTA direction:** Upgrade the light-vertex pool to full spatiotemporal Generalized RIS with hybrid shift mapping and specialized hidden-light / caustic reservoirs following [ReSTIR BDPT (SIGGRAPH 2025)](https://research.nvidia.com/labs/rtr/publication/hedstrom2025restir/) and ReSTIR PT. Close the loop between resampled paths and online directional guiding (as in ReSTIR-PG / production path guiding) so accepted high-contribution paths fit lightweight spatial-directional distributions rather than relying on noisy raw single-frame targets.

### 4. Shader-Native Neural Execution via Cooperative Vectors & Slang
- **Current bottleneck:** FastLight 2 uses a custom CUDA `nvcuda::wmma` inference kernel ([probe.cu](probe.cu)) bridged back to PyTorch for CUDA-graphed Adam updates, costing ~2.0–3.2 ms per 512 × 512 frame plus Python/CuPy dispatch overhead.
- **SOTA direction:** Move both neural inference and compact online updates directly into modern graphics/ray-tracing shaders using hardware **Cooperative Vectors** (NVIDIA OptiX 9 `optixCoopVec`, Vulkan `VK_NV_cooperative_vector`, DirectX Linear Algebra) and portable differentiable shading languages like [Slang](https://shader-slang.org/). Fusing neural evaluation directly into wavefront path-tracing kernels removes launch boundaries and memory round-trips, directly addressing the equal-time gap against non-neural filters.

### 5. Faster Adaptation to Dynamic Lighting & Camera Motion
- **Status:** The light-change part is now addressed for renderer-signalled changes by the opt-in `Settings(change_reset=True)`. On 100 held-out paired seeds it removes the post-switch deficit against the fixed filter, and it lowers relMSE by 1.3–4.1% against the plain preview on 14 of the 16 frames after a switch ([findings](PREVIEW.md#adapting-to-a-light-change-change_reset-opt-in)). Camera motion and change detection from the image remain open.
- **Current bottleneck:** After an abrupt lighting switch, FastLight 2's learned mixture weights temporarily lagged behind the fixed spatial filter (`+2.10%` relMSE in the 100-seed paired test) because the previous-frame running mean used as a variance-loss baseline takes several frames to catch up.
- **SOTA direction:** Add change-point / residual-spike detection to instantaneously reset the running baseline and boost learning rates on disocclusions or light transients, and extend the H4 pretraining experiment ([pretrain.py](pretrain.py)) toward latent-conditioned or meta-learned initializations that generalize across lighting and camera motion.

### 6. Arbitrary Meshes, Multi-Light Transport & Shared SOTA Benchmarks
- **Current bottleneck:** FastLight currently traces four analytic procedural rooms with a fixed camera and one rectangular emitter; no head-to-head run against published Falcor/OptiX implementations has been performed yet.
- **SOTA direction:** Integrate hardware-accelerated ray tracing (OptiX / Vulkan Ray Query / Falcor) over standard open scenes (Bistro, Sponza, Staircase, Veach Ajar) with textured triangle meshes, dielectrics/caustics, many dynamic lights, and moving cameras. Benchmark apples-to-apples against open reference implementations (such as [NIRC in Falcor](https://github.com/Mishok43/NIRCPython), ReSTIR PT/BDPT, and modern spatiotemporal denoisers) while adding temporal stability metrics (temporal FLIP / flicker) and strict p95/p99 frame-time reporting.

---

## References

- Bitterli et al., *Spatiotemporal Reservoir Resampling for Real-Time Ray Tracing with Dynamic Direct Lighting (ReSTIR)*, SIGGRAPH 2020 — [NVIDIA Research](https://research.nvidia.com/labs/rtr/publication/bitterli2020spatiotemporal/)
- Müller et al., *Neural Control Variates*, SIGGRAPH 2020 — [NVIDIA Research](https://research.nvidia.com/labs/rtr/publication/muller2020ncv/)
- Müller et al., *Real-Time Neural Radiance Caching for Path Tracing*, SIGGRAPH 2021 — [NVIDIA Research](https://research.nvidia.com/publication/2021-06_real-time-neural-radiance-caching-path-tracing)
- Hadadan et al., *Neural Radiosity*, SIGGRAPH Asia 2021 — [ACM TOG](https://doi.org/10.1145/3478513.3480569)
- Dereviannykh et al., *Neural Two-Level Monte Carlo Real-Time Rendering (NIRC)*, Eurographics 2025 — [Project Page](https://www.mishok43.com/nirc/) · [Falcor Code](https://github.com/Mishok43/NIRCPython)
- Yang & Moon, *Imperfect Image-Space Control Variates for Monte Carlo Rendering (IICV)*, SIGGRAPH Asia 2025 — [Project Page](https://cglab.gist.ac.kr/siga25iicv/)
- Hedström et al., *ReSTIR BDPT: Bidirectional Path Tracing with Caustics*, SIGGRAPH 2025 — [NVIDIA Research](https://research.nvidia.com/labs/rtr/publication/hedstrom2025restir/)
