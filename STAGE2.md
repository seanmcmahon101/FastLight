# Stage 2 status: real-time lighting model

Stage 2 meets every target in the spec at a single shipping configuration, measured the same way for speed and quality. The setup is an RTX 4060 Laptop GPU (8 GB) on Windows 11, with Cycles references from Blender 5.3.

**Shipping configuration:** 1 sample per pixel and online NIRC training every 4th frame (`NeuralConfig` defaults: `spp=1`, `online_train_interval=4`). The pretrained checkpoint is `models/pretrained_nirc.pt`.

## Results

### Quality

Each scene is scored after 56 frames, by comparing the last frame with the Cycles reference at the same resolution (`eval_metrics --res {720p,1080p} --spp 1 --online-train-interval 4`).

| | Target | 720p | 1080p |
|---|---|---|---|
| Mean FLIP | ≤ 0.15 | 0.132 | 0.130 |
| Mean SSIM | ≥ 0.88 | 0.936 | 0.936 |
| Mean PSNR | ≥ 26 dB | 28.3 | 28.8 |

| FLIP per scene | 720p | 1080p |
|---|---|---|
| scene1 (sunlit interior) | 0.123 | 0.118 |
| scene2 (dusk, lamps) | 0.146 | 0.145 |
| scene3 (golden hour) | 0.127 | 0.128 |

### Frame time

`bench_hero --spp 1 --online-train-interval 4`, 8 warm-up frames then 32 timed frames.

| Mean / p95 ms | scene1 | scene2 | scene3 |
|---|---|---|---|
| 720p | 15.8 / 16.7 | 19.5 / 20.3 | 11.6 / 12.6 |
| 1080p | 28.4 / 29.3 | 32.0 / 33.1 | 20.2 / 21.0 |

The target is a mean ≤ 33.33 ms. The worst case, 1080p scene2, has 1.3 ms of headroom. On this laptop that margin depends on GPU temperature: a run taken straight after another bench was 2–3 ms slower in every stage.

Peak PyTorch memory is 1.1 GB at 720p and 2.4 GB at 1080p, against a VRAM target of ≤ 4.5 GB.

### Motion test

The motion test runs at 720p with 1 spp and 36 frames (`eval_metrics --motion-test`).

| | Target | scene1 | scene2 | scene3 |
|---|---|---|---|---|
| NaN/Inf | 0 | 0 | 0 | 0 |
| Outlier pixels | < 0.5% | 0.002% | 0.062% | 0.186% |
| Warped L1 | ≤ 0.08 | 0.0038 | 0.0043 | 0.0072 |
| Temporal FLIP | ≤ 0.12 | 0.023 | 0.024 | 0.024 |
| Static ΔL | ≤ 0.03 | 0.0018 | 0.0026 | 0.0018 |

## What changed since the first Stage 2 build

The first build, measured the same way, was 37–43 ms per frame at 1080p and scored a mean FLIP of 0.160 at 720p with 2 spp. Most of that error was in the low-frequency lighting. When a frame's low frequencies were swapped for Cycles' own, FLIP dropped to 0.05–0.07.

- **The display transform is Blender's own AgX.** `blender_tools/bake_agx_lut.py` pushes a 97³ grid through Blender's OCIO AgX for each look and stores it in `fastlight_rt/data/agx_lut.npz`. The CPU tonemapper (`fastlight_rt/agx.py`) and the GPU tonemap kernel both look it up tetrahedrally. Applied to the Cycles linear references, it reproduces Blender's PNGs to FLIP 0.010–0.012; the old analytic fit managed 0.03–0.10.
- **The sky is Blender's own.** `blender_tools/bake_sky.py` renders the world through a Cycles panoramic camera and measures the sun disc's irradiance. The bake is stored in the exported scene (`EnvDesc.sky_bake`), and `export_scene.py` now runs it for every physical sky. Visible sky now matches Cycles to 0.2%, where the analytic model was 10–30% off in colour, and the scene3 sun is no longer 8–25% too dim. The bake holds while the sun keeps its elevation: turning the sun's azimuth rotates the bake with it, and moving its elevation falls back to the analytic model. This step alone cut mean FLIP from 0.159 to 0.135.
- **The BVH uses a binned-SAH build** for scenes up to 65,536 triangles, in the same node layout as the LBVH, which is still used above that size. GI tracing time roughly halved.
- **NIRC inference runs in persistent 16-warp blocks** and loads the input tile once per layer: 5.9 ms became 3.5 ms at 1080p, with bit-identical output. The secondary (bounce) query is fused with its shading, which saves 265 MB.
- **Each online training step is one captured CUDA graph.** A step was 0.8 ms of GPU work but 6 ms of wall time, spent on about 435 separate kernel launches and two host syncs. Fixed-size batches with per-sample weights replace boolean compaction, so the step can be captured. It now takes 0.86 ms, and the frame-time spike on training frames is gone (1080p p95 went from 37.8 ms to 33.1 ms). The weights it learns match the eager step to within 4×10⁻⁷.

## Reproduce

Git doesn't hold the hero scenes' `.blend` files, the exported scenes (`scenes/exported/`, about 150 MB) or the linear references (`*.npy`). To regenerate them, run the two scripts below. The first builds and exports the scenes, which includes the sky bake. The second renders the Cycles references.

```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --python scenes/generate_hero_scenes.py
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --python scenes/render_cycles_refs.py
```

```powershell
$env:CUPY_CACHE_DIR = "C:\FastLight\.cuda"
python -m pytest test_fastlight.py test_preview.py test_relight.py tests/
python -m fastlight_neural.eval_metrics --all-scenes --motion-test --res 720p --spp 1 --online-train-interval 4 --out-dir outputs/stage2_eval/720p
python -m fastlight_neural.eval_metrics --all-scenes --res 1080p --spp 1 --online-train-interval 4 --out-dir outputs/stage2_eval/1080p
python -m fastlight_neural.bench_hero --res 720p 1080p --spp 1 --online-train-interval 4
```

To refresh the baked data after changing Blender or a scene:

```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --factory-startup --python blender_tools/bake_agx_lut.py
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background scenes/scene3_golden_hour.blend --python blender_tools/bake_sky.py -- --scene-dir scenes/exported/scene3
```

## Open issues

- **For unseen scenes, the Stage 2 targets hold only from random weights, and only just.** The shipping checkpoint `models/pretrained_nirc.pt` was pretrained on the three hero scenes, so the results above are train-on-test. `models/pretrained_nirc_heldout.pt` was pretrained only on ten separate scenes from `scenes/generate_training_scenes.py`, and it misses the FLIP target at both resolutions: mean FLIP is 0.157 at 720p and 0.158 at 1080p, against ≤ 0.15. SSIM (0.924) still passes. PSNR (26.2–26.3 dB) passes only just. The held-out checkpoint is also worse than starting from random weights (0.149 / 0.148). It helps scene1 (0.164 against 0.184 at 720p), but it hurts scene2 and scene3. Its frame-1 FLIP beats random weights in every scene, but after 56 frames of online training it ends behind them. From random weights, the hero scenes are unseen by definition, and mean FLIP is 0.149 at 720p and 0.148 at 1080p: inside the target by 0.001–0.002, with scene1 alone at 0.184 / 0.165. SSIM and PSNR pass with margin. Frame 1 is much worse from random weights, though: a mean FLIP of 0.41 against 0.32 from the held-out checkpoint.

  | 720p | Mean FLIP | SSIM | PSNR | scene1 FLIP | scene2 FLIP | scene3 FLIP | Frame-1 FLIP (s1 / s2 / s3) |
  |---|---|---|---|---|---|---|---|
  | Held-out pretraining | 0.157 | 0.924 | 26.2 | 0.164 | 0.165 | 0.142 | 0.326 / 0.378 / 0.263 |
  | Hero pretraining (train-on-test) | 0.132 | 0.936 | 28.3 | 0.123 | 0.146 | 0.127 | 0.239 / 0.308 / 0.223 |
  | Random weights | 0.149 | 0.930 | 27.1 | 0.184 | 0.136 | 0.127 | 0.532 / 0.418 / 0.272 |

  | 1080p | Mean FLIP | SSIM | PSNR | scene1 FLIP | scene2 FLIP | scene3 FLIP | Frame-1 FLIP (s1 / s2 / s3) |
  |---|---|---|---|---|---|---|---|
  | Held-out pretraining | 0.158 | 0.925 | 26.3 | 0.155 | 0.171 | 0.147 | 0.325 / 0.410 / 0.280 |
  | Hero pretraining (train-on-test) | 0.130 | 0.936 | 28.8 | 0.118 | 0.145 | 0.128 | 0.243 / 0.338 / 0.243 |
  | Random weights | 0.148 | 0.931 | 27.3 | 0.165 | 0.146 | 0.133 | 0.525 / 0.448 / 0.288 |

  Settings: `eval_metrics --all-scenes --spp 1 --online-train-interval 4 --init-weights {models/pretrained_nirc_heldout.pt, models/pretrained_nirc.pt, none}`. The held-out checkpoint used the same pretraining settings as the hero checkpoint, fixed before any eval: `colab_pretrain.py --scenes-dir scenes/training --out models/pretrained_nirc_heldout.pt --epochs 12 --steps-per-scene 60 --batch-paths 4096 --augment-prob 0.25 --seed 42`, 57 s on the RTX 4060. To rebuild the training scenes (about 45 s, 510 MB, ignored by git), run `blender --background --python scenes/generate_training_scenes.py`; add `-- --preview` to get Cycles previews in `scenes/training/previews/`.

  The result holds on a validation split that never touches the hero scenes. The network was pretrained with the same settings on seven training scenes and scored on the other three. Those three are `t05_galley_kitchen`, `t08_desert_ruins` and `t09_rooftop_twilight`, with Cycles references at 512 spp made by `render_cycles_refs.render_scene_refs`. Before the run, the rule was fixed: whichever start scored the lowest validation FLIP would be the one carried to the hero scenes.

  | Validation, 720p | Mean FLIP | kitchen | desert | rooftop | Frame-1 FLIP (k / d / r) |
  |---|---|---|---|---|---|
  | Random weights | 0.112 | 0.165 | 0.083 | 0.089 | 0.528 / 0.135 / 0.181 |
  | Pretrained network only, hash table reset to its random init | 0.121 | 0.191 | 0.083 | 0.089 | 0.314 / 0.133 / 0.146 |
  | Full pretrained checkpoint | 0.128 | 0.211 | 0.085 | 0.089 | 0.317 / 0.133 / 0.143 |

  Random weights win, so the hero numbers to quote for unseen scenes are the random-weight rows above; the hash-table-reset variant was not run on the hero scenes. The pretrained hash table explains about half the loss. Its entries average 0.107 in magnitude, against 0.0005 at initialisation, and they are keyed to other scenes' bounding boxes. The other half comes from the pretrained network weights themselves. Both pretrained starts win frame 1 and lose by frame 56, mostly in the sunlit kitchen. With this pretraining recipe, pretraining buys a faster first frame at the cost of the converged image. Until a pretraining recipe beats random weights on this validation split, unseen scenes should start from random weights (`--init-weights none`) or accept the worse converged image.
- **The speed margin is thin.** Scene2 at 1080p leaves 1.3 ms of headroom. The biggest remaining costs there are GI tracing (8 ms), ReSTIR DI candidate generation (4 ms), À-Trous filtering (3.4 ms) and NIRC inference (3.5 ms).
- **Remaining error is in glossy reflections and dusk shadows.** Glossy metal reflections are softer than in Cycles, and scene2 stays closest to the FLIP limit.
