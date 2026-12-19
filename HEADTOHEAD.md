# Head-to-head: FastLight against published real-time GI methods

Status: rounds 1 and 2 complete (2026-12-15); FastLight lost both to B3. Round 3 complete (2026-12-16): FastLight beats B3 in both regimes at both resolutions; B1 (Cycles) is still better at 720p static, the one cell where it fits the budget. See the round-3 caveats. Round 4 complete (2026-12-16): FastLight beats B3 in all four cells by wider margins (14–26% lower FLIP); B1 is still better at 720p static, again the one cell where it fits the budget. See the round-4 caveats. The protocol below was fixed on 2026-12-14, before any comparison was run. Results are added under it without changing it. If the protocol has to change, the change is logged with its reason and time, and earlier results are kept.

## Protocol

**Hardware.** RTX 4060 Laptop GPU (8 GB), Windows 11, with no other GPU work running during timing.

**Budget.** 33.33 ms per frame (30 fps), at 1280 × 720 and 1920 × 1080. Each method uses its best configuration whose mean frame time fits the budget. Frame time is GPU wall time per frame. It excludes one-time setup: compilation, scene load, BVH build, probe baking and graph capture.

**Scenes.**
- Test: the three hero scenes, `scene1`–`scene3`.
- Validation: `t05_galley_kitchen`, `t08_desert_ruins` and `t09_rooftop_twilight` from `scenes/training/`.
- Any tuning of FastLight or of a baseline's settings uses the validation scenes only.
- FastLight's Stage 2 development already used the hero scenes, so FastLight carries some prior leakage on the test set. That counts in its favour.

**Reference.** The existing Cycles references in `scenes/references/` (512 spp, OIDN, AgX Medium High Contrast). Motion references are rendered with the same settings at the motion camera poses.

**Regimes.**
1. **Static.** The camera is fixed. Score frame 56, after 55 earlier frames of accumulation or training.
2. **Motion.** Frames 0–11 are static at the scene camera. In frames 12–35 the camera orbits the point 4 m ahead of it: yaw grows linearly to 0.20 rad and height to +0.10 m. Score frames 19, 27 and 35 against the motion references. Every method sees the same camera sequence and may reuse history only as it would in a live viewport.

**Metrics.** FLIP (LDR, on the AgX sRGB image) is primary, with SSIM and PSNR on the same image. Each result is the mean over the three test scenes, reported for each resolution and regime. For the motion regime, each scene's score is the mean over its three scored frames.

**FastLight setup.** The shipping Stage 2 pipeline starts from random weights (`--init-weights none`). The shipping checkpoint was pretrained on the hero scenes, so it is not used.

**Baselines.**
- **B1, Cycles path tracing with the OptiX AI denoiser** (Blender 5.3). Samples come from the budget, using measured per-sample and denoise times. Static: `56 × (budget − denoise time) / time per sample` samples, accumulated. Motion: `(budget − denoise time) / time per sample` samples per frame, with no reuse across frames, as in the Cycles viewport. Caveat: the reference is also Cycles, so B1 has no material or light-model mismatch.
- **B2, EEVEE** (Blender 5.3) with ray tracing enabled. Samples come from the budget in the same way.
- **B3, official NIRC** (Dereviannykh et al., EG 2025; `github.com/Mishok43/NIRCPython`, Falcor 7), if it builds. Hero scenes are ported to Falcor. It is scored against the Cycles reference and against its own Falcor high-sample image, and both are reported, so porting error can be told apart from method error.

**What "beats" means.** A method beats another in a regime if its mean FLIP over the test scenes is lower at both resolutions. All runs on the test scenes are logged. Each final configuration is run once on the test scenes; there is no picking the best of several test runs.

## Changes to the protocol

- **2026-12-14 21:40, before any baseline or test-scene result: which tone mapper each method is scored with.** Baselines save linear HDR, which is tone-mapped with the same Blender OCIO AgX transform as the references (`headtohead/tonemap_dir.py`). That round trip reproduces the reference PNG exactly. FastLight is scored on its displayed output: its own AgX plus TAA (`*_native.png`). Its linear buffer is taken before TAA, so tone-mapping that buffer with Blender is a different image from the one a user sees. On the validation scenes the Blender-tone-mapped version scored better on FLIP (static 0.108 against 0.112), so this choice is the conservative one. The Blender-tone-mapped FastLight numbers are reported as a secondary row.

- **2026-12-14 21:50, before any test-scene result for this baseline: B3 becomes Falcor's PathTracer + NRD pipeline.** The official NIRC code (`NIRCPython`) builds, but its method is a research notebook (256 × 256, Python + tiny-cuda-nn, offline-style training), not a renderer that can run at equal time at 720p or 1080p. The fork's Falcor PathTracer also crashes in the NRD configuration. B3 is therefore **Falcor 7.0's own `PathTracerNRD` pipeline**: Falcor's PathTracer (NEE + MIS, Russian roulette), NVIDIA NRD ReLAX (diffuse/specular, delta reflection, delta transmission), ModulateIllumination and DLSS, built from upstream `NVIDIAGameWorks/Falcor` 7.0. This is the published real-time path-tracing GI pipeline closest to production use (NRD and DLSS ship in games). Its samples per pixel come from the budget like the other baselines, tuned on the validation scenes only.
  - Light transport matches the reference's settings: 8 total, 4 diffuse, 4 glossy and 6 transmission bounces.
  - The hero scenes are ported from Blender through glTF by `headtohead/falcor_export.py`. Port fixes, all applied to every scene: the sky's sun disc becomes a DistantLight with the same irradiance; point lamps become Falcor PointLights; area lamps become emissive meshes with Cycles' radiance; the environment map is written as Radiance HDR (Falcor misreads Blender's EXRs); glTF metallic and roughness factors are baked into the textures (Falcor ignores them when a texture is present); Falcor's diffuse BRDF is switched from Frostbite to Lambert, as in Blender's Principled BSDF.
  - Area lamps stay visible to camera rays in Falcor, unlike Cycles lamps. This is a known port error.
  - B3 is scored against the Cycles reference (primary) and against Falcor's own 2048-spp image of the ported scene (`falcor_ref`), so porting error can be told apart from method error.

- **2026-12-14 23:20, FastLight development during the run (validation scenes only).** The user asked for FastLight to be improved before the final comparison. Shipping FastLight lost to B3 on the validation scenes (static 0.112 vs 0.086 FLIP), so its configuration was developed further, on `t05`, `t08` and `t09` only. Every change is an opt-in `NeuralConfig` flag whose default reproduces the shipping pipeline. The shipping results stay in the tables as their own row. The changes:
  - `gi_extra_bounce`: the GI path continues from x1 to x2 by BSDF sampling, with MIS-weighted emission and environment and NEE at x2, and the radiance cache is queried at x2 instead of x1. Cache error then reaches the image attenuated by x1's reflectance, and x1 gets the BSDF-sampled half of its MIS for sky and emitters, which it lacked.
  - `mv_at_sample`: bug fix. G-buffer motion vectors were measured from the pixel centre to the jittered sample's previous position, so a still camera produced random sub-pixel motion and blurred the history.
  - `still_camera`, `still_noclamp`, `still_taa=False`, `still_max_hist`: when the view matrix is unchanged since the last frame, temporal history is read at the same pixel, without the neighbourhood clamp, which biases skewed one-sample signals low. A luminance-shift test still resets history on lighting changes.
  - `sample_clamp_indirect` = 60 instead of 20. Stage 2 clamps in demodulated units, where a glossy dielectric's specular signal is about 1/F ≈ 25 times its contribution to the pixel. That made 20 much stricter than Cycles' indirect clamp of 20.
  - `atrous_sym`: the À-trous luminance edge-stop took its tolerance from the centre pixel only, so a dark pixel rejected a sparse bright neighbour while that bright pixel was itself averaged down. The filter lost energy: on `t05` the mean of 96 frames fell from 1.012 of the reference without the filter to 0.972 with it, and a glossy region from 0.92 to 0.78. A tolerance computed from both pixels of each pair (symmetric weights) removes the loss (1.014).
  - `tclamp_diff_motion` = 6 (was 1.75) and `max_hist_diff` = 32 (was 16): the temporal history clamp while the camera moves, in neighbourhood standard deviations of the current one-sample frame. The tight clamp biased skewed signals low. Disocclusion is still caught by the depth, normal and object tests, and lighting changes by the luminance-shift reset.
  - `taa_v2`: TAA with Catmull-Rom history sampling and YCoCg variance clipping (γ = 1.25, blend 0.15 while moving), the usual modern TAA resolve, replacing bilinear history and an RGB min/max clamp.
  - `render_scale`: render at a lower internal resolution and upscale the final image (bicubic, on the GPU, inside the timed frame). Used at 1080p so the configuration above fits the budget there. B3's DLSS Balanced likewise renders at 58% scale.
  - Tried and not adopted (validation): ReSTIR GI off, NIRC loss without Huber (β = 1000), 4 replay bounces, two-stream off, temporal firefly clamp off, counting no reservoir M for rejected reuse samples.
  - FastLight's 1080p configuration is chosen separately from its 720p one, as the budget rule allows.

- **2026-12-15 19:55, after round 1's results: round 2, on new test scenes.** Round 1 is final and its results below stay as they are. FastLight lost it. The user asked for a second round. Round 1's test scenes have now been seen, so they cannot test anything again. Round 2 uses the same protocol with these changes, fixed before any round-2 result:
  - **Round-2 test scenes:** `t01_noon_courtyard`, `t02_overcast_alley`, `t03_office_night`, `t04_gallery_skylight`, `t06_warehouse_night`, `t07_bathroom` and `t10_library_evening` from `scenes/training/`. These are all the scenes in the repository that no renderer configuration has been scored or tuned on. They were NIRC pretraining scenes, but the head-to-head starts FastLight from random weights, so that pretraining is not used. One of them, `t07`, has a Blender area lamp, which B3's port shows to the camera (round 1's known port error). B3 is also reported without `t07`.
  - **Round-2 validation (tuning) scenes:** `t05`, `t08`, `t09` and round 1's test scenes `scene1`–`scene3`.
  - **Baselines are not re-tuned.** B1, B2 and B3 use their round-1 settings. They are run on the new test scenes before FastLight's round-2 development, on an idle GPU, and are not scored until FastLight's final round-2 configuration has been run.
  - **References:** Cycles at 512 spp with OIDN, rendered by `headtohead/render_refs.py` at frame 0 (static) and the three motion frames, at both resolutions.
  - Everything else is unchanged: budget, regimes, metrics, the "beats" rule, and one run of the final configuration on the test scenes.

- **2026-12-15 23:00, FastLight round-2 development (validation scenes only), before any round-2 FastLight test-scene image.** Tuning used the six round-2 validation scenes only. As in round 1, every change is an opt-in `NeuralConfig` flag whose default reproduces shipping FastLight, or a bug fix that does not change shipping output. The code was peer-reviewed by a second model (OpenAI Codex, read-only), which also proposed several of the changes. The changes in the final configuration:
  - `cache_depth=2`, `cache_depth_frac=0.5`: the neural radiance cache's training targets cover a fixed number of further path vertices (a 50/50 blend of 2 and 3) instead of the full Russian-roulette path. With two explicitly traced indirect vertices this approximates the reference's finite transport depth (Cycles `diffuse_bounces=4`, which Cycles applies as 4 + 1 internally). Shipping FastLight trained the cache on up to 6 further vertices, which made sunlit interiors too bright (scene1's left third 12–20% over the reference). Disclosure: FastLight approximates the reference's bounce limit with a learned, shared cache; Russian roulette, clamping and a one-step bootstrapped auxiliary loss mean its effective path-depth distribution differs from Cycles. The setting is fixed across scenes. B3 receives the same four bounce limits as the reference; B1 is the reference renderer.
  - `online_train_interval=1`: train the cache every frame instead of every fourth. The cache starts from random weights, and the motion frames were 5–10% too dark at frame 19. Training cost is inside the timed frame.
  - `match_sky_mis=True`: fixes an energy loss. Below roughness 0.14 direct lighting skips the sky, but GI rays that escaped to the sky were still MIS-weighted against that skipped technique. Found by the peer review. Validation t05 static 0.124 → 0.109. With the flag on, ReSTIR DI reuse also gives zero weight to borrowed sky samples on those pixels; otherwise a sky sample reused from a rougher neighbour would be counted twice (also found by the peer review).
  - `spec_vmv_rough=0.2`, `spec_hist_motion=16`: smooth specular is reprojected with the reflection's virtual motion (the reflected point seen through the mirror) instead of the surface motion, and keeps 16 frames of history while moving.
  - `gi_cap_t_motion=4`, `gi_cap_s_motion=1`: while the camera moves, ReSTIR GI reuses at most M = 4 from the temporal reservoir and M = 1 from each spatial neighbour, which reduces correlated blotches.
  - `still_max_hist=56`, `restir_di_candidates=16`, and `atrous_flat=True` with `atrous_flat_still_only=True` (while the camera is still, the two coarsest À-trous passes relax the normal-map weight on flat coplanar surfaces, with a contrast gate for contact shadows).
  - Bug fix (all configurations): the cache-training kernel read one element past an array when a path reached six bounces. The value was never used, so shipping output is unchanged.
  - Tried and not adopted: a Cycles-style pixel clamp of indirect light (`clamp_indirect_px`), routing lamp diffuse through À-trous (`filter_lamps`), motion history-reset changes (`motion_temporal_flags`), the terminal-emission cache target (`cache_terminal_le`), `cache_depth=3`, `match_guide_mis`, `di_deferred_visibility`, `spec_vmv_mode`, a temporal cap of 8, and 2 samples per pixel.
  - Validation at 720p (mean FLIP, static / motion): shipping FastLight 0.1299 / 0.1620, round-1 FastLight configuration 0.0976 / 0.1062, B3 0.0957 / 0.1040, final round-2 configuration 0.0865 / 0.0960. Default settings still reproduce shipping FastLight (t08 rerun: relative mean difference 8e-9).
  - **Frozen at 23:05, before the run on the test scenes.** Full flag list: `C:/FastLightRef/h2h/r2/F1_cfg.txt`, on top of the round-1 configuration; at 1080p plus `render_scale=0.6667`.
  - 1080p uses `render_scale=0.6667` (1280 × 720 internal, bicubic upscale inside the timed frame). It was chosen with timing-only runs on the round-2 test scenes, whose images are kept in a separate folder (`C:/FastLightRef/h2h/timing_r2`) and were never scored: at 0.75 the heaviest scene (`t10`) took 39.0 ms.
  - Timing note (applies to both rounds): `run_fastlight.py` averages frame times after the first 8 frames. Training during those frames still affects the scored images.

- **2026-12-15 23:55, after round 2's results: round 3, on new test scenes.** Rounds 1 and 2 are final and their results stay as they are. FastLight lost both. The user asked for the work to continue. Every scene in the repository has now been scored at least once, so round 3 needs new scenes. Round 3 uses the same protocol with these changes, fixed before any round-3 scene exists:
  - **Round-3 test scenes:** seven new scenes, `r01`–`r07`, built by a new generator, `scenes/generate_round3_scenes.py`. A second model, OpenAI Codex (`gpt-6.3-astra`), writes it from a brief that fixes only the mix of scenes: three exteriors and four interiors, covering sun, sky only, night with point and spot lamps, emissive panels, and glossy, metallic and textured materials. Claude, which tunes FastLight, does not design the scenes. They use no Blender area lamps, because B3's port shows area lamps to the camera (the known error from rounds 1 and 2).
  - **Camera check:** the generator checks every frame of the shared camera path (`headtohead/camera_path.py`), static and motion. A scene is rejected and rebuilt before any rendering if the camera is within 0.3 m of geometry or the centre of the view is blocked closer than 0.5 m. This catches round 2's `t07` problem, where at frame 35 the camera sat inside the vanity. Claude views one low-sample preview of each new scene only to confirm the camera is valid. No FastLight image of a round-3 test scene is made before the final run, apart from timing-only runs whose images are kept in a separate folder and never scored, as in rounds 1 and 2.
  - **Round-3 development scenes:** all thirteen earlier scenes (`scene1`–`scene3`, `t01`–`t10`). This includes round 2's test scenes, which have now been seen and are treated as development data. The final configuration is chosen by its mean FLIP over all thirteen scenes, a broader set than round 2's six. Round 2's validation lead did not carry over to its test scenes.
  - **Baselines are not re-tuned.** B1, B2 and B3 keep their round-1 settings. They are run on the round-3 test scenes on an idle GPU and are not scored until FastLight's final round-3 configuration has been run.
  - Everything else is unchanged: references (Cycles, 512 spp, OIDN, frames 0, 19, 27 and 35, both resolutions), budget, regimes, metrics, the "beats" rule, and one run of the final configuration on the test scenes.

- **2026-12-16 02:53, FastLight round-3 development (the thirteen development scenes only), before any round-3 FastLight test-scene image.** As before, every change is an opt-in `NeuralConfig` flag whose default reproduces shipping FastLight (t08 rerun with defaults after all changes: relative mean difference 1.2e-8 from the shipping image). The code was peer-reviewed by OpenAI Codex (`gpt-6.3-astra`, read-only), which also found the three energy errors below and suggested the reuse fix and the upsampler's depth test. The diagnosis used a second, offline path tracer: FastLight's own BVH and BSDF code with Cycles' bounce limits and clamp rules (`headtohead/pt_cycles.py`, 512 spp on the development scenes), compared region by region with the references. The round-3 references were rendered while this work ran; FastLight development shared the GPU with them but made no image of a test scene. The changes in the final configuration, on top of round 2's:
  - `ms_ggx=True`: multiple-scattering GGX energy compensation (precomputed directional and average albedo tables, `fastlight_rt/kernels/ggx_ms_table.cuh`), as in Cycles' default multiscatter GGX. Single-scatter GGX loses up to about 60% of a rough metal's reflection.
  - `diel_diffuse=True`: the diffuse lobe is attenuated by the dielectric layer's Fresnel (F0 at most 0.04 per channel) instead of the metallic-mixed Fresnel. Cycles' Principled BSDF puts the dielectric coat only over the diffuse base. FastLight lost about 30% of the diffuse light on t06's partly metallic walls (metallic 0.7); the fix raises it by about 44%. Found by the peer review. Known approximation: non-metals with IOR above 1.5 get slightly too much diffuse (about 4.5% at IOR 1.8).
  - `replay_sun=True`: the paths that train the radiance cache sample the physical sky's sun disc at every vertex. Before, they left the disc out entirely, so the cache missed all sunlight after the first indirect bounce (t01 static FLIP 0.102 → 0.074). Found by the peer review.
  - `sample_clamp_indirect=1000`: Cycles clamps each light contribution's RGB sum at 3 × 20 = 60, while FastLight clamped the accumulated per-channel radiance of a path at 60 in demodulated units. The two are not the same rule. With the clamp lifted, FastLight's brightness on bright indirect lighting is closer to the references (scene2, t06, t07). Found by the peer review.
  - `gi_reuse_fair_m=3`: ReSTIR GI reuse counts no reservoir M for neighbour samples it rejects (normal, direction or Jacobian tests). Counting them biased the result dark. Suggested by the peer review.
  - `gi_cap_t_still=4`, `gi_cap_s_still=2`: while the camera is still, ReSTIR GI reuses at most M = 4 from the temporal reservoir and M = 2 from each spatial neighbour (default 12 and 4; round 2 already capped them at 4 and 1 while moving). Long reuse chains biased smooth indirect light, and the bias carried into the motion frames through the denoiser's history (t03 static 0.094 → 0.081, t04 0.100 → 0.086). One development scene got worse: scene1, a sunlit interior (static 0.103 → 0.124). Caps of 4 and 1 in both states tied on the 13-scene mean (0.0915 / 0.0977) but hurt scene1 more (0.130); 4 and 2 was chosen for that reason.
  - `nirc_lr_decay=0.985`: the cache's learning rate decays more slowly (default 0.97 per frame), because the head-to-head starts the cache from random weights.
  - 1080p only, `taa_upsample=True` with `taau_motion_only=True`: while the camera moves, a temporal upsampler (`fl_taau_kernel`) replaces TAA plus bicubic upscaling. It accumulates the jittered internal samples at the output resolution, with Catmull-Rom history, YCoCg variance clipping and four-tap depth confidence. While the camera is still, the image is TAA plus bicubic as before (both run every frame, inside the timed frame); the upsampler was noisier on fine static texture.
  - Tried and not adopted (13-scene 720p mean FLIP, static / motion, against the configuration it was tested on): a Cycles-style pixel clamp of indirect light, `clamp_indirect_px=60` (0.0980 / 0.1035 vs 0.0949 / 0.1018); TAA history confidence from the denoiser's history length while moving, `taa_hist_conf` (0.0949 / 0.1029 vs 0.0949 / 0.1018); cache loss without the bootstrapped term and with a wider Huber threshold, `nirc_td_weight=0 nirc_huber_beta=64` (0.0930 / 0.1017 vs 0.0939 / 0.1011: better static, worse motion); `sample_clamp_indirect=200` (0.0916 / 0.0983 vs 0.0911 / 0.0981); still caps of 8 and 2 (0.0909 / 0.0989); ReSTIR GI off (0.0971 / 0.1135). At 1080p on ten development scenes: the upsampler in both states (0.1014 / 0.1045, against bicubic 0.1008 / 0.1062), with a longer still-camera window (0.1107 / 0.1042) and with a wider gather (0.1012 / 0.1042).
  - Development results. 720p, mean FLIP over the thirteen scenes (static / motion; t07's degenerate motion frame 35 excluded): B3 0.1059 / 0.1098; round-2 final configuration 0.1046 / 0.1103; final round-3 configuration 0.0911 / 0.0981. 1080p, on the ten development scenes that have B3 1080p images: B3 0.1075 / 0.1084; final configuration 0.0971 / 0.1004. FastLight still loses to B3 on some development scenes: scene1 static, t06 motion, t09 motion.
  - **Frozen at 02:53, before the run on the test scenes (which started at 02:54).** Final configuration: round 2's (round-1 base X plus `C:/FastLightRef/h2h/r2/F1_cfg.txt`) plus `ms_ggx=True diel_diffuse=True replay_sun=True sample_clamp_indirect=1000 nirc_lr_decay=0.985 gi_reuse_fair_m=3 gi_cap_t_still=4 gi_cap_s_still=2`; at 1080p also `render_scale=0.6667 taa_upsample=True taau_motion_only=True`.
  - Timing-only runs on the round-3 test scenes (images in `C:/FastLightRef/h2h/timing_r3`, never viewed or scored): heaviest scene r07 at 29.0 ms (720p) and 30.4 ms (1080p, `render_scale=0.6667`), so the render scale stays at round 2's value.
  - Final peer review (Codex): nothing blocking. It found one launch-argument mismatch in the offline pretraining script `colab_pretrain.py`, which the head-to-head does not use; it is left for later. The GGX table files are new and not yet in git; the run uses the working tree.

- **2026-12-16 12:27, after round 3's results: round 4, on new test scenes.** Rounds 1–3 are final and their results stay as they are. FastLight won round 3, narrowly at 1080p, and B1 is still better at 720p static. The user asked for the work to continue. Round 4 uses the same protocol with these changes, fixed before any round-4 scene exists:
  - **Round-4 test scenes:** seven new scenes, `u01`–`u07`, built by a new generator, `scenes/generate_round4_scenes.py`, written by OpenAI Codex (`gpt-6.3-astra`) from round 3's brief with the same fixed mix (three exteriors, four interiors; sun, sky only, night with lamps, low sun, sky through windows, emissive panels only, dusk mixed), new layouts and materials, and the same camera check. The scene author is a fresh Codex session with no FastLight tuning context; the Codex session that works on FastLight does not design or see the scenes. Claude views one low-sample preview of each new scene only to confirm the camera is valid. No FastLight image of a round-4 test scene is made before the final run, apart from timing-only runs (separate folder, never viewed or scored).
  - **Round-4 development scenes:** all twenty earlier scenes (`scene1`–`scene3`, `t01`–`t10`, `r01`–`r07`). The final configuration is chosen by its mean FLIP over these at 720p, checked at 1080p on the seventeen that have B3 1080p images.
  - **Development method:** several Claude sub-agents work in parallel, each on its own copy of the code and one problem (still-camera convergence, 1080p reconstruction, glossy reflections, lamp-lit scenes, moving-camera quality), with Codex as research partner and reviewer. Changes are merged as opt-in flags, as before, and the shipping-default check is repeated.
  - **Baselines are not re-tuned.** B1, B2 and B3 keep their round-1 settings. They are run on the round-4 test scenes on an idle GPU and are not scored until FastLight's final round-4 configuration has been run.
  - Everything else is unchanged: references (Cycles, 512 spp, OIDN, frames 0, 19, 27 and 35, both resolutions), budget, regimes, metrics, the "beats" rule, and one run of the final configuration on the test scenes.
  - 13:20 progress. The scene author built `u01`–`u07` (all passed the camera check; Claude viewed one preview sheet of frames 0 and 35 to confirm the cameras). B1, B2, B3 and the references for the round-4 scenes were rendered 12:40–13:20 on an otherwise idle GPU; none has been viewed or scored. Disclosure: one development agent ("lamps"), tabulating light types, iterated over the harness's scene list after the round-4 names had been added to it, and printed the light-type counts and environment intensity of `u01`–`u05` from their scene files. It read no geometry, image or reference, stated that it would not use the information, and was stopped soon after (all five agents were stopped by an interruption at about 13:20).
  - 14:28: the swarm was restarted at 13:30 with a sixth agent (FastLight's scene model against Cycles) and stopped again at the user's request at 14:28, with its GPU jobs. No agent finished; their partial notes and code are in `C:/FastLightRef/h2h/r4/agents/` and `C:/FastLightWork/`. FastLight's own code is unchanged since the round-3 freeze, and no FastLight image of a round-4 test scene exists.
  - 19:28, development closed and the final configuration frozen, before any FastLight image of a round-4 test scene was made (apart from timing-only runs). After the stop, Claude continued alone (no agents), with Codex as reviewer.
    - **Merged** from the stopped agents' patches, as opt-in flags (defaults unchanged; the shipping-default check on `t08` still matches, relative difference 1.3e-8):
      - `soft_falloff`: Cycles' soft-falloff point and sphere lamps, Blender 5.3's default.
      - `filter_glossy`: Cycles' Filter Glossy, which widens glossy lobes after a low-pdf bounce.
      - `smooth_diff_frac=0.15`: under smooth, dark dielectrics, which previously took a specular-only shortcut, the GI ray samples the diffuse lobe with probability 0.15, instead of never.
      - `diel_layer`: diffuse under a dielectric coat is scaled by one minus the coat's directional albedo (Karis's fit), in direct, indirect and cached light.
      - Also merged, and not adopted: `di_jacobian`, `clamp_px_sample_only`, `atrous_spec_lo/hi`.
    - **Codex review.** Codex reviewed the merge and flagged three estimator errors: the MIS pdf with `smooth_diff_frac`, the coat factor missing from the cache's diffuse, and Filter Glossy using the guided pdf. All three were fixed and every candidate was re-run. Codex's final review found nothing blocking.
    - **Development scores** (mean FLIP; static / motion):
      - 720p, 20 scenes: round-3 configuration 0.0935 / 0.1032; final 0.0811 / 0.0970. B3 0.1096 / 0.1162; B1 0.0453 / 0.0796, where only static is within budget.
      - 1080p, 17 scenes: 0.0975 / 0.1046 before, 0.0847 / 0.0987 final; B3 0.1066 / 0.1113.
      - Ablations at 720p: without `smooth_diff_frac` 0.0819 / 0.0976; without `soft_falloff` 0.0827 / 0.0974.
    - **Tried and rejected:**
      - A progressive path-traced still mode (over budget; review found bugs).
      - Low-discrepancy jitter and other 1080p reconstruction changes (analysis put real 1080p detail at under 0.001).
      - Several motion and TAA changes (no gain or worse).
      - `smooth_diff_frac=0.3` (0.0810 / 0.0970), a different À-trous specular range, `di_jacobian`, and the film-filter jitter (`jitter_filter=bh`, a Gaussian approximation of Cycles' Blackman-Harris filter; 0.0807 / 0.0969): effectively tied, so not adopted.
    - **Scene-model floor.** On a Colab L4, FastLight's offline path tracer (512 spp, 720p static, 20 development scenes, no denoiser) scores 0.0791 against the references with the round-3 materials and 0.0659 with three of the new flags (`soft_falloff`, `filter_glossy`, `diel_layer`; `smooth_diff_frac` changes only the real-time estimator). Those flags therefore bring FastLight's light and material model closer to Cycles. B1's 0.0453 is well below this undenoised offline result. That result is an empirical diagnostic, not a proven floor, but it suggests that B1 at 720p static will not be beaten in this round.
    - **Timing-only runs** on the round-4 scenes (idle GPU, `C:/FastLightRef/h2h/timing_r4`, not viewed or scored): mean GPU time 16.7–30.5 ms at 720p and 18.0–32.2 ms at 1080p. The tightest case is `u07` 1080p static at 32.24 ms, 1.1 ms under the budget.
    - **Final configuration.** `C:/FastLightRef/h2h/r4/final_720.txt` holds the round-3 configuration plus `soft_falloff=True filter_glossy=True smooth_diff_frac=0.15 diel_layer=True`. At 1080p it adds `render_scale=0.6667 taa_upsample=True taau_motion_only=True`, as in round 3. The code is backed up with checksums in `C:/FastLightRef/h2h/r4/r4_frozen_code/`.
- **2026-12-16 19:55, after round 4's results: round 5, on new test scenes.** Rounds 1–4 are final and their results stay as they are. FastLight beat B3 in rounds 3 and 4, and B1 is still better at 720p static, the one cell where it fits the budget. The user asked for the work to use more powerful Colab GPUs. Round 5 uses the same protocol with these changes, fixed before any round-5 scene exists:
  - **Round-5 test scenes:** seven new scenes, `v01`–`v07`, built by a new generator, `scenes/generate_round5_scenes.py`. It is written by a fresh Codex session (`gpt-6.3-astra`, no FastLight tuning context) from round 4's brief, with the same fixed mix, new places, and the same camera check. The isolation rules are as in round 4. No round-5 test scene is uploaded to Colab.
  - **Round-5 development scenes:** all twenty-seven earlier scenes (`scene1`–`scene3`, `t01`–`t10`, `r01`–`r07`, `u01`–`u07`). The final configuration is chosen by its mean FLIP over these at 720p, and checked at 1080p on the twenty-four that have B3 1080p images.
  - **Development compute:** development quality runs and offline diagnostics may run on Colab GPUs (A100 or G4 when available, otherwise L4). A Colab run is used for development only after a check that it reproduces the local run's scores on development scenes. All timing runs and the final scored run stay on the local RTX 4060.
  - **Development method:** Claude, with Codex as research partner and reviewer; no sub-agent swarm. The main target is FastLight's remaining scene-model mismatch against Cycles, which limits 720p static, where B1 fits the budget.
  - **Baselines are not re-tuned.** B1, B2 and B3 keep their round-1 settings. They are run on the round-5 test scenes on an idle local GPU, and are not scored until FastLight's final round-5 configuration has been run.
  - Everything else is unchanged: references, budget, regimes, metrics, the "beats" rule, and one run of the final configuration on the test scenes.
  - 20:15 progress.
    - **Scenes.** The scene author built `v01`–`v07`, all passing the camera check. Claude viewed one preview sheet of frames 0 and 35 to confirm the cameras.
    - **Baselines.** B1, B2, B3 and the references for the round-5 scenes are queued on the local GPU, exclusive, after a Cycles diagnostic job on the development scenes.
    - **Colab GPUs.** The H100 is not available to this account, and A100 and G4 have had no capacity since 19:55; a script keeps requesting one. Development runs use an L4 meanwhile.
    - **Parity check.** The round-5 base configuration on the 27 development scenes at 720p gives per-scene static FLIP identical to the local runs (three decimals), and motion within 0.001 (mean +0.0002).
    - **Round-5 base on the development scenes:** 0.0810 static and 0.0977 motion at 720p, 0.0836 and 0.0982 at 1080p (24 scenes). B1 is at 0.0435 at 720p static.
  - 22:10 progress: a new idea's ceiling, development scenes only. The full write-up is `headtohead/still_ideas.md`.
    - **The idea.** The user asked for a new piece of the still-camera problem, not more tuning. The chosen idea: in still mode, FastLight path-traces progressively and trains its own denoiser live, self-supervised from two independent halves of its samples, with its radiance cache as a lighting guide. Nothing is pretrained.
    - **The ceiling test.** OIDN 2.5 (pretrained) stood in for a perfect denoiser, as a measuring instrument only.
      - FastLight's path tracer at its budget (mean 64 spp) plus that denoiser scores 0.0564.
      - Its converged image (512 spp) scores 0.0534.
      - Both are above B1's 0.0435, so the idea alone cannot beat B1. It would still cut FastLight's static error by about 30% and beat today's FastLight in 25 of 27 scenes.
      - Denoising today's real-time output gains almost nothing (0.0843 → 0.0809).
    - **The control.** Cycles' own render under identical processing scores 0.0222. Camera, film filter and Cycles' clamp were ruled out as causes.
    - **What limits FastLight is regional brightness bias against Cycles.** Locally it is 5–10%, though the image-wide average is within 1–2%. An oracle that removes only that bias (σ = 24 px, reading the reference, diagnostic only) takes the idea's ceiling to 0.0407, below B1, with B1 beaten in 16 of 27 scenes.
    - **Review.** Codex reviewed the test and found no flaw that would change the conclusion.
    - **Disclosure.** `fastlight_rt/oidn.py` (a ctypes binding to Blender's OIDN) was added for this diagnostic only. No configuration uses it.

## Results

Recorded 2026-12-15, about 00:30. Run logs are in `C:/FastLightRef/h2h/`: `cycles_hero.log`, `eevee_hero.log`, `falcor_hero.log`, `falcor_timing_quiet.log`, `fl_hero.log` (shipping FastLight) and `fl_hero_final.log` (final FastLight). Scores are from `headtohead/score.py --native` and are saved in `C:/FastLightRef/h2h/final_scores.md`.

### Verdict

**FastLight does not beat B3.** B3 (Falcor PathTracer + NRD + DLSS) has lower mean FLIP than FastLight at both resolutions in both regimes, so by the rule above B3 beats FastLight in both regimes.
- FastLight's final configuration cut its error by 25–46% compared with shipping FastLight, and it beats B2 (EEVEE) in both regimes. Among the methods that fit the budget it is second.
- FastLight has the higher SSIM in all four cells. B3 has the better FLIP and PSNR in all four.
- B1 (Cycles) has the lowest error everywhere but fits the budget only at 720p static. At 1080p the OptiX denoiser alone takes 49–52 ms per frame, and in 720p motion one sample plus denoising takes 51–57 ms on scene1 and scene2.
- On the validation scenes the final configuration beat B3 at 720p in both regimes (static 0.0842 vs 0.0857, motion 0.0936 vs 0.0964). That lead did not carry over to the test scenes.

### Mean FLIP over the test scenes (lower is better)

| Method | Static 720p | Static 1080p | Motion 720p | Motion 1080p |
|---|---|---|---|---|
| B1 Cycles + OptiX denoiser | 0.0397 | 0.0640 † | 0.0745 † | 0.0667 † |
| **B3 Falcor PathTracer + NRD + DLSS, 1 spp** | **0.1056** | **0.1010** | **0.1117** | **0.1041** |
| FastLight final (own AgX + TAA, primary) | 0.1110 | 0.1071 | 0.1188 | 0.1176 |
| FastLight final (Blender AgX, secondary) | 0.1129 | 0.1095 | 0.1130 | 0.1123 |
| FastLight shipping (own AgX + TAA) | 0.1482 | 0.1465 | 0.1913 | 0.2177 |
| B2 EEVEE + baked irradiance volume | 0.3735 | 0.3691 | 0.3878 | 0.3855 |

† Over budget, shown for information. Bold: best within budget.

Per scene (FLIP, scene1 / scene2 / scene3):

| Method | Static 720p | Static 1080p | Motion 720p | Motion 1080p |
|---|---|---|---|---|
| B3 | 0.109 / 0.128 / 0.080 | 0.099 / 0.127 / 0.077 | 0.133 / 0.106 / 0.096 | 0.120 / 0.100 / 0.092 |
| FastLight final | 0.159 / 0.096 / 0.077 | 0.150 / 0.095 / 0.077 | 0.133 / 0.120 / 0.104 | 0.132 / 0.118 / 0.103 |

SSIM and PSNR (mean over the test scenes):

| Method | Static 720p | Static 1080p | Motion 720p | Motion 1080p |
|---|---|---|---|---|
| B1 | 0.985, 40.8 dB | 0.959, 34.7 dB † | 0.950, 33.4 dB † | 0.958, 34.6 dB † |
| B3 | 0.932, 29.3 dB | 0.930, 30.0 dB | 0.928, 28.6 dB | 0.928, 29.4 dB |
| FastLight final (primary) | 0.939, 29.1 dB | 0.942, 29.7 dB | 0.930, 28.2 dB | 0.931, 28.3 dB |
| FastLight shipping | 0.930, 27.1 dB | 0.930, 27.3 dB | 0.903, 24.6 dB | 0.870, 23.6 dB |
| B2 | 0.757, 16.5 dB | 0.767, 16.5 dB | 0.744, 16.2 dB | 0.747, 16.1 dB |

### Frame time

Mean GPU time per frame in ms, scene1 / scene2 / scene3. The budget is 33.33 ms.

| Method | 720p | 1080p |
|---|---|---|
| FastLight final | 19.0 / 24.2 / 12.6 | 24.7 / 31.3 / 16.6 (render scale 0.75) |
| B3 | 12.4 / 13.7 / 10.5 | 23.1 / 25.6 / 18.2 |
| B1, one sample + denoise | 51.4 / 57.0 / 32.0 | 112.9 / 119.9 / 71.2 |
| B2 | fills the budget: 6 / 7 / 11 samples per motion frame | fills the budget: 4 / 4 / 6 |

- FastLight's motion frames cost within 0.2 ms of its static frames.
- B3 was first timed while other GPU work was running (scene1 at 1080p showed 42.6 ms). It was timed again on an idle GPU into a separate folder (`C:/FastLightRef/h2h/timing`); the times above are from that run. The scored images are from the first run.
- B1's static 720p fits: it accumulates 21, 11 and 63 samples over the 56 frames.

### Why FastLight loses on the test scenes

This is a diagnosis made after the run. Nothing was changed or run again on the test scenes because of it.
- **scene1 (sunlit interior): low-frequency bias.** The left third of the image is 1.15–1.22 times the reference's luminance. With error at scales above σ = 32 px removed, FastLight and B3 are close (0.092 vs 0.090). The likely cause has not been tested: the reference clamps indirect samples at 20 in pixel units, and the final configuration raised FastLight's clamp from 20 to 60 in demodulated units. That lets more of a strong sun bounce through. No validation scene is a sunlit interior.
- **scene2: FastLight is better than B3** (static 0.096 vs 0.128). Part of that margin is B3's known port error: Falcor shows the area lamps to the camera, and its image has 1.83 times the reference's mean luminance. Without scene2, B3 still leads static 720p, 0.095 vs 0.118.
- **Motion:** FastLight is worse than B3 on every scene except scene1 at 720p, where they tie at 0.133.
- **B3 against its own 2048-spp Falcor image:** 0.134 static 720p (0.135 / 0.193 / 0.076), worse than against the Cycles reference. Falcor's converged image carries the same port errors, so porting error and method error cannot be cleanly separated.

### Caveats

- FastLight traces rays with its own CUDA software BVH. Falcor uses hardware ray tracing (DXR on RT cores), and B3's DLSS is a trained network.
- FastLight's Stage 2 was developed on the hero scenes before this comparison, which counts in its favour.
- FastLight's 1080p render scale (0.75) was chosen with timing-only runs on the test scenes; no images from those runs were scored. Scene2 took 31.2 ms.
- `fastlight_final` is the only test-scene run of the final configuration. The shipping run (`fastlight_ship`) was made before the development started.

## Round 2 results

Recorded 2026-12-15, about 23:40. Round-2 test scenes: `t01`, `t02`, `t03`, `t04`, `t06`, `t07`, `t10`. Run logs are in `C:/FastLightRef/h2h/r2/`: `chain.log`, `falcor_nrd.log`, `cycles.log`, `eevee.log`, `refs.log` (baselines and references, run before FastLight's round-2 development) and `fl_final.log` (FastLight's one run of the frozen configuration). Scores are from `headtohead/score.py --native`, run on `C:/FastLightRef/h2h/score_r2` (copies of the four methods' test-scene outputs, so round 1's `scores.json` is not overwritten), log `r2/score_r2.log`. B3's linear outputs and FastLight's secondary row were tone-mapped with `headtohead/tonemap_dir.py`, as in round 1; the round-2 chain had left that step out, and it was run after FastLight's final run.

### Verdict

**FastLight does not beat B3 in round 2 either.** B3 has lower mean FLIP than FastLight at both resolutions in both regimes, with or without `t07`.
- The validation lead (720p: 0.0865 vs 0.0957 static, 0.0960 vs 0.1040 motion) did not carry over to the test scenes, as in round 1.
- FastLight wins clearly on `t04` (gallery skylight) and ties or narrowly wins on `t10` static. It loses most on `t06` (warehouse night), where it is 4–24% too dark against the reference, and on `t07` motion (see below).
- FastLight has the higher SSIM in static (0.928 vs 0.903 at 720p) and the lower SSIM in motion.
- B1 (Cycles) has the lowest error but again fits the budget only at 720p static (one sample plus denoising takes 43–67 ms per motion frame at 720p, and the denoiser alone 49–62 ms at 1080p). At 720p static it is the best method within budget (0.0514).

### Mean FLIP over the round-2 test scenes (lower is better)

FastLight's primary row is its displayed output (`*_native.png`); the Blender-tone-mapped row is secondary, as in round 1.

| Method | Static 720p | Static 1080p | Motion 720p | Motion 1080p |
|---|---|---|---|---|
| FastLight (final round-2 configuration) | 0.1202 | 0.1209 | 0.1595 | 0.1601 |
| FastLight, Blender-tone-mapped (secondary) | 0.1192 | 0.1214 | 0.1542 | 0.1558 |
| B3 Falcor PathTracer + NRD + DLSS | **0.1146** | **0.1102** | **0.1095** | **0.1051** |
| B1 Cycles + OptiX denoiser | **0.0514** | 0.0784 † | 0.0776 † | 0.0707 † |
| B2 EEVEE | 0.2961 | 0.2919 | 0.3344 | 0.3365 |

† Over budget, shown for information. Bold: best within budget for that cell among B1/B3 (B1 only at 720p static).

Without `t07` (pre-registered for B3; shown for all methods):

| Method | Static 720p | Static 1080p | Motion 720p | Motion 1080p |
|---|---|---|---|---|
| FastLight | 0.1222 | 0.1229 | 0.1241 | 0.1247 |
| B3 | 0.1162 | 0.1117 | 0.1152 | 0.1105 |

Per-scene FLIP, 720p, FastLight / B3: static `t01` 0.103 / 0.090, `t02` 0.089 / 0.086, `t03` 0.099 / 0.085, `t04` 0.101 / 0.134, `t06` 0.209 / 0.160, `t07` 0.108 / 0.105, `t10` 0.132 / 0.143; motion `t01` 0.112 / 0.103, `t02` 0.097 / 0.100, `t03` 0.103 / 0.094, `t04` 0.117 / 0.148, `t06` 0.215 / 0.153, `t07` 0.372 / 0.075, `t10` 0.100 / 0.094.

### Frame time (round 2)

Mean GPU time per frame, slowest test scene: FastLight 30.1 ms at 720p and 31.0 ms at 1080p (`t10`, idle GPU, from the scored run); B3 14.8 ms at 720p and 31.2 ms at 1080p (`t07`). All FastLight and B3 runs fit the 33.33 ms budget.

### Caveats (round 2)

- **`t07` motion frame 35 is degenerate.** At that frame the camera path puts the camera inside, or against, the wooden vanity. The reference (Cycles), B1 and B3 are all black there; B3 scores 0.000 on that frame. FastLight shades the wood surface instead (the whole frame is brown) and scores 0.888, which alone raises its `t07` motion mean from about 0.11 to 0.37. The camera path came from the round-2 scene generator and nobody checked it before the run. The frame stays in the pre-registered score. The verdict is the same without `t07`.
- Round-2 FastLight development used 6 validation scenes and a second model (Codex) as reviewer and research partner. The two fixes it found (`match_sky_mis` and the sky double-count gate) are real estimator corrections, but the overall gain still came from tuning to validation scenes and did not transfer.
- `t06` diagnosis (after the run, not used for anything scored): FastLight's display-space luminance is 0.76–0.96 of the reference, darkest on the ceiling, which is lit only indirectly. B3 is at 0.92–1.00. The cache-depth limit adopted in round 2 (`cache_depth=2`, `cache_depth_frac=0.5`) is the most likely cause, since it removes multi-bounce light; it fixed sunlit interiors but over-darkens interiors lit only by downward lamps.
- The comparison was run twice on fresh test scenes; both rounds are reported, and FastLight lost both.

## Round 3 results

Recorded 2026-12-16, about 03:05. Round-3 test scenes: `r01`–`r07`, made for this round and never used in development. FastLight's only run on them before the scored run was a timing-only run (images neither viewed nor scored), as the protocol allows. Run logs are in `C:/FastLightRef/h2h/r3/`: `chain.log`, `falcor_export.log`, `falcor_nrd.log`, `cycles.log`, `eevee.log`, `refs.log` (baselines and references; the baselines ran first, on an idle GPU, and none of their images was viewed before FastLight's run) and `fl_final.log` (FastLight's one run of the frozen configuration, idle GPU). Scores are from `headtohead/score.py --native`, run on `C:/FastLightRef/h2h/score_r3` (copies of the four methods' test-scene outputs), log `r3/score_r3.log`. B3's linear outputs and FastLight's secondary row were tone-mapped with `headtohead/tonemap_dir.py` first, as in rounds 1 and 2.

### Verdict

**FastLight beats B3 in round 3, in both regimes.** Under the pre-registered rule (lower mean FLIP over the test scenes at both resolutions), FastLight is lower than B3 at 720p and 1080p in static and in motion. It also has the higher SSIM and PSNR in all four cells.
- The margin is clear at 720p (16% lower static, 12% lower motion) and small at 1080p (7% static, 4% motion).
- The win is not uniform across scenes. FastLight has the lower FLIP on 6 of 7 scenes at 720p static, 4 of 7 at 720p motion and 1080p static, and 3 of 7 at 1080p motion. One scene, `r01` (sunlit market), contributes much of the mean margin; see the caveats.
- B1 (Cycles, the reference renderer) still has the lowest error. Within the budget it fits only at 720p static (13–32 samples accumulated over the 56 frames), where it is the best method (0.0465 against FastLight's 0.0980). At 1080p its denoiser alone takes 48–53 ms, and in 720p motion one sample plus denoising takes 40–63 ms.
- So FastLight is the best method within budget in three of the four cells (static 1080p, motion 720p and 1080p), and second to B1 at 720p static.

### Mean FLIP over the round-3 test scenes (lower is better)

FastLight's primary row is its displayed output (`*_native.png`); the Blender-tone-mapped row is secondary, as in rounds 1 and 2. The secondary row is made from FastLight's linear output, which at 1080p is the bicubic-upscaled internal image, without the temporal upsampler.

| Method | Static 720p | Static 1080p | Motion 720p | Motion 1080p |
|---|---|---|---|---|
| FastLight (final round-3 configuration) | 0.0980 | **0.0981** | **0.1128** | **0.1106** |
| FastLight, Blender-tone-mapped (secondary) | 0.1002 | 0.1008 | 0.1101 | 0.1105 |
| B3 Falcor PathTracer + NRD + DLSS | 0.1166 | 0.1054 | 0.1281 | 0.1154 |
| B1 Cycles + OptiX denoiser | **0.0465** | 0.0758 † | 0.0865 † | 0.0752 † |
| B2 EEVEE | 0.3650 | 0.3610 | 0.3753 | 0.3783 |

† Over budget, shown for information. Bold: best within budget.

SSIM / PSNR, FastLight (primary) against B3: static 720p 0.939 / 30.1 dB against 0.914 / 28.7 dB; static 1080p 0.940 / 30.6 dB against 0.927 / 29.9 dB; motion 720p 0.925 / 29.0 dB against 0.904 / 27.7 dB; motion 1080p 0.927 / 29.3 dB against 0.920 / 28.8 dB.

Without `r01` (not pre-registered; shown because of its weight in the margin):

| Method | Static 720p | Static 1080p | Motion 720p | Motion 1080p |
|---|---|---|---|---|
| FastLight | 0.1030 | 0.1028 | 0.1181 | 0.1157 |
| B3 | 0.1139 | 0.1033 | 0.1251 | 0.1130 |

Per-scene FLIP, FastLight / B3. 720p static: `r01` 0.068 / 0.133, `r02` 0.081 / 0.071, `r03` 0.113 / 0.115, `r04` 0.088 / 0.114, `r05` 0.079 / 0.098, `r06` 0.120 / 0.145, `r07` 0.138 / 0.140. 720p motion: `r01` 0.081 / 0.146, `r02` 0.082 / 0.079, `r03` 0.141 / 0.136, `r04` 0.104 / 0.133, `r05` 0.102 / 0.108, `r06` 0.126 / 0.155, `r07` 0.154 / 0.141. 1080p static: `r01` 0.070 / 0.118, `r02` 0.080 / 0.066, `r03` 0.112 / 0.103, `r04` 0.088 / 0.099, `r05` 0.079 / 0.084, `r06` 0.120 / 0.136, `r07` 0.139 / 0.132. 1080p motion: `r01` 0.081 / 0.130, `r02` 0.081 / 0.072, `r03` 0.137 / 0.123, `r04` 0.103 / 0.116, `r05` 0.096 / 0.092, `r06` 0.124 / 0.145, `r07` 0.153 / 0.130.

### Frame time (round 3)

Mean GPU time per frame, slowest test scene (`r07`): FastLight 28.9 ms at 720p and 30.3 ms at 1080p (`render_scale=0.6667`, idle GPU, from the scored run; the timing-only runs before it gave 29.0 and 30.4 ms). B3 13.7 ms at 720p and 28.3 ms at 1080p (wall time per frame of its static run, from its run log; B3's motion runs were not timed separately). All measured runs fit the 33.33 ms budget.

### Caveats (round 3)

- **The 1080p win is narrow and rests partly on one scene.** Without `r01`, FastLight still wins at 720p in both regimes, is level at 1080p static (0.1028 against 0.1033, still lower by 0.0005) and loses at 1080p motion (0.1157 against 0.1130). `r01` stays in the pre-registered score. On `r01` B3's mean linear luminance (720p static frame) is within 1% of the reference's, and within 2% on each cell of a 3×3 grid (FastLight's within 0.2% overall), so B3's error there is not a global exposure difference; its cause was not analysed further. The scene's sun is part of the physical sky, as in `t01`, where in round 2 B3 beat FastLight (0.090 against 0.103 static), so this is not a scene type that B3 always handles badly.
- **FastLight still loses some scenes.** It is worse than B3 on `r02` (garden and reflecting pool) in all four cells, and on `r03` (street at night) and `r07` (dusk bar) at 1080p and in motion. B3 gains much more from 1080p than FastLight does (B3 0.1166 → 0.1054 static and 0.1281 → 0.1154 motion, with DLSS upscaling; FastLight 0.0980 → 0.0981 and 0.1128 → 0.1106), so FastLight's margin shrinks at 1080p.
- **Brightness errors remain in both methods** (linear luminance of the 720p static frame against the reference's, overall and on a 3×3 grid). On `r07` FastLight is 11% too bright overall (up to 21% in the upper right), and B3 is 19% too dark. On `r03` FastLight is 4% too bright, with regions up to 16% over.
- **This is the third round.** FastLight lost rounds 1 and 2 on fresh scenes and won round 3 on fresh scenes, with a configuration developed on thirteen scenes (including the earlier rounds' test scenes) with Codex as reviewer and research partner. The development lead over B3 (720p: 0.0911 against 0.1059 static, 0.0981 against 0.1098 motion) carried over to the test scenes this time. A win on seven scenes on one GPU (8 GB) supports "FastLight beats B3 under this protocol", not a general state-of-the-art claim.
- The round-3 changes include a new temporal upsampler used only at 1080p while the camera moves, and three corrections of energy errors (multiscatter GGX, the diffuse layer's Fresnel, sunlight in the cache's training paths). The corrections are physical fixes rather than fitted parameters; the reuse caps, the clamp and the learning-rate decay were chosen on the development scenes.
- The reference is Cycles, so B1 has no material or light-model mismatch (as in rounds 1 and 2), and FastLight's materials were brought closer to Cycles' in this round.
- Not done before the run and left for later: the offline pretraining script `colab_pretrain.py` passes too few arguments to the replay kernel since this round's changes (the head-to-head does not use it), and the new GGX table files are not yet in git.

## Round 4 results

Recorded 2026-12-16, about 19:45. Round-4 test scenes: `u01`–`u07`, made for this round by a fresh Codex session and never used in development (see the round-4 entry under the protocol changes, including the disclosure about one agent's reading of scene metadata). FastLight's only run on them before the scored run was a timing-only run (images neither viewed nor scored), as the protocol allows. Run logs are in `C:/FastLightRef/h2h/r4/`:
- Baselines and references: `falcor_export.log`, `falcor_nrd.log`, `cycles.log`, `eevee.log` and `refs.log`. They ran first, 12:40–13:20, on an idle GPU, and none of their images was viewed before FastLight's run.
- FastLight: `fl_final.log`, its one run of the frozen configuration on an idle GPU. The code was checked against the frozen checksums first.

Scores are from `headtohead/score.py --native`, run on `C:/FastLightRef/h2h/score_r4` (copies of the four methods' test-scene outputs), log `r4/score_r4.log`. As before, B3's linear outputs and FastLight's secondary row were tone-mapped with `headtohead/tonemap_dir.py` first (log `r4/tonemap_r4.log`).

### Verdict

**FastLight beats B3 in round 4, in both regimes at both resolutions, by wider margins than in round 3.** Its mean FLIP is lower than B3's in all four cells, and its SSIM and PSNR are higher in all four.

| Cell | FastLight's FLIP vs B3, round 4 | Round 3 |
|---|---|---|
| Static 720p | 26% lower | 16% lower |
| Static 1080p | 19% lower | 7% lower |
| Motion 720p | 18% lower | 12% lower |
| Motion 1080p | 14% lower | 4% lower |

- **Per scene:** FastLight has the lower FLIP on 6 of 7 scenes in three cells and on 5 of 7 at 1080p motion.
- **No single scene carries the win.** Leaving out any one scene keeps the win in every cell. The largest contributor is `u02` (fishing quay); without it, the smallest margin is 0.0072, at 1080p motion.
- **B1 (Cycles, the reference renderer) still has the lowest error.** Within the budget it fits only at 720p static, accumulating 15–48 samples over the 56 frames. There it is the best method: 0.0383 against FastLight's 0.0808. In 720p motion, one sample plus denoising takes 35–59 ms per frame; at 1080p, the OptiX denoiser alone takes 50–69 ms.
- **So FastLight is the best method within budget in three of the four cells** (static 1080p, motion 720p and 1080p), and second to B1 at 720p static, as in round 3. Round 4's further aim, also beating B1 at 720p static, was not met.

### Mean FLIP over the round-4 test scenes (lower is better)

FastLight's primary row is its displayed output (`*_native.png`); the Blender-tone-mapped row is secondary, as in earlier rounds.

| Method | Static 720p | Static 1080p | Motion 720p | Motion 1080p |
|---|---|---|---|---|
| FastLight (final round-4 configuration) | 0.0808 | **0.0808** | **0.1000** | **0.0970** |
| FastLight, Blender-tone-mapped (secondary) | 0.0823 | 0.0828 | 0.0965 | 0.0966 |
| B3 Falcor PathTracer + NRD + DLSS | 0.1088 | 0.1001 | 0.1221 | 0.1125 |
| B1 Cycles + OptiX denoiser | **0.0383** | 0.0688 † | 0.0808 † | 0.0695 † |
| B2 EEVEE | 0.3104 | 0.3064 | 0.3189 | 0.3207 |

† Over budget, shown for information. Bold: best within budget.

SSIM / PSNR, FastLight (primary) against B3:

| Cell | FastLight | B3 |
|---|---|---|
| Static 720p | 0.940 / 30.6 dB | 0.926 / 28.8 dB |
| Static 1080p | 0.942 / 31.1 dB | 0.936 / 29.9 dB |
| Motion 720p | 0.927 / 29.1 dB | 0.913 / 27.7 dB |
| Motion 1080p | 0.930 / 29.4 dB | 0.926 / 28.7 dB |

Per-scene FLIP, FastLight / B3:

| Scene | Static 720p | Motion 720p | Static 1080p | Motion 1080p |
|---|---|---|---|---|
| `u01` | 0.061 / 0.113 | 0.073 / 0.118 | 0.062 / 0.100 | 0.070 / 0.105 |
| `u02` | 0.060 / 0.118 | 0.067 / 0.135 | 0.061 / 0.116 | 0.067 / 0.132 |
| `u03` | 0.094 / 0.109 | 0.119 / 0.120 | 0.091 / 0.097 | 0.113 / 0.108 |
| `u04` | 0.075 / 0.113 | 0.096 / 0.129 | 0.077 / 0.097 | 0.095 / 0.113 |
| `u05` | 0.106 / 0.091 | 0.129 / 0.103 | 0.105 / 0.082 | 0.126 / 0.094 |
| `u06` | 0.073 / 0.113 | 0.105 / 0.134 | 0.074 / 0.107 | 0.103 / 0.127 |
| `u07` | 0.096 / 0.106 | 0.110 / 0.116 | 0.096 / 0.101 | 0.106 / 0.108 |

### Frame time (round 4)

Mean GPU time per frame on the slowest test scene (`u07`), idle GPU, from the scored run:

| Method | 720p | 1080p |
|---|---|---|
| FastLight | 30.6 ms static, 30.3 ms motion | 32.0 ms static, 31.0 ms motion |
| B3 | 16.1 ms | 29.3 ms |

- FastLight runs 1080p at `render_scale=0.6667`. The timing-only runs before the scored run gave 30.5 ms (720p) and 32.2 ms (1080p).
- B3's times are wall time per frame of its static run, from its run log.
- All measured runs fit the 33.33 ms budget, but FastLight's margin at 1080p is only about 1.3 ms.

### Caveats (round 4)

- **The development result carried over.**
  - 720p: 0.0811 static and 0.0970 motion on the twenty development scenes, against 0.0808 and 0.1000 on the test scenes.
  - 1080p: 0.0847 and 0.0987 on development, against 0.0808 and 0.0970 on test.
- **FastLight still loses some scenes.**
  - `u05` (classroom): lost in all four cells, for example 0.106 against 0.091 at 720p static. It is not a global brightness error: FastLight's mean linear luminance (720p static frame) is within 1% of the reference's. Its darkest cell of a 3×3 grid is about 9% low, though, so local brightness errors are not ruled out. The cause was not analysed.
  - `u03` (night cinema street): lost at 1080p motion (0.113 against 0.108), and won only narrowly at 720p motion (0.119 against 0.120).
- **Brightness** (linear luminance of the 720p static frame against the reference's, overall and on a 3×3 grid):
  - FastLight is within 2% of the reference on all seven scenes, with every grid cell within 0.91–1.08.
  - B3 is within 0.94–1.03 overall, but darker in places: `u07` overall 0.94 (one grid cell 0.83), and one `u03` grid cell 0.78.
- **What the round-4 changes are.** All four are global settings, with no per-scene values.
  - Three correct FastLight's light and material model toward Cycles': soft-falloff lamps, Filter Glossy, and the dielectric coat's energy. Together they move FastLight's own offline path tracer (512 spp, undenoised, development scenes) from 0.0791 to 0.0659 against the references.
  - One removes a bias in the real-time estimator: under smooth, dark dielectrics it now samples the diffuse lobe instead of skipping it. Its probability (0.15) was chosen on the development scenes; 0.3 scored effectively the same (0.0810 / 0.0970 against 0.0811 / 0.0970).
  - Filter Glossy and the soft-falloff lamp profile are Cycles conventions rather than physics. They help because the reference is Cycles, and a different reference would credit them differently.
- **The metadata leak** (see the 13:20 progress note). The "lamps" agent had printed `u01`–`u05`'s light-type counts and environment intensity, and two of the four adopted changes (`soft_falloff` and `filter_glossy`) came from that agent's patch. Codex's strategy notes had already named both as mismatches with Cycles at 12:38, before the leak, and both were adopted on development scores as global settings. An influence of the leaked counts on which problems the agent pursued cannot be ruled out.
- **Colab.** Colab was used only for the offline path-tracer diagnostic on the development scenes. The upload bundle contained no round-4 scene.
- **This is the fourth round.** FastLight lost rounds 1 and 2 and won rounds 3 and 4; rounds 3 and 4 used test scenes made for them. A win on seven scenes on one GPU (8 GB) supports "FastLight beats B3 under this protocol", not a general state-of-the-art claim. B1 remains better at the one cell where it fits the budget. On the development scenes it is below even FastLight's undenoised offline path tracer (0.0453 against 0.0659). That suggests closing the cell needs a closer match to Cycles' scene model more than a better real-time estimator, though the offline result is not a proven floor.
- **Round 3's open item** about the pretraining script (`colab_pretrain.py` passing too few arguments to the replay kernel) is fixed: its argument count now matches the kernel's 49 parameters. The head-to-head does not use it.
