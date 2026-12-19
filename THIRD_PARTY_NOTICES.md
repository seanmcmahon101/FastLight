# Third-Party Notices & Attributions

FastLight is an original real-time neural lighting and ray-tracing engine implemented natively from first principles. No external renderer or neural-cache codebase was copied wholesale. Below are the third-party tools, specifications, and mathematical algorithms referenced or used across the project.

---

## 1. Software Dependencies & Runtime Toolchains

| Component | License | Usage in FastLight |
|---|---|---|
| **Blender 5.3 (`bpy`)** | GPL-3.0-or-later | Headless `.blend` hero scene generation, Cycles OPTIX reference rendering, scene exporter (`blender_tools/export_scene.py`), and Stage 3 Blender addon (`blender_addon/`). `blender_addon/` interacts with the native runtime strictly across a clean C ABI (`c_api.h`). |
| **NVIDIA CUDA Toolkit / NVRTC / Driver API** | NVIDIA CUDA Toolkit EULA | NVRTC runtime/build-time PTX compilation, CUDA Driver API (`nvcuda.dll`), and `nvcuda::wmma` Tensor Core instructions. |
| **CuPy (`cupy-cuda13x`)** | MIT License | Python-side GPU buffer management, CUB/Thrust GPU radix sort, and CUDA kernel launches in `fastlight_rt` and `fastlight_neural`. |
| **PyTorch (`torch`)** | BSD-3-Clause | Neural training/inference prototypes and tensor ops in `fastlight_neural` and `colab_pretrain.py`. |
| **NumPy / SciPy / Pillow** | BSD-3-Clause / HPND | Array interchange, binary scene I/O, and image encoding/decoding. |
| **Mitsuba 3 (`mitsuba`, `drjit`)** | BSD-3-Clause | Independent path-tracing reference used solely for Stage 1 verification. |
| **FLIP Evaluator (`flip-evaluator`)** | BSD-3-Clause | Perceptual image error verification (`FLIP` metric). |

---

## 2. Referenced Specifications & Mathematical Formulas

All GPU kernels, BVH builders, BSDF evaluators, sky models, and tone mappers in `fastlight_rt/` are written natively for FastLight and reference the following public specifications / academic literature:

1. **AgX View Transform (`fastlight_rt/agx.py`, `fastlight_rt/kernels/sky_kernels.cuh`)**
   - References Troy Sobotka's AgX (`https://github.com/sobotka/AgX`, MIT License) and EaryChow's AgX (`https://github.com/EaryChow/AgX`, MIT License) log2 shaper, inset/outset gamut rotation matrices, and `AgX - Medium High Contrast` log grading transform as configured in Blender 5.3 `config.ocio`.

2. **GPU LBVH & Traversal (`fastlight_rt/bvh.py`, `fastlight_rt/kernels/bvh_kernels.cuh`)**
   - 30-bit Morton bit-interleaving and parallel binary radix tree construction follow Tero Karras (2012), *"Maximizing Parallelism in the Construction of BVHs, Octrees, and k-d Trees"* (HPG 2012).
   - Triangle intersection follows Tomas Möller & Ben Trumbore (1997), *"Fast, Minimum Storage Ray-Triangle Intersection"* (JGT).

3. **Microfacet GGX BSDF & MIS (`fastlight_rt/kernels/bsdf_kernels.cuh`)**
   - Smith height-correlated masking-shadowing $G_2$ follows Eric Heitz (2014), *"Understanding the Masking-Shadowing Function in Microfacet-Based BRDFs"* (JCGT).
   - Visible normal distribution sampling (VNDF) follows Jonathan Dupuy & Anis Benyoub (2023), *"Sampling Visible GGX Normals with Spherical Caps"* (HPG 2023).
   - Next-Event Estimation and BSDF combination follow Eric Veach & Leonidas Guibas (1995), *"Optimally Combining Sampling Techniques for Monte Carlo Rendering"* (SIGGRAPH 1995, power heuristic).

4. **Physical Sky Model (`fastlight_rt/sky.py`, `fastlight_rt/kernels/sky_kernels.cuh`)**
   - Analytical Rayleigh + Henyey-Greenstein Mie + multiple-scattering approximation calibrated directly against Blender 5.3 Cycles `ShaderNodeTexSky` (`MULTIPLE_SCATTERING`).
