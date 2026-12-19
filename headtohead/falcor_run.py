"""Falcor 7 baselines for the head-to-head, run in Mogwai (headless) through headtohead/falcor_mogwai.py.

  nrd : Falcor PathTracer + NVIDIA NRD (ReLAX) + DLSS, Falcor's own PathTracerNRD pipeline, with the
        reference's light-path limits (8 total, 4 diffuse, 4 glossy, 6 transmission).
  ref : PathTracer + AccumulatePass: Falcor's converged image of the ported scene (porting error).

    python headtohead/falcor_run.py --scenes t08 --res 720p --out C:/FastLightRef/h2h/out
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import camera_path as CP  # noqa: E402

RES = {"720p": (1280, 720), "1080p": (1920, 1080)}
MOGWAI_DIR = Path("C:/FastLightRef/Falcor7/build/windows-ninja-msvc/bin/Release")
ENV_NAME = "envmap.hdr"
SITE = "C:/FastLightRef/nirc-venv/Lib/site-packages"


def fix_gltf(sdir: Path) -> Path:
    """Blender writes greyscale roughness maps as metallicRoughness textures (blue = 255) and relies
    on metallicFactor = 0. Falcor's importer reads metallic from the texture and ignores the factor,
    which turns stone and sand into metal. Bake the factors into the textures: G *= roughnessFactor,
    B = metallicFactor * B, and set both factors to 1."""
    from PIL import Image
    import numpy as np

    g = json.loads((sdir / "scene.gltf").read_text(encoding="utf-8"))
    for mat in g.get("materials", []):
        pbr = mat.get("pbrMetallicRoughness", {})
        if "metallicRoughnessTexture" not in pbr:
            continue
        tex = g["textures"][pbr["metallicRoughnessTexture"]["index"]]
        img = g["images"][tex["source"]]
        src = sdir / img["uri"]
        a = np.asarray(Image.open(src).convert("RGB")).astype(np.float32)
        mf = float(pbr.get("metallicFactor", 1.0))
        rf = float(pbr.get("roughnessFactor", 1.0))
        a[..., 1] = np.clip(a[..., 1] * rf, 0, 255)
        a[..., 2] = np.clip(a[..., 2] * mf, 0, 255)
        a[..., 0] = 255.0
        dst_name = f"{Path(img['uri']).stem}_falcor_{mat['name']}.png"
        Image.fromarray(a.astype(np.uint8)).save(sdir / dst_name)
        g["images"].append({"uri": dst_name, "mimeType": "image/png", "name": dst_name})
        g["textures"].append({"source": len(g["images"]) - 1, **({"sampler": tex["sampler"]} if "sampler" in tex else {})})
        pbr["metallicRoughnessTexture"] = {"index": len(g["textures"]) - 1}
        pbr["metallicFactor"] = 1.0
        pbr["roughnessFactor"] = 1.0
    out = sdir / "scene_falcor.gltf"
    out.write_text(json.dumps(g), encoding="utf-8")
    return out


def write_hdr(sdir: Path) -> Path:
    """Falcor's EXR loader misreads Blender's EXRs; write the env map as Radiance RGBE instead."""
    import numpy as np

    out = sdir / "envmap.hdr"
    npy = sdir / "envmap_falcor.npy"
    if out.exists() and out.stat().st_mtime >= (sdir / "envmap.exr").stat().st_mtime:
        return out
    if not npy.exists() or npy.stat().st_mtime < (sdir / "envmap.exr").stat().st_mtime:
        raise SystemExit(f"{npy} is missing or stale: run falcor_export.py (it writes the npy too)")
    env = np.load(npy).astype(np.float32)
    H, W, _ = env.shape
    m = env.max(-1)
    mant = np.zeros((H, W), np.float32)
    e = np.zeros((H, W), np.int32)
    nz = m > 1e-32
    mant[nz], e[nz] = np.frexp(m[nz])
    scale = np.where(nz, mant * 256.0 / np.maximum(m, 1e-32), 0)
    rgbe = np.zeros((H, W, 4), np.uint8)
    rgbe[..., :3] = np.clip(env * scale[..., None], 0, 255).astype(np.uint8)
    rgbe[..., 3] = np.where(nz, e + 128, 0).astype(np.uint8)
    with open(out, "wb") as f:
        f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n" + f"-Y {H} +X {W}\n".encode())
        f.write(rgbe.tobytes())
    return out


def write_pyscene(sdir: Path, info: dict) -> Path:
    fix_gltf(sdir)
    write_hdr(sdir)
    lines = [
        "from falcor import *",
        "import json, math",
        f"info = json.load(open(r'{sdir / 'scene.json'}'))",
        f"sceneBuilder.importScene(r'{sdir / 'scene_falcor.gltf'}')",
        "for m in sceneBuilder.materials:",
        "    if m.name in info['emissive']:",
        "        c = info['emissive'][m.name]",
        "        s = max(max(c), 1e-8)",
        "        m.emissiveColor = float3(c[0] / s, c[1] / s, c[2] / s)",
        "        m.emissiveFactor = s",
        "for l in info['lights']:",
        "    if l['type'] == 'distant':",
        "        d = DistantLight(l['name'])",
        "        d.direction = float3(*l['dir'])",
        "        d.angle = l['half_angle']",
        "        d.intensity = float3(*l['intensity'])  # irradiance: Falcor divides light samples by the pdf",
        "        sceneBuilder.addLight(d)",
        "    elif l['type'] == 'point':",
        "        pl = PointLight(l['name'])",
        "        pl.position = float3(*l['pos'])",
        "        pl.intensity = float3(*l['intensity'])",
        "        sceneBuilder.addLight(pl)",
        f"sceneBuilder.envMap = EnvMap(r'{sdir / ENV_NAME}')",
        "cam = Camera('Cam')",
        "p = info['camera']['poses']['0']",
        "cam.position = float3(*p['pos'])",
        "cam.target = float3(*p['target'])",
        "cam.up = float3(*info['camera']['up_static'])",
        "cam.frameHeight = 24.0",
        "cam.focalLength = 12.0 / math.tan(0.5 * info['camera']['fov_y_rad'])",
        "cam.nearPlane = 0.02",
        "cam.farPlane = 2000.0",
        "sceneBuilder.addCamera(cam)",
    ]
    path = sdir / "scene.pyscene"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--res", nargs="+", default=["720p"])
    ap.add_argument("--regimes", nargs="+", default=["static", "motion"])
    ap.add_argument("--mode", choices=["nrd", "ref"], default="nrd")
    ap.add_argument("--spp", type=int, default=1)
    ap.add_argument("--max-bounces", type=int, default=8)
    ap.add_argument("--diffuse-bounces", type=int, default=4)
    ap.add_argument("--specular-bounces", type=int, default=4)
    ap.add_argument("--transmission-bounces", type=int, default=6)
    ap.add_argument("--no-rr", action="store_true")
    ap.add_argument("--rtxdi", action="store_true")
    ap.add_argument("--aa", choices=["dlss", "taa", "none"], default="dlss")
    ap.add_argument("--dlss-profile", default="Balanced")
    ap.add_argument("--nrd-max-intensity", type=float, default=250.0)
    ap.add_argument("--ref-frames", type=int, default=512)
    ap.add_argument("--variant", default=None)
    ap.add_argument("--falcor-dir", default="C:/FastLightRef/h2h/falcor")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    variant = args.variant or ("falcor_ref" if args.mode == "ref" else f"falcor_nrd_s{args.spp}")

    for key in args.scenes:
        sdir = Path(args.falcor_dir) / key
        info = json.loads((sdir / "scene.json").read_text(encoding="utf-8"))
        pys = write_pyscene(sdir, info)
        out_dir = Path(args.out) / variant / key
        out_dir.mkdir(parents=True, exist_ok=True)
        for res in args.res:
            w, h = RES[res]
            cfg = {
                "mode": args.mode, "res": res, "regimes": args.regimes, "spp": args.spp,
                "max_bounces": args.max_bounces, "diffuse_bounces": args.diffuse_bounces,
                "specular_bounces": args.specular_bounces, "transmission_bounces": args.transmission_bounces,
                "russian_roulette": not args.no_rr, "rtxdi": args.rtxdi, "aa": args.aa, "dlss_profile": args.dlss_profile,
                "nrd_max_intensity": args.nrd_max_intensity, "ref_frames": args.ref_frames,
                "static_frames": CP.STATIC_NUM_FRAMES, "num_frames": CP.NUM_FRAMES, "scored_frames": list(CP.SCORED_MOTION_FRAMES),
                "first_moving_frame": CP.STATIC_FRAMES, "scene_json": str(sdir / "scene.json"), "pyscene": str(pys),
                "out_dir": str(out_dir), "site_packages": SITE,
            }
            cfg_path = out_dir / f"cfg_{res}.json"
            cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
            env = dict(os.environ, H2H_CFG=str(cfg_path))
            proc = subprocess.run(
                [str(MOGWAI_DIR / "Mogwai.exe"), "--headless", "--width", str(w), "--height", str(h), "--script", str(HERE / "falcor_mogwai.py")],
                cwd=str(MOGWAI_DIR), env=env, capture_output=True, text=True, errors="replace",
            )
            (out_dir / f"mogwai_{res}.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
            ok = "H2H_DONE" in proc.stdout
            extra = ""
            lp = out_dir / f"log_{res}.json"
            if ok and lp.exists():
                lg = json.loads(lp.read_text(encoding="utf-8"))
                if "static_wall_ms" in lg:
                    extra = f"wall {lg['static_wall_ms']:.2f} ms"
            print(f"[{variant} {key} {res}] {'ok' if ok else 'FAILED rc=%d' % proc.returncode} {extra}", flush=True)


if __name__ == "__main__":
    main()
