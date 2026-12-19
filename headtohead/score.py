"""Score every method's outputs against the Cycles references (FLIP primary, SSIM, PSNR).

    .venv/Scripts/python.exe headtohead/score.py --out C:/FastLightRef/h2h/out --refs C:/FastLightRef/h2h/refs
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import camera_path as CP  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from fastlight_neural.eval_metrics import compute_flip, compute_psnr, compute_ssim_rgb  # noqa: E402

TEST = ["scene1", "scene2", "scene3"]
VAL = ["t05", "t08", "t09"]
TEST2 = ["t01", "t02", "t03", "t04", "t06", "t07", "t10"]  # round 2 test scenes; their refs are under --refs
TEST3 = ["r01", "r02", "r03", "r04", "r05", "r06", "r07"]  # round 3 test scenes; their refs are under --refs
TEST4 = ["u01", "u02", "u03", "u04", "u05", "u06", "u07"]  # round 4 test scenes; their refs are under --refs
TEST5 = ["v01", "v02", "v03", "v04", "v05", "v06", "v07"]  # round 5 test scenes; their refs are under --refs


def load(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB")).astype(np.float32) / 255.0


def ref_path(refs: Path, scene: str, regime_file: str, res: str) -> Path:
    if regime_file == "static":
        if scene in TEST:
            return REPO / "scenes" / "references" / scene / f"ref_agx_{res}.png"
        return refs / scene / f"ref_agx_{res}.png"
    return refs / scene / f"ref_{regime_file.split('_', 1)[1]}_{res}.png"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--native", action="store_true", help="also score FastLight's own AgX (*_native.png)")
    args = ap.parse_args()
    out = Path(args.out)
    refs = Path(args.refs)
    rows = []
    methods = args.methods or sorted(p.name for p in out.iterdir() if p.is_dir())
    for m in methods:
        for scene_dir in sorted((out / m).iterdir()):
            if not scene_dir.is_dir():
                continue
            scene = scene_dir.name
            for res in ("720p", "1080p"):
                items = [("static", f"static_{res}")]
                items += [("motion", f"motion_f{f:02d}_{res}") for f in CP.SCORED_MOTION_FRAMES]
                for regime, stem in items:
                    variants = [(m, scene_dir / f"{stem}.png")]
                    if args.native:
                        variants.append((m + "~native", scene_dir / f"{stem}_native.png"))
                    for mname, png in variants:
                        if not png.exists():
                            continue
                        rp = ref_path(refs, scene, stem.rsplit("_", 1)[0] if regime == "motion" else "static", res)
                        if not rp.exists():
                            continue
                        ref = load(rp)
                        img = load(png)
                        flip, _ = compute_flip(ref, img)
                        rows.append({
                            "method": mname, "scene": scene, "split": "test" if scene in TEST else ("test2" if scene in TEST2 else ("test3" if scene in TEST3 else ("test4" if scene in TEST4 else ("test5" if scene in TEST5 else "val")))),
                            "res": res, "regime": regime, "image": png.name,
                            "flip": flip, "ssim": compute_ssim_rgb(ref, img), "psnr": compute_psnr(ref, img),
                        })
    (out / "scores.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    with (out / "scores.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Per-scene means (motion = mean of its scored frames), then the mean over scenes.
    agg: dict = {}
    for r in rows:
        k = (r["method"], r["split"], r["regime"], r["res"], r["scene"])
        agg.setdefault(k, []).append(r)
    per_scene = {k: {m: float(np.mean([x[m] for x in v])) for m in ("flip", "ssim", "psnr")} for k, v in agg.items()}
    summary: dict = {}
    for (meth, split, regime, res, scene), v in per_scene.items():
        summary.setdefault((meth, split, regime, res), {})[scene] = v
    lines = []
    for split in ("test", "val", "test2", "test3", "test4", "test5"):
        lines.append(f"\n## {split}\n")
        lines.append("| method | regime | res | mean FLIP | mean SSIM | mean PSNR | per-scene FLIP | n scenes |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for (meth, sp, regime, res), scenes in sorted(summary.items(), key=lambda kv: (kv[0][2], kv[0][3], np.mean([s["flip"] for s in kv[1].values()]))):
            if sp != split:
                continue
            fl = np.mean([s["flip"] for s in scenes.values()])
            ss = np.mean([s["ssim"] for s in scenes.values()])
            ps = np.mean([s["psnr"] for s in scenes.values()])
            per = " / ".join(f"{sc}:{scenes[sc]['flip']:.3f}" for sc in sorted(scenes))
            lines.append(f"| {meth} | {regime} | {res} | {fl:.4f} | {ss:.4f} | {ps:.2f} | {per} | {len(scenes)} |")
    text = "\n".join(lines)
    (out / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
