"""Independent online runs and confidence intervals for the corrected estimator."""

import argparse
import csv
import json
from dataclasses import asdict

import numpy as np
import torch
from scipy.stats import t

from engine import SCENES, Config, Renderer
from metrics import OUT, compare, get_ref, save


def assess(images, refs):
    # Separate reference replicas account for finite-SPP reference noise.
    # Use each independent render (not each pixel) as one observation.
    x, y = (np.mean(a, axis=(1, 2, 3), dtype=np.float64) for a in (images, refs))
    m, n = len(x), len(y)
    v, u = x.var(ddof=1) / m, y.var(ddof=1) / n
    df = (v + u) ** 2 / (v * v / (m - 1) + u * u / (n - 1))
    radius = t.ppf(0.975, df) * np.sqrt(v + u)
    bias = x.mean() - y.mean()
    return dict(
        signed_bias=bias,
        ci95=[bias - radius, bias + radius],
        includes_zero=bool(abs(bias) <= radius),
        mean_pixel_variance=float(images.var(0, ddof=1, dtype=np.float64).mean()),
        mean_image_mse=float(np.mean((images.mean(0) - refs.mean(0)) ** 2)),
        reference_mean_se=float(np.sqrt(u)),
    )


def run(args):
    c = Config(size=args.size, spp=args.spp, switch=args.frames // 2)
    out = OUT / args.name
    out.mkdir(exist_ok=True, parents=True)
    info = dict(config=asdict(c), args=vars(args), gpu=torch.cuda.get_device_name())
    config_path = out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != info:
        raise ValueError("Use a new --name for changed trial settings")
    config_path.write_text(json.dumps(info, indent=2))
    summary = {}
    for scene in SCENES:
        refs = np.stack(
            [
                get_ref(scene, c.size, args.ref_spp, 812467 + j)
                for j in range(args.replicas)
            ]
        )
        images = []
        rows = []
        for i in range(args.runs):
            seed = 30000 + i
            path = out / f"{scene}-{seed}.npz"
            if path.exists():
                with np.load(path) as data:
                    image, rec = data["image"], json.loads(str(data["row"]))
            else:
                model = Renderer(scene, args.method, c, seed)
                for _ in range(args.frames):
                    image, rec = model.render()
                rec.update(compare(image, refs[0]))
                np.savez(path, image=image, row=json.dumps(rec))
            rows.append(rec)
            images.append(image)
            if (i + 1) % 20 == 0:
                print(scene, i + 1, flush=True)
        images = np.stack(images)
        save(out / (scene + "-mean"), images.mean(0))
        summary[scene] = assess(images, refs)
        print(scene, summary[scene], flush=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        with (out / (scene + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--spp", type=int, default=2)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--replicas", type=int, default=4)
    p.add_argument("--ref-spp", type=int, default=65536)
    p.add_argument("--name", default="bias")
    p.add_argument(
        "--method", choices=("pt", "nrc", "cv", "physics"), default="physics"
    )
    args = p.parse_args()
    if min(args.runs, args.replicas, args.frames) < 2:
        p.error("Need >=2 runs, references and frames")
    run(args)
