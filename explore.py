"""Development sweeps. Separate seeds from reported benchmarks."""

import sys
from dataclasses import replace

import numpy as np

from fastlight import write_table
from metrics import OUT, compare, get_ref, save
from probe import SCENES, PreviewRenderer, Settings


def evaluate(configs, name="dev", scenes=SCENES, frames=32, runs=3, window=8):
    rows = []
    for tag, c in configs.items():
        m = PreviewRenderer(scenes[0], c)
        m.render()
        m.render()
        for scene in scenes:
            ref = get_ref(scene, c.size)
            sample = []
            for k in range(runs):
                m.reset(scene, 88031 + k)
                for j in range(frames):
                    a, row = m.render()
                    if j >= frames - window:
                        row.update(compare(a, ref))
                        sample.append(row)
            save(OUT / name / scene / tag, a)
            stats = {
                f: float(np.mean([r[f] for r in sample]))
                for f in (
                    "total_ms",
                    "rpp",
                    "relmse",
                    "flip",
                    "signed_error",
                    "training_ms",
                    "inference_ms",
                    "loss",
                )
            }
            print(
                f"{tag:14} {scene:8}",
                " ".join(
                    f"{stats[f]:.5f}"
                    for f in ("total_ms", "rpp", "relmse", "flip", "signed_error")
                ),
                flush=True,
            )
            rows.append(dict(tag=tag, scene=scene, **stats))
            write_table(OUT / name / "grid.csv", rows)
        del m
    return rows


if __name__ == "__main__":
    base = Settings(spp=int(sys.argv[1]) if len(sys.argv) > 1 else 8)
    variants = {
        "probe": base,
        "no_guide": replace(base, guide=0),
        "no_nn": replace(base, neural=False),
        "qmc": replace(base, neural=False, spatial=0),
        "no_spatial": replace(base, spatial=0),
        "soft": replace(base, spatial=0.55),
        "restir": replace(base, restir=True),
        "no_penalty": replace(base, penalty=0),
    }
    evaluate(variants)
