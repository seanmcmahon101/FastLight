"""Paired run-level ablation, using the same seeds for both cache losses."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t


def paired(left, right):
    rows = []
    for path in (left, right):
        with path.open() as f:
            rows.append({int(r["seed"]): r for r in csv.DictReader(f)})
    a, b = rows
    if len(a) < 2 or a.keys() != b.keys():
        raise ValueError("Both arms need the same set of at least two seeds")
    summary = {"runs": len(a)}
    for field in ["relmse", "flip", "mse", "rpp"]:
        values = np.array(
            [[float(group[k][field]) for k in sorted(a)] for group in rows]
        )
        d = values[0] - values[1]
        half = t.ppf(0.975, len(a) - 1) * d.std(ddof=1) / np.sqrt(len(a))
        summary[field] = dict(
            physics=values[0].mean(),
            cv=values[1].mean(),
            percent_change=100 * d.mean() / values[1].mean(),
            difference_ci95=[d.mean() - half, d.mean() + half],
        )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--physics", type=Path, default=Path("outputs/bias"))
    p.add_argument("--cv", type=Path, default=Path("outputs/ablation"))
    args = p.parse_args()
    configs = []
    for path, method in [(args.physics, "physics"), (args.cv, "cv")]:
        info = json.loads((path / "config.json").read_text())
        if info["args"].pop("method") != method:
            p.error("Expected physics and cv trials")
        info["args"].pop("name")
        configs.append(info)
    if configs[0] != configs[1]:
        p.error("Settings differ between trial sets")
    result = {}
    for s in ["diffuse", "dynamic", "glossy", "hidden"]:
        stats = paired(args.physics / (s + ".csv"), args.cv / (s + ".csv"))
        result[s] = stats
        print(s, stats["relmse"], stats["rpp"]["percent_change"])
    (args.physics / "paired.json").write_text(json.dumps(result, indent=2))
