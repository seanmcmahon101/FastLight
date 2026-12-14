"""Calibrate at a common time budget, using timings only. Evaluate unseen seeds."""

import argparse
import json
import random

import numpy as np
import torch

from engine import SCENES
from fastlight import summarize, write_table
from metrics import OUT, compare, get_ref, save
from study import create, restart


def calibrate(arm, scene, size, budget, log, sustained=False):
    # Initial guesses only. The actual selection uses fresh timing samples.
    n = max(
        1,
        int(
            dict(pt=360, nrc=15, original=12, preview=104, fixed=110, qmc=260)[arm]
            * (budget / 33.33)
            * (128 / size) ** 2
        ),
    )
    n = min(n, 1024)
    trials = {}
    for k in range(7):
        m = create(arm, size, n, 0)
        m = restart(m, scene, 8214 + k)
        for _ in range(16 if sustained else 4):
            m.render()
        times = [m.render()[1]["total_ms"] for _ in range(12 if sustained else 7)]
        ms = float(np.percentile(times, 75 if sustained else 50))
        trials[n] = ms
        log.append(dict(scene=scene, method=arm, spp=n, ms=ms))
        del m
        if 0.87 * budget <= ms <= 0.96 * budget or (n == 1 and ms > budget):
            break
        overhead = min(ms * 0.6, 8.0 if arm in ("original", "nrc") else 1.0)
        target = round(n * (budget * 0.92 - overhead) / (ms - overhead))
        target = int(np.clip(target, 1, 1024))
        if target in trials:
            break
        n = target
    under = [i for i, v in trials.items() if v <= budget * 0.98]
    return max(under) if under else min(trials)


def run(args):
    size = args.size
    out = OUT / "research" / args.name
    out.mkdir(exist_ok=True, parents=True)
    (out / "config.json").write_text(
        json.dumps(dict(gpu=torch.cuda.get_device_name(), args=vars(args)), indent=2)
    )
    refs = {s: get_ref(s, size) for s in SCENES}
    jobs = [(a, s) for a in args.arms for s in SCENES]
    random.Random(551).shuffle(jobs)
    rows = []
    log = []
    for arm, scene in jobs:
        n = calibrate(arm, scene, size, args.budget, log, args.sustained)
        write_table(out / "calibration.csv", log)
        m = create(arm, size, n, 12)
        samples = []
        images = []
        for k in range(args.repeats):
            m = restart(m, scene, 736201 + k)
            for j in range(24):
                a, stats = m.render()
                if j >= 16:
                    if args.sustained:
                        images.append(a)
                    else:
                        stats.update(compare(a, refs[scene]))
                    samples.append(stats)
            if k == 0:
                save(out / scene / arm, a)
        del m
        if args.sustained:
            for stats, img in zip(samples, images, strict=True):
                stats.update(compare(img, refs[scene]))
        write_table(out / scene / (arm + ".csv"), samples)
        row = dict(scene=scene, method=arm, spp=n, **summarize(samples))
        row["in_budget"] = row["total_ms"] <= args.budget
        row["at_error"] = row["relmse"] <= 0.02 and row["flip"] <= 0.1
        print(
            scene,
            arm,
            n,
            *(round(row[k], 5) for k in ["total_ms", "rpp", "relmse", "flip"]),
            row["in_budget"],
            flush=True,
        )
        rows.append(row)
        write_table(out / "results.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--budget", type=float, default=1000 / 30)
    p.add_argument("--name", default="timed")
    p.add_argument(
        "--arms",
        nargs="+",
        choices=["preview", "fixed", "pt", "original", "qmc", "nrc"],
        default=["preview", "fixed", "pt", "qmc", "nrc", "original"],
    )
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--sustained", action="store_true")
    args = p.parse_args()
    if not 128 <= args.size <= 512 or args.budget <= 0 or args.repeats < 1:
        p.error("Invalid time protocol")
    run(args)
