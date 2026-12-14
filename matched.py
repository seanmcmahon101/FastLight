"""Match frame times with independent calibration samples. Keep all misses visible."""

import argparse
import json
import random
from dataclasses import asdict, replace

import numpy as np
import torch

from engine import METHODS, SCENES, Config, Renderer
from fastlight import summarize, trial, write_table
from metrics import OUT, get_ref


def calibrate(scene, method, config, ms, history):
    # Use times alone to choose spp. Use different seeds for reported frames.
    n = dict(pt=280, nrc=16, cv=13, physics=13)[method]
    attempts = {}
    for i in range(6):
        m = Renderer(scene, method, replace(config, spp=n, switch=0), 1043 + i)
        m.render()
        elapsed = np.median([m.render()[1]["total_ms"] for _ in range(5)])
        history.append(dict(scene=scene, method=method, spp=n, ms=elapsed))
        attempts[n] = elapsed
        if abs(elapsed - ms) < ms * 0.035:
            break
        overhead = 0 if method == "pt" else min(elapsed * 0.7, 8.0)
        next_n = int(np.clip(round(n * (ms - overhead) / (elapsed - overhead)), 1, 768))
        if next_n in attempts:
            break
        n = next_n
    return min(attempts, key=lambda k: abs(attempts[k] - ms))


def run(args):
    c = Config()
    out = OUT / args.name
    out.mkdir(parents=True, exist_ok=True)
    info = dict(config=asdict(c), args=vars(args), gpu=torch.cuda.get_device_name())
    (out / "config.json").write_text(json.dumps(info, indent=2))
    refs = {s: get_ref(s, c.size) for s in SCENES}
    jobs = [(s, m) for s in SCENES for m in METHODS]
    history, table = [], []
    random.Random(3321).shuffle(jobs)
    for scene, m in jobs:
        n = calibrate(scene, m, c, args.ms, history)
        write_table(out / "calibration.csv", history)
        samples = []
        for i in range(args.repeats):
            rows = trial(
                scene,
                m,
                replace(c, spp=n),
                12451 + i,
                24,
                refs,
                out / scene / m / f"run-{i}",
            )
            samples.extend(rows[-8:])
        stats = summarize(samples)
        record = dict(
            scene=scene,
            method=m,
            spp=n,
            **stats,
            within_10pct=abs(stats["total_ms"] / args.ms - 1) <= 0.10,
            at_target=stats["relmse"] <= 0.02 and stats["flip"] <= 0.10,
        )
        table.append(record)
        print(
            scene,
            m,
            n,
            round(stats["total_ms"], 2),
            round(stats["rpp"], 2),
            round(stats["relmse"], 5),
            round(stats["flip"], 4),
            flush=True,
        )
        write_table(out / "results.csv", table)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ms", type=float, default=1000 / 30)
    p.add_argument("--name", default="matched")
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    if args.ms < 1 or args.repeats < 1:
        p.error("Positive frame budget and repeat count required")
    run(args)
