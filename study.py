"""Frozen research-preview protocols. Use a fresh output name for a new study."""

import argparse
import json
import random
from dataclasses import asdict, replace
from time import perf_counter

import numpy as np
import torch
from scipy.stats import t

from bias import assess
from engine import SCENES, Config, Renderer
from fastlight import summarize, write_table
from metrics import OUT, compare, get_ref, save
from probe import PreviewRenderer, Settings

FINAL = Settings(candidates=12, mixture=True)
ARMS = {
    "preview": FINAL,
    "restir": replace(FINAL, restir=True),
    "fixed": replace(FINAL, neural=False, mixture=False),
    "uniform": replace(FINAL, neural=False),
    "no_physics": replace(FINAL, penalty=0),
    "no_mixture": replace(FINAL, mixture=False),
    "no_light": replace(FINAL, connections=False),
    "qmc": Settings(neural=False, connections=False, spatial=0),
    "incident": Settings(connections=False, spatial=0, penalty=0),
    "original": "physics",
    "pt": "pt",
    "nrc": "nrc",
}


def create(arm, size, spp, switch):
    spec = ARMS[arm]
    if isinstance(spec, Settings):
        return PreviewRenderer(
            "diffuse", replace(spec, size=size, spp=spp, switch=switch)
        )
    return Renderer("diffuse", spec, Config(size=size, spp=spp, switch=switch))


def restart(m, scene, seed):
    if isinstance(m, PreviewRenderer):
        m.reset(scene, seed)
        return m
    return Renderer(scene, m.method, m.c, seed)


def interval(x):
    x = np.array(x)
    half = t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [x.mean() - half, x.mean() + half]


def validation(args, out):
    refs = {
        s: np.stack([get_ref(s, args.size, 65536, 812467 + j) for j in range(4)])
        for s in SCENES
    }
    summary = {}
    differences = {}
    for arm in ["preview", "fixed", "uniform", "no_physics"]:
        model = create(arm, args.size, 8, 8)
        model.render()
        model.render()
        summary[arm] = {}
        for s in SCENES:
            samples = []
            records = []
            for i in range(args.runs):
                model = restart(model, s, 519040 + i)
                for _ in range(16):
                    a, r = model.render()
                r.update(compare(a, refs[s][0]))
                samples.append(a)
                records.append(r)
            images = np.stack(samples)
            report = assess(images, refs[s])
            report.update(summarize(records))
            summary[arm][s] = report
            if arm == "preview":
                differences[s] = records
            else:
                for key in ["relmse", "flip", "rpp"]:
                    d = [
                        a[key] - b[key]
                        for a, b in zip(differences[s], records, strict=True)
                    ]
                    report["preview_minus_" + key + "_ci95"] = interval(d)
            save(out / s / (arm + "-mean"), images.mean(0))
            save(out / s / (arm + "-single"), images[0])
            write_table(out / s / (arm + ".csv"), records)
            np.save(out / s / (arm + "-trials.npy"), images)
            (out / "summary.json").write_text(json.dumps(summary, indent=2))
            print(
                arm,
                s,
                report["ci95"],
                round(report["relmse"], 6),
                round(report["flip"], 5),
                report.get("preview_minus_relmse_ci95"),
                flush=True,
            )
        del model


def grid(args, out):
    refs = {s: get_ref(s, args.size) for s in SCENES}
    for scene, image in refs.items():
        save(out / scene / "reference", image)
    rows = []
    jobs = [(tag, n) for tag in args.arms for n in args.grid]
    random.Random(876).shuffle(jobs)
    for tag, n in jobs:
        start = perf_counter()
        m = create(tag, args.size, n, args.frames // 2)
        for _ in range(3):
            m.render()
        warm = perf_counter() - start
        for scene in SCENES:
            trials = []
            path = out / scene / f"{tag}-{n}"
            for i in range(args.repeats):
                m = restart(m, scene, 496783 + i)
                for frame in range(args.frames):
                    a, r = m.render()
                    if frame >= args.frames - args.window:
                        r.update(compare(a, refs[r["state"]]))
                        trials.append(r)
                if i == 0:
                    save(path / "last", a)
            write_table(path / "frames.csv", trials)
            row = dict(
                scene=scene,
                method=tag,
                spp=n,
                setup_and_3_warmups_s=warm,
                **summarize(trials),
            )
            row["passes"] = (
                row["relmse"] <= 0.02
                and row["flip"] <= 0.1
                and row["total_ms"] <= 1000 / 30
            )
            rows.append(row)
            print(
                scene,
                tag,
                n,
                *(round(row[k], 5) for k in ("rpp", "total_ms", "relmse", "flip")),
                row["passes"],
                flush=True,
            )
            write_table(out / "results.csv", rows)
        del m
    decisions = {}
    for s in SCENES:
        decisions[s] = {}
        for arm in args.arms:
            valid = [
                r
                for r in rows
                if r["scene"] == s and r["method"] == arm and r["passes"]
            ]
            decisions[s][arm] = min(valid, key=lambda r: r["rpp"], default=None)
    (out / "budget.json").write_text(json.dumps(decisions, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["validation", "grid"])
    p.add_argument("--name")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--runs", type=int, default=100)
    p.add_argument(
        "--arms",
        nargs="+",
        choices=list(ARMS),
        default=["preview", "fixed", "restir", "incident", "qmc"],
    )
    p.add_argument("--grid", nargs="+", type=int, default=[2, 4, 8, 16, 32, 64])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--window", type=int, default=4)
    args = p.parse_args()
    if (
        args.runs < 2
        or min(args.window, args.repeats, *args.grid) < 1
        or args.window > args.frames // 2
    ):
        p.error("Check sample counts, measurement window and repeat count")
    out = OUT / "research" / (args.name or args.mode)
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(
        args=vars(args),
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        variants={
            k: asdict(v) if isinstance(v, Settings) else v for k, v in ARMS.items()
        },
    )
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    (validation if args.mode == "validation" else grid)(args, out)
