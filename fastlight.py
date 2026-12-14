"""FastLight command line renderer and consumer-GPU benchmark."""

import argparse
import csv
import json
import random
from dataclasses import asdict, replace

import numpy as np
import torch

from engine import METHODS, SCENES, Config, Renderer
from metrics import OUT, compare, get_ref, save


def write_table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    fields = [
        "rpp",
        "total_ms",
        "trace_other_ms",
        "training_ms",
        "inference_ms",
        "training_rays",
        "render_rays",
        "relmse",
        "flip",
        "signed_error",
        "mse",
    ]
    stats = {key: float(np.mean([row[key] for row in rows])) for key in fields}
    stats["p95_ms"] = float(np.percentile([row["total_ms"] for row in rows], 95))
    return stats


def trial(
    scene, method, c, seed, frames, ref, directory, record_all=False, weights=None
):
    model = Renderer(scene, method, c, seed, weights)
    rows = []
    for i in range(frames):
        image, row = model.render()
        row.update(compare(image, ref[row["state"]]))
        rows.append(row)
        if record_all:
            save(directory / f"frame-{i:04d}", image)
    save(directory / "last", image)
    write_table(directory / "frames.csv", rows)
    return rows


def recover(rows, switch, window):
    # First pair after switch within 10% of final steady error in both metrics.
    if switch >= len(rows) or not switch:
        return None
    bound = summarize(rows[-window:])
    for i in range(switch, len(rows) - 1):
        if all(
            row[k] <= bound[k] * 1.1
            for row in rows[i : i + 2]
            for k in ("relmse", "flip")
        ):
            return i - switch + 1
    return None


def compare_budget(table, args):
    decisions = {}
    for scene in args.scenes:
        arms = {}
        for method in args.methods:
            valid = [
                r
                for r in table
                if r["scene"] == scene
                and r["method"] == method
                and r["total_ms"] <= args.budget
            ]
            hits = [
                r
                for r in valid
                if r["relmse"] <= args.relmse and r["flip"] <= args.flip
            ]
            arms[method] = dict(
                min_rpp_at_target=min(hits, key=lambda r: r["rpp"], default=None),
                best_relmse_under_budget=min(
                    valid, key=lambda r: r["relmse"], default=None
                ),
            )
        a = arms.get("physics", {}).get("min_rpp_at_target")
        b = arms.get("nrc", {}).get("min_rpp_at_target")
        saving = 1 - a["rpp"] / b["rpp"] if a and b else None
        decisions[scene] = dict(
            methods=arms,
            saving_vs_nrc=saving,
            meets_ray_goal=saving is not None and saving >= 0.30,
        )
    return decisions


def run(args):
    c = Config(**{k: getattr(args, k) for k in Config.__annotations__})
    out = OUT / args.name
    out.mkdir(exist_ok=True, parents=True)
    metadata = dict(
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        settings=vars(args),
    )
    (out / "config.json").write_text(json.dumps(metadata, indent=2))
    print(metadata)
    needed = set(args.scenes)
    if "dynamic" in needed:
        needed.add("diffuse")
    refs = {s: get_ref(s, c.size, args.ref_spp) for s in sorted(needed)}
    for s, r in refs.items():
        save(out / s / "reference", r)
    if args.command == "reference":
        return
    # Exclude library startup and JIT, discard all warmup weights and reservoirs.
    for m in args.methods:
        warm = Renderer(args.scenes[0], m, replace(c, spp=1), 908)
        warm.render()
        warm.render()
    jobs = [
        (scene, method, replace(c, spp=n), "")
        for scene in args.scenes
        for method in args.methods
        for n in args.grid
    ]
    if args.command == "sweep":
        jobs = []
        for scene in args.scenes:
            for key, values in dict(
                width=[32, 64],
                layers=[2, 4],
                lr=[0.001, 0.008],
                penalty=[0.0, 0.25, 2.0, 4.0],
                batch=[512, 4096],
                ratio=[1, 2, 8],
            ).items():
                for v in values:
                    if v != getattr(c, key):
                        jobs.append(
                            (scene, "physics", replace(c, **{key: v}), f"{key}-{v}")
                        )
            jobs.append((scene, "physics", c, "default"))
    random.Random(args.seed).shuffle(jobs)
    table = []
    for scene, m, config, label in jobs:
        all_rows, recovery = [], []
        directory = out / scene / (label or f"{m}-{config.spp}")
        for i in range(args.repeats):
            rows = trial(
                scene,
                m,
                config,
                args.seed + i,
                args.frames,
                refs,
                directory / f"run-{i}",
                args.save_frames,
            )
            all_rows.extend(rows[-args.window :])
            if scene == "dynamic":
                delay = recover(rows, config.switch, args.window)
                if delay is not None:
                    recovery.append(delay)
        summary = dict(
            scene=scene,
            method=m,
            setting=label,
            spp=config.spp,
            **summarize(all_rows),
            recovered_runs=len(recovery),
            frames_to_recover=float(np.mean(recovery)) if recovery else None,
        )
        table.append(summary)
        print(
            f"{scene:8} {m:7} {label or str(config.spp):12} "
            f"{summary['rpp']:7.1f} rpp  {summary['total_ms']:7.2f} ms  "
            f"relMSE {summary['relmse']:.5f}  FLIP {summary['flip']:.4f}",
            flush=True,
        )
        write_table(out / "results.csv", table)
    if args.command == "bench":
        result = compare_budget(table, args)
        (out / "budget.json").write_text(json.dumps(result, indent=2))
        from report import build

        build(out)
    print(out)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command",
        choices=["render", "bench", "reference", "sweep"],
        nargs="?",
        default="render",
    )
    p.add_argument("--scenes", nargs="+", choices=SCENES)
    p.add_argument("--methods", nargs="+", choices=METHODS)
    for key, value in asdict(Config()).items():
        p.add_argument("--" + key, type=type(value), default=value)
    p.add_argument("--grid", type=int, nargs="+")
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--window", type=int, default=4)
    p.add_argument("--ref-spp", type=int, default=65536)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--seed", type=int, default=5701)
    p.add_argument("--save-frames", action="store_true")
    p.add_argument("--name")
    p.add_argument(
        "--budget", type=float, default=1000 / 30, help="mean frame budget, ms"
    )
    p.add_argument("--relmse", type=float, default=0.02)
    p.add_argument("--flip", type=float, default=0.10)
    return p


if __name__ == "__main__":
    p = parser()
    args = p.parse_args()
    args.scenes = args.scenes or (
        ["diffuse"] if args.command in ("render", "sweep") else list(SCENES)
    )
    args.methods = args.methods or (
        list(METHODS) if args.command == "bench" else ["physics"]
    )
    args.grid = args.grid or ([1, 4, 16, 64] if args.command == "bench" else [args.spp])
    args.name = args.name or args.command
    args.window = min(args.window, args.frames)
    if min(args.frames, args.window, args.repeats, args.ref_spp, *args.grid) < 1:
        p.error("Positive frame, window, repeat and sample counts required.")
    if (
        "dynamic" in args.scenes
        and args.command == "bench"
        and args.frames - args.window < args.switch
    ):
        p.error("The measurement window must follow the light change")
    run(args)
