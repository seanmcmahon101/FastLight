"""H4 only. Pretrain on 32 two-sphere rooms, evaluate on three-sphere rooms."""

import argparse
import json
from dataclasses import asdict

import numpy as np
import torch

from engine import SCENES, Config, Renderer
from fastlight import summarize, trial, write_table
from metrics import OUT, get_ref


def run(args):
    c = Config(spp=2, switch=0)
    out = OUT / args.name
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(9237)
    model = Renderer("diffuse", "physics", c, 9237)
    order = []
    cost = 0
    for _ in range(args.epochs):
        for room in rng.permutation(np.arange(4, 36)).tolist():
            cost += int(model.train(offline_room=room)[0])
            model.frame += 1
            order.append(room)
    weights = model.net.state_dict()
    torch.save(weights, out / "pretrained.pt")
    print("Offline rays", cost, flush=True)
    info = dict(
        config=asdict(c),
        args=vars(args),
        gpu=torch.cuda.get_device_name(),
        pretraining_rays=cost,
        room_order=order,
    )
    (out / "config.json").write_text(json.dumps(info, indent=2))
    refs = {s: get_ref(s, c.size) for s in SCENES}
    results = []
    for scene in SCENES:
        groups = {}
        for start in ("random", "pretrained"):
            groups[start] = [
                trial(
                    scene,
                    "physics",
                    c,
                    64310 + i,
                    args.frames,
                    refs,
                    out / scene / start / f"run-{i}",
                    weights=weights if start == "pretrained" else None,
                )
                for i in range(args.runs)
            ]
        steady = summarize([row for rows in groups["random"] for row in rows[-4:]])
        for start, runs in groups.items():
            warm = []
            for rows in runs:
                for i in range(len(rows) - 1):
                    if all(
                        row[k] <= steady[k] * 1.1
                        for row in rows[i : i + 2]
                        for k in ("relmse", "flip")
                    ):
                        warm.append(i + 1)
                        break
            early = summarize([row for rows in runs for row in rows[:4]])
            record = dict(
                scene=scene,
                start=start,
                runs=len(runs),
                reached=len(warm),
                mean_frames_if_reached=float(np.mean(warm)) if warm else None,
                early_relmse=early["relmse"],
                early_flip=early["flip"],
                steady_random_relmse=steady["relmse"],
                steady_random_flip=steady["flip"],
            )
            print(record, flush=True)
            results.append(record)
        write_table(out / "results.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--name", default="pretrain")
    p.add_argument("--runs", type=int, default=8)
    p.add_argument("--frames", type=int, default=20)
    args = p.parse_args()
    if args.frames < 8 or min(args.epochs, args.runs) < 1:
        p.error("Use at least 8 frames and positive runs and epochs")
    run(args)
