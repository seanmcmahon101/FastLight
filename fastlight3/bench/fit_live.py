import argparse
from pathlib import Path
import time, math
import random
import torch as t
import numpy as np
from .data import read
from ..network import Model
from ..reconstruct import measure

TRAIN = [
    "bathroom",
    "classroom",
    "cornell-box",
    "veach-mis",
    "house",
    "lamp",
    "glass-of-water",
    "lego",
    "coffee",
]
VAL = ["staircase2", "living-room-3"]
FMT = t.channels_last


def example(d, i):
    stream = d.parent.name
    a, p, ref = read(d, i, d.parent.parent / "tune", 4 if stream == "low" else 12)
    x = measure(a, p)
    return t.cat([x, ref.permute(2, 0, 1)[None]], 1).contiguous(memory_format=FMT)


def training(args):
    start = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    t.manual_seed(args.seed)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    net = Model("live").cuda().to(memory_format=FMT)
    opt = t.optim.AdamW(
        net.parameters(), lr=args.lr, betas=(0.9, 0.995), weight_decay=0.002, fused=True
    )
    print("args", vars(args), flush=True)
    print("parameters", sum(x.numel() for x in net.parameters()), flush=True)
    sets = []
    for label in TRAIN:
        for stream in ("tune", "mid", "low"):
            for k in range(min(args.samples, dict(tune=12, mid=8, low=10)[stream])):
                sets.append(example(Path(args.data, stream, label), k))
    val = {
        label + "_" + stream: [
            example(Path(args.data, stream, label), k) for k in range(args.valid)
        ]
        for label in VAL
        for stream in ("tune", "low", "mid")
    }
    print(f"loaded {len(sets)} images {time.perf_counter() - start:.2f}s", flush=True)

    @t.no_grad()
    def validate():
        results = {}
        for label, test in val.items():
            stats = []
            for z in test:
                with t.autocast("cuda", dtype=t.float16):
                    y = net(z[:, :24])
                r = z[:, 24:]
                stats.append(
                    t.stack(
                        [
                            ((y - r).square() / (r.square() + 0.01)).mean(),
                            (y - r).abs().mean(),
                            (y - r).mean(),
                        ]
                    )
                )
            results[label] = [round(float(x), 7) for x in t.stack(stats).mean(0)]
        return results

    batch = args.batch
    steps = args.steps
    size = args.tile
    import itertools

    perms = [
        t.tensor(
            [3 * i + (j if i == 7 else order[j]) for i in range(9) for j in range(3)],
            device="cuda",
        )
        for order in itertools.permutations(range(3))
    ]
    gains = t.tensor([1.0] * 21 + [0.0] * 2 + [1.0] * 4, device="cuda")[
        None, :, None, None
    ]
    losses = []
    for step in range(1, steps + 1):
        crops = []
        for i in range(batch):
            x = random.choice(sets)
            h, w = x.shape[-2:]
            iy = random.randrange(h - size + 1)
            ix = random.randrange(w - size + 1)
            crops.append(x[:, :, iy : iy + size, ix : ix + size])
        z = t.cat(crops, 0)
        aug = random.randrange(4)
        if aug & 1:
            z = z.flip(-1)
        if aug & 2:
            z = z.transpose(-1, -2)

        z = t.index_select(z, 1, random.choice(perms))
        z = z * (
            1
            + (t.empty(batch, 1, 1, 1, device="cuda").uniform_(-1.4, 1.4).exp() - 1)
            * gains
        )
        z = z.contiguous(memory_format=FMT)
        lr = (
            args.lr
            * min(1.0, step / 80.0)
            * (0.10 + 0.90 * (1 + math.cos(math.pi * step / steps)) * 0.5)
        )
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with t.autocast("cuda", dtype=t.bfloat16):
            pred = net(z[:, :24])
        pred = pred[:, :, 6:-6, 6:-6]
        target = z[:, 24:, 6:-6, 6:-6]
        diff = (pred - target) / (target + 0.085)
        sq = diff.square()
        loss = (t.sqrt(0.0001 + t.log1p(sq)) + 0.34 * t.log1p(16 * sq)).mean()
        # Discourage spatially coherent drifts in exposure.
        local = t.nn.functional.avg_pool2d(diff.clip(-1.5, 1.5), 8)
        loss = loss + 0.15 * t.sqrt(0.0001 + local.square()).mean()
        loss.backward()
        t.nn.utils.clip_grad_norm_(net.parameters(), 0.2)
        opt.step()
        losses.append(loss.detach())
        if step in (1, 50) or step % args.interval == 0 or step == steps:
            cost = t.stack(losses).mean().item()
            if not math.isfinite(cost):
                raise FloatingPointError(step)
            losses.clear()
            stats = validate()
            print(
                f"{step:5d} {time.perf_counter() - start:6.1f}s {cost:.6f} {stats}",
                flush=True,
            )
            if step >= args.interval or step == steps:
                t.save(net.state_dict(), output / f"step-{step}.pt")
    print("done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--out", default="../models/live")
    ap.add_argument("--samples", type=int, default=7)
    ap.add_argument("--valid", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.0015)
    ap.add_argument("--steps", type=int, default=14000)
    ap.add_argument("--tile", type=int, default=64)
    ap.add_argument("--interval", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=97031)
    training(ap.parse_args())
