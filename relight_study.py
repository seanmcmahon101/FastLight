"""Paired light-change study for Settings.change_reset.

The light switches at frame 8 as in `study.py validation`, and the +7 checkpoint
is that protocol's measured frame. Every arm renders the same held-out seeds, so
per-seed differences are paired. Use a fresh --name to keep a recorded study.
"""

import argparse
import json
from dataclasses import asdict, replace

import numpy as np
import torch

from bias import assess
from fastlight import write_table
from metrics import OUT, compare, get_ref, save
from probe import RELIGHT_RAMP, PreviewRenderer
from study import ARMS, interval

RELIGHT = {
    "preview": ARMS["preview"],
    "preview_relight": replace(ARMS["preview"], change_reset=True),
    "fixed": ARMS["fixed"],
}
PAIRS = [
    ("preview_relight", "preview"),
    ("preview_relight", "fixed"),
    ("preview", "fixed"),
]
CHECKPOINTS = (0, 7)  # Frames after the switch with FLIP and bias tests.


def run(args, out):
    refs = {
        s: np.stack([get_ref(s, args.size, 65536, 812467 + j) for j in range(4)])
        for s in ("diffuse", "dynamic")
    }
    errors, rows, arms = {}, [], {}
    for arm, spec in RELIGHT.items():
        c = replace(spec, size=args.size, spp=args.spp, switch=args.switch)
        m = PreviewRenderer("dynamic", c)
        m.render()
        m.render()
        err = np.zeros((args.runs, args.frames))
        kept = {k: [] for k in CHECKPOINTS}
        flips = {k: [] for k in CHECKPOINTS}
        for i in range(args.runs):
            m.reset("dynamic", args.seed + i)
            for f in range(args.frames):
                image, r = m.render()
                after = f - args.switch
                stats = compare(image, refs[r["state"]][0], after in kept)
                err[i, f] = stats["relmse"]
                rows.append(
                    dict(
                        arm=arm,
                        seed=args.seed + i,
                        frame=f,
                        after_switch=after,
                        relmse=stats["relmse"],
                        signed_error=stats["signed_error"],
                    )
                )
                if after in kept:
                    kept[after].append(image)
                    flips[after].append(stats["flip"])
        errors[arm] = err
        arms[arm] = {"mean_relmse_by_frame": err.mean(0).tolist()}
        for k in CHECKPOINTS:
            report = assess(np.stack(kept[k]), refs["dynamic"])
            report.update(
                relmse=float(err[:, args.switch + k].mean()),
                flip=float(np.mean(flips[k])),
            )
            arms[arm][f"plus{k}"] = report
        save(out / f"{arm}-plus7", kept[7][0])
        print(arm, {k: round(arms[arm][f"plus{k}"]["relmse"], 6) for k in CHECKPOINTS})
        del m
    pairs = {}
    for a, b in PAIRS:
        pairs[f"{a}_vs_{b}"] = series = []
        for f in range(args.switch, args.frames):
            # Paired per-seed difference, relative to the baseline arm's mean.
            d = (errors[a][:, f] - errors[b][:, f]) / errors[b][:, f].mean()
            series.append(
                dict(
                    after_switch=f - args.switch, mean=float(d.mean()), ci95=interval(d)
                )
            )
    write_table(out / "frames.csv", rows)
    summary = dict(arms=arms, relative_relmse=pairs)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    (out / "relight.svg").write_text(
        chart(pairs, args, ["preview_vs_fixed", "preview_relight_vs_fixed"]),
        encoding="utf-8",
    )
    for name, series in pairs.items():
        print(name)
        for p in series:
            lo, hi = p["ci95"]
            mean, lo, hi = (100 * v for v in (p["mean"], lo, hi))
            print(f"  +{p['after_switch']:2d} {mean:+6.2f}% [{lo:+6.2f}, {hi:+6.2f}]")


def chart(pairs, args, keys):
    """Static SVG: paired relMSE change vs the fixed filter, with 95% CI bands."""
    names = {
        "preview_vs_fixed": ("FastLight 2 preview", "--s2"),
        "preview_relight_vs_fixed": ("+ change_reset", "--s1"),
    }
    w, h, left, right, top, bottom = 720, 380, 64, 150, 64, 48
    n = len(pairs[keys[0]])
    lows = [100 * p["ci95"][0] for k in keys for p in pairs[k]]
    highs = [100 * p["ci95"][1] for k in keys for p in pairs[k]]
    lo, hi = min(lows + [0]), max(highs + [0])
    step = 1 if hi - lo <= 6 else 2
    # Snap to whole steps so the zero (fixed filter) line is always a tick.
    lo, hi = step * np.floor(lo / step), step * np.ceil(hi / step)

    def x(i):
        return left + (w - left - right) * i / (n - 1)

    def y(v):
        return top + (h - top - bottom) * (hi - v) / (hi - lo)

    # Reference palette slots 1 and 2, with their dark-surface steps.
    style = (
        "svg{--bg:#fff;--ink:#191919;--ink2:#666;--grid:#e6e6e6;"
        "--s1:#257de0;--s2:#f47230}"
        "@media (prefers-color-scheme:dark){svg{--bg:#191919;--ink:#efefef;"
        "--ink2:#9c9c9c;--grid:#333;--s1:#338ced;--s2:#e76624}}"
        "text{fill:var(--ink2)}.t{fill:var(--ink);font-weight:600;font-size:14px}"
    )
    subtitle = (
        f"{args.size}², {args.spp} spp, {args.runs} paired held-out seeds. "
        "Shaded: 95% CI. Below 0: better than the fixed filter."
    )
    svg = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
            'font-family="system-ui, Segoe UI, sans-serif" font-size="12">'
        ),
        f"<style>{style}</style>",
        f'<rect width="{w}" height="{h}" fill="var(--bg)"/>',
        (
            f'<text class="t" x="{left}" y="22">'
            "relMSE vs fixed spatial filter after a light switch</text>"
        ),
        f'<text x="{left}" y="40">{subtitle}</text>',
    ]
    v = lo
    while v <= hi:
        ink = "--ink2" if v == 0 else "--grid"
        svg.append(
            f'<line x1="{left}" x2="{w - right}" y1="{y(v):.1f}" y2="{y(v):.1f}" '
            f'stroke="var({ink})"/>'
            f'<text x="{left - 8}" y="{y(v) + 4:.1f}" text-anchor="end">'
            f"{v:+.0f}%</text>"
        )
        v += step
    for i in range(0, n, 2):
        svg.append(
            f'<text x="{x(i):.1f}" y="{h - bottom + 18}" '
            f'text-anchor="middle">+{i}</text>'
        )
    svg.append(
        f'<text x="{(left + w - right) / 2}" y="{h - 10}" text-anchor="middle">'
        "Frames after the light switch</text>"
    )
    svg.append(f'<text x="{w - right + 8}" y="{y(0) + 4:.1f}">Fixed filter</text>')
    ends = []
    for k in keys:
        label, var = names[k]
        pts = pairs[k]
        band = [(x(i), y(100 * p["ci95"][1])) for i, p in enumerate(pts)]
        band += [
            (x(i), y(100 * p["ci95"][0])) for i, p in reversed(list(enumerate(pts)))
        ]
        path = " ".join(f"{a:.1f},{b:.1f}" for a, b in band)
        svg.append(f'<polygon points="{path}" fill="var({var})" opacity="0.16"/>')
        line = " ".join(
            f"{x(i):.1f},{y(100 * p['mean']):.1f}" for i, p in enumerate(pts)
        )
        svg.append(
            f'<polyline points="{line}" fill="none" stroke="var({var})" '
            'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
        )
        for i, p in enumerate(pts):
            # Hover target larger than the line, with a native tooltip.
            mean, a, b = (100 * v for v in (p["mean"], *p["ci95"]))
            svg.append(
                f'<circle cx="{x(i):.1f}" cy="{y(mean):.1f}" r="8" fill="transparent">'
                f"<title>{label}, +{i} frames: {mean:+.2f}% "
                f"(95% CI {a:+.2f} to {b:+.2f})</title></circle>"
            )
        ends.append([y(100 * pts[-1]["mean"]), label, var])
    # Keep the two end labels apart.
    ends.sort()
    if len(ends) == 2 and ends[1][0] - ends[0][0] < 16:
        mid = (ends[0][0] + ends[1][0]) / 2
        ends[0][0], ends[1][0] = mid - 8, mid + 8
    for yy, label, var in ends:
        svg.append(
            f'<circle cx="{w - right + 12}" cy="{yy:.1f}" r="4" fill="var({var})"/>'
            f'<text x="{w - right + 22}" y="{yy + 4:.1f}" '
            f'style="fill:var(--ink)">{label}</text>'
        )
    svg.append("</svg>")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="relight")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--spp", type=int, default=8)
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--switch", type=int, default=8)
    # Held out: the ramp was chosen while exploring seeds 519040-519069.
    p.add_argument("--seed", type=int, default=730000)
    args = p.parse_args()
    if args.runs < 2 or args.switch < 2 or args.frames < args.switch + 8:
        p.error("Need 2+ runs, a switch at frame 2+, and 8+ frames after it")
    out = OUT / "research" / args.name
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(
        args=vars(args),
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        relight_ramp=RELIGHT_RAMP,
        variants={k: asdict(v) for k, v in RELIGHT.items()},
    )
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    run(args, out)
