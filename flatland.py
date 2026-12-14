"""Square diffuse enclosure. Exact 2D form factors via crossed strings."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t
from torch import nn


def enclosure(n=16):
    v = torch.tensor([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    side = torch.arange(4).repeat_interleave(n)
    a = v[side].double()
    step = (v.roll(-1, 0)[side].double() - a) / n
    a += step * (torch.arange(4 * n) % n)[:, None]
    b = a + step
    d = lambda x, y: torch.cdist(x, y, compute_mode="donot_use_mm_for_euclid_dist")
    F = (d(a, a) + d(b, b) - d(a, b) - d(b, a)) * (n / 4)
    F[side[:, None] == side] = 0
    rho = torch.tensor([0.79, 0.6, 0.75, 0.48], dtype=torch.double)[side]
    light = (side == 2) & (a[:, 0].abs() < 0.2)
    E = light.double() * 3.0
    rho[light] = 0
    T = rho[:, None] * F
    truth = torch.linalg.solve(torch.eye(4 * n) - T, E)
    features = torch.cat(
        ((a + b) / 2, torch.nn.functional.one_hot(side), rho[:, None]), 1
    )
    return features.float(), F, rho, E, truth


def run(runs=100, frames=24, seed=917):
    torch.set_num_threads(1)
    x, F, rho, E, truth = enclosure()
    T = rho[:, None] * F
    rows = []
    for r in range(runs):
        torch.manual_seed(seed + r)
        # One training stream shared across arms. Independent correction paths.
        i = torch.arange(len(x)).repeat(4)
        j = torch.multinomial(F, frames * 3 * 4, True).T.reshape(-1, len(i))
        k = torch.multinomial(F[j.flatten()], 1).view_as(j)
        g = torch.Generator().manual_seed(seed + 10**7 + r)
        u = torch.multinomial(F, 128, True, generator=g)
        # Fresh RR continuation from every sampled secondary patch.
        w, f, h = (
            rho[:, None].expand_as(u).clone(),
            torch.zeros_like(u, dtype=torch.double),
            u.clone(),
        )
        while (w != 0).any():
            f += w * E[h]
            w *= rho[h] * (torch.rand(h.shape, generator=g) < 0.85) / 0.85
            active = w != 0
            current = h[active]
            h[active] = torch.searchsorted(
                F.cumsum(1)[current],
                torch.rand((len(current), 1), generator=g, dtype=torch.double),
            ).flatten()
        for lam in (0.0, 2.0):
            torch.manual_seed(seed + 500000 + r)
            net = nn.Sequential(
                nn.Linear(7, 32),
                nn.ReLU(),
                nn.Linear(32, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )
            opt = torch.optim.Adam(net.parameters(), lr=0.008)
            for y, z in zip(j, k, strict=True):
                q = E + (rho > 0) * net(x).flatten()
                target = E[i] + rho[i] * (E[y] + rho[y] * q.detach()[z])
                loss = (q[i] - target).square().mean()
                if lam:
                    loss += lam * (q - E - T @ q).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            q = E + (rho > 0) * net(x).flatten().detach()
            estimate = (E + T @ q)[:, None] + f - rho[:, None] * q[u]
            rows.append(
                [
                    r,
                    lam,
                    float((estimate - truth[:, None]).mean()),
                    float(estimate.var(1).mean()),
                    float(((truth - q) ** 2).mean()),
                    float(f.var(1).mean()),
                ]
            )
    a = np.array(rows).reshape(runs, 2, -1)

    def interval(v):
        m = v.mean()
        half = t.ppf(0.975, runs - 1) * v.std(ddof=1) / np.sqrt(runs)
        return [m - half, m + half]

    return dict(
        runs=runs,
        frames=frames,
        seed=seed,
        plain_variance=a[:, 0, 5].mean(),
        cache_variance=a[:, 0, 3].mean(),
        physics_variance=a[:, 1, 3].mean(),
        paired_variance_change_ci95=interval(a[:, 1, 3] - a[:, 0, 3]),
        physics_bias=a[:, 1, 2].mean(),
        bias_ci95=interval(a[:, 1, 2]),
        cache_mse=a[:, 0, 4].mean(),
        physics_mse=a[:, 1, 4].mean(),
    ), np.array(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--seed", type=int, default=917)
    args = p.parse_args()
    if args.runs < 2 or args.frames < 1:
        p.error("Need >=2 runs and >=1 frame")
    result, data = run(**vars(args))
    out = Path("outputs/flatland")
    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        out / "runs.csv",
        data,
        delimiter=",",
        header="run,weight,bias,variance,cache_mse,plain_variance",
        comments="",
    )
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
