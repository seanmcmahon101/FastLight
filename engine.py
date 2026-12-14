"""CUDA integrator, online radiance cache, and split Monte Carlo estimator."""

import os
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("CUPY_CACHE_DIR", str(ROOT / ".cuda"))
import cupy as cp

SCENES = ("diffuse", "dynamic", "glossy", "hidden")
METHODS = ("pt", "nrc", "cv", "physics")
MODULE = cp.RawModule(code=(ROOT / "transport.cu").read_text(), options=("-std=c++17",))


@dataclass(frozen=True)
class Config:
    size: int = 128
    spp: int = 4
    ratio: int = 4
    batch: int = 2048
    steps: int = 3
    width: int = 64
    layers: int = 3
    lr: float = 0.004
    penalty: float = 1.0
    probes: int = 4
    switch: int = 12
    backend: str = "torch"

    def __post_init__(self):
        if (
            min(
                self.size,
                self.spp,
                self.ratio,
                self.batch,
                self.steps,
                self.probes,
                self.width,
                self.layers,
                self.lr,
            )
            <= 0
            or self.penalty < 0
        ):
            raise ValueError("Positive counts and learning rate required, penalty >= 0")
        if (
            self.layers > 4
            or self.width > 64
            or self.size > 4096
            or self.batch * (2 + self.probes) > 4000000
        ):
            raise ValueError("Network, resolution or training batch out of bounds")
        if self.backend not in ("torch", "tcnn"):
            raise ValueError("Unknown network backend")


def empty(*shape, dtype=torch.float32):
    return torch.empty(shape, device="cuda", dtype=dtype)


def launch(name, n, size, s, seed, *arrays):
    args = [np.int32(n), np.int32(size), np.int32(s), np.uint64(seed)]
    for a in arrays:
        if isinstance(a, int):
            args.append(np.int32(a))
        else:
            assert a.is_contiguous() and a.is_cuda
            args.append(np.uint64(a.data_ptr()))
    # Use the same stream for PyTorch allocations, CUDA kernels and inference.
    stream = cp.cuda.Stream.from_external(torch.cuda.current_stream())
    MODULE.get_function(name)(((n + 127) // 128,), (128,), tuple(args), stream=stream)


def stream_seed(seed, frame, domain, chunk=0):
    return np.random.SeedSequence([seed, frame, domain, chunk]).generate_state(
        1, dtype=np.uint64
    )[0]


@torch.no_grad()
def reference(scene, size, spp, seed=812467):
    if size < 1 or spp < 1:
        raise ValueError("Reference dimensions and sample count must be positive")
    p = size**2
    acc = empty(p, 3, dtype=torch.float64).zero_()
    step = max(1, 2**21 // p)
    for j in range(0, spp, step):
        n = min(step, spp - j) * p
        rgb = empty(n, 3)
        launch("reference", n, size, SCENES.index(scene), stream_seed(seed, j, 50), rgb)
        acc += rgb.view(-1, p, 3).sum(0, dtype=torch.float64)
        if j % (step * 16) == 0:
            torch.cuda.synchronize()
    return (acc / spp).float().view(size, size, 3).cpu().numpy()


def network(c, seed):
    torch.manual_seed(seed)
    if c.backend == "tcnn":
        import tinycudann as tcnn

        return tcnn.Network(
            16,
            3,
            dict(
                otype="FullyFusedMLP",
                activation="ReLU",
                output_activation="None",
                n_neurons=c.width,
                n_hidden_layers=c.layers,
            ),
            seed=seed,
        )
    layers = []
    for i in range(c.layers):
        layers += [nn.Linear(16 if i == 0 else c.width, c.width), nn.ReLU()]
    return nn.Sequential(*layers, nn.Linear(c.width, 3)).cuda()


class Renderer:
    def __init__(self, scene, method, config, seed=1, weights=None):
        if method not in METHODS or scene not in SCENES:
            raise ValueError((scene, method))
        self.c, self.scene, self.method, self.seed = config, scene, method, seed
        self.previous = {}
        self.frame = 0
        if method != "pt":
            self.net = network(config, seed)
            if weights is not None:
                self.net.load_state_dict(weights)
            self.opt = torch.optim.Adam(self.net.parameters(), lr=config.lr, fused=True)

    @property
    def state(self):
        if self.scene == "dynamic" and self.frame < self.c.switch:
            return 0
        return SCENES.index(self.scene)

    def train(self, offline_room=None):
        c = self.c
        if offline_room is not None and offline_room not in range(4, 36):
            raise ValueError(
                "Offline training must use a held-out room ID from 4 to 35"
            )
        room = self.state if offline_room is None else offline_room
        k = c.probes if self.method == "physics" and c.penalty > 0 else 0
        n = c.batch
        costs = []
        for i in range(c.steps):
            x = empty(k + 2, n, 16)
            a, b = empty(k + 1, n, 3), empty(k + 1, n, 3)
            rays = empty(n, dtype=torch.int32)
            launch(
                "training",
                n,
                c.size,
                room,
                stream_seed(self.seed, self.frame, 1, i),
                k,
                x,
                a,
                b,
                rays,
            )
            costs.append(rays.sum())
            # Two-step self-training. The additional residual uses separate
            # one-step samples and a stopped RHS (semi-gradient update).
            with torch.no_grad():
                rhs = a + b * self.net(x[1:].flatten(0, 1)).float().view_as(
                    a
                ).clamp_min(0)
            q = self.net(x[0]).float()
            loss = (q - rhs[0]).square().mean()
            if k:
                loss = loss + c.penalty * (q - rhs[1:].mean(0)).square().mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
        return sum(costs), loss.detach()

    @torch.no_grad()
    def block(self, base, ns):
        c, s = self.c, self.state
        p = c.size**2
        n = ns * p
        seed = lambda domain: stream_seed(self.seed, self.frame, domain, base)
        hits, reservoir = empty(n, 14), empty(n, 3)
        direct, rays = empty(n, 3), empty(n, dtype=torch.int32)
        launch("initial", n, c.size, s, seed(2), hits, reservoir)
        prev = self.previous.get(base)
        launch(
            "resample",
            n,
            c.size,
            s,
            seed(3),
            hits,
            reservoir,
            prev if prev is not None else reservoir,
            int(prev is not None),
            direct,
            rays,
        )
        self.previous[base] = reservoir
        cost = rays.sum()
        result = direct.view(ns, p, 3).sum(0)
        inference = []

        def scatter(mode, count, domain):
            nonlocal cost
            nr = count * p
            x, w = (empty(nr, 16), empty(nr, 3)) if mode != 0 else (empty(1), empty(1))
            full = empty(nr, 3) if mode != 1 else empty(1)
            counts = empty(nr, dtype=torch.int32)
            launch(
                "scatter", nr, c.size, s, seed(domain), hits, mode, x, w, full, counts
            )
            cost += counts.sum()
            if mode == 0:
                return full.view(count, p, 3).sum(0)
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            g = self.net(x).float().clamp_min(0) * w
            end.record()
            inference.append((start, end))
            return (g if mode == 1 else full - g).view(count, p, 3).sum(0)

        if self.method == "pt":
            result += scatter(0, ns, 5)
        else:
            # Independent integral and correction. Never clamp signed residuals.
            result += scatter(1, ns * c.ratio, 4) / c.ratio
            if self.method != "nrc":
                result += scatter(2, ns, 5)
        return result, cost, inference

    def render(self):
        c = self.c
        p = c.size**2
        torch.cuda.synchronize()
        start = perf_counter()
        if self.method != "pt":
            train_cost, loss = self.train()
            torch.cuda.synchronize()
            training_ms = (perf_counter() - start) * 1000
        else:
            train_cost, loss, training_ms = 0, 0, 0.0
        result = empty(p, 3).zero_()
        render_cost = 0
        events = []
        step = max(1, 2**19 // (p * (c.ratio if self.method != "pt" else 1)))
        for j in range(0, c.spp, step):
            rgb, cost, times = self.block(j, min(c.spp - j, step))
            result += rgb
            render_cost += cost
            events += times
        result = (result / c.spp).view(c.size, c.size, 3)
        torch.cuda.synchronize()
        total_ms = (perf_counter() - start) * 1000
        inference_ms = sum(a.elapsed_time(b) for a, b in events)
        record = dict(
            frame=self.frame,
            state=SCENES[self.state],
            scene=self.scene,
            method=self.method,
            seed=self.seed,
            spp=c.spp,
            training_rays=int(train_cost),
            render_rays=int(render_cost),
            rpp=(int(train_cost) + int(render_cost)) / p,
            total_ms=total_ms,
            training_ms=training_ms,
            inference_ms=inference_ms,
            trace_other_ms=total_ms - training_ms - inference_ms,
            loss=float(loss),
        )
        self.frame += 1
        return result.cpu().numpy(), record
