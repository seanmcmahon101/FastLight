"""FastLight research preview. Analytically integrated incident-light controls."""

import os
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import numpy as np
import torch
from torch import nn

from engine import ROOT, SCENES, cp, empty, launch, stream_seed

TOOLKIT = os.environ.get("CUDA_PATH", "/usr/local/cuda")
MODULE = cp.RawModule(
    code="\n".join(
        (ROOT / p).read_text()
        for p in ("transport.cu", "connections.cuh", "probe.cu", "mixture.cuh")
    ),
    options=("-std=c++17", "-I" + TOOLKIT + "/include"),
)


@lru_cache
def kernel(name):
    return MODULE.get_function(name)


def call(name, n, *args):
    def cast(a):
        if isinstance(a, torch.Tensor):
            assert a.is_cuda and a.is_contiguous()
            return np.uint64(a.data_ptr())
        if isinstance(a, np.uint64):
            return a
        return np.float32(a) if isinstance(a, float) else np.int32(a)

    kernel(name)(
        ((n + 127) // 128,),
        (128,),
        tuple(cast(a) for a in (n, *args)),
        stream=cp.cuda.Stream.from_external(torch.cuda.current_stream()),
    )


@lru_cache
def sequence(count):
    samples = torch.quasirandom.SobolEngine(5).draw(count, dtype=torch.float64)
    return (samples * 2**32).to(torch.int64).int().cuda()


# Control-variate coefficient scale by frames since a lighting change
# (change_reset only). Chosen once, a priori, then validated on held-out seeds.
RELIGHT_RAMP = {0: 0.0, 1: 0.5}


@dataclass(frozen=True)
class Settings:
    size: int = 128
    spp: int = 8
    switch: int = 12
    batch: int = 2048
    steps: int = 3
    penalty: float = 1.0
    guide: float = 0.0
    spatial: float = 0.82
    restir: bool = False
    neural: bool = True
    fused: bool = True
    coefficient: float = 0.85
    connections: bool = True
    candidates: int = 4
    adaptive: bool = False
    mixture: bool = False
    variance_loss: float = 3.0
    # When the lighting state changes: restart the per-pixel running means
    # (mixture variance baseline and path-variance history), zero Adam's
    # moments, and ramp the control-variate coefficient back in over two
    # frames. Off by default so every frozen study protocol reproduces
    # bit-for-bit. See relight_study.py.
    change_reset: bool = False

    def __post_init__(self):
        if not 1 <= self.spp <= 1024 or not 8 <= self.size <= 2048:
            raise ValueError("Use 1 to 1024 samples, 8 to 2048 pixels per side")
        if self.steps < 1 or self.batch < 16 or self.batch * self.steps > 2**20:
            raise ValueError("Invalid training size")
        if (
            not 0 <= self.guide <= 0.95
            or not 0 <= self.spatial <= 1
            or self.penalty < 0
        ):
            raise ValueError("Invalid guide, spatial or residual weight")
        if self.adaptive and (
            not self.neural
            or self.guide
            or self.restir
            or self.size**2 * self.spp > 2**24
        ):
            raise ValueError(
                "Adaptive needs the unguided neural sampler and <=16M paths"
            )
        if not 1 <= self.candidates <= 32:
            raise ValueError("Use 1 to 32 light candidates")
        if self.mixture and (self.guide or self.adaptive or self.spatial <= 0):
            raise ValueError(
                "Mixture needs spatial sampling with no adaptive or guide head"
            )


class Learner:
    """Owns a reusable training graph. A reset restores all weights and Adam state."""

    def __init__(self, c):
        self.c = c
        self.net = nn.Sequential(
            nn.Linear(16, 64, bias=False),
            nn.ReLU(),
            nn.Linear(64, 64, bias=False),
            nn.ReLU(),
            nn.Linear(64, 64, bias=False),
        ).cuda()
        self.opt = torch.optim.Adam(
            self.net.parameters(), lr=0.004, fused=True, capturable=True
        )
        self.inputs = empty(c.steps, 2 * c.batch, 16, dtype=torch.float16).zero_()
        self.values = empty(c.steps, c.batch, 3, 3).zero_()
        self.indices = empty(c.steps, c.batch, dtype=torch.int32).zero_()
        self.sigma = empty(c.steps, c.batch).zero_()
        self.errors = empty(c.steps, c.batch, 8, 3).zero_()
        self.half = [
            empty(*w.shape, dtype=torch.float16) for w in self.net.parameters()
        ]
        # Capture fixed work once. No actual scene sample or retained optimizer state.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.update()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.loss = self.update()
        self.reset(1)

    @torch.no_grad()
    def reset(self, seed):
        gen = torch.Generator().manual_seed(seed)
        for param, half in zip(self.net.parameters(), self.half, strict=True):
            limit = param.size(1) ** (-0.5)
            param.copy_(torch.empty(param.shape).uniform_(-limit, limit, generator=gen))
            half.copy_(param)
        self.restart_optimizer()

    @torch.no_grad()
    def restart_optimizer(self):
        """Zero Adam moments and step counts in place (the graph keeps their
        addresses) while keeping the current weights."""
        for param in self.net.parameters():
            for t in self.opt.state[param].values():
                if isinstance(t, torch.Tensor):
                    t.zero_()

    def update(self):
        c = self.c
        for i in range(c.steps):
            self.opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
                pred = self.net(self.inputs[i]).float().view(2, c.batch, 16, 4)
            bins = self.indices[i].long()[:, None, None].expand(-1, 1, 4)
            q = pred[0].gather(1, bins).squeeze(1)
            full, direct, beta = self.values[i].unbind(1)
            # E[L(y)] = D(y) + albedo(y) * E[Q(y)].
            # The one-step RHS uses only vertices and shadow rays already visited.
            with torch.no_grad():
                rhs = direct + beta * pred[1, :, :, :3].clamp_min(0).mean(1)
                mag = self.sigma[i] if c.adaptive else full.amax(1)
            # Common normalisation prevents the gradient scale changing with lambda.
            data = (q[:, :3] - full).square().mean()
            residual = (q[:, :3] - rhs).square().mean()
            confidence = pred[0, :, :, 3].mean(1) if c.adaptive else q[:, 3]
            loss = (data + c.penalty * residual) / (1 + c.penalty)
            if c.mixture and c.spp > 1:
                logits = pred[0, :, :, 3].view(c.batch, 2, 8).sum(1)
                weights = logits.softmax(dim=1)
                err = (self.errors[i] * weights[:, :, None]).sum(1)
                loss = loss + c.variance_loss * err.square().mean()
            else:
                loss = loss + 0.25 * (confidence - mag).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.opt.step()
        with torch.no_grad():
            for w, half in zip(self.net.parameters(), self.half, strict=True):
                half.copy_(w)
        return loss.detach()

    def train(self, x, replay, seed, size, history, bank):
        c = self.c
        call(
            "pack_training",
            c.batch * c.steps,
            size,
            0,
            seed,
            c.batch,
            x,
            replay,
            self.inputs,
            self.values,
            self.indices,
            history,
            self.sigma,
        )
        if c.mixture and c.spp > 1:
            call("sample_bank", c.batch * c.steps, size, 0, seed, bank, self.errors)
        self.graph.replay()
        return self.loss

    @torch.no_grad()
    def predict(self, x):
        n = len(x)
        if self.c.fused:
            y = empty(n, 64, dtype=torch.float16)
            assert n % 16 == 0
            kernel("fused")(
                (n // 64 + (n % 64 != 0),),
                (128,),
                (np.int32(n), *(np.uint64(t.data_ptr()) for t in (x, *self.half, y))),
                stream=cp.cuda.Stream.from_external(torch.cuda.current_stream()),
            )
            return y
        return self.net(x.float()).half()


class PreviewRenderer:
    """One instance per view. A previous frame is consumed before writing the next."""

    def __init__(self, scene, c=Settings(), seed=1):
        self.c = c
        self.p = c.size**2
        n = (self.p + 15) // 16 * 16
        self.learner = Learner(c) if c.neural else None
        self.inputs = empty(n, 16, dtype=torch.float16).zero_()
        self.hits = empty(self.p, 14)
        self.replay = empty(self.p, 18)
        self.seq = sequence(c.spp * (21 if c.adaptive else 1))
        self.history = empty(self.p, 2)
        self.priority = empty(self.p)
        self.bank = empty(self.p, 8, 3) if c.mixture else None
        self.mean = empty(self.p, 3)
        self.balance = empty(self.p)
        self.zeros = empty(1).zero_()
        self.cdf = empty(self.p, 16)
        self.integral = empty(self.p, 3)
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
        self.reset(scene, seed)

    def reset(self, scene, seed):
        if scene not in SCENES:
            raise ValueError(scene)
        self.scene, self.seed, self.frame = scene, seed, 0
        # Frames since the running means last restarted. Equals self.frame
        # unless change_reset restarted them after a lighting change.
        self.age = 0
        self.last_state = None
        self.relit = False
        self.previous = {}
        self.history.zero_()
        self.mean.zero_()
        if self.learner:
            self.learner.reset(seed)

    @property
    def state(self):
        if self.scene == "dynamic" and self.frame < self.c.switch:
            return 0
        return SCENES.index(self.scene)

    def restir(self, j, n, s, seed):
        c = self.c
        h, r, d = empty(n, 14), empty(n, 3), empty(n, 3)
        rays = empty(n, dtype=torch.int32)
        launch("initial", n, c.size, s, seed(2, j), h, r)
        prev = self.previous.get(j)
        launch(
            "resample",
            n,
            c.size,
            s,
            seed(3, j),
            h,
            r,
            prev if prev is not None else r,
            int(prev is not None),
            d,
            rays,
        )
        self.previous[j] = r
        return d, rays.sum()

    def render(self):
        c, p, s = self.c, self.p, self.state
        if c.change_reset and self.last_state is not None and s != self.last_state:
            # The old means and Adam moments describe the previous lighting.
            # Both only shape later weights and never enter this frame's image,
            # so restarting them depends on history alone and keeps E[image].
            self.age, self.relit = 0, True
            if self.learner:
                self.learner.restart_optimizer()
        # Running-mean rate: 1, 1/2, ... 1/32 frames after the last restart.
        eta = 1.0 / min(self.age + 1, 32)
        coefficient = c.coefficient
        if self.relit:
            # On the change frame the cache has only seen the old lighting, so
            # its control variate adds variance. E[ctrl] equals the analytic
            # integral, so any per-frame constant coefficient stays unbiased.
            coefficient *= RELIGHT_RAMP.get(self.age, 1.0)

        def seed(domain, offset=0):
            return stream_seed(self.seed, self.frame, domain, offset)

        ev = self.events
        neural = bool(self.learner)
        active = neural and self.frame > 0
        paired = c.spatial > 0 and c.spp > 1
        na = c.spp // 2 if paired else c.spp
        torch.cuda.synchronize()
        start = perf_counter()
        ev[0].record()
        loss = 0.0
        if active:
            loss = self.learner.train(
                self.inputs, self.replay, seed(21), c.size, self.history, self.bank
            )
        ev[1].record()
        call("primary", p, c.size, s, seed(22), self.hits, self.inputs)
        ev[2].record()
        pred = self.zeros
        if active:
            pred = self.learner.predict(self.inputs)
            call(
                "integrate",
                p,
                c.size,
                s,
                seed(23),
                pred,
                self.integral,
                self.cdf,
                float(c.guide),
                self.hits,
                self.priority,
            )
        ev[3].record()
        rays = p
        pool = self.zeros
        num_lights = 0
        if c.connections:
            num_lights = p * min(4, c.spp)
            pool = empty(num_lights, 14)
            call("lights", num_lights, c.size, s, seed(26), pool)
            rays += num_lights
        streams = []
        # Temporal reservoirs are only unbiased marginally. Keep their
        # contribution outside all history-conditioned mixture weights.
        if c.restir:
            direct = empty(p, 3).zero_()
        step = max(1, 2**21 // p)
        adapt = c.adaptive and self.frame >= 5 and na >= 2
        jobs = starts = self.zeros
        if adapt:
            prefix = self.priority.cumsum(0, dtype=torch.float64)
            step = c.spp
        for begin, end in [(0, na), (na, c.spp)] if paired else [(0, c.spp)]:
            if adapt and (not begin or end - begin != na):
                jobs = empty(p * (end - begin), dtype=torch.int32)
                starts = empty(p + 1, dtype=torch.int32)
                call("schedule", p, end - begin, prefix, jobs, starts)
            acc = empty(p, 3).zero_()
            for j in range(begin, end, step):
                ns = min(end - j, step)
                n = p * ns
                raw, ctrl = empty(n, 3), empty(n, 3) if active else self.zeros
                counts = empty(n, dtype=torch.int32)
                call(
                    "paths",
                    n,
                    c.size,
                    s,
                    seed(24),
                    j,
                    na,
                    int(paired),
                    int(neural),
                    int(active and c.guide > 0),
                    int(c.restir),
                    self.hits,
                    pred,
                    self.cdf,
                    self.seq,
                    raw,
                    ctrl,
                    counts,
                    self.replay,
                    int(active),
                    pool,
                    num_lights,
                    c.candidates,
                    int(adapt),
                    jobs,
                    starts,
                    self.history,
                    eta,
                )
                rays = rays + counts.sum()
                if c.restir:
                    d, cost = self.restir(j, n, s, seed)
                    direct.add_(d.view(ns, p, 3).sum(0))
                    rays = rays + cost
                if active:
                    raw.add_(ctrl, alpha=-coefficient)
                if adapt:
                    call("average", p, raw, starts, acc)
                else:
                    acc.add_(raw.view(ns, p, 3).sum(0))
            if not adapt:
                acc.div_(end - begin)
            streams.append(acc)
        if paired:
            image = empty(p, 3)
            if c.mixture:
                call(
                    "mixture",
                    p,
                    c.size,
                    s,
                    seed(25),
                    self.hits,
                    *streams,
                    image,
                    pred,
                    self.integral,
                    float(coefficient) if active else 0.0,
                    int(active),
                    self.bank,
                    self.mean,
                    eta,
                    self.balance,
                )
            else:
                call(
                    "spatial",
                    p,
                    c.size,
                    s,
                    seed(25),
                    self.hits,
                    *streams,
                    image,
                    float(na / c.spp),
                    float(c.spatial),
                )
        else:
            image = streams[0]
        if active:
            image.add_(self.integral, alpha=coefficient)
        if c.restir:
            image.add_(direct, alpha=1.0 / c.spp)
        ev[4].record()
        torch.cuda.synchronize()
        elapsed = 1000 * (perf_counter() - start)
        train = ev[0].elapsed_time(ev[1]) if active else 0.0
        infer = ev[2].elapsed_time(ev[3]) if active else 0.0
        stats = dict(
            frame=self.frame,
            scene=self.scene,
            state=SCENES[s],
            seed=self.seed,
            spp=c.spp,
            training_rays=0,
            render_rays=int(rays),
            rpp=int(rays) / p,
            total_ms=elapsed,
            training_ms=train,
            inference_ms=infer,
            trace_other_ms=elapsed - train - infer,
            loss=float(loss),
        )
        self.frame += 1
        self.age += 1
        self.last_state = s
        return image.view(c.size, c.size, 3).cpu().numpy(), stats
