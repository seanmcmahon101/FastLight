"""Render 'Sunset Solarium' using FastLight 2's FP16 WMMA Tensor Core neural GI engine."""

import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from engine import ROOT, cp, empty, stream_seed
from probe import Learner, Settings, sequence

TOOLKIT = os.environ.get("CUDA_PATH", "/usr/local/cuda")
MODULE = cp.RawModule(
    code=(ROOT / "sunset.cu").read_text(encoding="utf8"),
    options=("-std=c++17", "-I" + TOOLKIT + "/include"),
)


def kcall(name, n, *args):
    def cast(a):
        if isinstance(a, torch.Tensor):
            assert a.is_cuda and a.is_contiguous()
            return np.uint64(a.data_ptr())
        if isinstance(a, np.uint64):
            return a
        return np.float32(a) if isinstance(a, float) else np.int32(a)

    MODULE.get_function(name)(
        ((n + 127) // 128,),
        (128,),
        tuple(cast(a) for a in (n, *args)),
        stream=cp.cuda.Stream.from_external(torch.cuda.current_stream()),
    )


def aces_filmic(hdr, exposure=0.92):
    """ACES filmic tone mapping + subtle photographic bloom + sRGB transfer."""
    x = np.nan_to_num(hdr, nan=0.0, posinf=20.0, neginf=0.0)
    x = np.maximum(x * exposure, 0.0).astype(np.float32)

    # Gentle physical bloom on super-bright sunset highlights (> 1.8 linear)
    bright = np.maximum(x - 1.8, 0.0)
    if bright.max() > 0:
        def blur1d(arr, sigma, axis):
            r = int(sigma * 3)
            t = np.arange(-r, r + 1, dtype=np.float32)
            g = np.exp(-0.5 * (t / sigma) ** 2)
            g /= g.sum()
            return np.apply_along_axis(lambda m: np.convolve(m, g, mode="same"), axis, arr)

        glow = blur1d(blur1d(bright, 6.0, 0), 6.0, 1) * 0.11
        glow += blur1d(blur1d(bright, 20.0, 0), 20.0, 1) * 0.05
        x = x + glow

    # Narkowicz ACES filmic fit
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    mapped = np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)
    # Exact sRGB transfer
    srgb = np.where(mapped <= 0.0031308, 12.92 * mapped, 1.055 * np.power(mapped, 1.0 / 2.4) - 0.055)
    return np.rint(np.clip(srgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def render_sunset(W=1280, H=720, spp=8, warmup=16, frames=64, seed=2026):
    p = W * H
    assert p % 16 == 0
    cfg = Settings(size=512, spp=spp, mixture=True, batch=2048, steps=3, penalty=1.0)
    learner = Learner(cfg)
    learner.reset(seed)

    inputs = empty(p, 16, dtype=torch.float16).zero_()
    hits = empty(p, 14)
    primary_sky = empty(p, 3)
    replay = empty(p, 18)
    history = empty(p, 2).zero_()
    bank = empty(p, 8, 3).zero_()
    mean = empty(p, 3).zero_()
    balance = empty(p).zero_()
    integral = empty(p, 3).zero_()
    out = empty(p, 3)
    seq = sequence(spp)

    chunk = max(1, min(spp, (2**21) // p))
    raw = empty(chunk * p, 3)
    ctrl = empty(chunk * p, 3)
    counts = empty(chunk * p, dtype=torch.int32)
    na = spp // 2
    nb = spp - na

    rng = np.random.default_rng(seed)
    accum = np.zeros((H, W, 3), dtype=np.float64)
    realtime_frame = None
    last_weights = None
    timings = []

    total_frames = warmup + frames
    for frame in range(total_frames):
        jx = float(rng.random()) if frame >= warmup else 0.5
        jy = float(rng.random()) if frame >= warmup else 0.5

        torch.cuda.synchronize()
        t0 = perf_counter()

        # 1. Online CUDA-graphed training on the preceding frame
        t_train = 0.0
        if frame > 0:
            ts = torch.cuda.Event(enable_timing=True)
            te = torch.cuda.Event(enable_timing=True)
            ts.record()
            tseed = stream_seed(seed, frame, 7)
            kcall(
                "pack_training",
                cfg.batch * cfg.steps,
                p,
                tseed,
                cfg.batch,
                inputs,
                replay,
                learner.inputs,
                learner.values,
                learner.indices,
                history,
                learner.sigma,
            )
            kcall("sample_bank", cfg.batch * cfg.steps, p, tseed, bank, learner.errors)
            learner.graph.replay()
            te.record()
            te.synchronize()
            t_train = ts.elapsed_time(te)

        # 2. Primary ray intersection
        kcall("primary", p, W, H, stream_seed(seed, frame, 1), jx, jy, hits, inputs, primary_sky)

        # 3. Warp-fused FP16 Tensor Core WMMA MLP inference + exact 16-cell integral
        is_ev = torch.cuda.Event(enable_timing=True)
        ie_ev = torch.cuda.Event(enable_timing=True)
        is_ev.record()
        q = empty(p, 64, dtype=torch.float16)
        MODULE.get_function("fused")(
            (p // 64 + (p % 64 != 0),),
            (128,),
            (np.int32(p), *(np.uint64(t.data_ptr()) for t in (inputs, *learner.half, q))),
            stream=cp.cuda.Stream.from_external(torch.cuda.current_stream()),
        )
        active = 1 if frame > 0 else 0
        if active:
            kcall("integrate", p, q, integral, hits)
        ie_ev.record()

        # 4. Two-stream Sobol QMC path tracing (stream A independent, stream B shared)
        a_sum = empty(p, 3).zero_()
        b_sum = empty(p, 3).zero_()
        rays = 0
        eta = 1.0 / min(frame + 1, 12)
        pseed = stream_seed(seed, frame, 2)
        for off in range(0, spp, chunk):
            k = min(chunk, spp - off)
            kcall(
                "paths",
                k * p,
                p,
                pseed,
                off,
                na,
                1,
                hits,
                q,
                seq,
                primary_sky,
                raw,
                ctrl,
                counts,
                replay,
                active,
                history,
                eta,
            )
            rays += int(counts[: k * p].sum().item())
            vals = raw[: k * p].view(k, p, 3)
            if active:
                vals = vals - ctrl[: k * p].view(k, p, 3) * cfg.coefficient
            a_end = max(0, min(k, na - off))
            if a_end > 0:
                a_sum = a_sum + vals[:a_end].sum(0)
            if a_end < k:
                b_sum = b_sum + vals[a_end:].sum(0)

        a_img = a_sum * (1.0 / na)
        b_img = b_sum * (1.0 / nb)

        # 5. Unbiased 8-candidate learned spatial mixture
        kcall(
            "mixture",
            p,
            W,
            H,
            hits,
            a_img,
            b_img,
            out,
            q,
            integral,
            cfg.coefficient if active else 0.0,
            active,
            bank,
            mean,
            eta,
            balance,
        )
        if active:
            out = out + integral * cfg.coefficient

        torch.cuda.synchronize()
        dt = (perf_counter() - t0) * 1000.0
        t_inf = is_ev.elapsed_time(ie_ev)
        if frame >= 2:
            timings.append((dt, t_inf, t_train, rays / p))

        img = out.view(H, W, 3).cpu().numpy()
        assert np.isfinite(img).all(), f"Non-finite values at frame {frame}"
        if frame == warmup - 1:
            realtime_frame = img.copy()
            last_weights = balance.view(H, W).cpu().numpy().copy()
        if frame >= warmup:
            accum += img.astype(np.float64)

        if (frame + 1) % 16 == 0 or frame == warmup - 1:
            print(
                f"frame {frame+1:3d}/{total_frames} | {dt:5.1f} ms "
                f"(WMMA {t_inf:.2f} ms, train {t_train:.2f} ms) | {rays/p:.1f} rays/px",
                flush=True,
            )

    final_hdr = (accum / frames).astype(np.float32)
    out_dir = ROOT / "outputs" / "captures"
    out_dir.mkdir(parents=True, exist_ok=True)

    Image.fromarray(aces_filmic(final_hdr)).save(out_dir / "sunset.png")
    Image.fromarray(aces_filmic(realtime_frame)).save(out_dir / "sunset_realtime.png")
    w = last_weights
    w_rgb = np.stack([w, 0.82 * np.sqrt(np.clip(w, 0, 1)), 1.0 - w], axis=2)
    Image.fromarray(np.rint(np.clip(w_rgb, 0, 1) * 255).astype(np.uint8)).save(
        out_dir / "sunset_weights.png"
    )

    arr = np.array(timings)
    print(
        f"\nSaved {out_dir / 'sunset.png'} ({W}x{H}, {frames*spp} progressive spp)"
        f"\nMean single frame: {arr[:,0].mean():.2f} ms "
        f"(WMMA inference {arr[:,1].mean():.2f} ms, CUDA-graph train {arr[:,2].mean():.2f} ms, "
        f"{arr[:,3].mean():.1f} rays/px)"
    )


if __name__ == "__main__":
    render_sunset()
