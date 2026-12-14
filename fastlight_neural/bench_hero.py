"""Hero scene GPU frame-time and VRAM benchmark for Stage 2 neural pipeline."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.environ.setdefault("CUPY_CACHE_DIR", str(Path(__file__).resolve().parent.parent / ".cuda"))

from fastlight_rt.schema import FastLightScene
from fastlight_neural.pipeline import FastLightNeuralPipeline, NeuralConfig

_RES_MAP: dict[str, tuple[int, int]] = {
    "720p": (1280, 720),
    "1080p": (1920, 1080),
}


def benchmark_config(
    scenes_dir: Path,
    scenes: list[str],
    resolutions: list[str],
    spps: list[int],
    init_weights: str | Path | None,
    warmup: int = 8,
    frames: int = 32,
    online_train_interval: int = 16,
    enable_online_train: bool = True,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for res_name in resolutions:
        w, h = _RES_MAP[res_name]
        for spp in spps:
            for sname in scenes:
                sc = FastLightScene.load(scenes_dir / sname)
                torch.cuda.reset_peak_memory_stats()
                cfg = NeuralConfig(
                    spp=spp,
                    online_train=enable_online_train,
                    online_train_interval=online_train_interval,
                )
                pipe = FastLightNeuralPipeline(sc, cfg, init_weights=init_weights)
                for _ in range(warmup):
                    pipe.render_frame(spp=spp, width=w, height=h, return_linear=False, return_agx=False, sync_timing=True)

                gpu_times: list[float] = []
                trace_times: list[float] = []
                infer_times: list[float] = []
                temp_times: list[float] = []
                train_times: list[float] = []
                wall_times: list[float] = []
                peak_vram = 0.0

                for _ in range(frames):
                    r = pipe.render_frame(spp=spp, width=w, height=h, return_linear=False, return_agx=False, sync_timing=True)
                    gpu_times.append(r.gpu_ms)
                    trace_times.append(r.trace_ms)
                    infer_times.append(r.nirc_infer_ms)
                    temp_times.append(r.temporal_ms)
                    train_times.append(r.nirc_train_ms)
                    wall_times.append(r.total_ms)
                    peak_vram = max(peak_vram, r.peak_vram_mb)

                mean_ms = float(np.mean(gpu_times))
                p95_ms = float(np.percentile(gpu_times, 95))
                fps = 1000.0 / max(mean_ms, 1e-6)
                row = {
                    "scene": sname,
                    "resolution": res_name,
                    "width": w,
                    "height": h,
                    "spp": spp,
                    "mean_gpu_ms": round(mean_ms, 3),
                    "p95_gpu_ms": round(p95_ms, 3),
                    "mean_wall_ms": round(float(np.mean(wall_times)), 3),
                    "fps": round(fps, 2),
                    "trace_ms": round(float(np.mean(trace_times)), 3),
                    "nirc_infer_ms": round(float(np.mean(infer_times)), 3),
                    "temporal_ms": round(float(np.mean(temp_times)), 3),
                    "nirc_train_ms": round(float(np.mean(train_times)), 3),
                    "peak_vram_mb": round(peak_vram, 1),
                    "pass_30fps": bool(mean_ms <= 33.33),
                    "pass_vram_4_5gb": bool(peak_vram <= 4608.0),
                }
                rows.append(row)
                print(
                    f"[{res_name:5s} {spp}spp {sname}] mean={mean_ms:6.2f}ms p95={p95_ms:6.2f}ms "
                    f"({fps:5.1f} FPS) | tr={row['trace_ms']:5.2f} inf={row['nirc_infer_ms']:4.2f} "
                    f"tmp={row['temporal_ms']:4.2f} trn={row['nirc_train_ms']:4.2f} | VRAM={peak_vram:6.1f} MB",
                    flush=True,
                )
                del pipe
                torch.cuda.empty_cache()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FastLight Stage 2 neural pipeline across hero scenes.")
    parser.add_argument("--scenes-dir", type=str, default="scenes/exported")
    parser.add_argument("--scenes", nargs="+", default=["scene1", "scene2", "scene3"])
    parser.add_argument("--res", nargs="+", choices=["720p", "1080p"], default=["720p", "1080p"])
    parser.add_argument("--spp", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--init-weights", type=str, default="models/pretrained_nirc.pt")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--online-train-interval", type=int, default=16)
    parser.add_argument("--no-online-train", action="store_true")
    parser.add_argument("--out-dir", type=str, default="outputs/stage2_eval")
    args = parser.parse_args()

    init_w = args.init_weights if Path(args.init_weights).exists() else None
    rows = benchmark_config(
        scenes_dir=Path(args.scenes_dir),
        scenes=args.scenes,
        resolutions=args.res,
        spps=args.spp,
        init_weights=init_w,
        warmup=args.warmup,
        frames=args.frames,
        online_train_interval=args.online_train_interval,
        enable_online_train=not args.no_online_train,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_p = out_dir / "bench_hero.json"
    csv_p = out_dir / "bench_hero.csv"
    json_p.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    if rows:
        with csv_p.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(f"[bench_hero] Saved {json_p} and {csv_p}")


if __name__ == "__main__":
    main()
