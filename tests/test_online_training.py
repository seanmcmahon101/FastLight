"""Online NIRC training: the captured CUDA-graph step must train exactly like the eager step."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("CUPY_CACHE_DIR", str(REPO_ROOT / ".cuda"))

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or os.environ.get("FASTLIGHT_SKIP_GPU") == "1", reason="CUDA required"
)


def _train(use_graph: bool, frames: int = 6):
    from fastlight_neural.pipeline import FastLightNeuralPipeline, NeuralConfig
    from fastlight_rt.schema import FastLightScene

    cfg = NeuralConfig(spp=1, online_train=True, online_train_interval=1, online_train_cuda_graph=use_graph)
    pipe = FastLightNeuralPipeline(
        FastLightScene.load(REPO_ROOT / "scenes" / "exported" / "scene2"),
        cfg,
        init_weights=REPO_ROOT / "models" / "pretrained_nirc.pt",
    )
    start = {k: getattr(pipe.nirc, k).detach().clone() for k in ("hash_table", "w1", "w2", "w3")}
    losses = [pipe.render_frame(width=320, height=180, return_agx=False, return_linear=False).loss for _ in range(frames)]
    end = {k: getattr(pipe.nirc, k).detach().clone() for k in start}
    w3_fp16 = pipe.nirc.w3_fp16.detach().clone()
    del pipe
    torch.cuda.empty_cache()
    return start, end, losses, w3_fp16


def test_graph_step_matches_eager_step():
    start, eager, eager_losses, _ = _train(False)
    _, graph, graph_losses, graph_w3_fp16 = _train(True)
    for k in eager:
        moved = (eager[k] - start[k]).abs().max().item()
        assert moved > 1e-4, f"{k} did not train"
        # Run-to-run noise from atomics is ~1e-7; the graph's warm-up steps must leave no trace.
        assert (graph[k] - eager[k]).abs().max().item() < 1e-5 * max(moved, 1.0), k
    assert graph_losses == pytest.approx(eager_losses, rel=1e-4)
    assert all(isinstance(x, float) and x > 0.0 for x in graph_losses)
    # Inference reads the fp16 mirrors, which the captured step refreshes.
    assert torch.equal(graph_w3_fp16, graph["w3"].to(torch.float16))
