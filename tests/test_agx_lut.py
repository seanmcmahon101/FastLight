"""The baked AgX table must reproduce Blender's own display transform."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("CUPY_CACHE_DIR", str(REPO_ROOT / ".cuda"))

from fastlight_rt.agx import agx_tonemap, load_agx_lut  # noqa: E402

REFS = REPO_ROOT / "scenes" / "references"


@pytest.mark.parametrize("scene_key", ["scene1", "scene2", "scene3"])
def test_matches_blender_on_the_cycles_references(scene_key):
    """The reference PNGs are Blender's AgX of the reference linear arrays."""
    meta = json.loads((REFS / scene_key / "meta.json").read_text(encoding="utf-8"))
    linear = np.load(REFS / scene_key / "ref_linear_720p.npy")[..., :3]
    with Image.open(REFS / scene_key / "ref_agx_720p.png") as im:
        blender = np.asarray(im.convert("RGB"), dtype=np.int32)
    ours = agx_tonemap(linear, exposure=meta["exposure"], look=meta["look"], as_uint8=True).astype(np.int32)
    diff = np.abs(ours - blender)
    assert diff.mean() < 0.15  # 8-bit steps; the old analytic fit was 1-3 steps off on average
    assert np.mean(diff == 0) > 0.85
    assert diff.max() <= 6


@pytest.mark.parametrize("look", ["Medium High Contrast", "None"])
def test_grey_ramp_is_monotonic_and_spans_black_to_white(look):
    ramp = np.repeat(np.geomspace(1e-6, 1e4, 4000, dtype=np.float32)[:, None], 3, axis=1)
    out = agx_tonemap(ramp, look=look)
    assert np.all(np.diff(out, axis=0) >= 0.0)
    assert np.allclose(out[:, 0], out[:, 1], atol=2e-4) and np.allclose(out[:, 0], out[:, 2], atol=2e-4)
    assert out[0].max() < 0.01 and out[-1].min() > 0.999
    assert agx_tonemap(np.zeros((1, 3), np.float32), look=look).max() == 0.0


def test_table_layout():
    table, log_min, log_max = load_agx_lut("Medium High Contrast")
    n = table.shape[0]
    assert table.shape == (n, n, n, 3) and table.dtype == np.float32
    assert log_min < np.log2(0.18) - 12.0 and log_max > np.log2(0.18) + 9.0
    assert table[0, 0, 0].max() == 0.0 and table[-1, -1, -1].min() == 1.0


@pytest.mark.skipif(os.environ.get("FASTLIGHT_SKIP_GPU") == "1", reason="GPU disabled")
def test_gpu_tonemap_matches_cpu():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("CUDA required")
    from fastlight_neural.pipeline import FastLightNeuralPipeline, NeuralConfig
    from fastlight_rt.schema import FastLightScene

    pipe = FastLightNeuralPipeline(
        FastLightScene.load(REPO_ROOT / "scenes" / "exported" / "scene2"),
        NeuralConfig(spp=1, online_train=False, enable_temporal=False),
        init_weights=REPO_ROOT / "models" / "pretrained_nirc.pt",
    )
    res = pipe.render_frame(width=160, height=90, return_agx=True, return_linear=True)
    cpu = agx_tonemap(res.linear_rgb, exposure=pipe.scene.camera.exposure, look=pipe.cfg.look)
    np.testing.assert_allclose(res.agx_srgb, cpu, atol=1e-5)
    assert res.agx_srgb.std() > 0.05  # A real image, not a constant.
