from types import SimpleNamespace

import numpy as np
import pytest
import torch

from engine import Config, Renderer, reference, stream_seed
from fastlight import compare_budget
from flatland import enclosure
from metrics import compare


def test_form_factors_and_exact_solution():
    _, F, rho, E, L = enclosure()
    assert torch.all(F >= 0)
    torch.testing.assert_close(F.sum(1), torch.ones_like(L))
    torch.testing.assert_close(F, F.T)
    torch.testing.assert_close(E + rho * (F @ L), L)
    # An arbitrary control leaves the exact mean unchanged.
    q = torch.cos(3 * L)
    torch.testing.assert_close(E + rho * (F @ q) + rho * (F @ (L - q)), L)


def test_stream_separation():
    samples = {
        stream_seed(s, f, d, b)
        for s in range(10)
        for f in range(5)
        for d in range(1, 6)
        for b in range(4)
    }
    assert len(samples) == 1000


def test_parameters():
    for config in [dict(width=65), dict(layers=5), dict(steps=0), dict(penalty=-1)]:
        with pytest.raises(ValueError):
            Config(**config)


def test_budget_no_extrapolation():
    args = SimpleNamespace(
        scenes=["diffuse"], methods=["physics", "nrc"], budget=33, relmse=0.02, flip=0.1
    )
    rows = [
        dict(scene="diffuse", method=m, total_ms=ms, rpp=r, relmse=0.01, flip=0.05)
        for m, ms, r in [("nrc", 31, 100), ("physics", 34, 65)]
    ]
    assert compare_budget(rows, args)["diffuse"]["saving_vs_nrc"] is None
    rows[1]["total_ms"] = 30
    assert compare_budget(rows, args)["diffuse"]["meets_ray_goal"]


def test_signed_values():
    a = np.ones((10, 10, 3), np.float32)
    stats = compare(-a, a, False)
    assert stats["signed_error"] == -2 and stats["mse"] == 4


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@cuda
@pytest.mark.parametrize("method", ["pt", "nrc", "cv", "physics"])
def test_training_and_switch(method):
    c = Config(size=32, spp=2, switch=1, batch=256)
    model = Renderer("dynamic", method, c, 123)
    for state in ("diffuse", "dynamic"):
        rgb, stats = model.render()
        assert stats["state"] == state and np.isfinite(rgb).all()
        assert stats["rpp"] == (stats["render_rays"] + stats["training_rays"]) / 1024
        assert (stats["training_rays"] == 0) == (method == "pt")
        assert stats["render_rays"] >= 2048
        assert np.isclose(
            stats["total_ms"],
            sum(stats[k] for k in ["training_ms", "inference_ms", "trace_other_ms"]),
        )


@cuda
def test_no_physics_equals_ablation():
    c = Config(size=32, spp=3, penalty=0, batch=256)
    a, aa = Renderer("diffuse", "physics", c, 17).render()
    b, bb = Renderer("diffuse", "cv", c, 17).render()
    np.testing.assert_allclose(a, b, atol=1e-5)
    assert aa["training_rays"] == bb["training_rays"]


@cuda
def test_reference_and_zero_cache():
    c = Config(size=32, spp=128, batch=128)
    model = Renderer("diffuse", "physics", c, 19)
    with torch.no_grad():
        for param in model.net.parameters():
            param.zero_()

        def evaluate_frozen():
            return (
                model.block(0, c.spp)[0].view(c.size, c.size, 3).cpu().numpy() / c.spp
            )

        estimate = evaluate_frozen()
        plain = Renderer("diffuse", "pt", c, 19).render()[0]
    np.testing.assert_allclose(plain, estimate, atol=1e-6)
    ref = reference("diffuse", 32, 4096, 12345)
    assert 0.2 < ref.mean() < 0.4
    assert compare(plain, ref, False)["relmse"] < 0.009


@cuda
def test_learned_control_convergence():
    c = Config(size=32, spp=256, batch=256)
    model = Renderer("diffuse", "physics", c, 25)
    for _ in range(8):
        model.train()
    estimate, _ = model.render()
    ref = reference("diffuse", 32, 8192, 98765)
    observed = compare(estimate, ref, False)
    assert abs(observed["signed_error"]) < 0.002
    assert observed["relmse"] < 0.005
