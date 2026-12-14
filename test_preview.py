"""Independent numerical and state-isolation tests for the preview."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from engine import reference, stream_seed
from metrics import compare
from probe import PreviewRenderer, Settings, call, empty

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(scope="module")
def model():
    return PreviewRenderer(
        "diffuse", Settings(size=48, spp=8, mixture=True, batch=512, switch=4)
    )


def test_tensor_core_agreement(model):
    x = torch.randn((128, 16), device="cuda", dtype=torch.float16)
    actual = model.learner.predict(x).float()
    expected = model.learner.net(x.float())
    assert (actual - expected).abs().max() < 0.002
    assert (actual - expected).square().mean() < 1e-7


def test_integral_and_guide_normalization():
    n = 64
    h = empty(n, 14)
    mean = empty(n, 3)
    inputs = empty(n, 16, dtype=torch.half)
    cdf = empty(n, 16)
    priority = empty(n)
    q = torch.randn((n, 16, 4), device="cuda", dtype=torch.half)
    seed = stream_seed(2, 3, 4)
    call("primary", n, 8, 0, seed, h, inputs)
    call("integrate", n, 8, 0, seed, q, mean, cdf, 0.85, h, priority)
    mask = h[:, 13].view(torch.int32) == 1
    expected = q[:, :, :3].float().relu().mean(1) * h[:, 6:9] * mask[:, None]
    torch.testing.assert_close(expected, mean)
    torch.testing.assert_close(cdf[:, -1], torch.ones_like(priority))
    assert cdf.diff(dim=1).min() > 0.009


def test_reset_and_previous_frame_only(model):
    model.reset("dynamic", 15)
    w = model.learner.half[0].clone()
    a, r = model.render()
    assert torch.equal(w, model.learner.half[0])
    assert r["training_rays"] == r["training_ms"] == 0
    b, t = model.render()
    assert t["training_ms"] > 0 and t["training_rays"] == 0
    assert not torch.equal(w, model.learner.half[0])
    for _ in range(3):
        _, rec = model.render()
    assert rec["state"] == "dynamic"
    model.reset("dynamic", 15)
    np.testing.assert_array_equal(a, model.render()[0])
    np.testing.assert_allclose(b, model.render()[0], atol=1e-5)


def test_fixed_weights_preserve_constants(model):
    # A and B identical implies the spatial difference is exactly zero.
    model.reset("diffuse", 15)
    model.render()
    n = model.p
    a = torch.rand(n, 3, device="cuda")
    out = empty(n, 3)
    q = torch.randn(n, 64, device="cuda", dtype=torch.float16)
    call(
        "mixture",
        n,
        48,
        0,
        stream_seed(4, 5, 6),
        model.hits,
        a,
        a,
        out,
        q,
        model.integral,
        0.0,
        1,
        model.bank,
        model.mean,
        1.0,
        model.balance,
    )
    torch.testing.assert_close(a, out)


def test_adaptive_counts_are_fixed():
    for n in [65, 4096]:
        a = torch.linspace(0.15, 3, n, device="cuda").double().cumsum(0)
        jobs = empty(n * 6, dtype=torch.int32)
        starts = empty(n + 1, dtype=torch.int32)
        call("schedule", n, 6, a, jobs, starts)
        assert starts[0] == 0 and starts[-1] == 6 * n
        assert starts.diff().min() >= 1
        np.testing.assert_array_equal(
            np.bincount(jobs.cpu().numpy()), starts.diff().cpu()
        )


@pytest.mark.parametrize("s", ["diffuse", "glossy", "hidden"])
def test_light_connections_unbiased_at_scale(s):
    base = Settings(size=48, spp=128, candidates=12, neural=False, mixture=True)
    m = PreviewRenderer(s, base, 178)
    ref = reference(s, 48, 16384, 404)
    image = np.mean([m.render()[0] for _ in range(24)], axis=0)
    stats = compare(image, ref, False)
    assert abs(stats["signed_error"]) < 0.002
    assert stats["relmse"] < 0.006


def test_invalid_settings():
    with pytest.raises(ValueError):
        Settings(candidates=0)
    with pytest.raises(ValueError):
        Settings(guide=0.5, mixture=True)
    with pytest.raises(ValueError):
        Settings(adaptive=True, restir=True)


def test_temporal_direct_pass_bypasses_learned_weights():
    m = PreviewRenderer(
        "diffuse", Settings(size=24, spp=4, restir=True, mixture=True, batch=64), 19
    )
    # Inject a nonuniform estimate into only the first stream. The spatial
    # filter and neural head must leave its plain four-sample mean intact.
    injected = empty(m.p, 3).zero_()
    injected[100, 0] = 1.0

    def measure(enabled):
        m.reset("diffuse", 19)

        def direct(j, n, s, seed):
            a = empty(n, 3).zero_()
            if enabled and j == 0:
                a[: m.p] = injected
            return a, 0

        m.restir = direct
        m.render()
        return m.render()[0]

    np.testing.assert_allclose(
        measure(True) - measure(False),
        injected.cpu().numpy().reshape(24, 24, 3) / 4,
        atol=1.0e-6,
    )


def test_odd_size_chunks():
    base = Settings(size=41, spp=5, batch=64, steps=1)
    for cfg in [
        base,
        replace(base, restir=True),
        replace(base, adaptive=True),
        replace(base, fused=False, guide=0.3, connections=False),
    ]:
        m = PreviewRenderer("diffuse", cfg)
        for _ in range(7):
            a, s = m.render()
        assert np.isfinite(a).all()
        assert s["render_rays"] / 41**2 == s["rpp"]
        assert s["rpp"] >= 5
