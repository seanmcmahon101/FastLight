"""Tests for Settings.change_reset: restart running state after a lighting change."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from engine import reference
from metrics import compare
from probe import RELIGHT_RAMP, PreviewRenderer, Settings

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

BASE = Settings(size=48, spp=8, mixture=True, candidates=12, batch=512, switch=4)


def adam_steps(m):
    param = next(m.learner.net.parameters())
    return int(m.learner.opt.state[param]["step"].item())


def test_inert_without_a_lighting_change():
    # A static room never changes state, so the flag must not alter anything.
    images = {}
    for flag in (False, True):
        m = PreviewRenderer("glossy", replace(BASE, change_reset=flag), 7)
        images[flag] = [m.render()[0] for _ in range(6)]
        assert m.age == m.frame == 6 and not m.relit
    for a, b in zip(images[False], images[True], strict=True):
        np.testing.assert_allclose(a, b, atol=1e-4)


def test_restarts_running_state_at_the_switch():
    off = PreviewRenderer("dynamic", BASE, 3)
    on = PreviewRenderer("dynamic", replace(BASE, change_reset=True), 3)
    for frame in range(BASE.switch + 1):
        a, ra = off.render()
        b, rb = on.render()
        assert ra["state"] == rb["state"]
        if frame < BASE.switch:
            # Identical until the light moves.
            np.testing.assert_allclose(a, b, atol=1e-4)
    assert rb["state"] == "dynamic" and on.relit and not off.relit
    assert on.age == 1 and off.age == off.frame == BASE.switch + 1
    # Frames 1..switch each run `steps` Adam updates; the reset run restarted
    # its counters just before the switch frame's update.
    assert adam_steps(off) == BASE.switch * BASE.steps
    assert adam_steps(on) == BASE.steps
    # A live light toggle (live.py assigns .scene directly) also counts.
    on.scene = "diffuse"
    on.render()
    assert on.age == 1 and adam_steps(on) == BASE.steps


def test_ramp_returns_to_full_coefficient():
    assert RELIGHT_RAMP[0] < RELIGHT_RAMP[1] < 1
    assert max(RELIGHT_RAMP) < 4  # Only the first frames after a change.


def test_change_frames_stay_unbiased():
    # Average many independent change-frame estimates. A coefficient applied
    # to the control but not to its analytic integral would bias these.
    c = replace(BASE, change_reset=True, switch=2)
    m = PreviewRenderer("dynamic", c, 1)
    ref = reference("dynamic", 48, 16384, 404)
    frames = {0: [], 1: []}
    for seed in range(40):
        m.reset("dynamic", 9100 + seed)
        for frame in range(c.switch + 2):
            image, _ = m.render()
            if frame >= c.switch:
                frames[frame - c.switch].append(image)
    for images in frames.values():
        stats = compare(np.mean(images, axis=0), ref, False)
        assert abs(stats["signed_error"]) < 0.002
        assert stats["relmse"] < 0.003
