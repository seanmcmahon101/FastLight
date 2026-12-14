"""Render a progressive high-resolution example of the live view, separate from timing."""

import json

import numpy as np
from PIL import Image

from engine import SCENES
from metrics import OUT, compare, get_ref, save
from study import create


def render():
    root = OUT / "research" / "progressive"
    root.mkdir(parents=True, exist_ok=True)
    info = {}
    m = create("preview", 512, 8, 32)
    for s in SCENES:
        ref = get_ref(s, 512)
        m.reset(s, 6313701)
        total = 0.0
        rays = 0
        for i in range(96):
            img, r = m.render()
            if i == 32:
                total = 0.0
                rays = 0
            total = total + img.astype(np.float64)
            rays += r["render_rays"]
        average = (total / 64).astype(np.float32)
        save(root / s, average)
        weights = m.balance.reshape(512, 512).cpu().numpy()
        w = np.stack([weights, 0.82 * np.sqrt(weights), 1 - weights], axis=2)
        Image.fromarray(np.rint(w * 255).astype(np.uint8)).save(
            root / (s + "-weight.png")
        )
        info[s] = dict(
            frames=64,
            spp=512,
            discarded_frames=32,
            rpp=rays / 512**2,
            **compare(average, ref),
        )
        print(s, info[s], flush=True)
    (root / "metrics.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    render()
