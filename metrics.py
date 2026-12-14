"""Image outputs and comparison metrics. No clipping for linear-space statistics."""

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from engine import ROOT, reference

OUT = ROOT / "outputs"


def display(a):
    x = np.maximum(a, 0)
    x = x / (1 + x)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055).astype(
        np.float32
    )


def save(path, image):
    if not np.isfinite(image).all():
        raise FloatingPointError("Nonfinite radiance")
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    np.save(str(path) + ".npy", image)
    Image.fromarray(np.rint(display(image) * 255).astype(np.uint8)).save(
        str(path) + ".png"
    )


def compare(image, ref, flip=True):
    e = image.astype(np.float64) - ref
    result = dict(
        relmse=float(np.mean(e**2 / (ref**2 + 0.01))),
        mse=float(np.mean(e**2)),
        signed_error=float(e.mean()),
    )
    if flip:
        import flip_evaluator

        _, value, _ = flip_evaluator.evaluate(
            display(ref), display(image), "LDR", inputsRGB=True, applyMagma=False
        )
        result["flip"] = float(value)
    if not np.isfinite(list(result.values())).all():
        raise FloatingPointError("Nonfinite image metric")
    return result


def get_ref(scene, size, spp=65536, seed=812467):
    digest = hashlib.sha256((ROOT / "transport.cu").read_bytes()).hexdigest()[:10]
    path = OUT / "references" / f"{scene}-{size}-{spp}-{seed}-{digest}"
    if not path.with_suffix(".npy").exists():
        from time import perf_counter

        start = perf_counter()
        image = reference(scene, size, spp, seed)
        save(path, image)
        print(f"Reference {path.name} in {perf_counter() - start:.2f}s", flush=True)
    return np.load(path.with_suffix(".npy"))
