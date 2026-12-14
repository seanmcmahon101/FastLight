"""Generate the offline research comparison from measured images and CSV records."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "research"


def build():
    bundles = {}
    for name in ("detail", "comparison", "grid"):
        folder = OUT / name
        config = json.loads((folder / "config.json").read_text())
        rows = list(csv.DictReader((folder / "results.csv").open()))
        spec = config["args"]
        if len(rows) != 4 * len(spec["grid"]) * len(spec["arms"]):
            raise ValueError(f"Incomplete {name}")
        for row in rows:
            scene = row["scene"]
            path = folder / scene / (row["method"] + "-" + row["spp"])
            ref = np.load(folder / scene / "reference.npy")
            image = np.load(path / "last.npy")
            assert image.shape == ref.shape and np.isfinite(image).all()
            error = np.sqrt(np.mean((image - ref) ** 2 / (ref**2 + 0.01), axis=2))
            # Fixed colour ramp, from black-blue at zero to ivory at 0.5.
            palette = np.array(
                [
                    [10, 16, 29],
                    [24, 69, 103],
                    [45, 162, 162],
                    [242, 161, 71],
                    [255, 249, 217],
                ]
            )
            rgb = np.stack(
                [
                    np.interp(error, [0, 0.05, 0.125, 0.25, 0.5], col)
                    for col in palette.T
                ],
                axis=2,
            )
            Image.fromarray(rgb.astype(np.uint8)).save(path / "error.png")
            row["src"] = path.relative_to(OUT).as_posix()
        bundles[name] = dict(spec=spec, gpu=config["gpu"], rows=rows)
    bundles["validation"] = json.loads(
        (OUT / "validation" / "summary.json").read_text()
    )
    bundles["timed"] = list(csv.DictReader((OUT/"sustained"/"results.csv").open()))
    bundles["progressive"] = json.loads((OUT/"progressive"/"metrics.json").read_text())
    shell = (ROOT / "viewer.html").read_text(encoding="utf8")
    css = shell.split("<style>")[1].split("</style>")[0]
    html = (ROOT / "research.html").read_text(encoding="utf8")
    html = html.replace("/*STYLES*/", css).replace(
        "/*DATA*/null", json.dumps(bundles).replace("<", "\\u003c")
    )
    (OUT / "index.html").write_text(html, encoding="utf8")


if __name__ == "__main__":
    build()
