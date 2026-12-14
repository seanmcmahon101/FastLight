"""Build a portable results viewer. The viewer only needs the benchmark directory."""

import argparse
import csv
import json
from pathlib import Path


def build(root):
    config = json.loads((root / "config.json").read_text())
    with (root / "results.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        path = root / r["scene"] / (r["method"] + "-" + r["spp"]) / "run-0" / "last.png"
        if not path.is_file():
            raise ValueError(f"No benchmark image at {path}")
        r["src"] = path.relative_to(root).as_posix()
    data = json.dumps(dict(config=config, rows=rows)).replace("<", "\\u003c")
    page = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    (root / "index.html").write_text(
        page.replace("/*BENCHMARK*/null", data), encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path, default=Path("outputs/bench"), nargs="?")
    build(p.parse_args().directory)
