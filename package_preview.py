"""Create a portable source and experiment report archive, excluding the local venv."""

import csv
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT / "outputs" / "research"
ARCHIVE = ROOT / "FastLight-2-preview.zip"


def verify():
    for section, count in (("comparison", 60), ("grid", 120), ("detail", 16)):
        folder = RESEARCH / section
        rows = list(csv.DictReader((folder / "results.csv").open()))
        assert len(rows) == count
        for r in rows:
            path = folder / r["scene"] / (r["method"] + "-" + r["spp"])
            for f in ("last.png", "error.png", "frames.csv"):
                assert (path / f).is_file(), path / f
    for name in ("timed", "sustained"):
        assert len(list(csv.DictReader((RESEARCH / name / "results.csv").open()))) == 24
    summary = json.loads((RESEARCH / "validation" / "summary.json").read_text())
    for arm, values in summary.items():
        for scene in values:
            records = RESEARCH / "validation" / scene / (arm + ".csv")
            assert len({r["seed"] for r in csv.DictReader(records.open())}) == 100
    print("Verified 196 grid cells, 48 timing cells and 1,600 validation rows.")


def pack():
    sources = [
        p
        for p in ROOT.iterdir()
        if p.is_file()
        and p.suffix in (".py", ".md", ".cu", ".cuh", ".html", ".ps1", ".cmd", ".txt")
    ]
    folders = (
        "research",
        "bench",
        "bias",
        "ablation",
        "matched",
        "flatland",
        "mitsuba",
        "sweep",
        "pretrain",
        "preview",
    )
    files = [
        p
        for d in folders
        for p in (ROOT / "outputs" / d).rglob("*")
        if p.suffix in (".csv", ".json", ".png", ".pt", ".html")
    ]
    with ZipFile(ARCHIVE, "w", compression=ZIP_DEFLATED) as z:
        for p in sorted(sources + files + [ROOT / ".gitignore"]):
            z.write(p, Path("FastLight") / p.relative_to(ROOT))
    with ZipFile(ARCHIVE) as z:
        assert z.testzip() is None
        names = set(z.namelist())
        for doc in ["README.md", "RESULTS.md", "PREVIEW.md"]:
            for link in re.findall(
                r"\]\(([^)]+)\)", (ROOT / doc).read_text(encoding="utf8")
            ):
                if link.startswith("http") or link == "outputs/captures":
                    continue
                assert "FastLight/" + link in names, link
        print(
            len(names),
            "files,",
            ARCHIVE.stat().st_size,
            "bytes; all local document links verified",
        )
    digest = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    ARCHIVE.with_suffix(".sha256").write_text(digest + "  " + ARCHIVE.name + "\n")


if __name__ == "__main__":
    verify()
    pack()
