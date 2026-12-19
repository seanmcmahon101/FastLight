"""Package the completed experiment as a local or single-file viewer."""
import argparse
import base64
from pathlib import Path
import json

from .evaluate import digest
from ..reconstruct import ROOT

SCENES={
    "hidden":"Hidden light","glossy":"Glossy","dynamic":"Cool light","diffuse":"Diffuse",
    "kitchen":"Kitchen","living-room-2":"Living room II","bedroom":"Bedroom",
    "dining-room":"Dining room","bathroom2":"Bathroom II","staircase":"Staircase",
    "living-room":"Living room","veach-ajar":"Veach · Ajar","veach-bidir":"Veach · Bidirectional",
}
NAMES={
    "quality":"FastLight 3 Quality","live":"FastLight 3 Live","v2":"FastLight 2",
    "matched":"FastLight 3 on v2 paths","rgb":"RGB only on v2 paths","pt":"Path tracing",
    "oidn_pt":"OIDN · independent","oidn_mix":"OIDN · mixed","iicv":"IICV 2025","iduw":"IDUW 2023",
    "moments":"Without alignment","means":"Two means only","mix":"Raw mixed mean","reference":"Reference",
}


def pack(directory,standalone=False):
    def load(path):
        return json.loads((directory/path).read_text(encoding="utf8"))
    def picture(rel):
        src=directory/rel
        if not src.is_file():
            raise FileNotFoundError(src)
        if standalone:
            return "data:image/png;base64,"+base64.b64encode(src.read_bytes()).decode("ascii")
        return rel.as_posix()
    exp={}
    for key in ("rooms","192","48"):
        data=load(key+"/summary.json")
        if key=="rooms":
            scenes=list(SCENES)[:4]
            means=data
            per_frame="frames.csv"
            methods=list(data[scenes[0]])
            stats={}
        else:
            scenes=list(SCENES)[4:]
            means=data["means"]
            methods=data["methods"]
            stats=data["ratios"]
            per_frame="trials.csv"
            meta=load(key+"/environment.json")
            if meta["pilot"] or meta.get("primary_only"):
                raise ValueError("Build the viewer from the complete comparison only")
            if set(scenes)!=set(means):raise ValueError("Missing gallery scene")
            for k,h in meta["weights"].items():
                if digest(ROOT/(k+".pt"))!=h:raise ValueError("Model mismatch "+k)
        images={n:{k:picture(Path(key,"images",n,k+".png")) for k in [*methods,"reference"]} for n in scenes}
        exp[key]=dict(scenes=scenes,means=means,methods=methods,ratios=stats,images=images,
                      csv=(directory/key/per_frame).read_text(encoding="utf8"))
    return dict(experiments=exp,names=NAMES,scenes=SCENES,timing=load("timing-summary.json"))


def build(directory,out,standalone=False):
    if not standalone and directory.resolve()!=out.resolve().parent:raise ValueError("Relative assets need the results directory")
    template=Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    dataset=json.dumps(pack(directory,standalone),separators=(",",":"),allow_nan=False).replace("</","<\\/")
    output=template.replace("/*EXPERIMENT*/",dataset)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(output,encoding="utf8")
    print(out,out.stat().st_size,"bytes")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--directory",type=Path,default=Path("outputs/fastlight3"))
    ap.add_argument("--standalone",type=Path)
    args=ap.parse_args()
    build(args.directory,args.directory/"index.html")
    if args.standalone:build(args.directory,args.standalone,True)
