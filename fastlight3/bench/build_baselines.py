"""Build the two external benchmark bridges in a CUDA developer shell.

Pin the external checkouts as listed in PROTOCOL.md. These libraries are for
the benchmark only. A FastLight render never loads either shared library.
"""
import argparse
from pathlib import Path
import os
import shutil
import subprocess
import sys

import torch

PINS={"iicv":"7db1b4a9fd9d84706b92309c20de848ccb5bfa4f","iduw":"7a04d92fa05d8d066001bad396cbb90debd95305"}


def build(name,path,arch):
    rev=subprocess.check_output(["git","-C",str(path),"rev-parse","HEAD"],text=True).strip()
    if rev!=PINS[name]:
        raise ValueError(f"Expected {name} at {PINS[name]}. Got {rev}.")
    if subprocess.check_output(["git","-C",str(path),"status","--porcelain","--","src/core"]).strip():
        raise ValueError(f"Use the unmodified {name} source")
    cache=Path(".cuda").resolve()
    cache.mkdir(exist_ok=True)
    ext=".dll" if sys.platform=="win32" else ".so"
    out=cache/(name+ext)
    src=Path(__file__).with_name(name+"_bridge.cu").resolve()
    opt="/Zc:preprocessor" if sys.platform=="win32" else "-fPIC"
    cmd=["nvcc","-std=c++17","-Xcompiler",opt,"-arch=sm_"+arch,"-O3","-shared",
         "-I"+str((path/"src/core").resolve()),str(src),"-o",str(out)]
    subprocess.run(cmd,cwd=cache,check=True,env={**os.environ,"TEMP":str(cache),"TMP":str(cache)})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iicv",type=Path,default=Path("../imperfect-cv"))
    ap.add_argument("--iduw",type=Path,default=Path("../iduw"))
    args=ap.parse_args()
    if not shutil.which("nvcc") or (sys.platform=="win32" and not shutil.which("cl")):
        ap.error("Start an x64 Visual Studio developer shell with nvcc and cl on PATH.")
    arch="".join(map(str,torch.cuda.get_device_capability()))
    build("iicv",args.iicv,arch)
    build("iduw",args.iduw,arch)
