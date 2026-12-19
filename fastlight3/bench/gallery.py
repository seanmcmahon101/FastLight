"""Stage the public benchmark archives only. No assets bundled."""
from pathlib import Path
from urllib.request import urlopen
import hashlib
import json
import zipfile

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stage(root, manifest):
    root = Path(root).resolve()
    root.mkdir(parents=True,exist_ok=True)
    for name, expected in manifest.items():
        path = root / f"{name}.zip"
        if not path.exists():
            with urlopen(f"https://d38rqfq1h7iukm.cloudfront.net/scenes/{name}.zip",timeout=150) as response:
                payload=response.read()
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError(f"Archive changed for {name}")
            path.write_bytes(payload)
        if sha(path) != expected:
            raise ValueError(f"Unexpected archive {name}")
        with zipfile.ZipFile(path) as z:
            if not all((root/n).resolve().is_relative_to(root/name) for n in z.namelist()):
                raise ValueError(f"Unexpected path in {name}")
            if not (root / name / "scene.xml").exists():
                z.extractall(root)
        print(name,"ready",flush=True)

if __name__=="__main__":
    import sys
    stage(sys.argv[1] if len(sys.argv)>1 else "../gallery",
          json.loads(Path(__file__).with_name("gallery.json").read_text()))
