"""Audit exact mesh-file overlap across the fixed gallery split."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
import sys

FIT=("bathroom","classroom","cornell-box","veach-mis","house","lamp","glass-of-water","lego","coffee")
VAL=("staircase2","living-room-3")
TEST=("veach-bidir","veach-ajar","bathroom2","bedroom","dining-room","kitchen","living-room","living-room-2","staircase")

def hashes(root,names):
    result={}
    for name in names:
        with ZipFile(root/(name+".zip")) as pack:
            for item in pack.infolist():
                if item.file_size and item.filename.lower().endswith((".obj",".ply",".serialized")):
                    h=sha256(pack.read(item)).hexdigest()
                    result.setdefault(h,[]).append(item.filename)
    return result


if __name__=="__main__":
    root=Path(sys.argv[1] if len(sys.argv)>1 else "../gallery")
    dev,test=hashes(root,FIT+VAL),hashes(root,TEST)
    common=set(dev)&set(test)
    print(len(dev),"development meshes,",len(test),"test meshes,",len(common),"matching file hashes")
    if common:
        for h in common:print(h,dev[h],test[h])
        raise AssertionError("Check overlapping assets before evaluation")
