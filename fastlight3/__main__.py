"""Render a room or reconstruct a pair of linear RGB input buffers."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def save_output(path,image,meta):
    path=Path(path)
    if image.ndim!=3 or image.shape[-1]!=3 or not np.isfinite(image).all():
        raise ValueError("Invalid result")
    path.parent.mkdir(parents=True,exist_ok=True)
    np.save(str(path)+".npy",image)
    x=np.maximum(image,0)
    y=x/(1+x)
    s=np.where(y<=.0031308,12.92*y,1.055*y**(1/2.4)-.055)
    Image.fromarray(np.rint(s*255).astype(np.uint8)).save(str(path)+".png")
    Path(str(path)+".json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf8")
    print(f"Saved linear RGB, display PNG and settings at {path}")


def reconstruct(args):
    with np.load(args.input,allow_pickle=False) as data:
        a,parts=(torch.from_numpy(np.ascontiguousarray(data[key],dtype=np.float32)) for key in ("A","B"))
    if args.cpu:
        from .reference import reference
        if args.tile:
            raise ValueError("The CPU reference processes whole images.")
        x=reference(a,parts,args.profile)
    else:
        from .reconstruct import Reconstructor
        net=Reconstructor(args.profile,check=True)
        a,parts=a.cuda(),parts.cuda()
        x=net(a,parts,tile=args.tile)
    save_output(args.out,x.cpu().numpy(),dict(profile=args.profile,device=x.device.type,
                groups=len(parts),input=str(args.input),tile=args.tile))


def render(args):
    from .preview import Renderer
    if args.frames<1:
        raise ValueError("Use at least one frame")
    r=Renderer(args.scene,args.size,args.spp,args.seed,switch=args.switch,
        progressive=args.frames>1,raw=args.raw,geometry=not args.no_geometry,matched=args.matched)
    log=[]
    for i in range(args.frames):
        frame,stats=r.render()
        log.append(stats)
        if i<2 or (i+1)%16==0 or i+1==args.frames:
            print(f"{stats['state']} / frame {i+1} / {stats['history']*args.spp} spp / {stats['total_ms']:.2f} ms")
    save_output(args.out,frame,dict(frames=log))


def gui(args):
    import tkinter as tk
    from live import Preview
    root=tk.Tk()
    app=Preview(root,fastlight3=True)
    if args.scene:
        from live import ROOMS
        app.room.set(next(k for k,v in ROOMS.items() if v==args.scene))
        app.reset()
    root.mainloop()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(required=True)
    scenes=("diffuse","dynamic","glossy","hidden")
    preview=sub.add_parser("preview",help="Open the live comparison window")
    preview.add_argument("--scene",choices=scenes,default="hidden")
    preview.set_defaults(fn=gui)
    room=sub.add_parser("render",help="Render a built-in room on an NVIDIA GPU")
    room.add_argument("--scene",choices=scenes,default="hidden")
    room.add_argument("--frames",type=int,default=1,help="Accumulate raw samples first")
    room.add_argument("--spp",type=int,default=8)
    room.add_argument("--size",type=int,default=512)
    room.add_argument("--seed",type=int,default=94)
    room.add_argument("--switch",type=int,default=0,help="Switch frame for dynamic lighting")
    room.add_argument("--raw",action="store_true",help="Unfiltered mean, no inference")
    room.add_argument("--matched",action="store_true",help="Use the original FastLight 2 path kernel")
    room.add_argument("--no-geometry",action="store_true",help="RGB reconstruction only")
    room.add_argument("--out",default="outputs/fastlight3/render",help="Output stem without an extension")
    room.set_defaults(fn=render)
    rgb=sub.add_parser("reconstruct",help="Denoise existing linear RGB samples")
    rgb.add_argument("input",type=Path,help="NPZ with A[H,W,3] and B[K,H,W,3]")
    rgb.add_argument("--profile",choices=("quality","live"),default="quality")
    rgb.add_argument("--tile",type=int,help="Interior tile side, multiple of 4. Try 512 for large images.")
    rgb.add_argument("--cpu",action="store_true",help="Run the slower float32 PyTorch reference for small images")
    rgb.add_argument("--out",default="outputs/fastlight3/image")
    rgb.set_defaults(fn=reconstruct)
    args=p.parse_args()
    args.fn(args)


if __name__=="__main__":
    main()
