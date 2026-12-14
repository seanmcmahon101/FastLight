"""Push scene-linear Rec.709 float arrays through Blender's own OCIO view transform.

This is the transform the Cycles references were saved with (render_cycles_refs.py
loads the EXR and calls Image.save_render), so it is ground truth for the AgX
lookup table in fastlight_rt/data (see bake_agx_lut.py).

    blender --background --factory-startup --python blender_tools/agx_via_blender.py -- \
        --in a.npy [b.npy ...] --out-dir DIR [--look "AgX - Medium High Contrast"] [--depth 16] [--npy]

Each input is float32[H, W, 3]; each output DIR/<stem>.png is display-referred sRGB
at the requested bit depth, with dithering off and exposure 0 (scale the input to
apply exposure). With --npy, DIR/<stem>.npy holds the PNG's code values as float32
(Pillow cannot read 16-bit RGB PNGs).
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np


def configure(look: str, depth: str = "16") -> bpy.types.Scene:
    scene = bpy.context.scene
    scene.display_settings.display_device = "sRGB"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = look
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.view_settings.use_curve_mapping = False
    scene.render.dither_intensity = 0.0
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = depth
    return scene


def save_display_png(rgb: np.ndarray, png_path: Path, scene: bpy.types.Scene) -> None:
    """Encode float32[H, W, 3] scene-linear Rec.709 through the scene's view settings."""
    h, w = rgb.shape[:2]
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[..., :3] = rgb
    img = bpy.data.images.new(png_path.stem, width=w, height=h, float_buffer=True, alpha=False)
    img.colorspace_settings.name = "Linear Rec.709"
    img.pixels.foreach_set(rgba[::-1].ravel())  # Blender stores rows bottom-up.
    img.save_render(str(png_path), scene=scene)
    bpy.data.images.remove(img)


def read_code_values(png_path: Path, h: int, w: int) -> np.ndarray:
    """The PNG's code values in [0, 1] as float32[H, W, 3], no colour conversion."""
    img = bpy.data.images.load(str(png_path))
    img.colorspace_settings.name = "Non-Color"
    px = np.empty(h * w * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(h, w, 4)[::-1, :, :3].copy()


def display_encode(rgb: np.ndarray, look: str) -> np.ndarray:
    """Blender's AgX display encoding of rgb as float32 code values (16-bit precision)."""
    scene = configure(look, "16")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "encode.png"
        save_display_png(rgb.astype(np.float32), path, scene)
        return read_code_values(path, *rgb.shape[:2])


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inputs", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--look", default="AgX - Medium High Contrast")
    ap.add_argument("--depth", default="16", choices=("8", "16"))
    ap.add_argument("--npy", action="store_true", help="also write DIR/<stem>.npy of the encoded values")
    args = ap.parse_args(argv)

    scene = configure(args.look, args.depth)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in map(Path, args.inputs):
        rgb = np.load(path).astype(np.float32)
        png_path = out_dir / f"{path.stem}.png"
        save_display_png(rgb, png_path, scene)
        if args.npy:
            np.save(out_dir / f"{path.stem}.npy", read_code_values(png_path, *rgb.shape[:2]))
        print(f"[agx_via_blender] {path} -> {png_path}")


if __name__ == "__main__":
    main()
