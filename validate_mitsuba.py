"""Independent Mitsuba 3 transport cross-check of the diffuse room."""

import argparse
import json

import numpy as np

from metrics import OUT, compare, get_ref, save


def room(mi):
    T = mi.ScalarTransform4f
    scene = {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": -1, "rr_depth": 4},
    }

    def diffuse(c):
        return {"type": "diffuse", "reflectance": {"type": "rgb", "value": c}}

    def quad(name, p, axis, angle, c, half=(1, 1)):
        scene[name] = dict(
            type="rectangle",
            to_world=T.translate(p) @ T.rotate(axis, angle) @ T.scale([*half, 1]),
            bsdf=diffuse(c),
        )

    x, y = [1, 0, 0], [0, 1, 0]
    quad("back", [0, 0, -1], x, 0, 0.72)
    quad("floor", [0, -1, 0], x, -90, 0.74)
    quad("left", [-1, 0, 0], y, 90, [0.74, 0.135, 0.075])
    quad("right", [1, 0, 0], y, -90, [0.08, 0.54, 0.48])
    # Tile the ceiling to avoid overlapping the emitter.
    for i, (lo, hi, a, b) in enumerate(
        [
            (-1, -0.52, -1, 1),
            (0.12, 1, -1, 1),
            (-0.52, 0.12, -1, -0.43),
            (-0.52, 0.12, 0.11, 1),
            (-0.52, 0.12, -0.43, 0.11),
        ]
    ):
        quad(
            f"top{i}",
            [(lo + hi) / 2, 1, (a + b) / 2],
            x,
            90,
            0.74 if i < 4 else 0,
            ((hi - lo) / 2, (b - a) / 2),
        )
    scene["top4"]["emitter"] = dict(
        type="area", radiance=dict(type="rgb", value=[15, 13, 11])
    )
    for i, (p, r, c) in enumerate(
        [
            ([-0.41, -0.46, -0.27], 0.54, 0.83),
            ([0.45, -0.65, 0.35], 0.35, [0.88, 0.56, 0.21]),
            ([0.52, -0.78, -0.53], 0.22, [0.31, 0.48, 0.84]),
        ]
    ):
        scene[f"ball{i}"] = dict(type="sphere", center=p, radius=r, bsdf=diffuse(c))
    return mi.load_dict(scene)


def render(size, spp):
    import drjit as dr
    import mitsuba as mi

    mi.set_variant("cuda_ad_rgb")
    scene = room(mi)
    integrator = scene.integrator()
    sampler = mi.load_dict({"type": "independent", "sample_count": 1})
    p = size**2
    result = np.zeros((size, size, 3), np.float64)
    step = max(1, 2**19 // p)
    for j in range(0, spp, step):
        n = min(step, spp - j) * p
        sampler.seed(4127 + j, n)
        i = dr.arange(mi.UInt, n) % p
        direction = mi.Vector3f(
            2 * ((i % size + 0.5) / size) - 1, 1 - 2 * ((i // size + 0.5) / size), -2.36
        )
        ray = mi.Ray3f(mi.Point3f(0, 0, 3.35), dr.normalize(direction))
        L, _, _ = integrator.sample(scene, sampler, ray)
        result += np.array(L).T.reshape(-1, size, size, 3).sum(0, dtype=np.float64)
    return (result / spp).astype(np.float32)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--spp", type=int, default=4096)
    args = p.parse_args()
    ref = get_ref("diffuse", args.size)
    image = render(args.size, args.spp)
    save(OUT / "mitsuba" / "diffuse", image)
    # Pixel-centre rays that hit two walls exactly have no unique normal.
    y, x = np.indices(ref.shape[:2])
    mask = (x != y) & (x + y != args.size - 1)
    stats = dict(
        size=args.size,
        spp=args.spp,
        all_pixels=compare(image, ref),
        excluding_diagonals=compare(image[mask], ref[mask], False),
    )
    print(stats)
    (OUT / "mitsuba" / "check.json").write_text(json.dumps(stats, indent=2))
