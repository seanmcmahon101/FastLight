"""Generate independent and common-random-number image buffers with Mitsuba 3.

Run from the FastLight root with python -m fastlight3.bench.capture --help.
Pinhole, uniform sub-pixel jitter, box pixels, RGB surfaces with NEE and
power MIS. Random dimensions stay aligned after path divergence. No clamping.
"""
import argparse
import json
import time
from pathlib import Path
from xml.etree import ElementTree
import numpy as np
import mitsuba as mi
import drjit as dr

mi.set_variant("cuda_ad_rgb")

DEV = ("veach-mis", "bathroom", "classroom")
TEST = ("veach-bidir", "veach-ajar", "bathroom2", "bedroom", "dining-room",
        "kitchen", "living-room", "living-room-2", "staircase")
MORE = ("cornell-box", "living-room-3", "staircase2",
        "teapot-full","house","lego","lamp","glass-of-water","coffee")
EXTERNAL=("car","car2","spaceship","dragon","rover","matpreview")


def load(root, name, size, depth):
    xml = Path(root, name, "scene.xml").resolve()
    attrs = {x.get("name"): x.get("value") for x in ElementTree.parse(xml).findall('default')}
    xy = ("resx","resy") if "resx" in attrs else ("width","height")
    old = np.array([int(attrs[k]) for k in xy])
    w, h = (int(max(1, round(d * size / old.max() / 4))) * 4 for d in old)
    mx = int(attrs["max_depth"])
    limit = min(depth,mx) if mx>0 else depth
    scene = mi.load_file(str(xml), max_depth=limit, **dict(zip(xy,(w,h))))
    return scene, w, h, limit


def balance(p, q):
    # Limit at p=+infinity is 1, not infinity / infinity.
    return dr.select(p > 0, dr.rcp(1 + dr.square(q / p)), 0)


@dr.syntax
def trace(scene, ray, sampler, depth_limit):
    # A path depth of one admits the directly visible emitter only.
    beta = mi.Color3f(1)
    radiance = mi.Color3f(0)
    active = mi.Bool(True)
    depth = mi.UInt32(0)
    eta = mi.Float(1)
    prev = dr.zeros(mi.Interaction3f)
    prev_pdf = mi.Float(1.0)
    specular = mi.Bool(True)
    ctx = mi.BSDFContext()
    while dr.hint(active, mode="symbolic"):
        si = scene.ray_intersect(ray)
        emitter = si.emitter(scene)
        valid_light = active & (emitter != None)
        hit_ds = mi.DirectionSample3f(scene, si, prev)
        light_pdf = scene.pdf_emitter_direction(prev, hit_ds, valid_light & ~specular)
        weight = dr.select(specular, 1, balance(prev_pdf, light_pdf))
        le = emitter.eval(si, valid_light)
        radiance += dr.select(valid_light, beta * weight * le, mi.Color3f(0))

        depth += 1
        active &= si.is_valid() & (depth < depth_limit)
        material = si.bsdf(ray)
        use_nee = active & mi.has_flag(material.flags(), mi.BSDFFlags.Smooth)
        dl, flux = scene.sample_emitter_direction(si, sampler.next_2d(), True, use_nee)
        use_nee &= dl.pdf > 0
        f, pdf = material.eval_pdf(ctx, si, si.to_local(dl.d), use_nee)
        w = dr.select(dl.delta, 1, balance(dl.pdf, pdf))
        radiance += dr.select(use_nee, beta * flux * f * w, mi.Color3f(0))

        bs, bsdf_weight = material.sample(ctx, si, sampler.next_1d(), sampler.next_2d(), active)
        prev = mi.Interaction3f(si)
        prev_pdf = bs.pdf
        specular = mi.has_flag(bs.sampled_type, mi.BSDFFlags.Delta)
        ray = mi.Ray3f(si.spawn_ray(si.to_world(bs.wo)))
        beta *= bsdf_weight
        eta *= bs.eta
        p = dr.select(depth >= 5, dr.minimum(dr.max(beta) * dr.square(eta), .95), 1.)
        active &= (dr.max(beta) > 0) & (sampler.next_1d() < p)
        beta *= dr.select(p > 0, dr.rcp(p), 0)
    return radiance


class Streams:
    def __init__(self, n=None, lanes=None, seed=None):
        if n is None:
            return
        # Make independent streams via Mitsuba's TEA hash. In CRN mode
        # replicate each path's entire PCG state, including its increment.
        i = dr.arange(mi.UInt32, n)
        seq = i % lanes
        s = dr.opaque(mi.UInt32, seed)
        lo, hi = mi.sample_tea_32(s, seq, 8)
        self.gen = dr.cuda.PCG32(n)
        self.gen.state = dr.cuda.UInt64(lo) + (dr.cuda.UInt64(hi) << 32)
        self.gen.inc = (dr.cuda.UInt64(seq) << 1) | 1

    DRJIT_STRUCT = {'gen': dr.cuda.PCG32}

    def next_1d(self):
        return mi.Float(self.gen.next_float32())

    def next_2d(self):
        return mi.Point2f(self.next_1d(), self.next_1d())


def image(setup, spp, seed, shared):
    scene, w, h, depth = setup
    n = w * h * spp
    sampler = Streams(n, spp if shared else n, seed)
    pix = dr.arange(mi.UInt32, n) // spp
    pos = (mi.Point2f(pix % w, pix // w) + sampler.next_2d()) / mi.ScalarVector2f(w, h)
    ray, weight = scene.sensors()[0].sample_ray(0, 0, pos, sampler.next_2d())
    signal = weight * trace(scene, ray, sampler, depth)
    bad = ~dr.all(dr.isfinite(signal))
    signal = dr.select(bad, mi.Color3f(0), signal)
    rgb = dr.block_reduce(dr.ReduceOp.Add, signal, spp) / spp
    return mi.TensorXf(dr.ravel(rgb), shape=(h,w,3)), dr.count(bad)


def seed32(*parts):
    return int(np.random.SeedSequence(parts).generate_state(1)[0])


def render(setup, spp, seed, shared, block=8):
    acc = None
    invalid = mi.UInt32(0)
    for start in range(0, spp, block):
        take = min(block, spp-start)
        a, bad = image(setup, take, seed32(seed, start), shared)
        invalid += bad
        acc = a * take if acc is None else acc + a * take
        dr.eval(acc, invalid)
    val = (acc / spp).numpy()
    if not np.isfinite(val).all():
        raise ValueError("Nonfinite radiance in captured data")
    return val, int(invalid[0])


def generate(args, name):
    start = time.perf_counter()
    setup = load(args.gallery, name, args.size, args.depth)
    scene, w, h, limit = setup
    idx = (DEV + TEST + MORE + EXTERNAL).index(name)
    out = Path(args.out, name)
    out.mkdir(parents=True, exist_ok=True)
    config = dict(name=name, width=w, height=h, limit=limit, seed=args.seed,
                  ref_spp=args.ref, group_spp=args.spp//(2*args.groups), groups=args.groups, mitsuba=mi.__version__, block=args.block)
    if args.split_a:
        config["subgroups_a"]=4
        config["ref_namespace"]=1
    meta = out / "config.json"
    if meta.exists() and {"groups":12,**json.loads(meta.read_text())} != config:
        raise ValueError(f"Choose a fresh capture directory. Mismatch in {meta}")
    meta.write_text(json.dumps(config, indent=2))
    print(name, w, h, limit, flush=True)

    def capture(fn, count, key, shared=False):
        path = out / (fn + ".npy")
        if path.exists():
            return
        t0 = time.perf_counter()
        result, bad = render(setup, count, key, shared, block=args.block)
        if bad:
            print(name, fn, "nonfinite paths dropped to zero:",bad,flush=True)
            with (out / "nonfinite.jsonl").open("a") as f:
                f.write(json.dumps(dict(buffer=fn, invalid=bad, paths=w*h*count))+"\n")
            if bad > max(1, w*h*count*1e-6):
                raise FloatingPointError("Too many invalid samples")
        with (out / "partial.npy").open("wb") as f:
            np.save(f, result)
        (out / "partial.npy").replace(path)
        if fn.startswith("ref") or fn.endswith(f"b{args.groups-1:02d}"):
            print(f"   {fn} {time.perf_counter()-t0:.2f}s  mean {result.mean():.6f}  max {result.max():.4f}  total {time.perf_counter()-start:.1f}s", flush=True)
    for trial in range(args.first, args.first + args.trials):
        if args.split_a:
            # Use the identical set of independent samples for the four-buffer
            # comparison. Index 0 in the five-element seed denotes stream A.
            for k in range(4):
                capture(f"{trial:03d}-a{k}",args.spp//8,seed32(args.seed,idx,trial,0,k))
            parts=[np.load(out/f"{trial:03d}-a{k}.npy") for k in range(4)]
            with (out/"partial.npy").open("wb") as f:
                np.save(f,np.mean(parts,axis=0))
            (out/"partial.npy").replace(out/f"{trial:03d}-a.npy")
        else:
            capture(f"{trial:03d}-a", args.spp//2, seed32(args.seed,idx,trial,0))
        if args.pt:
            capture(f"{trial:03d}-c", args.spp//2, seed32(args.seed,idx,trial,3))
        for g in range(args.groups):
            capture(f"{trial:03d}-b{g:02d}", args.spp//(2*args.groups), seed32(args.seed,idx,trial,1,g), True)
    if args.ref:
        for g in range(2):
            # Separate the four-buffer study references from the original
            # development namespace. The benchmark seed audit checks all
            # physical blocks together for accidental 32-bit seed reuse.
            key=seed32(args.seed,idx,g,2,1) if args.split_a else seed32(args.seed,idx,g,2)
            capture(f"ref{g}", args.ref//2, key)
    print(f"   {name} complete in {time.perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenes", nargs="+", default=list(DEV), choices=DEV+TEST+MORE+EXTERNAL)
    ap.add_argument("--gallery", default="../gallery")
    ap.add_argument("--out", default="../data/dev")
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--seed", type=int, default=10737)
    ap.add_argument("--groups", type=int, default=12)
    ap.add_argument("--pt",action="store_true",help="Also render another independent half for PT")
    ap.add_argument("--spp", type=int, default=192)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--ref", type=int, default=4096)
    ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--split-a",action="store_true",help="Keep four independent sub-buffers for the IDUW comparison")
    cfg = ap.parse_args()
    if cfg.split_a and cfg.spp%8:
        ap.error("--split-a needs a multiple of eight samples")
    if cfg.block < 1 or cfg.size < 4 or cfg.depth < 1 or cfg.first < 0 or cfg.trials < 0:
        ap.error("Check block, size, depth, first and trials")
    if not 2<=cfg.groups<=12 or cfg.spp % (2*cfg.groups) or cfg.spp < 2*cfg.groups or cfg.ref % 2 or cfg.ref < 0:
        ap.error("spp must be a multiple of twice groups and ref a nonnegative even number")
    for label in cfg.scenes:
        generate(cfg, label)
        dr.flush_malloc_cache()
