# Mogwai script (runs inside Falcor's Mogwai.exe; `m` is the Mogwai instance). Driven by falcor_run.py
# through the H2H_CFG environment variable, which names a JSON config.
#
# Pipelines:
#   nrd : GBufferRT -> PathTracer -> NRD (ReLAX diffuse/specular + delta reflection/transmission, as in
#         Falcor's PathTracerNRD.py) -> ModulateIllumination -> DLSS (or Falcor TAA)
#   ref : GBufferRT -> PathTracer -> AccumulatePass (Falcor's own converged image of the ported scene)
import json
import os
import sys
import time

CFG = json.load(open(os.environ["H2H_CFG"], encoding="utf-8"))
sys.path.append(CFG["site_packages"])
import numpy as np  # noqa: E402
from falcor import *  # noqa: E402,F401,F403

INFO = json.load(open(CFG["scene_json"], encoding="utf-8"))
STATIC_FRAMES = CFG["static_frames"]
NUM_FRAMES = CFG["num_frames"]
SCORED = CFG["scored_frames"]


def pt_props(spp):
    return {
        "samplesPerPixel": spp,
        "maxSurfaceBounces": CFG["max_bounces"],
        "maxDiffuseBounces": CFG["diffuse_bounces"],
        "maxSpecularBounces": CFG["specular_bounces"],
        "maxTransmissionBounces": CFG["transmission_bounces"],
        "useRussianRoulette": CFG["russian_roulette"],
        **({"useRTXDI": True} if CFG["rtxdi"] else {}),
    }


def graph_nrd():
    g = RenderGraph("H2H_NRD")
    g.addPass(createPass("GBufferRT", {"samplePattern": "Halton", "sampleCount": 32, "useAlphaTest": True}), "GBufferRT")
    g.addPass(createPass("PathTracer", pt_props(CFG["spp"])), "PathTracer")
    g.addPass(createPass("NRD", {"maxIntensity": CFG["nrd_max_intensity"]}), "NRDDiffuseSpecular")
    g.addPass(createPass("NRD", {"method": "RelaxDiffuse", "maxIntensity": CFG["nrd_max_intensity"], "worldSpaceMotion": False,
                                 "enableReprojectionTestSkippingWithoutMotion": True, "spatialVarianceEstimationHistoryThreshold": 1}), "NRDDeltaReflection")
    g.addPass(createPass("NRD", {"method": "RelaxDiffuse", "maxIntensity": CFG["nrd_max_intensity"], "worldSpaceMotion": False,
                                 "enableReprojectionTestSkippingWithoutMotion": True}), "NRDDeltaTransmission")
    g.addPass(createPass("NRD", {"method": "SpecularReflectionMv", "worldSpaceMotion": False}), "NRDReflectionMotionVectors")
    g.addPass(createPass("NRD", {"method": "SpecularDeltaMv", "worldSpaceMotion": False}), "NRDTransmissionMotionVectors")
    g.addPass(createPass("ModulateIllumination", {"useResidualRadiance": False}), "ModulateIllumination")
    e = g.addEdge
    e("GBufferRT.vbuffer", "PathTracer.vbuffer")
    e("GBufferRT.viewW", "PathTracer.viewW")
    e("PathTracer.nrdDiffuseRadianceHitDist", "NRDDiffuseSpecular.diffuseRadianceHitDist")
    e("PathTracer.nrdSpecularRadianceHitDist", "NRDDiffuseSpecular.specularRadianceHitDist")
    e("GBufferRT.mvecW", "NRDDiffuseSpecular.mvec")
    e("GBufferRT.normWRoughnessMaterialID", "NRDDiffuseSpecular.normWRoughnessMaterialID")
    e("GBufferRT.linearZ", "NRDDiffuseSpecular.viewZ")
    e("PathTracer.nrdDeltaReflectionHitDist", "NRDReflectionMotionVectors.specularHitDist")
    e("GBufferRT.linearZ", "NRDReflectionMotionVectors.viewZ")
    e("GBufferRT.normWRoughnessMaterialID", "NRDReflectionMotionVectors.normWRoughnessMaterialID")
    e("GBufferRT.mvec", "NRDReflectionMotionVectors.mvec")
    e("PathTracer.nrdDeltaReflectionRadianceHitDist", "NRDDeltaReflection.diffuseRadianceHitDist")
    e("NRDReflectionMotionVectors.reflectionMvec", "NRDDeltaReflection.mvec")
    e("PathTracer.nrdDeltaReflectionNormWRoughMaterialID", "NRDDeltaReflection.normWRoughnessMaterialID")
    e("PathTracer.nrdDeltaReflectionPathLength", "NRDDeltaReflection.viewZ")
    e("GBufferRT.posW", "NRDTransmissionMotionVectors.deltaPrimaryPosW")
    e("PathTracer.nrdDeltaTransmissionPosW", "NRDTransmissionMotionVectors.deltaSecondaryPosW")
    e("GBufferRT.mvec", "NRDTransmissionMotionVectors.mvec")
    e("PathTracer.nrdDeltaTransmissionRadianceHitDist", "NRDDeltaTransmission.diffuseRadianceHitDist")
    e("NRDTransmissionMotionVectors.deltaMvec", "NRDDeltaTransmission.mvec")
    e("PathTracer.nrdDeltaTransmissionNormWRoughMaterialID", "NRDDeltaTransmission.normWRoughnessMaterialID")
    e("PathTracer.nrdDeltaTransmissionPathLength", "NRDDeltaTransmission.viewZ")
    e("PathTracer.nrdEmission", "ModulateIllumination.emission")
    e("PathTracer.nrdDiffuseReflectance", "ModulateIllumination.diffuseReflectance")
    e("NRDDiffuseSpecular.filteredDiffuseRadianceHitDist", "ModulateIllumination.diffuseRadiance")
    e("PathTracer.nrdSpecularReflectance", "ModulateIllumination.specularReflectance")
    e("NRDDiffuseSpecular.filteredSpecularRadianceHitDist", "ModulateIllumination.specularRadiance")
    e("PathTracer.nrdDeltaReflectionEmission", "ModulateIllumination.deltaReflectionEmission")
    e("PathTracer.nrdDeltaReflectionReflectance", "ModulateIllumination.deltaReflectionReflectance")
    e("NRDDeltaReflection.filteredDiffuseRadianceHitDist", "ModulateIllumination.deltaReflectionRadiance")
    e("PathTracer.nrdDeltaTransmissionEmission", "ModulateIllumination.deltaTransmissionEmission")
    e("PathTracer.nrdDeltaTransmissionReflectance", "ModulateIllumination.deltaTransmissionReflectance")
    e("NRDDeltaTransmission.filteredDiffuseRadianceHitDist", "ModulateIllumination.deltaTransmissionRadiance")
    e("PathTracer.nrdResidualRadianceHitDist", "ModulateIllumination.residualRadiance")
    out = "ModulateIllumination.output"
    if CFG["aa"] == "dlss":
        g.addPass(createPass("DLSSPass", {"enabled": True, "profile": CFG.get("dlss_profile", "Balanced"), "motionVectorScale": "Relative",
                                          "isHDR": True, "sharpness": 0.0, "exposure": 0.0}), "DLSS")
        e("GBufferRT.mvec", "DLSS.mvec")
        e("GBufferRT.linearZ", "DLSS.depth")
        e("ModulateIllumination.output", "DLSS.color")
        out = "DLSS.output"
    elif CFG["aa"] == "taa":
        g.addPass(createPass("TAA", {}), "TAA")
        e("ModulateIllumination.output", "TAA.colorIn")
        e("GBufferRT.mvec", "TAA.motionVecs")
        out = "TAA.colorOut"
    g.markOutput("PathTracer.color")  # the PathTracer needs its color output bound
    g.markOutput(out)
    return g, out


def graph_ref():
    g = RenderGraph("H2H_REF")
    g.addPass(createPass("GBufferRT", {"samplePattern": "Halton", "sampleCount": 32, "useAlphaTest": True}), "GBufferRT")
    g.addPass(createPass("PathTracer", pt_props(CFG["spp"])), "PathTracer")
    g.addPass(createPass("AccumulatePass", {"enabled": True, "precisionMode": "Single"}), "Accumulate")
    g.addEdge("GBufferRT.vbuffer", "PathTracer.vbuffer")
    g.addEdge("GBufferRT.viewW", "PathTracer.viewW")
    g.addEdge("PathTracer.color", "Accumulate.input")
    g.markOutput("Accumulate.output")
    return g, "Accumulate.output"


def set_camera(f):
    p = INFO["camera"]["poses"][str(f)]
    cam = m.scene.camera
    cam.position = float3(*p["pos"])
    cam.target = float3(*p["target"])
    up = INFO["camera"]["up_static"] if f < CFG["first_moving_frame"] else INFO["camera"]["up_motion"]
    cam.up = float3(*up)


def grab(out):
    tex = m.activeGraph.getOutput(out)
    a = np.asarray(tex.to_numpy(), dtype=np.float32)
    return a[..., :3].copy()


def save(name, arr):
    os.makedirs(CFG["out_dir"], exist_ok=True)
    np.save(os.path.join(CFG["out_dir"], name), arr)


def profile(n):
    m.profiler.enabled = True
    m.profiler.start_capture()
    t0 = time.perf_counter()
    for _ in range(n):
        m.renderFrame()
    cap = m.profiler.end_capture()
    wall = (time.perf_counter() - t0) * 1e3 / n
    m.profiler.enabled = False
    gpu = {}
    for k, v in cap.get("events", {}).items():
        if k.endswith("gpu_time"):
            st = v.get("stats", {})
            gpu[k] = st.get("mean", None)
    return wall, gpu


log = {"cfg": CFG}
print("H2H_STAGE load", flush=True)
m.loadScene(CFG["pyscene"])
print("H2H_STAGE loaded", flush=True)
# m.clock.pause()
if CFG["mode"] == "ref":
    g, out = graph_ref()
    m.addGraph(g)
    frames = [0] if "static" in CFG["regimes"] else []
    if "motion" in CFG["regimes"]:
        frames += [f for f in SCORED]
    for f in frames:
        set_camera(f)
        m.removeGraph(g)
        g, out = graph_ref()
        m.addGraph(g)
        for _ in range(CFG["ref_frames"]):
            m.renderFrame()
        save(("static_%s.npy" % CFG["res"]) if f == 0 and "static" in CFG["regimes"] and f not in SCORED else ("motion_f%02d_%s.npy" % (f, CFG["res"])), grab(out))
else:
    g, out = graph_nrd()
    m.addGraph(g)
    print("H2H_STAGE graph", flush=True)
    m.renderFrame()
    print("H2H_STAGE frame1", flush=True)
    if "static" in CFG["regimes"]:
        set_camera(0)
        for _ in range(8):
            m.renderFrame()
        wall, gpu = profile(32)
        log["static_wall_ms"] = wall
        log["static_gpu"] = gpu
        for _ in range(STATIC_FRAMES - 40):
            m.renderFrame()
        save("static_%s.npy" % CFG["res"], grab(out))
    if "motion" in CFG["regimes"]:
        m.removeGraph(g)
        g, out = graph_nrd()
        m.addGraph(g)
        for f in range(NUM_FRAMES):
            set_camera(f)
            m.renderFrame()
            if f in SCORED:
                save("motion_f%02d_%s.npy" % (f, CFG["res"]), grab(out))
with open(os.path.join(CFG["out_dir"], "log_%s.json" % CFG["res"]), "w", encoding="utf-8") as fh:
    json.dump(log, fh, indent=1, default=str)
print("H2H_DONE", flush=True)
exit()
