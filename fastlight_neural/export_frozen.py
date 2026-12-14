"""Export frozen FastLight NIRC weights into FLM1 binary + JSON layout manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

from fastlight_neural.hashgrid import (
    NIRC_FEATURES,
    NIRC_HIDDEN_DIM,
    NIRC_IN_DIM,
    NIRC_LEVELS,
    NIRC_MAX_RES,
    NIRC_MIN_RES,
    NIRC_NUM_CELLS,
    NIRC_OUT_DIM,
    NIRC_TABLE_SIZE,
    FastLightHashGridNIRC,
    pack_inferencing_optimal_fp16,
)

FLM_MAGIC = b"FLM1"
FLM_VERSION = 1
_HEADER_FMT = "<4s14If4I"  # 4 + 14*4 + 4 + 4*4 = 80 bytes (16-byte aligned)


def _align16(n: int) -> int:
    return (n + 15) & ~15


def _agx_lut_manifest(look: str) -> dict[str, Any]:
    from fastlight_rt.agx import LUT_PATH, load_agx_lut, look_key

    table, log_min, log_max = load_agx_lut(look)
    repo = Path(__file__).resolve().parent.parent
    return {
        "path": LUT_PATH.resolve().relative_to(repo).as_posix(),
        "key": look_key(look),
        "size": int(table.shape[0]),
        "layout": "uint16 [r][g][b][3] display code values / 65535",
        "log2_min": float(log_min),
        "log2_max": float(log_max),
        "interpolation": "tetrahedral; node 0 is black, nodes 1..n-1 evenly spaced in log2",
        "sha256": hashlib.sha256(LUT_PATH.read_bytes()).hexdigest(),
    }


def export_frozen_model(
    checkpoint_path: str | Path,
    out_flm_path: str | Path = "models/fastlight_frozen.flm",
    out_json_path: str | Path = "models/fastlight_frozen.json",
    exposure: float = 0.0,
    look: str = "Medium High Contrast",
) -> dict[str, Any]:
    """Export a FastLightHashGridNIRC checkpoint to `.flm` binary + `.json` manifest."""
    ckpt_p = Path(checkpoint_path)
    flm_p = Path(out_flm_path)
    json_p = Path(out_json_path)
    flm_p.parent.mkdir(parents=True, exist_ok=True)
    json_p.parent.mkdir(parents=True, exist_ok=True)

    model, ckpt_meta = FastLightHashGridNIRC.load_checkpoint(ckpt_p, device="cpu", load_hash_table=True)
    model.sync_fp16_mirrors()

    hash_fp16 = model.hash_table.detach().cpu().to(torch.float16).contiguous().numpy()
    w1_rm = model.w1.detach().cpu().to(torch.float16).contiguous().numpy()
    w2_rm = model.w2.detach().cpu().to(torch.float16).contiguous().numpy()
    w3_rm = model.w3.detach().cpu().to(torch.float16).contiguous().numpy()

    w1_opt = pack_inferencing_optimal_fp16(model.w1.detach().cpu()).contiguous().numpy()
    w2_opt = pack_inferencing_optimal_fp16(model.w2.detach().cpu()).contiguous().numpy()
    w3_opt = pack_inferencing_optimal_fp16(model.w3.detach().cpu()).contiguous().numpy()

    look_mode = 1 if "medium high contrast" in look.lower() else 0
    header = struct.pack(
        _HEADER_FMT,
        FLM_MAGIC,
        FLM_VERSION,
        NIRC_LEVELS,
        NIRC_FEATURES,
        NIRC_TABLE_SIZE,
        NIRC_MIN_RES,
        NIRC_MAX_RES,
        NIRC_IN_DIM,
        NIRC_HIDDEN_DIM,
        NIRC_OUT_DIM,
        NIRC_NUM_CELLS,
        1,
        2654435761,
        805459861,
        look_mode,
        float(exposure),
        0, 0, 0, 0,
    )
    assert len(header) == 80

    tensors: list[tuple[str, np.ndarray]] = [
        ("hash_table_fp16", hash_fp16),
        ("w1_row_major_fp16", w1_rm),
        ("w2_row_major_fp16", w2_rm),
        ("w3_row_major_fp16", w3_rm),
        ("w1_inferencing_optimal_fp16", w1_opt),
        ("w2_inferencing_optimal_fp16", w2_opt),
        ("w3_inferencing_optimal_fp16", w3_opt),
    ]

    buf = bytearray(header)
    layout: dict[str, dict[str, Any]] = {}
    for name, arr in tensors:
        pad = _align16(len(buf)) - len(buf)
        if pad:
            buf.extend(b"\x00" * pad)
        offset = len(buf)
        raw = arr.tobytes(order="C")
        buf.extend(raw)
        layout[name] = {
            "offset": int(offset),
            "nbytes": int(len(raw)),
            "shape": [int(x) for x in arr.shape],
            "dtype": "float16",
            "crc32": f"{zlib.crc32(raw) & 0xFFFFFFFF:08x}",
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    flm_bytes = bytes(buf)
    flm_p.write_bytes(flm_bytes)

    file_crc32 = f"{zlib.crc32(flm_bytes) & 0xFFFFFFFF:08x}"
    file_sha256 = hashlib.sha256(flm_bytes).hexdigest()

    manifest: dict[str, Any] = {
        "format": "FLM1",
        "magic": "FLM1",
        "version": FLM_VERSION,
        "header_bytes": len(header),
        "total_bytes": len(flm_bytes),
        "crc32": file_crc32,
        "sha256": file_sha256,
        "source_checkpoint": str(ckpt_p),
        "nirc_config": {
            "levels": NIRC_LEVELS,
            "features_per_level": NIRC_FEATURES,
            "table_size": NIRC_TABLE_SIZE,
            "min_res": NIRC_MIN_RES,
            "max_res": NIRC_MAX_RES,
            "in_dim": NIRC_IN_DIM,
            "hidden_dim": NIRC_HIDDEN_DIM,
            "out_dim": NIRC_OUT_DIM,
            "num_cells": NIRC_NUM_CELLS,
            "primes": [1, 2654435761, 805459861],
            "mlp_layers": [32, 64, 64, 64],
            "bias_free": True,
            "compression": "signed_log1p_expm1",
        },
        "agx_defaults": {
            "exposure": float(exposure),
            "look": look,
            "look_mode": look_mode,
            # The display transform is Blender's own AgX, baked into a table
            # (fastlight_rt/agx.py): runtimes must use this table for parity.
            "lut": _agx_lut_manifest(look),
        },
        "tensors": layout,
        "checkpoint_metadata": ckpt_meta,
    }
    json_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_frozen_flm(
    flm_path: str | Path = "models/fastlight_frozen.flm",
    json_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Load and verify `.flm` binary + optional `.json` manifest."""
    flm_p = Path(flm_path)
    raw = flm_p.read_bytes()
    hdr = struct.unpack(_HEADER_FMT, raw[:80])
    if hdr[0] != FLM_MAGIC:
        raise ValueError(f"Invalid FLM magic: {hdr[0]!r}")
    if hdr[1] != FLM_VERSION:
        raise ValueError(f"Unsupported FLM version: {hdr[1]}")

    jp = Path(json_path) if json_path is not None else flm_p.with_suffix(".json")
    manifest = json.loads(jp.read_text(encoding="utf-8"))
    if hashlib.sha256(raw).hexdigest() != manifest["sha256"]:
        raise ValueError("FLM SHA256 mismatch")

    arrays: dict[str, np.ndarray] = {}
    for name, info in manifest["tensors"].items():
        off = int(info["offset"])
        nb = int(info["nbytes"])
        sl = raw[off : off + nb]
        if hashlib.sha256(sl).hexdigest() != info["sha256"]:
            raise ValueError(f"Tensor {name} SHA256 mismatch")
        arrays[name] = np.frombuffer(sl, dtype=np.float16).reshape(tuple(info["shape"])).copy()
    return manifest, arrays


def main() -> None:
    parser = argparse.ArgumentParser(description="Export frozen FastLight NIRC model to FLM1 + JSON.")
    parser.add_argument("--checkpoint", type=str, default="models/pretrained_nirc.pt")
    parser.add_argument("--out-flm", type=str, default="models/fastlight_frozen.flm")
    parser.add_argument("--out-json", type=str, default="models/fastlight_frozen.json")
    parser.add_argument("--exposure", type=float, default=0.0)
    parser.add_argument("--look", type=str, default="Medium High Contrast")
    args = parser.parse_args()

    manifest = export_frozen_model(
        checkpoint_path=args.checkpoint,
        out_flm_path=args.out_flm,
        out_json_path=args.out_json,
        exposure=args.exposure,
        look=args.look,
    )
    print(
        f"[export_frozen] Wrote {args.out_flm} ({manifest['total_bytes']} bytes, crc32={manifest['crc32']}, sha256={manifest['sha256'][:12]}...) + {args.out_json}"
    )


if __name__ == "__main__":
    main()
