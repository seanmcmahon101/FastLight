"""The frozen FLM1 export must hold exactly the checkpoint's weights and name its AgX table."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

torch = pytest.importorskip("torch")

CKPT = REPO_ROOT / "models" / "pretrained_nirc.pt"


@pytest.mark.skipif(not CKPT.is_file(), reason="no pretrained checkpoint")
def test_export_round_trips_weights_and_names_the_agx_table(tmp_path: Path):
    from fastlight_neural.export_frozen import export_frozen_model, load_frozen_flm
    from fastlight_neural.hashgrid import FastLightHashGridNIRC, pack_inferencing_optimal_fp16

    flm, js = tmp_path / "m.flm", tmp_path / "m.json"
    export_frozen_model(CKPT, flm, js)
    manifest, arrays = load_frozen_flm(flm, js)

    model, _ = FastLightHashGridNIRC.load_checkpoint(CKPT, device="cpu")
    np.testing.assert_array_equal(arrays["hash_table_fp16"].ravel(), model.hash_table.detach().half().numpy().ravel())
    for k in ("w1", "w2", "w3"):
        w = getattr(model, k).detach()
        np.testing.assert_array_equal(arrays[f"{k}_row_major_fp16"], w.half().numpy())
        np.testing.assert_array_equal(arrays[f"{k}_inferencing_optimal_fp16"], pack_inferencing_optimal_fp16(w).numpy())

    lut = manifest["agx_defaults"]["lut"]
    lut_path = REPO_ROOT / lut["path"]
    assert lut["key"] == "mhc" and lut["size"] == 97
    assert hashlib.sha256(lut_path.read_bytes()).hexdigest() == lut["sha256"]
    with np.load(lut_path) as z:
        assert z[lut["key"]].shape == (97, 97, 97, 3)

    # Tampering is caught.
    raw = bytearray(flm.read_bytes())
    raw[-1] ^= 0xFF
    flm.write_bytes(bytes(raw))
    with pytest.raises(ValueError):
        load_frozen_flm(flm, js)
    assert json.loads(js.read_text(encoding="utf-8"))["magic"] == "FLM1"
