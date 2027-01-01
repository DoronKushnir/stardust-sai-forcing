"""paper2_lw_adopted.py -- round 62: the adopted longwave factor of the product, in one place.

Since round 62 the product carries the FULL-COLUMN adjusted longwave factor on the observed scene by latitude
(paper2_lw_full_column.py, lw_full_column.json: L = I - e H).  The LOCAL form (secant 1.66, aerosol-only return;
analyze_lw_above_layer.py, lw_above_layer.json 'sarf_masked_*') stays the form of the model comparison, because
that is what the model's radiation code does, and is returned alongside.

    LW_FORM=local   restores the local form as the adopted one (comparison runs only).

adopted() -> dict(form, lat, fresh={material: {glob, zonal, local_glob, local_zonal}}, eq8={...})
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

_REC = Path(__file__).resolve().parent.parent / "outputs" / "paper2"
LW_FORM = os.environ.get("LW_FORM", "full")
MATS = ("silica", "calcite", "dolomite", "alumina")


def adopted(form: str | None = None) -> dict:
    form = form or LW_FORM
    loc = json.load(open(_REC / "lw_above_layer.json"))
    lat = np.array(loc["lat"], float)
    out = dict(form=form, lat=lat, fresh={}, eq8={})
    full = json.load(open(_REC / "lw_full_column.json")) if form == "full" else None
    if full is not None:
        assert np.allclose(full["lat"], lat), "latitude grids of lw_full_column.json and lw_above_layer.json differ"
    for key in ("fresh", "eq8"):
        for m in MATS:
            if m not in loc[key]:
                continue
            lz = np.array(loc[key][m]["sarf_masked_zonal"], float); lg = float(loc[key][m]["sarf_masked_glob"])
            if full is not None:
                S = full["states"][m if key == "fresh" else f"{m} eq8"]
                z = np.array(S["by_lat"]["full"], float); gl = float(S["global_mean"]["full"])
            else:
                z, gl = lz, lg
            out[key][m] = dict(glob=gl, zonal=z, local_glob=lg, local_zonal=lz)
    return out
