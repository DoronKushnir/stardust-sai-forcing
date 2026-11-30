"""paper2_sweep_lw_steps.py -- the term-by-term longwave closure of the 2-D sweep (Paper 2 Sect. 6.5).

Joins the three per-case records of the sweep comparison on the model's own surface and clouds
(validate_srf_model.py with SWEEP_CLOUD=model_state):
  per_case_spectral_modelstate.csv                 -- the line-resolved chain, transparent atmosphere above the layer
  per_case_spectral_lwabove_modelstate.csv         -- with the above-layer masking (--lw-above)
  per_case_spectral_lwabove_lwbands_modelstate.csv -- and on the model's 16 longwave bands (--lw-bands): the paper's closure
and writes the median closure of the longwave term at each step and the median over the cases of the per-case change
of the predicted longwave term at each step.

Writes outputs/paper2/sweep_lw_steps.json.
Usage: python scripts/paper2_sweep_lw_steps.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

_PARENT = Path(__file__).resolve().parent.parent
D = _PARENT / "outputs" / "validate_srf_model"
import os as _os
_SET = _os.environ.get("SWEEP_SET", ""); _TGT = _os.environ.get("SWEEP_TARGET", "raw")       # round 42: the sweep set of validate_srf_model.py
SET_TAG = ("_" + _SET if _SET else "") + ("_az" if _TGT == "matched_zero" else "")
OUT = _PARENT / "outputs" / "paper2" / f"sweep_lw_steps{SET_TAG}.json"
STEPS = [("transparent_above", f"per_case_spectral_modelstate{SET_TAG}.csv"),
         ("above_layer_masking", f"per_case_spectral_lwabove_modelstate{SET_TAG}.csv"),
         ("masking_and_16_bands", f"per_case_spectral_lwabove_lwbands_modelstate{SET_TAG}.csv")]


def main() -> None:
    rows = {k: {r["case"]: r for r in csv.DictReader(open(D / fn))} for k, fn in STEPS}
    cases = sorted(set.intersection(*(set(v) for v in rows.values())))
    lw = {k: np.array([float(rows[k][c]["pred_lw"]) for c in cases]) for k, _ in STEPS}
    mod = {k: np.array([float(rows[k][c]["model_lw_g"]) for c in cases]) for k, _ in STEPS}
    inj = np.array([abs(float(rows[STEPS[-1][0]][c]["inj_lat"])) for c in cases])
    med = lambda x: float(np.median(x))
    closure = {k: med(lw[k] / mod[k]) for k, _ in STEPS}
    final = lw["masking_and_16_bands"] / mod["masking_and_16_bands"]
    rec = dict(
        note="longwave term of the chain over the model's OLR change, medians over the cases of the 2-D sweep on the model's own "
             "surface and clouds; 'change' = median over cases of the per-case relative change of the predicted longwave term",
        n_cases=len(cases), files={k: fn for k, fn in STEPS},
        closure_median=closure,
        change_above_layer_masking=med(lw["above_layer_masking"] / lw["transparent_above"] - 1.0),
        change_16_bands=med(lw["masking_and_16_bands"] / lw["above_layer_masking"] - 1.0),
        closure_final_by_injection_band={"0-15": med(final[inj < 15]), "15-35": med(final[(inj >= 15) & (inj < 35)]),
                                         "35-55": med(final[(inj >= 35) & (inj < 55)]), "55-90": med(final[inj >= 55])},
        residual_final=closure["masking_and_16_bands"] - 1.0)
    with open(OUT, "w") as fh:
        rec["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
        json.dump(rec, fh, indent=1)
    for k, v in rec.items():
        if k not in ("note", "files"):
            print(k, v)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
