#!/usr/bin/env python3
"""paper2_ref6_adjustment_coefficient.py -- referee report 6, comment 4 (first and second paragraphs).

Record arithmetic only (no radiative transfer): everything is read from outputs/paper2/lw_fdh_column.json (the
line-by-line full-column columns, shell at 20 km) and combined with the rule of paper2_lw_full_column.py, whose
functions column_e and e_of_lat are imported and used as they stand.

1. For every column and state: the fitted coefficient
       e_fit   = (I_approx - L_full) / H_approx        I_approx, H_approx: the two forms of the product on the column
                                                       (local 'irf_190', 'H_190'), L_full the full-column adjusted value
   beside the coefficient of the column's own exact terms
       e_exact = (I_exact - L_full) / H_exact          I_exact: instantaneous flux change at the top ('irf_toa'),
                                                       H_exact: heating change of the whole stratosphere ('H_stratosphere')
   and the small-H fallback exactly as coded (|H_approx| < H_MIN_SHARE |I_approx| on the column -> the e of silica on
   that column), with its residual.

2. The DEPLOYED rule on all eight columns: the zone mean of the summer and winter e, placed at 15, 45, 60 degrees and
   interpolated linearly in |latitude| with numpy.interp (constant equatorward of 15 and poleward of 60), evaluated at
   the latitude each column represents; predicted (I_approx - e H_approx) over L_full, beside the matched-column rule
   (the e of the paired clear column).  Also the same at the edges of the latitude range a column stands for.

Output: outputs/paper2/ref6_adjustment_coefficient.json
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
_sp = importlib.util.spec_from_file_location("lwfull", _THIS.parent / "paper2_lw_full_column.py")
lwfull = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(lwfull)

REC = _PARENT / "outputs" / "paper2"
OUT = REC / "ref6_adjustment_coefficient.json"
MATS = ("silica", "calcite", "dolomite", "alumina")
# latitude each column represents (AFGL convention: tropical 15 N, midlatitude 45 N, subarctic 60 N; the US standard
# atmosphere is a midlatitude annual mean and is placed at 45: an ASSUMPTION, it does not enter the construction)
COL_LAT = {"tropical": 15.0, "midlatitude summer": 45.0, "midlatitude winter": 45.0, "subarctic summer": 60.0,
           "subarctic winter": 60.0, "US standard": 45.0, "tropical, overcast top 6 km": 15.0,
           "midlatitude winter, overcast top 6 km": 45.0}
# latitude range a column could be taken to stand for (for the interpolation / extrapolation test)
COL_RANGE = {"tropical": (0.0, 30.0), "midlatitude": (30.0, 60.0), "subarctic": (60.0, 90.0), "US standard": (30.0, 60.0)}


def main() -> None:
    cols = json.load(open(REC / "lw_fdh_column.json"))["columns"]
    e_col, tests = lwfull.column_e(cols)
    R: dict = dict(note=__doc__.split("Output:")[0].strip(), H_min_share=lwfull.H_MIN_SHARE, nodes_deg=lwfull.NODES_DEG,
                   zones=lwfull.ZONES, units="I, H, L: W m^-2 per unit 448-nm optical depth (shell at 20 km); e dimensionless",
                   column_latitude_deg=COL_LAT, table={}, deployed_rule={}, fallback={}, fitted_e_above_one=[])
    for st in MATS + ("silica eq8",):
        ez = {z: float(np.mean([e_col[st][c] for c in cs])) for z, cs in lwfull.ZONES.items()}
        R["deployed_rule"][st] = dict(e_zone=ez, columns={})
        for col, c in cols.items():
            x = c["cases"]["shell20"][st]
            I, H, L = x["local"]["irf_190"], x["local"]["H_190"], x["full"]["sarf_toa"]
            Ie, He = x["full"]["irf_toa"], x["full"]["H_stratosphere"]
            clear = "overcast" not in col
            own = abs(H) >= lwfull.H_MIN_SHARE * abs(I)
            e_fit = (I - L) / H
            e_exact = (Ie - L) / He
            row = dict(I_approx=I, H_approx=H, L_full=L, I_exact=Ie, H_exact=He, H_over_I_approx=H / I, H_over_I_exact=He / Ie,
                       e_fit=e_fit, e_exact=e_exact, passes_small_H_test=bool(own),
                       e_used_in_construction=(e_col[st][col] if (clear and st in e_col and col in e_col[st]) else None),
                       entered_the_zone_means=bool(clear and col != "US standard"))
            R["table"].setdefault(st, {})[col] = row
            if e_fit > 1.0 and own:
                R["fitted_e_above_one"].append(dict(state=st, column=col, e_fit=e_fit, e_exact=e_exact, H_over_I_approx=H / I,
                                                    clear_column=clear))
            if clear and not own:
                e_sil = e_col["silica"][col]
                R["fallback"].setdefault(st, {})[col] = dict(
                    H_over_I_approx=H / I, e_silica_used=e_sil, e_fit_own_undefined_value=e_fit, e_exact=e_exact,
                    predicted_over_reference=(I - e_sil * H) / L, predicted_minus_reference=(I - e_sil * H) - L,
                    I_alone_over_reference=I / L)
            # ---- the deployed rule at the latitude of the column ----
            base = lwfull.OVERCAST.get(col, col)
            e_match = e_col[st][base]
            e_dep = float(lwfull.e_of_lat(np.array([COL_LAT[col]]), ez, "interp")[0])
            zone = next((z for z, cs in lwfull.ZONES.items() if base in cs), "US standard")
            lo, hi = COL_RANGE[zone]
            rng = {f"{la:g}": dict(e=float(lwfull.e_of_lat(np.array([la]), ez, "interp")[0]),
                                   predicted_over_reference=float((I - lwfull.e_of_lat(np.array([la]), ez, "interp")[0] * H) / L))
                   for la in (lo, 0.5 * (lo + hi), hi)}
            R["deployed_rule"][st]["columns"][col] = dict(
                latitude_deg=COL_LAT[col], e_matched_column=e_match, e_deployed=e_dep,
                matched_over_reference=(I - e_match * H) / L, deployed_over_reference=(I - e_dep * H) / L,
                matched_is_in_sample=bool(clear and col != "US standard"),
                note=("clear column of the construction: the matched rule is exact by construction" if (clear and col != "US standard" and own)
                      else "clear column with the silica fallback" if (clear and col != "US standard")
                      else "US standard: not in the construction; 'matched' uses its own e" if clear else "overcast: out of sample"),
                deployed_over_reference_across_latitude_range=rng)
    # where the deployed (zone-mean, interpolated) e exceeds one on the map
    lat = np.arange(-89.5, 90.0, 1.0)
    R["deployed_e_on_the_map"] = {}
    for st in MATS:
        ez = R["deployed_rule"][st]["e_zone"]
        e = lwfull.e_of_lat(lat, ez, "interp")
        ezw = {z: float(e_col[st][cs[-1]]) for z, cs in lwfull.ZONES.items()}
        ew = lwfull.e_of_lat(lat, ezw, "interp")
        above = np.abs(lat[ew > 1.0])
        R["deployed_e_on_the_map"][st] = dict(max=float(e.max()), min=float(e.min()), exceeds_one=bool((e > 1).any()),
                                              winter_columns_variant_max=float(ew.max()),
                                              winter_variant_exceeds_one_poleward_of_deg=(float(above.min()) if above.size else None))
    R["extrapolation_as_coded"] = ("numpy.interp on |latitude| with nodes 15, 45, 60 degrees: the tropical value is held constant "
                                   "equatorward of 15 and the subarctic value poleward of 60; no polar column enters")

    # ---------------- printout ----------------
    print("Table: e_fit = (I_approx - L)/H_approx against e_exact = (I_exact - L)/H_exact  [shell at 20 km]")
    for st in MATS:
        print(f"\n{st}")
        print(f"  {'column':40s} {'I_app':>7s} {'H_app':>7s} {'L':>7s} {'I_ex':>7s} {'H_ex':>7s} {'H/I':>7s} {'e_fit':>7s} {'e_exact':>7s}  small-H test")
        for col, r in R["table"][st].items():
            print(f"  {col:40s} {r['I_approx']:7.3f} {r['H_approx']:7.3f} {r['L_full']:7.3f} {r['I_exact']:7.3f} {r['H_exact']:7.3f} "
                  f"{r['H_over_I_approx']:7.3f} {r['e_fit']:7.3f} {r['e_exact']:7.3f}  {'own e' if r['passes_small_H_test'] else 'FALLBACK (silica e)'}")
    print("\nfitted e above one:", [(x["state"], x["column"], round(x["e_fit"], 3), round(x["e_exact"], 3)) for x in R["fitted_e_above_one"]])
    print("fallback:", json.dumps(R["fallback"], indent=1))
    print("\nDeployed rule against the matched-column rule (predicted / line-by-line reference)")
    for st in MATS:
        print(f"\n{st}: e zones {json.dumps({k: round(v, 4) for k, v in R['deployed_rule'][st]['e_zone'].items()})}")
        for col, r in R["deployed_rule"][st]["columns"].items():
            rr = r["deployed_over_reference_across_latitude_range"]
            print(f"  {col:40s} lat {r['latitude_deg']:4.0f}  e matched {r['e_matched_column']:6.3f} deployed {r['e_deployed']:6.3f} | "
                  f"matched {r['matched_over_reference']:6.3f}  deployed {r['deployed_over_reference']:6.3f} | over range "
                  + " ".join(f"{k}:{v['predicted_over_reference']:.3f}" for k, v in rr.items()))
    print("\ndeployed e on the map:", json.dumps(R["deployed_e_on_the_map"], indent=1))
    OUT.write_text(json.dumps(R, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
