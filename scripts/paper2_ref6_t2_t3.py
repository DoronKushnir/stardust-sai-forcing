#!/usr/bin/env python3
"""paper2_ref6_t2_t3.py -- referee report 6, technical corrections T2 and T3.

T2.  The adjusted longwave factor per unit 448-nm optical depth, global mean, for the injected size distribution and
     the equilibrium 8 Tg/yr agglomerate mixture, in both branches (paper2_lw_adopted.adopted(): 'glob' the adopted
     full-column factor, 'local_glob' the local form of the model comparison), with the ratios.

T3.  The instantaneous curve of Fig. 4c.  analyze_srf_lw.py plots results[('silica', 'fresh')]['irf'], which is
         1.66 int r_abs [U_TOA - pi B(T_lay)] dl
     with the AIRS spectrum at the top of the atmosphere (not carried to the layer, no masking by the column above).
     It is stored as srf_lw.json fresh.silica.irf_zonal.  The adopted instantaneous term is
         I = int tbar r_abs [1.90 U - 2 pi B(T_lay)] dl ,   U the spectrum carried to the layer,
     stored as lw_full_column.json states.silica.by_lat.I.  Both are tabulated, with the instantaneous term of the
     local branch (1.66 int tbar r_abs [U - pi B] dl, recomputed here with the forms of paper2_lw_full_column.py).
     Nothing is changed in the script or the figure.

Output: outputs/paper2/ref6_t2_t3.json
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
sys.path.insert(0, str(_THIS.parent))
REC = _PARENT / "outputs" / "paper2"
OUT = REC / "ref6_t2_t3.json"
MATS = ("silica", "calcite", "dolomite", "alumina")
LATS = (-60.0, -45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0, 60.0)


def main() -> None:
    import paper2_lw_adopted as lwa
    ad = lwa.adopted("full")
    R: dict = dict(note=__doc__.split("Output:")[0].strip())
    # ---------------- T2 ----------------
    t2 = {"units": "W m^-2 per unit 448-nm optical depth, global mean", "materials": {}}
    for m in MATS:
        f, q = ad["fresh"][m], ad["eq8"][m]
        t2["materials"][m] = dict(full_column_fresh=f["glob"], full_column_eq8=q["glob"], full_column_eq8_over_fresh=q["glob"] / f["glob"],
                                  local_fresh=f["local_glob"], local_eq8=q["local_glob"], local_eq8_over_fresh=q["local_glob"] / f["local_glob"])
    t2["e_of_the_coagulated_states"] = ("silica eq8 has its own line-by-line e on every column; calcite, dolomite and alumina eq8 take the e of the "
                                        "fresh state of the same material (paper2_lw_full_column.py, E_FROM)")
    t2["printed_in_sect_4_3_last_psd_paragraph"] = dict(
        pairs={"silica": [7.6, 8.9], "calcite": [2.0, 2.4], "dolomite": [3.3, 4.0], "alumina": [18.3, 21.2]}, rise_pct=[16, 22],
        branch_of_the_pairs="local", note="every printed pair rounds from local_fresh / local_eq8; the rise of 16-22 % holds in both branches")
    t2["rise_pct_range"] = dict(full_column=[100 * (min(v["full_column_eq8_over_fresh"] for v in t2["materials"].values()) - 1),
                                             100 * (max(v["full_column_eq8_over_fresh"] for v in t2["materials"].values()) - 1)],
                                local=[100 * (min(v["local_eq8_over_fresh"] for v in t2["materials"].values()) - 1),
                                       100 * (max(v["local_eq8_over_fresh"] for v in t2["materials"].values()) - 1)])
    R["T2"] = t2
    print("T2: adjusted longwave factor, global mean [W m^-2 per unit tau_448]")
    for m, v in t2["materials"].items():
        print(f"  {m:9s} full column {v['full_column_fresh']:7.3f} -> {v['full_column_eq8']:7.3f} (x{v['full_column_eq8_over_fresh']:.4f}) | "
              f"local {v['local_fresh']:7.3f} -> {v['local_eq8']:7.3f} (x{v['local_eq8_over_fresh']:.4f})")
    print("  rise:", json.dumps({k: [round(x, 1) for x in v] for k, v in t2["rise_pct_range"].items()}))

    # ---------------- T3 ----------------
    sl = json.load(open(REC / "srf_lw.json"))
    full = json.load(open(REC / "lw_full_column.json"))
    lat_p = np.array(sl["lat"], float); plotted = np.array(sl["fresh"]["silica"]["irf_zonal"], float)
    lat = np.array(full["lat"], float); I_ad = np.array(full["states"]["silica"]["by_lat"]["I"], float)
    assert np.allclose(lat_p, lat)
    # the instantaneous term of the local branch, with the forms of paper2_lw_full_column.py
    sp = importlib.util.spec_from_file_location("lwfull", _THIS.parent / "paper2_lw_full_column.py")
    lwfull = importlib.util.module_from_spec(sp); sp.loader.exec_module(lwfull)
    qp, srflw = lwfull.qp, lwfull.srflw
    lam, U, W, B, dB, tbar = lwfull.scene(lat, "all", srflw.t_layer(lat))
    lam_c = np.geomspace(4.0e-6, 50.0e-6, srflw.N_LAM_LW)
    r = qp.on_grid(lam, lam_c, srflw.lw_abs_ratio("silica", [(srflw.NOMINAL_RMED_NM, srflw.NOMINAL_SIGMA, 1.0)], lam_c))
    I_chk = np.trapezoid(tbar[None, :] * r[None, :] * (lwfull.D_A * U - 2.0 * B), lam, axis=1)
    I_loc = lwfull.D_CODE * np.trapezoid(tbar[None, :] * r[None, :] * (U - B), lam, axis=1)
    w = np.cos(np.deg2rad(lat)); gm = lambda x: float(np.nansum(x * w) / np.sum(w))     # noqa: E731
    i_eq = int(np.argmin(np.abs(lat - 0)))                                              # the index analyze_srf_lw.py prints as 'eq'
    t3 = dict(
        units="W m^-2 per unit 448-nm optical depth, fresh silica",
        plotted_curve="analyze_srf_lw.py line 467: results[('silica','fresh')]['irf'] = D_LW int r_abs (U - B_lay), D_LW = 1.66, U = AIRS all-sky "
                      "spectrum at the top of the atmosphere, B_lay = pi B(T_lay); no carrying to the layer, no masking",
        adopted_term="lw_full_column.json states.silica.by_lat.I = int tbar r_abs (1.90 U_layer - 2 pi B_lay)",
        latitude_of_the_equator_sample_deg=float(lat[i_eq]),
        at_equator_sample=dict(plotted=float(plotted[i_eq]), adopted_I=float(I_ad[i_eq]), local_branch_instantaneous=float(I_loc[i_eq]),
                               adopted_over_plotted=float(I_ad[i_eq] / plotted[i_eq])),
        global_mean=dict(plotted=gm(plotted), adopted_I=gm(I_ad), local_branch_instantaneous=gm(I_loc), adopted_over_plotted=gm(I_ad) / gm(plotted),
                         adopted_full_column_adjusted=full["states"]["silica"]["global_mean"]["full"]),
        by_latitude={f"{la:+.0f}": dict(plotted=float(np.interp(la, lat, plotted)), adopted_I=float(np.interp(la, lat, I_ad)),
                                        local_branch_instantaneous=float(np.interp(la, lat, I_loc)),
                                        adopted_full_column_adjusted=float(np.interp(la, lat, np.array(full["states"]["silica"]["by_lat"]["full"])))) for la in LATS},
        adopted_over_plotted_range=[float(np.min(I_ad / plotted)), float(np.max(I_ad / plotted))],
        adopted_over_plotted_range_within_60deg=[float(np.min((I_ad / plotted)[np.abs(lat) <= 60])), float(np.max((I_ad / plotted)[np.abs(lat) <= 60]))],
        check_recomputed_adopted_I_max_rel=float(np.max(np.abs(I_chk / I_ad - 1.0))),
        corrected_panel="plot lw_full_column.json states.silica.by_lat.I (the I of L = I - e H) as the dotted curve, or keep the curve and "
                        "label it as the instantaneous factor of the local convention with the spectrum at the top of the atmosphere")
    R["T3"] = t3
    print("\nT3: instantaneous curve of Fig. 4c, fresh silica")
    print(f"  equator sample (lat {lat[i_eq]:+.1f}): plotted {plotted[i_eq]:.2f}, adopted I {I_ad[i_eq]:.2f}, local-branch instantaneous {I_loc[i_eq]:.2f}")
    print(f"  global: plotted {gm(plotted):.2f}, adopted I {gm(I_ad):.2f}, local-branch {gm(I_loc):.2f}; adopted/plotted over latitude {t3['adopted_over_plotted_range']}, within 60 deg {t3['adopted_over_plotted_range_within_60deg']}")
    for k, v in t3["by_latitude"].items():
        print(f"   lat {k:>4s}: plotted {v['plotted']:6.2f}  adopted I {v['adopted_I']:6.2f}  local-branch I {v['local_branch_instantaneous']:6.2f}  adjusted (full column) {v['adopted_full_column_adjusted']:6.2f}")
    print("  check of the recomputed adopted I against the record:", t3["check_recomputed_adopted_I_max_rel"])
    OUT.write_text(json.dumps(R, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
