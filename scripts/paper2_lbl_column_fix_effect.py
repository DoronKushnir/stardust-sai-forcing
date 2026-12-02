"""
paper2_lbl_column_fix_effect.py -- round 51 (referee report 2, comment 1): how far the layer-column quadrature defect
reaches into the EARLIER line-by-line code, and what correcting it changes.

The defect: a gas column of a layer was formed by masking the profile to the layer, both endpoints included, and
integrating over the whole altitude grid.  The trapezoids from each kept endpoint to its zeroed neighbour add half a
grid cell at every boundary.

Scripts examined
  validate_q_lbl.py           layer_spectra / col_weighted: SAME construction, 250-m grid, 20 layers  -> affected
  analyze_lw_above_layer.py   gas_spectra_above -> sage3.trace_gases.representative_tp: the profile masked to z >= z_layer and
                              integrated over the whole grid: half a cell (125 m) too much BELOW the layer         -> affected, slightly
  analyze_q_profile.py        above_slab() reads the same slab                                                      -> affected through it
  derive_diffusivity.py       analytic radiance fields, no layer columns                                           -> not affected
  shortwave gas tables        MODTRAN band transmittances, not built from these columns                            -> not affected

This script (i) measures the column excess of each construction, (ii) compares the committed records with the
records of the earlier construction (COLUMN_QUADRATURE=overlap -> validate_q_lbl_overlap.json, lw_above_layer_overlap.json;
'committed' in the output means that earlier construction, 'corrected' the present default), and (iii) evaluates the heating
observable with the two slabs.  Since the adoption of round 51 the corrected construction is the default of both scripts.

Usage:  COLUMN_QUADRATURE=overlap .venv/bin/python scripts/validate_q_lbl.py; COLUMN_QUADRATURE=overlap .venv/bin/python scripts/analyze_lw_above_layer.py
        .venv/bin/python scripts/paper2_lbl_column_fix_effect.py
Output: outputs/paper2/lbl_column_fix_effect.json
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
sys.path.insert(0, str(_PARENT)); sys.path.insert(0, str(_THIS.parent))
OUT = _PARENT / "outputs" / "paper2"

from sage3.atmosphere import us_standard_atmosphere
from sage3 import trace_gases as tg

_sp = importlib.util.spec_from_file_location("qprof", _THIS.parent / "analyze_q_profile.py")
qp = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(qp)
lw = qp.lwab_module(); srflw, ext2alb = qp.srflw, qp.ext2alb
EDGES_QLBL = [0, 1.5, 3, 4.5, 6, 7.5, 9, 10.5, 12, 14, 16, 18, 20, 22.5, 25, 27.5, 30, 32.5, 35, 40, 45]


def main() -> None:
    z = np.linspace(0.0, 60e3, 241); prof = us_standard_atmosphere(z)
    dens = tg.number_density_profiles(z, prof.number_density_m3, gases=list(lw.GASES)); dens["air"] = prof.number_density_m3
    R = dict(note=__doc__.split("Usage:")[0].strip(), column_conservation={})
    # (i) columns
    cq, ca = {}, {}
    for g, n in dens.items():
        m = (z >= 0) & (z <= 45e3); native = float(np.trapezoid(n[m], z[m]))
        masked = sum(float(np.trapezoid(np.where((z >= a * 1e3) & (z <= b * 1e3), n, 0.0), z)) for a, b in zip(EDGES_QLBL[:-1], EDGES_QLBL[1:]))
        interval = 0.0
        for a, b in zip(EDGES_QLBL[:-1], EDGES_QLBL[1:]):
            zz = np.linspace(a * 1e3, b * 1e3, 257); interval += float(np.trapezoid(np.exp(np.interp(zz, z, np.log(np.maximum(n, 1e-300)))), zz))
        cq[g] = dict(masked_sum_over_profile=masked / native, interval_sum_over_profile=interval / native)
        per = {}
        for zk in (16.0, 20.0, 25.0):
            mm = z >= zk * 1e3; nat = float(np.trapezoid(n[mm], z[mm]))
            mk = float(np.trapezoid(np.where(mm, n, 0.0), z)); iv = lw._interval_tp(z, n, prof.pressure_pa, prof.temperature_k, zk * 1e3)[2]
            per[f"{zk:g}"] = dict(masked_over_profile=mk / nat, interval_over_profile=iv / nat)
        ca[g] = per
    # the slab above 20 km as the layered column of validate_q_lbl builds it (layers 20-45 km)
    R["column_conservation"]["validate_q_lbl_layers_0_45km"] = cq
    R["column_conservation"]["above_layer_slab"] = ca
    # per-layer excess of validate_q_lbl (air)
    n = dens["air"]
    R["column_conservation"]["validate_q_lbl_per_layer_air_masked_over_interval"] = {
        f"{a:g}-{b:g}": float(np.trapezoid(np.where((z >= a * 1e3) & (z <= b * 1e3), n, 0.0), z)
                              / np.trapezoid(np.exp(np.interp(np.linspace(a * 1e3, b * 1e3, 257), z, np.log(n))), np.linspace(a * 1e3, b * 1e3, 257)))
        for a, b in zip(EDGES_QLBL[:-1], EDGES_QLBL[1:])}
    # (ii) records
    def J(n_):
        f = OUT / n_
        return json.load(open(f)) if f.exists() else None
    q0, q1 = J("validate_q_lbl_overlap.json"), J("validate_q_lbl.json")
    if q0 and q1:
        cmp = {}
        for k in ("olr_lbl", "t_win", "D_LBL_window", "D_LBL_silica_weighted"):
            cmp[k] = dict(committed=q0[k], corrected=q1[k], ratio=q1[k] / q0[k])
        for mat in ("silica fresh", "silica eq8", "calcite fresh", "dolomite fresh", "alumina fresh"):
            e = {}
            for k in ("exact", "obs_phys1.9", "obs_phys1.83", "obs_conv166", "q0", "e166", "e19"):
                e[k] = dict(committed=q0[mat][k], corrected=q1[mat][k], difference=q1[mat][k] - q0[mat][k])
            e["form_190_over_exact"] = dict(committed=q0["observed_scene_form_over_exact"][mat]["phys19"], corrected=q1["observed_scene_form_over_exact"][mat]["phys19"])
            e["lw_factor_scene_check_masked_ratio"] = dict(committed=q0["lw_factor_scene_check"][mat]["masked_ratio"], corrected=q1["lw_factor_scene_check"][mat]["masked_ratio"])
            cmp[mat] = e
        R["validate_q_lbl"] = cmp
    a0, a1 = J("lw_above_layer_overlap.json"), J("lw_above_layer.json")
    if a0 and a1:
        g = J("srf_geometry.json")["per_tg"]; cmp = {}
        for mat in a0["materials"]:
            l0, l1 = a0["fresh"][mat]["sarf_masked_glob"], a1["fresh"][mat]["sarf_masked_glob"]
            sw = g[mat]["net_per_tau_spectral"] - g[mat]["lw_per_tau"]; tpt = g[mat]["tau449_per_tg"]
            cmp[mat] = dict(lw_per_tau=dict(committed=l0, corrected=l1, ratio=l1 / l0),
                            masked_over_unmasked=dict(committed=a0["fresh"][mat]["masked_over_unmasked"], corrected=a1["fresh"][mat]["masked_over_unmasked"]),
                            net_per_tg=dict(committed=(sw + l0) * tpt, corrected=(sw + l1) * tpt, ratio=(sw + l1) / (sw + l0)),
                            altitude_dependence=dict(committed=a0["altitude_dependence"][mat], corrected=a1["altitude_dependence"][mat]))
        cmp["rrtmg_16band_over_line_resolved_silica"] = dict(committed=a0["rrtmg_16band_over_line_resolved_silica"], corrected=a1["rrtmg_16band_over_line_resolved_silica"])
        R["lw_above_layer"] = cmp
    # (iii) the heating observable with the two slabs
    lat = np.arange(-89.0, 90.0, 2.0); w = np.cos(np.deg2rad(lat)); T_lay = srflw.t_layer(lat)
    lam_c = np.geomspace(qp.LAM_LW_UM[0] * 1e-6, qp.LAM_LW_UM[1] * 1e-6, qp.N_LAM_LW)
    fresh = [(qp.NOMINAL_RMED_NM, qp.NOMINAL_SIGMA, 1.0)]
    res = {}
    for mode in ("masked", "interval"):
        lw.ABOVE_COLUMNS = mode
        lam, U, W = qp.observed_scene(lat, t_lay=T_lay)
        for mat in qp.SAI:
            r = qp.on_grid(lam, lam_c, qp.lw_abs_ratio_anchored(mat, fresh, lam_c, qp.ANCHOR_NM))
            q = np.array([qp.q_lw_hat(r, U[i], W, float(T_lay[i]), lam, d_abs=qp.D_PHYS, d_emi=2.0) for i in range(len(lat))])
            res.setdefault(mat, {})[mode] = dict(glob=float(np.sum(q * w) / np.sum(w)), eq=float(np.interp(0.0, lat, q)))
    lw.ABOVE_COLUMNS = "masked"
    for mat, e in res.items():
        e["difference_glob"] = e["interval"]["glob"] - e["masked"]["glob"]; e["ratio_glob"] = e["interval"]["glob"] / e["masked"]["glob"]
    R["heating_observable_q_hat"] = res
    (OUT / "lbl_column_fix_effect.json").write_text(json.dumps(R, indent=1))
    r = lambda x: round(x, 5)
    print("validate_q_lbl layers, sum/profile:", {g: (r(v["masked_sum_over_profile"]), r(v["interval_sum_over_profile"])) for g, v in cq.items()})
    print("slab above 20 km, masked/profile:", {g: r(v["20"]["masked_over_profile"]) for g, v in ca.items()})
    if "validate_q_lbl" in R:
        c = R["validate_q_lbl"]; print("D_LBL window", c["D_LBL_window"], "\nOLR", c["olr_lbl"])
        for mat in ("silica fresh", "calcite fresh", "dolomite fresh", "alumina fresh"):
            print(" ", mat, "exact", r(c[mat]["exact"]["committed"]), "->", r(c[mat]["exact"]["corrected"]), "| form 1.90", r(c[mat]["obs_phys1.9"]["committed"]), "->", r(c[mat]["obs_phys1.9"]["corrected"]),
                  "| form/exact", r(c[mat]["form_190_over_exact"]["committed"]), "->", r(c[mat]["form_190_over_exact"]["corrected"]))
    if "lw_above_layer" in R:
        for mat in a0["materials"]:
            c = R["lw_above_layer"][mat]; print(" lw", mat, r(c["lw_per_tau"]["committed"]), "->", r(c["lw_per_tau"]["corrected"]), "ratio", r(c["lw_per_tau"]["ratio"]), "| net/Tg", r(c["net_per_tg"]["committed"]), "->", r(c["net_per_tg"]["corrected"]))
    print("q_hat glob:", {m: (r(e["masked"]["glob"]), r(e["interval"]["glob"])) for m, e in res.items()})
    print(f"wrote {OUT / 'lbl_column_fix_effect.json'}")


if __name__ == "__main__":
    main()
