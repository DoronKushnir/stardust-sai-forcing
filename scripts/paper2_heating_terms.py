#!/usr/bin/env python3
"""Term-by-term longwave budget of the silica layer, for the comparison with an independent
discrete-ordinate calculation (Appendix C of the paper).

For fresh silica (and alumina, calcite) on the observed AIRS scene carried to the layer, all-sky
and clear-sky, per latitude band and in the global mean, per teragram [mW m^-2 per Tg]:

  A   = int r_abs U dl          absorbed upwelling per unit secant
  Wt  = int r_abs W dl          absorbed downwelling of the column above
  E   = int r_abs pi B(T_lay)   emission per unit secant and hemisphere

  forcing conventions (D = 1.66, emission 2 D pi B):
      top   = D (A - E)      instantaneous effect above the layer
      trop  = D E            instantaneous effect below the layer
      H     = D (A - 2 E)    layer heating  (= top - trop)
      rule  = top - H / 2    local adjusted value
  heating conventions (D = 1.90 on the absorption, exact emission 4 pi B, downwelling included):
      top   = 1.9 A - 2 E
      trop  = 2 E - 1.9 Wt
      H     = 1.9 (A + Wt) - 4 E

It also gives the share of A and E by spectral band, the same budget with the layer temperature
shifted, and the layer temperature used.  Nothing here enters the paper's product.

Output: outputs/paper2/heating_terms.json
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
_sp = importlib.util.spec_from_file_location("qp", _THIS.parent / "analyze_q_profile.py")
qp = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(qp)
srflw, ext2alb = qp.srflw, qp.ext2alb

OUT = _PARENT / "outputs" / "paper2" / "heating_terms.json"
BANDS = {"0-20": (0, 20), "20-40": (20, 40), "40-60": (40, 60), "60-90": (60, 90.01)}
SPEC = {"4-7.7 um": (1300, 2500), "window 800-1300 cm-1": (800, 1300), "CO2 600-800": (600, 800),
        "340-600 (16.7-29 um)": (340, 600), "200-340 (29-50 um)": (200, 340)}
D_F, D_H = 1.66, 1.90


def scene(lat, which, t_lay):
    lw = qp.lwab_module()
    lam, tbar, wdown = qp.above_slab(20.0)
    U_toa = lw.airs.scene_U_toa(lam, lat, which)
    B_lay = np.array([np.pi * ext2alb.planck_B(lam, float(t)) for t in t_lay])
    ok = tbar >= lw.TBAR_MIN
    U = np.where(ok[None, :], (U_toa - wdown[None, :]) / np.where(ok, tbar, 1.0)[None, :], B_lay)
    return lam, U, wdown, B_lay, tbar, U_toa


def main() -> None:
    lat = np.arange(-89.5, 90.0, 1.0)
    w = np.cos(np.deg2rad(lat))
    T0 = srflw.t_layer(lat)
    fresh = [(qp.NOMINAL_RMED_NM, qp.NOMINAL_SIGMA, 1.0)]
    lam_c = np.geomspace(qp.LAM_LW_UM[0] * 1e-6, qp.LAM_LW_UM[1] * 1e-6, qp.N_LAM_LW)
    lwrec = json.load(open(_PARENT / "outputs" / "paper2" / "srf_lw.json"))
    R: dict = {"units": "mW m^-2 per Tg (uniform shell), net downward for top/trop/rule; H = heating",
               "T_layer_source": srflw.T_LAYER,
               "T_layer_mean": {}, "materials": {}}

    def mean(x, lo=None, hi=None):
        m = np.ones_like(lat, bool) if lo is None else (np.abs(lat) >= lo) & (np.abs(lat) < hi)
        return float(np.sum(x[m] * w[m]) / np.sum(w[m]))

    R["T_layer_mean"] = {"global": mean(T0), **{k: mean(T0, *v) for k, v in BANDS.items()}}

    for mat in ("silica", "alumina", "calcite", "dolomite"):
        tau_tg = lwrec["net"][mat]["tau449_per_tg"]
        r_c = qp.lw_abs_ratio_anchored(mat, fresh, lam_c, qp.ANCHOR_NM)
        M: dict = {"tau448_per_tg": tau_tg}
        for which in ("all", "clr"):
            for dT in (0.0, -5.0, +5.0):
                if which == "clr" and dT != 0.0:
                    continue
                T = T0 + dT
                lam, U, W, B, tbar, U_toa = scene(lat, which, T)
                r = qp.on_grid(lam, lam_c, r_c)
                nu = 1e-2 / lam
                k = 1e3 * tau_tg
                A = k * np.trapezoid(r[None, :] * U, lam, axis=1)
                E = k * np.trapezoid(r[None, :] * B, lam, axis=1)
                Wt = k * float(np.trapezoid(r * W, lam)) * np.ones_like(lat)
                A_toa = k * np.trapezoid(r[None, :] * U_toa, lam, axis=1)
                terms = {
                    "A": A, "A_with_toa_spectrum": A_toa, "E": E, "Wt": Wt,
                    "conv166_top": D_F * (A - E), "conv166_trop": D_F * E, "conv166_H": D_F * (A - 2 * E),
                    "conv166_rule": D_F * A / 2,
                    "phys_top": D_H * A - 2 * E, "phys_trop": 2 * E - D_H * Wt, "phys_H": D_H * (A + Wt) - 4 * E,
                    "phys_rule": D_H * A - 2 * E - 0.5 * (D_H * (A + Wt) - 4 * E),
                }
                # the paper's own longwave construction (analyze_lw_above_layer.sarf_profiles, 'exact'): the instantaneous
                # effect at the top with the masking by the column above, the layer heating, their difference (the effect
                # below the layer), the escape share kappa and the adjusted value
                dB = np.array([np.pi * (ext2alb.planck_B(lam, float(x) + 1.0) - ext2alb.planck_B(lam, float(x))) for x in T])
                p_irf = k * D_F * np.trapezoid(tbar[None, :] * r[None, :] * (U - B), lam, axis=1)
                p_H = k * D_F * np.trapezoid(r[None, :] * (U + W[None, :] - 2.0 * B), lam, axis=1)
                kap = np.trapezoid(tbar[None, :] * r[None, :] * dB, lam, axis=1) / (2.0 * np.trapezoid(r[None, :] * dB, lam, axis=1))
                # bookkeeping: just above the layer D (A - E), just below it D (E - Wt); their difference is the layer
                # heating paper_H; the column above the layer changes by paper_top - D (A - E)
                terms.update({"paper_top": p_irf, "paper_H": p_H, "paper_adjusted": p_irf - kap * p_H, "paper_kappa": kap,
                              "paper_above_layer": D_F * (A - E), "paper_below_layer": D_F * (E - Wt),
                              "paper_column_above_heating": p_irf - D_F * (A - E),
                              "paper_stratosphere_heating": p_irf - D_F * (E - Wt)})
                blk = {name: {"global": mean(x), **{b: mean(x, *v) for b, v in BANDS.items()}}
                       for name, x in terms.items()}
                if dT == 0.0:
                    sh = {}
                    for sname, (n0, n1) in SPEC.items():
                        m = (nu >= n0) & (nu < n1)
                        sh[sname] = {"A_share": mean(k * np.trapezoid(np.where(m, r[None, :] * U, 0), lam, axis=1)) / mean(A),
                                     "E_share": mean(k * np.trapezoid(np.where(m, r[None, :] * B, 0), lam, axis=1)) / mean(E)}
                    blk["spectral_shares_global"] = sh
                    win = (nu >= 800) & (nu < 1250)
                    Fw = np.trapezoid(np.where(win, U_toa, 0), lam, axis=1)
                    Fa = np.trapezoid(U_toa, lam, axis=1)
                    blk["toa_flux_W_m2"] = {"window_800_1250": {"global": mean(Fw), **{b: mean(Fw, *v) for b, v in BANDS.items()}},
                                            "all_200_2500": {"global": mean(Fa), **{b: mean(Fa, *v) for b, v in BANDS.items()}}}
                M[f"{which}_dT{dT:+.0f}"] = blk
        R["materials"][mat] = M
        a, c = M["all_dT+0"], M["clr_dT+0"]
        print(f"\n=== {mat}  (mW m^-2 per Tg; global | 0-20 | 20-40 | 40-60 | 60-90)")
        for tag, blk in (("all-sky", a), ("clear", c)):
            for name in ("A", "E", "Wt", "conv166_top", "conv166_trop", "conv166_H", "conv166_rule",
                         "phys_top", "phys_trop", "phys_H", "phys_rule", "paper_top", "paper_above_layer", "paper_below_layer", "paper_H", "paper_column_above_heating", "paper_stratosphere_heating", "paper_adjusted", "paper_kappa"):
                v = blk[name]
                print(f"  {tag:8s} {name:14s} " + " ".join(f"{v[b]:8.3f}" if "kappa" in name else f"{v[b]:8.1f}" for b in ("global", *BANDS)))
        print("  window flux all / clr [W m^-2]:",
              {b: (round(a["toa_flux_W_m2"]["window_800_1250"][b], 1), round(c["toa_flux_W_m2"]["window_800_1250"][b], 1))
               for b in ("global", *BANDS)})
        print("  spectral shares (all-sky):", {s: (round(v["A_share"], 3), round(v["E_share"], 3))
                                              for s, v in a["spectral_shares_global"].items()})
        for dT in ("-5", "+5"):
            b = M[f"all_dT{dT}"]
            print(f"  T_lay {dT} K: phys_H {b['phys_H']['global']:.1f}  phys_top {b['phys_top']['global']:.1f}  "
                  f"phys_trop {b['phys_trop']['global']:.1f}")
    print("\nT_layer means [K]:", {k: round(v, 1) for k, v in R["T_layer_mean"].items()})
    OUT.write_text(json.dumps(R, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
