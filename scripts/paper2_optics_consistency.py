"""paper2_optics_consistency.py -- Paper 2's optical constants against Paper 1's adopted model (round 41).

the author: "verify that all numbers that we use are consistent with paper1. Especially, the way we treat
the optical constants of the other materials."

(1) Uniaxial crystals: the index that Paper 2 loads (ea.MATERIALS[m]['loader'], i.e.
    sage3.materials.PolarizabilityMeanUniaxialRefractiveIndex) against Paper 1's adopted index,
    ConventionRI(RayTables(cls), "b") of scripts/materials_uniaxial_round70.py (the one
    restored_results_adopted_round81.py uses), on a wavelength grid from 0.25 to 60 um.
(2) Background sulfate: sage3.refractive_index.sulfuric_acid_background_member("LM65T223") against
    scripts/calibrated_background_thresholds.member_ri("LM65T223") (the Paper-1 background optics).
(3) The same comparisons against the arithmetic ray mean and Palmer-Williams 75 wt %, the optics
    of Paper 2 before round 41, for the size of the change.

Writes outputs/paper2/optics_consistency.json.   Usage: python scripts/paper2_optics_consistency.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_PARENT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PARENT)); sys.path.insert(0, str(_PARENT / "scripts"))
import analyze_extinction_to_albedo as ea  # noqa: E402
from sage3.refractive_index import sulfuric_acid_at_temperature, sulfuric_acid_background_member  # noqa: E402

OUT = _PARENT / "outputs" / "paper2" / "optics_consistency.json"


def main() -> None:
    from materials_uniaxial_round70 import RayTables, ConventionRI, MAT_CLS
    lam = np.geomspace(0.25e-6, 60e-6, 4000)
    rec = dict(note="Paper 2's optical constants against Paper 1's adopted model; max |difference| of the complex index "
                    "over 0.25-60 um (4000 log-spaced wavelengths)", **ea.record_meta(), uniaxial={}, sulfate={})
    for mat, cls in MAT_CLS.items():
        m2 = ea.MATERIALS[mat]["loader"]()(lam)
        m1 = ConventionRI(RayTables(cls), "b")(lam)
        ma = ConventionRI(RayTables(cls), "a")(lam)
        sol = lam < 4e-6; win = (lam > 8e-6) & (lam < 13e-6)
        rec["uniaxial"][mat] = dict(max_abs_diff_paper2_vs_paper1_adopted=float(np.max(np.abs(m2 - m1))),
                                    max_abs_diff_adopted_vs_ray_mean=float(np.max(np.abs(m1 - ma))),
                                    max_abs_diff_adopted_vs_ray_mean_solar=float(np.max(np.abs(m1 - ma)[sol])),
                                    max_abs_diff_adopted_vs_ray_mean_window=float(np.max(np.abs(m1 - ma)[win])),
                                    n_adopted_at_anchor=float(np.interp(ea.ANCHOR_NM * 1e-9, lam, m1.real)),
                                    n_ray_mean_at_anchor=float(np.interp(ea.ANCHOR_NM * 1e-9, lam, ma.real)))
        print(f"{mat:9s}: Paper 2 vs Paper 1 adopted max |dm| {rec['uniaxial'][mat]['max_abs_diff_paper2_vs_paper1_adopted']:.2e}; "
              f"adopted vs ray mean: solar {rec['uniaxial'][mat]['max_abs_diff_adopted_vs_ray_mean_solar']:.3f}, "
              f"8-13 um {rec['uniaxial'][mat]['max_abs_diff_adopted_vs_ray_mean_window']:.3f}; n({ea.ANCHOR_NM:.0f}) "
              f"{rec['uniaxial'][mat]['n_adopted_at_anchor']:.4f} vs {rec['uniaxial'][mat]['n_ray_mean_at_anchor']:.4f}")
    import calibrated_background_thresholds as cbt
    lam_s = np.geomspace(0.25e-6, 26e-6, 4000)
    s2 = ea.MATERIALS["sulfate"]["loader"]()(lam_s)
    s1 = cbt.member_ri("LM65T223")[0](lam_s)
    spw = sulfuric_acid_at_temperature(215.0)(lam_s)
    sv = ea.MATERIALS["sulfate_volcanic"]["loader"]()(lam_s)
    below = lam_s < 2.04e-6
    rec["sulfate"] = dict(member="LM65T223 above 2.05 um, Palmer-Williams at 215 K below",
                          max_abs_diff_paper2_vs_paper1_member=float(np.max(np.abs(s2 - s1))),
                          max_abs_diff_member_vs_pw75_below_2um=float(np.max(np.abs(s1 - spw)[below])),
                          max_abs_diff_member_vs_pw75_2_to_4um=float(np.max(np.abs(s1 - spw)[(lam_s > 2.05e-6) & (lam_s < 4e-6)])),
                          max_abs_diff_member_vs_pw75_above_4um=float(np.max(np.abs(s1 - spw)[lam_s > 4e-6])),
                          volcanic_is_pw75=bool(np.max(np.abs(sv - spw)) == 0.0))
    print("sulfate  :", {k: (f"{v:.2e}" if isinstance(v, float) else v) for k, v in rec["sulfate"].items()})
    # round 42: the post-Hunga Tonga member (72 wt %, 213 K) and the solution densities, against Paper 1's code
    # (calibrated_background_thresholds.member_ri; sage3.sulfate_background.sulfate_solution_density_kg_m3 at the
    # member's weight per cent and temperature, as restored_results_adopted_round81.py calls it)
    from sage3.sulfate_background import sulfate_solution_density_kg_m3
    h2 = ea.MATERIALS["sulfate_ht"]["loader"]()(lam_s)
    h1r = cbt.member_ri("LM72T213")
    h1 = h1r[0](lam_s)
    sw = lam_s < 4e-6
    rec["sulfate_post_hunga_tonga"] = dict(
        member="LM72T213 above 2.05 um, Palmer-Williams at 215 K below",
        member_wt_percent_and_temperature=[float(h1r[1]), float(h1r[2])],
        max_abs_diff_paper2_vs_paper1_member=float(np.max(np.abs(h2 - h1))),
        max_abs_diff_vs_quiet_member_below_2um=float(np.max(np.abs(h1 - s1)[below])),
        max_abs_diff_vs_quiet_member_2_to_4um=float(np.max(np.abs(h1 - s1)[(lam_s > 2.05e-6) & sw])),
        max_abs_diff_vs_quiet_member_above_4um=float(np.max(np.abs(h1 - s1)[~sw])))
    q1r = cbt.member_ri("LM65T223")
    rho1 = dict(quiet=sulfate_solution_density_kg_m3(float(q1r[1]), float(q1r[2])),
                post_hunga_tonga=sulfate_solution_density_kg_m3(float(h1r[1]), float(h1r[2])),
                volcanic_75wt_215K=sulfate_solution_density_kg_m3(75.0, 215.0))
    rho2 = dict(quiet=ea.MATERIALS["sulfate"]["rho_kg_m3"], post_hunga_tonga=ea.MATERIALS["sulfate_ht"]["rho_kg_m3"],
                volcanic_75wt_215K=ea.MATERIALS["sulfate_volcanic"]["rho_kg_m3"])
    rec["sulfate_density_kg_m3"] = dict(paper1_function_at_member=rho1, paper2=rho2,
                                        max_rel_diff_quiet_and_post_hunga_tonga=float(max(abs(rho2[k] / rho1[k] - 1) for k in ("quiet", "post_hunga_tonga"))),
                                        rel_diff_volcanic=float(rho2["volcanic_75wt_215K"] / rho1["volcanic_75wt_215K"] - 1))
    print("post-HT  :", {k: (f"{v:.2e}" if isinstance(v, float) else v) for k, v in rec["sulfate_post_hunga_tonga"].items()})
    print("density  :", rec["sulfate_density_kg_m3"])
    rec["consistent"] = bool(all(v["max_abs_diff_paper2_vs_paper1_adopted"] < 1e-10 for v in rec["uniaxial"].values())
                             and rec["sulfate"]["max_abs_diff_paper2_vs_paper1_member"] < 1e-10
                             and rec["sulfate_post_hunga_tonga"]["max_abs_diff_paper2_vs_paper1_member"] < 1e-10
                             and rec["sulfate_density_kg_m3"]["max_rel_diff_quiet_and_post_hunga_tonga"] < 1e-12)
    with open(OUT, "w") as fh:
        json.dump(rec, fh, indent=1)
    print("consistent with Paper 1:", rec["consistent"], "->", OUT)
    if not rec["consistent"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
