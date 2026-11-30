"""
validate_q_rrtmg.py — RRTMG cross-check of the Q factorization: the local
comparison half.

The remote half (scripts/remote_rrtmg_q.py, run on a cloud VM with
conda-forge climlab 0.9.2 + climlab-rrtmg) performed single-column
clear-sky RRTMG_LW diagnostics on the 2-D model's DJF reference state
(Models/transport_paper/ref) with and without a 16-band silica aerosol
optical depth (CSVFiles/cache/rrtmg_band_rabs.npz — the same Planck-250K
band averaging as the model's tau_aer feed) at FIXED temperature: the
instantaneous heating perturbation dTdotLW(z) for tau449 = 0.05 in a
Gaussian layer at ~55 hPa.  Results: CSVFiles/cache/rrtmg_q_result.npz.
Its no-aerosol OLR reproduces the model's own reference clear OLR to
~1 W/m^2, so the column reconstruction is faithful.

This script compares those RRTMG heating profiles against the operational
chain of Eq. (q_observable): T_win fitted to the RRTMG clear OLR (c_win=1,
clear sky), q_hat(T(z)) per level, dTdot = q_hat k449 / (rho c_p).  The
comparison exercises the full chain INCLUDING the 16-band averaging of the
aerosol spectrum — independent of, and complementary to, the in-house LBL
check (validate_q_lbl.py: monochromatic, exact angular integral).

Usage:  python scripts/validate_q_rrtmg.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))

_spec = importlib.util.spec_from_file_location(
    "qp", _THIS.parent / "analyze_q_profile.py")
qp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qp)
srflw = qp.srflw
ext2alb = qp.ext2alb

RESULT = _PARENT / "CSVFiles" / "cache" / "rrtmg_q_result.npz"
LATS = [0, 30, -30, 60, -60]
import json as _json_clbl
C_LBL = float(_json_clbl.load(open(_PARENT / "outputs" / "paper2" / "validate_q_lbl.json"))["silica fresh"]["C_LBL"])   # round 40: read from the record (was the literal 1/1.09)
CP = qp.CP_J_KG_K
FIG_DIR = _PARENT / "figures"


def main() -> None:
    d = np.load(RESULT)
    lev = d["lev"]                      # hPa
    tau449 = float(d["tau449"])
    lam = np.geomspace(qp.LAM_LW_UM[0] * 1e-6, qp.LAM_LW_UM[1] * 1e-6,
                       qp.N_LAM_LW)
    lam_fit = np.geomspace(1e-6, 200e-6, 600)
    fresh = [(qp.NOMINAL_RMED_NM, qp.NOMINAL_SIGMA, 1.0)]
    r_abs = srflw.lw_abs_ratio("silica", fresh, lam)
    W = qp.downwelling(lam)

    # the stored RRTMG run defines its layer by the extinction at 449 nm; the chain's q_hat is per unit extinction at
    # the anchor of the product, so the stored k449 is carried to the anchor with the fresh-silica extinction ratio
    _sp = ext2alb.psd_spectra(ext2alb.build_tables("silica"), qp.NOMINAL_RMED_NM, qp.NOMINAL_SIGMA)
    k_anchor_over_k449 = float(ext2alb.k_ext_at(_sp, ext2alb.ANCHOR_NM) / ext2alb.k_ext_at(_sp, 449.0))
    print(f"RRTMG cross-check, tau449 = {tau449} at ~55 hPa "
          "(clear-sky DJF reference columns)")
    print(f"{'lat':>5s} {'T_win':>6s} {'peak RRTMG':>11s} "
          f"{'peak chain':>11s} {'ratio':>6s} {'x C_LBL':>8s}")
    fig, ax = plt.subplots(figsize=(7, 6))
    ratios = []; rec_rows = {}
    for lat0 in LATS:
        key = f"lat{lat0:+.0f}"
        dtdot = d[f"{key}_dtdot"]       # K/day, (lev,)
        k449 = d[f"{key}_k449"] * k_anchor_over_k449         # 1/m at the anchor channel (the run stores it at 449 nm)
        T_z = d[f"{key}_Tatm"]
        olr_clr = d[f"{key}_olr"][0]    # RRTMG no-aerosol OLR
        t_win = srflw.fit_t_win(float(olr_clr), lam_fit)
        U = srflw.piecewise_B_fast(lam, t_win)      # clear sky: c_win = 1
        rho = lev * 100.0 / (287.0 * T_z)
        q_hat = np.array([
            float(np.trapezoid(r_abs * (qp.D_LW * (U + W)
                                        - 2.0 * qp.D_LW * np.pi
                                        * ext2alb.planck_B(lam, t)), lam))
            for t in T_z])
        dtdot_chain = q_hat * k449 / (rho * CP) * 86400.0
        ip = int(np.argmax(dtdot))
        ratio = float(dtdot_chain[ip] / dtdot[ip])
        ratios.append(ratio)
        rec_rows[str(lat0)] = dict(t_win_K=float(t_win), olr_clr_rrtmg_W_m2=float(olr_clr), peak_rrtmg_mK_day=float(dtdot[ip] * 1e3),
                                   peak_chain_mK_day=float(dtdot_chain[ip] * 1e3), chain_over_rrtmg=ratio, chain_times_C_LBL_over_rrtmg=float(ratio * C_LBL))
        print(f"{lat0:5d} {t_win:6.1f} {dtdot[ip] * 1e3:11.1f} "
              f"{dtdot_chain[ip] * 1e3:11.1f} {ratio:6.2f} "
              f"{ratio * C_LBL:8.2f}")
        ax.plot(dtdot * 1e3, lev, lw=1.6,
                label=f"RRTMG {lat0:+d}$^\\circ$")
        ax.plot(dtdot_chain * C_LBL * 1e3, lev, lw=1.2, ls="--",
                color=ax.lines[-1].get_color())
    print(f"\nmean chain/RRTMG = {np.mean(ratios):.2f} "
          f"(x C_LBL: {np.mean(ratios) * C_LBL:.2f}) — "
          "chain vs full RRTMG physics incl. 16-band averaging")
    print("(units: mK/day at the layer peak)")
    import json as _json   # round 39: the printed table as a record
    with open(_PARENT / "outputs" / "paper2" / "validate_q_rrtmg.json", "w") as fh:
        _json.dump(dict(note="RRTMG-LW single-column heating of the silica layer against the piecewise-scene chain in the model's conventions, peak of the profile per latitude",
                        tau449=float(tau449), C_LBL=float(C_LBL), per_latitude=rec_rows, mean_chain_over_rrtmg=float(np.mean(ratios))), fh, indent=1)

    ax.set_yscale("log")
    ax.invert_yaxis()
    ax.set_ylim(400, 5)
    ax.set_xlabel("$\\Delta \\dot{T}_\\mathrm{LW}$ [mK/day] "
                  f"(instantaneous, $\\tau_{{449}}$ = {tau449})")
    ax.set_ylabel("pressure [hPa]")
    ax.set_title("RRTMG (solid) vs chain $\\times C_\\mathrm{LBL}$ "
                 "(dashed), silica, clear-sky DJF")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = FIG_DIR / "validate_q_rrtmg.png"
    fig.savefig(out, dpi=180)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
