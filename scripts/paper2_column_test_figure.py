"""paper2_column_test_figure.py -- the ground truth at fixed solar angle
(Paper 2 round 26, the author: Fig. 9 shows the chain-model deviation without
the reference).  Draws the fixed-angle column tests of rounds 24-26:
(a) clear sky over a black and a 0.3 surface: the exact doubling-adding
column, the chain (adding kernel), the chain with the Lambertian-scene
bracket of Eq. (3), and RRTMG-SW (two-stream); (b) the cloudy column
(overcast scattering cloud, tau_c = 5, 20 and 50): exact, the chain's
scattering cloud of solved optical depth (round 27), the Lambertian cloud of
rounds 11-26, and RRTMG-SW with its own cloud.  Forcing per unit
tau_449 = 0.01 against mu0.  Inputs: outputs/paper2/rrtmg_column_exact.json,
rrtmg_column_test.json, rrtmg_column_cloudy.json, rrtmg_column/rrtmg_out.json.
Figure: figures/column_test.png (the paper copy via paper2_make_figures.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
sys.path.insert(0, str(_THIS.parent))
try:
    from paper2_style import DOUBLE_IN
except Exception:
    DOUBLE_IN = 15 / 2.54
OUT = _PARENT / "outputs" / "paper2"


def main() -> None:
    ex = json.load(open(OUT / "rrtmg_column_exact.json"))["rows"]
    inp = json.load(open(OUT / "rrtmg_column" / "inputs.json"))
    cl = json.load(open(OUT / "rrtmg_column_cloudy.json"))["results"]
    vm = json.load(open(OUT / "rrtmg_column" / "rrtmg_out.json"))
    # the chain with the adding kernel at the column points (the records hold
    # the Eq.-3 bracket as 'chain'); same scene as paper2_column_adding.py
    import importlib.util
    sys.path.insert(0, str(_PARENT))
    _ak = importlib.util.spec_from_file_location("ak", _THIS.parent / "adding_kernel.py"); ak = importlib.util.module_from_spec(_ak); _ak.loader.exec_module(ak)
    _ss = importlib.util.spec_from_file_location("ss", _THIS.parent / "analyze_spectral_scene_correction.py"); ss = importlib.util.module_from_spec(_ss); _ss.loader.exec_module(ss)
    srfgeo, ext2alb = ss.srfgeo, ss.ext2alb
    ens = srfgeo.ensemble_phase("silica", srfgeo.NOMINAL_RMED_NM, srfgeo.NOMINAL_SIGMA)
    K = ak.Kernel(ens, f"silica_r{srfgeo.NOMINAL_RMED_NM:.0f}_s{srfgeo.NOMINAL_SIGMA:.2f}")
    lam = K.lam
    s_l = ext2alb.solar_spectrum(lam); s_l /= np.trapezoid(s_l, lam)
    k_ratio = ens["k_ext"] / np.interp(ext2alb.STORED_COLUMN_ANCHOR_NM * 1e-9, lam, ens["k_ext"])   # the stored test layer: tau(449 nm) = 0.01
    tau_rb = ss.rayleigh_tau(lam) * (1.0 - np.exp(-20.0 / 8.0))

    def kernel_forcing(mu0, a_s):
        dR = K.delta_R(np.array([mu0]), tau_rb, np.full_like(lam, a_s))[0]
        return -inp["S0"] * mu0 * np.trapezoid(s_l * k_ratio * dR, lam) * inp["tau449"]

    # round 33 (the author: panel c not required and confusing): two panels, the overcast ratios dropped
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(DOUBLE_IN, DOUBLE_IN * 0.44))
    cols = {0.0: "k", 0.3: "tab:red"}
    for a_s in (0.0, 0.3):
        rows = [r for r in ex if r["a_s"] == a_s]
        mu = [r["mu0"] for r in rows]
        ax.plot(mu, [r["exact"] for r in rows], "-", color=cols[a_s], lw=2.0, label=f"exact, surface {a_s:.1f}")
        ax.plot(mu, [kernel_forcing(m, a_s) for m in mu], "--", color=cols[a_s], lw=1.4, label="chain, adding kernel" if a_s == 0 else None)
        ax.plot(mu, [inp["chain"][f"mu0={r['mu0']}|a_s={a_s}|o3=0|banded=0"]["total"] for r in rows], ":", color=cols[a_s], lw=1.2,
                label="chain, Eq. (3) bracket" if a_s == 0 else None)
        ax.plot(mu, [r["rrtmg"] for r in rows], "-.", color=cols[a_s], lw=1.2, label="RRTMG-SW, two-stream" if a_s == 0 else None)
    ax.axhline(0, color="0.5", lw=0.6)
    ax.set_xlabel(r"$\mu_0$")
    ax.set_ylabel(r"forcing of the test layer [W m$^{-2}$]")   # the layer of the stored column runs: tau(449 nm) = 0.01
    ax.set_title("(a) clear sky", fontsize=10)
    ax.legend(fontsize=6.0, loc="upper left", handlelength=2.2)
    cols_c = {5.0: "tab:blue", 20.0: "tab:green", 50.0: "tab:purple"}
    for key, r in cl.items():
        tau_c = float(key.split("|")[0].split("=")[1]); frac = float(key.split("frac_above=")[1])
        if frac != 0.45 or tau_c not in cols_c or "a_s=0.1|" not in key:
            continue
        c = cols_c[tau_c]
        bx.plot(r["mu0"], r["exact"], "-", color=c, lw=2.0, label=f"exact, $\\tau_c$ = {tau_c:.0f}")
        # round 27: the chain's scattering cloud (adding_kernel.delta_R_cloud), its
        # optical depth solved per angle to the exact stack's albedo as the product
        # solves it to the all-sky albedo; the Lambertian cloud of rounds 11-26 dotted
        a_s = float(key.split("a_s=")[1].split("|")[0])
        tau_be = tau_rb * (1.0 - frac); tau_ab = tau_rb * frac
        rbar_be = ss.rx.spherical_albedo(tau_be)
        A3 = rbar_be + a_s * (1.0 - rbar_be) ** 2 / (1.0 - a_s * rbar_be)
        sc = []
        for m0, A_ex in zip(r["mu0"], r["A_exact"]):
            lo, hi = np.log(ak.TAU_C_GRID[0]), np.log(ak.TAU_C_GRID[-1])
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                A = np.trapezoid(s_l * K.cloud_albedo(np.array([m0]), np.exp(mid), tau_rb[None, :], frac, np.full((1, len(lam)), a_s))[0, 0], lam)
                lo, hi = (mid, hi) if A < A_ex else (lo, mid)
            tc = np.exp(0.5 * (lo + hi))
            dR = K.delta_R_cloud(np.array([m0]), tc, tau_rb[None, :], frac, np.full((1, len(lam)), a_s))[0, 0]
            sc.append(-inp["S0"] * m0 * np.trapezoid(s_l * k_ratio * dR, lam) * inp["tau449"])
        bx.plot(r["mu0"], sc, "--", color=c, lw=1.4, label="chain, scattering cloud" if tau_c == 5.0 else None)
        bx.plot(r["mu0"], r["chain_matched_per_angle"], ":", color=c, lw=1.0, label="chain, Lambertian cloud" if tau_c == 5.0 else None)
        rr = [vm["cloudy"].get(f"tau_c={tau_c}|mu0={m}", {}).get("total") for m in r["mu0"]]
        if all(v is not None for v in rr):
            bx.plot(r["mu0"], rr, "-.", color=c, lw=1.2, label="RRTMG-SW with its cloud" if tau_c == 5.0 else None)
    bx.axhline(0, color="0.5", lw=0.6)
    bx.set_xlabel(r"$\mu_0$")
    bx.set_title("(b) overcast, surface 0.1", fontsize=10)
    # round 43 (the author: the axis must include all lines): limits from the plotted lines, headroom for the legend
    _y = np.concatenate([np.asarray(l.get_ydata(), dtype=float) for l in bx.get_lines()])
    _lo, _hi = float(np.nanmin(_y)), float(np.nanmax(_y))
    bx.set_ylim(_lo - 0.05 * (_hi - _lo), _hi + 0.50 * (_hi - _lo))
    print(f"panel (b) lines span {_lo:.3f} to {_hi:.3f}; axis {bx.get_ylim()}")
    bx.legend(fontsize=6.0, loc="upper left", ncol=1, handlelength=2.2)
    fig.tight_layout()
    out = _PARENT / "figures" / "column_test.png"
    fig.savefig(out, dpi=200)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
