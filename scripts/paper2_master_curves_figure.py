"""
paper2_master_curves_figure.py -- the two master curves in one two-panel
figure (Paper 2 round 15, the author: combine Figs. ext2alb and srf_master_full).

(a) Phi(449) against the measured 449/1020 colour ratio (Block A, from the
    plot cache outputs/paper2/block_a_master_figure.npz written by
    scripts/paper2_block_a_calibrated.py);
(b) the full conversion -<SRF_SW>_yr / tau_meas(449) against the same ratio
    (outputs/paper2/srf_master_full.json, scripts/paper2_srf_master_full.py).

Same symbol set in both panels, one legend under the panels.  No numbers
are computed here.

Usage:  python scripts/paper2_master_curves_figure.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_PARENT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PARENT / "scripts"))
from paper2_style import DOUBLE_IN, apply as _apply_style, letter, legend_height_in  # noqa: E402
import analyze_extinction_to_albedo as ea  # noqa: E402

NPZ = _PARENT / "outputs" / "paper2" / "block_a_master_figure.npz"
JSN = _PARENT / "outputs" / "paper2" / "srf_master_full.json"
FIG = _PARENT / "figures" / "master_curves.png"
SAI = ["silica", "calcite", "dolomite", "alumina"]
COL = ea.MATERIAL_COLORS


def main() -> None:
    _apply_style()
    z = np.load(NPZ, allow_pickle=False)
    with JSN.open() as fh:
        R = json.load(fh)
    pts = R["points"]
    coag_sigma = R["coag_sigma"]

    leg_h = legend_height_in(10, 3)
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE_IN, 0.46 * DOUBLE_IN + leg_h))
    handles = []

    # ---- (a) Phi master curve ----
    ax = axs[0]
    for mat in SAI + ["sulfate"]:
        ax.plot(z[f"env_rat_{mat}"], z[f"env_phi_{mat}"], ".", color=COL[mat], alpha=0.45, ms=3.0)
        handles.append(plt.Line2D([], [], ls="none", marker="o", ms=5, color=COL[mat], label=mat))
    handles.append(ax.plot(z["rr"], z["mc"], "k-", lw=1.6, label="master curve (low index)")[0])
    handles.append(ax.plot(z["rr"], z["mc_all"], "k:", lw=1.0, label="fit incl. alumina")[0])
    for mat in SAI:
        ax.plot(*z[f"nom_{mat}"], "*", ms=10, mfc="none", mec="k", mew=1.0, zorder=5)
        for row_r, row_p in zip(z[f"coag_rat_{mat}"], z[f"coag_phi_{mat}"]):
            ax.plot(row_r, row_p, "-", lw=0.8, color=COL[mat], alpha=0.9)
    handles.append(ax.plot([], [], "*", ms=9, mfc="none", mec="k", mew=1.0, label="injected PSD")[0])
    handles.append(ax.plot([], [], "-", color="0.3", lw=0.8, label="coagulation, $N=1$–$12$")[0])
    ax.plot(z["eq_pts"][:, 0], z["eq_pts"][:, 1], "x", color="k", ms=5, mew=1.2, zorder=4)
    handles.append(plt.Line2D([], [], ls="none", marker="x", ms=5, mew=1.2, color="k", label="agglomerate mixtures"))
    for key, mk, lbl in (("quiet", "s", "quiet background"), ("hunga", "D", "post-Hunga Tonga")):
        handles.append(ax.plot(*z[f"sulf_{key}"], mk, color="darkgreen", ms=6, mfc="none", mew=1.3, label=lbl)[0])
    handles.append(ax.plot(z["bim"][:, 0], z["bim"][:, 1], "-", color="darkgreen", lw=1, alpha=0.7,
                           label="coarse share 0–40 %")[0])
    ax.set_ylabel(f"$\\Phi({ea.ANCHOR_LABEL})$")
    letter(ax, "(a)")

    # ---- (b) full-conversion master curve ----
    ax = axs[1]

    def arr(mats, key):
        return np.array([p[key] for p in pts if p["material"] in mats and p["family"] == "envelope"])

    for mat in SAI + ["sulfate"]:
        ax.plot(arr([mat], "colour"), -arr([mat], "srf_sw_glob"), ".", color=COL[mat], alpha=0.45, ms=3.0)
    rat_all = np.array([p["colour"] for p in pts])
    rr = np.geomspace(rat_all.min(), rat_all.max(), 200)
    for key, ls, lw in (("fit_low_index", "k-", 1.6), ("fit_all_compositions", "k:", 1.0)):
        fit = R["master"][key]                        # log10(-SRF) quartic in log10(ratio), clamped (ea.master_curve)
        lo, hi = fit["log10_ratio_range"]
        ax.plot(rr, 10.0 ** np.polyval(fit["coeff_increasing"][::-1], np.clip(np.log10(rr), lo, hi)), ls, lw=lw)
    for mat in SAI:
        p = R["nominal"][mat]
        ax.plot(p["colour"], -p["srf_sw_glob"], "*", ms=10, mfc="none", mec="k", mew=1.0, zorder=5)
        for sg in coag_sigma:
            seq = sorted([q for q in pts if q["material"] == mat and q["family"] == "coag" and abs(q["sigma"] - sg) < 1e-9],
                         key=lambda q: q["N"])
            ax.plot([q["colour"] for q in seq], [-q["srf_sw_glob"] for q in seq], "-", lw=0.8, color=COL[mat], alpha=0.9)
    for key, rec in R["mixtures"]["agglomerate"].items():
        ax.plot(rec["colour"], -rec["srf_sw_glob"], "x", color="k", ms=5, mew=1.2, zorder=4)
    for name, mk in (("calibrated quiet (2-comp)", "s"), ("post-Hunga Tonga (2-comp)", "D")):
        rec = R["mixtures"]["two_component_sulfate"][name]
        ax.plot(rec["colour"], -rec["srf_sw_glob"], mk, color="darkgreen", ms=6, mfc="none", mew=1.3)
    bim = R["mixtures"]["bimodal_family"]
    ax.plot([b["colour"] for b in bim], [-b["srf_sw_glob"] for b in bim], "-", color="darkgreen", lw=1, alpha=0.7)
    ax.set_ylabel(f"$-\\langle\\mathrm{{SRF_{{SW}}}}\\rangle_\\mathrm{{yr}}/\\tau_\\mathrm{{meas}}({ea.ANCHOR_LABEL})$ [W m$^{{-2}}$]")
    letter(ax, "(b)")

    for ax in axs:
        ax.set_xscale("log")
        ax.set_xlabel(f"color ratio ${ea.RATIO_LABEL}$")
        _lo, _hi = ax.get_xlim()                                  # round 41: the ticks follow the range of the chosen colour-ratio pair
        _tk = [v for v in (0.5, 1, 2, 5, 10, 20, 50, 100, 200) if _lo <= v <= _hi]
        ax.set_xticks(_tk); ax.set_xticklabels([f"{v:g}" for v in _tk])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
    fig.tight_layout(rect=(0, leg_h / fig.get_size_inches()[1], 1, 1))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG)
    print(f"figure -> {FIG}")


if __name__ == "__main__":
    main()
