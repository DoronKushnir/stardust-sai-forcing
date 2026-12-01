"""paper2_modtran_fixed_angle_figure.py -- the chain against the per-angle MODTRAN
columns (Paper 2 Fig. 'modtran_fixed_angle', round 33 form): the operational
adding kernel from the base record and the exact column with the complete
above-layer column from the full-variant record, as ratios to MODTRAN against
the solar cosine on the day-91 columns.

Inputs: outputs/paper2/modtran_fixed_angle.json (kernel, Eq.-3 bracket) and
outputs/paper2/modtran_fixed_angle_sap_o3b_rab_o3m.json (exact column with
the reference's layer sampling and solar spectrum, the Rayleigh column above
the layer, the ozone above it per direction and below it as a slab), both from
scripts/paper2_modtran_fixed_angle.py.  Run through paper2_make_figures.py.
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
    from paper2_style import SINGLE_IN
except Exception:                                   # noqa: BLE001
    SINGLE_IN = 8.3 / 2.54
OUT = _PARENT / "outputs" / "paper2"
FULL = "_sap_o3b_rab_o3m"


def main() -> None:
    base = json.load(open(OUT / "modtran_fixed_angle.json"))
    full_fn = OUT / f"modtran_fixed_angle{FULL}.json"
    full = json.load(open(full_fn)) if full_fn.exists() else None
    day = base["setup"]["days"][0]
    rows = [r for r in base["cases"] if r["day"] == day and r["modtran"] < -0.05]
    mu0 = np.array([r["mu0"] for r in rows]); lat = np.array([abs(r["lat"]) for r in rows])
    mod = np.array([r["modtran"] for r in rows]); ker = np.array([r["kernel"] for r in rows]); eq3 = np.array([r["eq3"] for r in rows])
    fig, ax = plt.subplots(figsize=(SINGLE_IN * 1.6, SINGLE_IN * 1.2))
    sc = ax.scatter(mu0, ker / mod, c=lat, s=6, cmap="viridis", label="chain, adding kernel (operational)")
    ax.scatter(mu0, eq3 / mod, s=4, color="0.6", marker="x", label="chain, Eq. (3) bracket")
    if full is not None:
        key = {(r["lat"], round(r["mu0"], 5)): r["exact"] for r in full["cases"] if r["day"] == day}
        exa = np.array([key.get((r["lat"], round(r["mu0"], 5)), np.nan) for r in rows])
        ok = np.isfinite(exa)
        ax.scatter(mu0[ok], (exa / mod)[ok], s=5, color="k", marker=".", label="exact column, complete above-layer column")
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set_xlabel(r"$\mu_0$"); ax.set_ylabel("chain / MODTRAN")
    # round 43 (the author: the axis must include all data; the top can come down to 2)
    allr = np.concatenate([ker / mod, eq3 / mod] + ([(exa / mod)[ok]] if full is not None else []))
    ax.set_ylim(min(0.3, np.floor(10 * allr.min()) / 10 - 0.05), max(2.0, np.ceil(10 * allr.max()) / 10))
    print(f"ratio range of the plotted points: {allr.min():.3f} to {allr.max():.3f}; axis {ax.get_ylim()}")
    fig.colorbar(sc, ax=ax, label="|latitude| [deg]")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(_PARENT / "figures" / "modtran_fixed_angle.png", dpi=200)
    print("saved -> figures/modtran_fixed_angle.png")


if __name__ == "__main__":
    main()
