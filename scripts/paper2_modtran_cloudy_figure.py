"""paper2_modtran_cloudy_figure.py -- the cloudy column against MODTRAN at
fixed angle (Paper 2 round 32, Fig. 'modtran_cloudy'): (a) the forcing of the
Fig.-3 silica layer over the MODTRAN stratus cloud of optical depth 0, 1, 5
and 20 at 550 nm (surface albedo 0.1) against the solar cosine: MODTRAN 6
(symbols), the exact doubling-adding column with the gas absorption below
the layer (solid) and without it (dotted); (b) the ratio to MODTRAN of the
exact column and of the chain's adding kernel at the cloud's optical depth,
both with the gas, over both surfaces.  Inputs: outputs/paper2/modtran_cloudy.json
(gas) and modtran_cloudy_nogas.json.  Run through paper2_make_figures.py.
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
except Exception:                                   # run outside the wrapper
    DOUBLE_IN = 15.0 / 2.54
OUT = _PARENT / "outputs" / "paper2"


def main() -> None:
    gas = json.load(open(OUT / "modtran_cloudy.json"))["cases"]
    nog = json.load(open(OUT / "modtran_cloudy_nogas.json"))["cases"]
    cols = {0.0: "0.25", 1.0: "#4477AA", 5.0: "#228833", 20.0: "#CC6677"}
    # round 33 (the author: panel a is clear enough): the ratio panel dropped, a single-column figure
    SINGLE_IN = 8.3 / 2.54
    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_IN, SINGLE_IN * 0.85))
    for tc, c in cols.items():
        g = sorted([r for r in gas if r["a_s"] == 0.1 and r["tau_c"] == tc], key=lambda r: r["mu0"])
        n = sorted([r for r in nog if r["a_s"] == 0.1 and r["tau_c"] == tc], key=lambda r: r["mu0"])
        mu = [r["mu0"] for r in g]
        ax.plot(mu, [r["modtran_forcing"] for r in g], "o", color=c, ms=5, mfc="none", mew=1.4, label=f"MODTRAN, $\\tau_c$ = {tc:g}")
        ax.plot(mu, [r["exact_forcing"] for r in g], "-", color=c, lw=1.6, label="exact column, with gases" if tc == 0 else None)
        ax.plot(mu, [r["exact_forcing"] for r in n], ":", color=c, lw=1.4, label="exact column, no gases" if tc == 0 else None)
    ax.axhline(0, color="0.7", lw=0.6)
    ax.set_xlabel(r"$\mu_0$"); ax.set_ylabel(r"forcing (W m$^{-2}$)"); ax.set_xlim(0, 1.05)
    # round 43 (the author: the legend sat behind the data): the legend goes under the panel
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, columnspacing=1.0, handlelength=1.8)
    fig.set_size_inches(SINGLE_IN, SINGLE_IN * 1.12)
    fig.tight_layout()
    fig.savefig(_PARENT / "figures" / "modtran_cloudy.png", dpi=300)
    print("saved -> figures/modtran_cloudy.png")


if __name__ == "__main__":
    main()
