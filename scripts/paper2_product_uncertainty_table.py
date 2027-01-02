"""paper2_product_uncertainty_table.py -- the table of the product uncertainty (Table D1), generated into
outputs/paper2/tables/product_uncertainty.tex.

Round 51 (referee report 2, comment 2): the table is the LOCAL monthly result of paper2_product_uncertainty_local.py
(product_uncertainty_local.json): 10-degree bands between 60S and 60N in January, April, July and October, the cells with at
least one sounding, deployment burdens, the sounding number of each cell.  Entries are the median over the cells with the
range in parentheses.  Net entries are the absolute error over the magnitude of the net forcing of the injected PSD in the
cell, so that they stay defined where the net of a particle state approaches zero; the absolute errors are given in
mW m-2 per Tg.  The last rows are the global-scene benchmark of paper2_product_uncertainty.py (product_uncertainty.json),
labelled as such, and its noise-free standard deviation (the estimator alone).
--check compares the manuscript copy manuscript_tables/product_uncertainty.tex with the generated one (numbers of the rows)."""
import json, re, sys
from pathlib import Path
import numpy as np
P = Path(__file__).resolve().parent.parent
L = json.load(open(P / "outputs/paper2/product_uncertainty_local.json")); G = json.load(open(P / "outputs/paper2/product_uncertainty.json"))
M = ("silica", "calcite", "dolomite", "alumina")
cells = lambda m: [c for c in L["materials"][m]["cells"].values() if not c.get("no_product")]
def mr(vals, nd=1):
    v = np.array(vals); return f"{np.median(v):.{nd}f} ({v.min():.{nd}f}--{v.max():.{nd}f})"
def row(name, fn, nd=1):
    return name + " & " + " & ".join(mr([fn(c) for c in cells(m)], nd) for m in M) + r" \\"
nn = lambda c: abs(c["net_per_tg_nominal_W_m2"])
tot = lambda p, k: (lambda c: c["deployment"]["totals"][p][k])
frac = lambda p, thr: " & ".join(f"{np.mean([c['deployment']['totals'][p]['abs_over_abs_net_nominal_pct'] <= thr for c in cells(m)]) * 100:.0f}" for m in M)
GT = G["budget"]["totals"]; g = lambda p: " & ".join(f"{GT[p]['deployment'][m]['of_net']:.1f}" for m in M)
gnf = " & ".join(f"{G['materials'][m]['cases']['noise-free']['F_net']['std']:.2f}" for m in M)
n_c = len(cells("silica")); n_all = len(L["materials"]["silica"]["cells"])
cap = (r"\caption{Uncertainty of the delivered product, the forcing of the injected component in a $10^\circ$ latitude band and a month, at "
       r"deployment burdens. The deployment burden sets the noise of the partition, and the conversion is the thin-layer one. The longwave factor of each month is the explicit spectral one for the simulated state and for the estimator. The upper part is the joint experiment evaluated on the local scene of each cell, with the local shortwave "
       r"conversion, longwave factor, net normalization, and number of soundings. The cells are the twelve bands between $60^\circ$S and "
       r"$60^\circ$N in January, April, July, and October that contain a sounding (" + f"{n_c} of {n_all}" + r"). Entries are the median over the "
       r"cells and the range in parentheses, as one standard deviation. Shortwave entries are in percent of the shortwave forcing. Net entries "
       r"are the absolute error in percent of the net forcing of the injected size distribution in the cell, and in "
       r"$\mathrm{mW\,m^{-2}}$ per teragram at the optical depth per teragram of the injected size distribution. The spread is an ensemble error distribution over the pooled particle states and the "
       r"measurement noise. It is not wholly random measurement noise. The estimator row is the part that remains without noise, and it "
       r"does not average down. The lower part is the global annual scene with $1\,\%$ per channel, in percent of the net forcing of each particle state and not of the nominal one. It is a benchmark "
       r"and not a local result.}")
lines = [r"\begin{table*}[t]", r"\centering", cap, r"\label{tab:product_uncertainty}", r"\begin{tabular}{lcccc}", r"\toprule",
         r" & silica & calcite & dolomite & alumina \\", r"\midrule",
         r"\multicolumn{5}{l}{Local monthly cells, median (range)} \\",
         row(r"particle state and amplitude, \% of SW", lambda c: c["deployment"]["sw"]["std"]),
         row(r"particle state and amplitude, \% of net", lambda c: c["deployment"]["net"]["abs_std_per_tg"] / nn(c) * 100),
         row(r"\quad estimator alone, \% of net", lambda c: c["noise_free"]["net"]["abs_std_per_tg"] / nn(c) * 100),
         row(r"total, albedo climatology alone, \% of net", tot("climatology_only", "abs_over_abs_net_nominal_pct")),
         row(r"total, concurrent radiometry, \% of net", tot("with_concurrent_radiometry", "abs_over_abs_net_nominal_pct")),
         row(r"total, albedo climatology alone, mW\,m$^{-2}$\,Tg$^{-1}$", lambda c: tot("climatology_only", "abs_per_tg")(c) * 1e3),
         row(r"total, concurrent radiometry, mW\,m$^{-2}$\,Tg$^{-1}$", lambda c: tot("with_concurrent_radiometry", "abs_per_tg")(c) * 1e3),
         r"cells within $10\,\%$ of net, climatology alone, \% of cells & " + frac("climatology_only", 10.0) + r" \\",
         r"cells within $5\,\%$ of net, concurrent radiometry, \% of cells & " + frac("with_concurrent_radiometry", 5.0) + r" \\",
         r"\midrule", r"\multicolumn{5}{l}{Global-scene benchmark, \% of the net of each state} \\",
         "total, albedo climatology alone & " + g("climatology_only") + r" \\",
         "total, concurrent radiometry & " + g("with_concurrent_radiometry") + r" \\",
         "estimator alone & " + gnf + r" \\",
         r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
out = P / "outputs/paper2/tables/product_uncertainty.tex"
if "--check" in sys.argv:
    num = lambda t: re.findall(r"\d+\.\d+|(?<=& )\d+(?= [&\\])", "\n".join(l for l in t.split("\n") if "&" in l and "caption" not in l))
    a, b = num(open(P / "manuscript_tables/product_uncertainty.tex").read()), num("\n".join(lines))
    print("check product_uncertainty:", "ok" if a == b else f"DIFFERS ({len(a)} vs {len(b)} numbers)"); sys.exit(0 if a == b else 1)
out.write_text("\n".join(lines) + "\n"); print("wrote", out)
