"""paper2_monitoring_target_table.py -- the table of the monitoring-target study (monitoring_target_coag.json, summary_table).

Writes outputs/paper2/tables/monitoring_target.tex (--check compares manuscript_tables/monitoring_target.tex with it): for each material and
each burden rung (the uniform burden that gives a global instantaneous forcing of 0.03, 0.1, 0.3 and 1 W m-2) the total
root-mean-square error of the locally averaged monthly instantaneous forcing, in per cent of the nominal instantaneous
forcing of the cell, with concurrent radiometry (zonal 10-degree bands and 1000-km boxes) and with the albedo
climatology alone (zonal bands).
Usage: python scripts/paper2_monitoring_target_table.py [--check]
"""
from __future__ import annotations
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# the table is the adopted case, every material on its coagulation sequence (paper2_monitoring_target.py --prior
# coagulation); the record of the wide ensemble (monitoring_target.json) is quoted in the text as the case without it.
REC = ROOT / "outputs" / "paper2" / "monitoring_target_coag.json"
OUTS = [ROOT / "outputs" / "paper2" / "tables" / "monitoring_target.tex"]
MAN = ROOT / "manuscript_tables" / "monitoring_target.tex"      # the manuscript copy (compared by --check)
RUNGS = [("irf_0p03", "0.03"), ("irf_0p1", "0.1"), ("irf_0p3", "0.3"), ("irf_1", "1")]
MATS = ("silica", "calcite", "dolomite", "alumina")


def body() -> str:
    d = json.load(open(REC)); rows = {(r["material"], r["rung"]): r for r in d["summary_table"]["rows"]}
    L = []
    for m in MATS:
        for i, (rk, lab) in enumerate(RUNGS):
            r = rows[(m, rk)]; zr, br, zc = r["zonal_radiometry"], r["box_radiometry"], r["zonal_climatology_published"]
            L.append(f"{m.capitalize() if i == 0 else '':9s} & {lab:4s} & {r['burden_tg']:.2f} & "
                     f"{zr['median']:.1f} & {zr['p90']:.1f} & {zr['max']:.1f} & {zr['n_within_10pct']} & "
                     f"{br['median']:.1f} & {br['p90']:.1f} & {100.0 * br['n_within_10pct'] / br['n']:.0f} & "
                     f"{zc['median']:.1f} & {zc['n_within_10pct']} \\\\")
        if m != MATS[-1]:
            L.append("\\midrule")
    return "\n".join(L)


HEAD = r"""\begin{table*}[t]
\caption{The error of the locally averaged monthly instantaneous forcing against the monitoring target of \citet{Waxman2026}. Each row is a uniform burden that gives the stated instantaneous forcing in the global mean for the injected size distribution. The forcing and the burden are therefore fresh-layer equivalents, and the other particle states have the same $448$-nm optical depth and a different forcing. The entries are the total root-mean-square error in per cent of the nominal instantaneous forcing of the cell, over the particle states of the coagulation sequence of each material and the measurement noise, in January, April, July, and October between $60^\circ$S and $60^\circ$N. The bands are the $46$ sampled $10^\circ$ band-months. The boxes are $1546$ box-months of $\approx1000$~km along the band, with the retrieval of the band and the scene of the box. The last column of each group counts the cells within $10\,\%$, as a number of the $46$ bands or as a percentage of the boxes. The error is pooled over the states with equal weight, and single states can exceed it. The boxes are local scenes evaluated with the estimate of the band, and the accuracy of the radiometer and the scene brackets are not included. The rows at $1~\mathrm{W\,m^{-2}}$ use the thin-layer conversion.}
\label{tab:monitoring_target}
\centering
\begin{tabular}{llr rrrr rrr rr}
\toprule
 & & & \multicolumn{4}{c}{Radiometry, bands} & \multicolumn{3}{c}{Radiometry, boxes} & \multicolumn{2}{c}{Climatology, bands} \\
Material & Forcing & Burden & median & 90th & max & within & median & 90th & within & median & within \\
 & ($\mathrm{W\,m^{-2}}$) & (Tg) & (\%) & (\%) & (\%) & (of 46) & (\%) & (\%) & (\%) & (\%) & (of 46) \\
\midrule
"""
TAIL = "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"

if __name__ == "__main__":
    tex = HEAD + body() + TAIL
    if "--check" in sys.argv:
        ok = MAN.read_text() == tex; print("monitoring_target.tex", "agrees with the record" if ok else "DIFFERS from the record"); sys.exit(0 if ok else 1)
    for o in OUTS:
        o.parent.mkdir(parents=True, exist_ok=True); o.write_text(tex)
    print(tex)
