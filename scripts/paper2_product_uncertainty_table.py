"""paper2_product_uncertainty_table.py -- round 48 (referee comment 1): the table of the product uncertainty, generated from
outputs/paper2/product_uncertainty.json (paper2_product_uncertainty.py) into outputs/paper2/tables/product_uncertainty.tex.
Rows: the joint particle-and-amplitude term and the random totals of the two products, one standard deviation, in % of the
net forcing (and the range in % of the shortwave forcing), plus the terms kept outside the totals.  --check compares the
manuscript copy manuscript_tables/product_uncertainty.tex with the generated one (numbers only)."""
import json, re, sys
from pathlib import Path
P = Path(__file__).resolve().parent.parent
d = json.load(open(P / "outputs/paper2/product_uncertainty.json")); b = d["budget"]; T = b["totals"]
M = ("silica", "calcite", "dolomite", "alumina")
f = lambda x: f"{x:.1f}"
def row(name, blk):
    sw = [blk[m]["of_sw"] for m in M]
    return f"{name} & {f(min(sw))}--{f(max(sw))} & " + " & ".join(f(blk[m]["of_net"]) for m in M) + r" \\"
pj = b["particle state and amplitude (joint experiment)"]["monthly_deployment"]["std"]
lines = [r"\begin{table}[t]", r"\centering",
         r"\caption{Random uncertainty of the delivered product, the forcing of the injected component in a $10^\circ$ latitude band and a month, as one standard deviation in percent. The first row is the joint particle and amplitude term at deployment burdens. The other rows are totals of the random terms. Sensitivity brackets and signed corrections are not included (Sect.~\ref{sec:validation_budget}).}",
         r"\label{tab:product_uncertainty}", r"\begin{tabular}{lccccc}", r"\toprule",
         r" & \% of SW & \multicolumn{4}{c}{\% of net} \\", r" & & silica & calcite & dolomite & alumina \\", r"\midrule",
         f"particle state and amplitude & {f(min(pj['sw'].values()))}--{f(max(pj['sw'].values()))} & " + " & ".join(f(pj["net"][m]) for m in M) + r" \\",
         row("total, albedo climatology only, deployment", T["climatology_only"]["deployment"]),
         row("total, albedo climatology only, 1~Tg", T["climatology_only"]["at_1tg"]),
         row("total, concurrent radiometry, deployment", T["with_concurrent_radiometry"]["deployment"]),
         row("total, concurrent radiometry, 1~Tg", T["with_concurrent_radiometry"]["at_1tg"]),
         r"\bottomrule", r"\end{tabular}", r"\end{table}"]
out = P / "outputs/paper2/tables/product_uncertainty.tex"
if "--check" in sys.argv:
    num = lambda t: re.findall(r"\d+\.\d+", "\n".join(l for l in t.split("\n") if "&" in l))
    a, g = num(open(P / "manuscript_tables/product_uncertainty.tex").read()), num("\n".join(lines))
    print("check product_uncertainty:", "ok" if a == g else f"DIFFERS {a} vs {g}"); sys.exit(0 if a == g else 1)
out.write_text("\n".join(lines) + "\n"); print("wrote", out)
