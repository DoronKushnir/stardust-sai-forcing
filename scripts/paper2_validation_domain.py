"""paper2_validation_domain.py -- round 48 (referee comments 6 and 11): the tested domain of the chain in one table.

One row per test, from the stored records: target quantity, material and size distribution, atmospheric state, cloud, layer
optical depth, the reference and whether it is independent of the chain, the global (or median) result, and the LARGEST LOCAL
departure from the reference with the place where it occurs (latitude band, solar cosine, cloud depth).  Ratios are
chain / reference unless stated.  Nothing is computed here beyond minima, maxima and ratios of stored values.

Outputs: outputs/paper2/validation_domain.json and outputs/paper2/tables/validation_domain.tex
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_PARENT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = _PARENT / "outputs" / "paper2"
J = lambda n: json.load(open(OUT / n))
BANDS = ("0-15", "15-35", "35-55", "55-75")
BL = {"0-15": r"$0$--$15^\circ$", "15-35": r"$15$--$35^\circ$", "35-55": r"$35$--$55^\circ$", "55-75": r"$55$--$75^\circ$", "55-90": r"$55$--$90^\circ$", "75-91": r"poleward of $75^\circ$"}


def worst(d: dict) -> tuple:
    """(key, value) of the entry farthest from 1"""
    k = max(d, key=lambda x: abs(d[x] - 1.0)); return k, float(d[k])


def main() -> None:
    cfg = __import__("paper2_config"); tag = cfg.SWEEP_TAG
    rows = []

    def add(**kw):
        rows.append(kw)

    # 1. clear-sky MODTRAN columns of day 91, integrated over the day
    cb = J("lederer_fig3.json")["columns"]["bands"]
    for who, key in (("adding kernel", "kernel_over_modtran"), ("exact column", "exact_complete_over_modtran")):
        b, v = worst({x: cb[x][key] for x in BANDS})
        add(test="MODTRAN columns, day 91, daily integral", who=who, quantity="SW forcing", material="silica, $d = 0.5~\\mu$m monodisperse", state="model reference state, 88 latitudes",
            cloud="clear", tau="0.10", reference="MODTRAN (model group's runs)", independent="yes", result=cb["global_le80"][key], local=v, where=BL[b],
            source=f"lederer_fig3.json columns/bands/*/{key}")
    # 2. the same columns at fixed solar angle
    fk = J("modtran_fixed_angle.json"); fe = J("modtran_fixed_angle_sap_o3b_rab_o3m.json")
    for who, rec, key, src in (("adding kernel", fk, "kernel", "modtran_fixed_angle.json"), ("exact column", fe, "exact", "modtran_fixed_angle_sap_o3b_rab_o3m.json")):
        d = {f"mu0 {k}": v[key]["median"] for k, v in rec["by_mu0"].items()}; d.update({f"lat {k}": v[key]["median"] for k, v in rec["by_lat_band"].items()})
        b, v = worst(d)
        where = (r"$\mu_0 = " + b[4:].replace("-", "$--$") + "$") if b.startswith("mu0") else BL[b[4:]]
        add(test=f"MODTRAN columns, day 91, fixed solar angle ({rec['setup']['n_cases']} columns)", who=who, quantity="SW forcing", material="silica, $d = 0.5~\\mu$m monodisperse",
            state="model reference state", cloud="clear", tau="0.10", reference="MODTRAN (model group's runs)", independent="yes", result=rec["all"][key]["median"],
            local=v, where=where + " (bin median)", p10=rec["all"][key]["p10"], p90=rec["all"][key]["p90"], source=f"{src} all, by_mu0, by_lat_band")
    # 3. overcast MODTRAN columns at the scenario burden
    lc = J("modtran_latitude_cloudy_sap_o3b_rab_o3m.json")["bands"]
    for tc in ("5", "20"):
        for who, key in (("adding kernel", "kernel_over_modtran"), ("exact column", "exact_over_modtran")):
            b, v = worst({x: lc[f"tau_c={tc}"][x][key] for x in BANDS})
            add(test=f"MODTRAN overcast columns, day 91, daily integral", who=who, quantity="SW forcing", material="silica, $d = 0.5~\\mu$m monodisperse",
                state="model reference state, 88 latitudes", cloud=f"stratus, $\\tau_c = {tc}$", tau="0.10", reference="MODTRAN (run in-house)", independent="yes",
                result=lc[f"tau_c={tc}"]["global_le80"][key], local=v, where=BL[b], source=f"modtran_latitude_cloudy_sap_o3b_rab_o3m.json bands/tau_c={tc}/*/{key}")
    # 4. the kernel against the exact column at the monitoring burden, four materials
    mats = {}
    for m in ("silica", "calcite", "dolomite", "alumina"):
        fn = OUT / f"modtran_latitude_cloudy_o3b_rab_o3m_b0.1{'' if m == 'silica' else '_' + m}.json"
        if not fn.exists():
            continue
        d = json.load(open(fn)); mats[m] = dict(tau448=d["setup"]["tau449_chain"], bands={}, by_mu0={})
        for tc in ("0", "5", "20"):
            mats[m]["bands"][tc] = {b: v["kernel"] / v["exact"] for b, v in d["bands"][f"tau_c={tc}"].items()}
            mats[m]["by_mu0"][tc] = {b: v["kernel"] / v["exact"] for b, v in d["by_mu0"][f"tau_c={tc}"].items()}
    for tc, cl in (("0", "clear"), ("5", "HG cloud, $\\tau_c = 5$"), ("20", "HG cloud, $\\tau_c = 20$")):
        g = {m: mats[m]["bands"][tc]["global_le80"] for m in mats}
        loc = {}
        for m in mats:
            for b in BANDS:
                loc[(m, b)] = mats[m]["bands"][tc][b]
        (mw, bw), v = worst(loc)
        add(test="exact column, day 91, daily integral, monitoring burden", who="adding kernel", quantity="SW forcing", material="silica, calcite, dolomite, alumina, $d = 0.5~\\mu$m monodisperse",
            state="model reference state, 88 latitudes", cloud=cl, tau="0.006--0.010", reference="exact doubling--adding column", independent="no (same optics and scene)",
            result=[min(g.values()), max(g.values())], local=v, where=f"{BL[bw]}, {mw}", by_material=g,
            by_material_bands={m: mats[m]["bands"][tc] for m in mats}, by_material_mu0={m: mats[m]["by_mu0"][tc] for m in mats},
            source="modtran_latitude_cloudy_o3b_rab_o3m_b0.1[_<material>].json bands, kernel / exact")
    # 5. single columns at fixed angle
    sc = J("rrtmg_column_exact.json")["rows"]
    d = {(r["a_s"], r["mu0"]): r["chain_over_exact"] for r in sc if r["a_s"] <= 0.3}
    (a_, m_), v = worst(d)
    add(test="single column, fixed solar angle", who="adding kernel", quantity="SW forcing", material="silica, fresh PSD", state="gray surface $0$--$0.3$, no ozone", cloud="clear", tau="0.01",
        reference="exact doubling--adding column", independent="no (same optics)", result=float(np.median(list(d.values()))), local=v, where=f"$\\mu_0 = {m_:g}$, surface ${a_:g}$",
        note_bright=dict(rule="surface albedo 0.5, where the forcing passes through zero", min=float(min(r["chain_over_exact"] for r in sc if r["a_s"] == 0.5)),
                         max=float(max(r["chain_over_exact"] for r in sc if r["a_s"] == 0.5))), source="rrtmg_column_exact.json rows chain_over_exact")
    cc = J("rrtmg_column_cloudy.json")
    lo = {k: v["min"] for k, v in cc["scattering_solved_over_exact_summary"].items()}; hi = {k: v["max"] for k, v in cc["scattering_solved_over_exact_summary"].items()}
    low_sun = [x for k in ("mu0=0.05", "mu0=0.1", "mu0=0.2", "mu0=0.3") for x in (lo[k], hi[k])]
    tc5 = cc["results"]["tau_c=5.0|g=0.85|a_s=0.1|frac_above=0.45"]
    d5 = dict(zip([f"{m:g}" for m in tc5["mu0"]], tc5["scattering_solved_over_exact"])); b, v = worst(d5)
    add(test="single overcast column, fixed solar angle", who="kernel, cloud depth solved to the albedo", quantity="SW forcing", material="silica, fresh PSD",
        state="gray surface $0.1$--$0.5$, no ozone", cloud="HG cloud, $\\tau_c = 0.5$--$50$", tau="0.01", reference="exact doubling--adding column", independent="no (same optics)",
        result=float(np.median(tc5["scattering_solved_over_exact"])), local=v, where=f"$\\tau_c = 5$, $\\mu_0 = {b}$",
        all_clouds_low_sun=[float(min(low_sun)), float(max(low_sun))], all_clouds_high_sun=[float(lo["mu0>=0.2"]), float(hi["mu0>=0.2"])],
        source="rrtmg_column_cloudy.json results (tau_c = 5 row) and scattering_solved_over_exact_summary")
    # 6. the equatorial MODTRAN cloudy column
    mc = J("modtran_cloudy.json")["summary"]
    for who, key in (("exact column", "exact_over_modtran"), ("kernel, cloud depth solved to the albedo", "kernel_solved_to_modtran_over_modtran")):
        s = mc["cloudy"][key]
        add(test="MODTRAN equatorial column, fixed solar angle (40 cloudy cases)", who=who, quantity="SW forcing", material="silica, $d = 0.5~\\mu$m monodisperse",
            state="equatorial column, surface $0.1$ and $0.3$", cloud="stratus, $\\tau_c = 1$--$20$", tau="0.10", reference="MODTRAN (run in-house)", independent="yes",
            result=s["median"], local=(s["min"] if abs(s["min"] - 1) > abs(s["max"] - 1) else s["max"]), where="one case (cloud and angle not stored in the summary)",
            min=s["min"], max=s["max"], source=f"modtran_cloudy.json summary/cloudy/{key}")
    # 7. the two-dimensional sweep
    sw = J(f"validate_srf_model_spectral_lwabove_lwbands_modelstate{tag}.json")
    sd = json.load(open(_PARENT / "outputs" / "validate_srf_model" / f"seasonal_diagnosis_modelstate{tag}.json"))
    for q, key, nm in (("SW forcing", "sw", "ratio_sw"), ("net forcing", "net", "ratio_net"), ("LW term", "lw", "ratio_lw")):
        b, v = worst({x: sw["by_injection_band"][x][key] for x in sw["by_injection_band"]})
        add(test="two-dimensional model sweep (452 cases)", who="full chain", quantity=q, material="silica, coagulated, 11 size bins", state="model surface and clouds, four seasons",
            cloud="model clouds (median $\\tau_c \\approx 1$)", tau="0.08--0.15", reference="model, stratosphere-adjusted forcing, matched zero control",
            independent="yes for the code; its scheme has documented errors", result=sw[nm]["median"], local=v, where="injections at " + BL[b] + " (band median)",
            p10=sw[nm]["p10"], p90=sw[nm]["p90"], source=f"validate_srf_model_spectral_lwabove_lwbands_modelstate{tag}.json {nm}, by_injection_band")
    b, v = worst({k: x["r_clr"] for k, x in sd["clear_sky_by_mu24"].items()})
    add(test="two-dimensional model sweep (452 cases)", who="full chain", quantity="clear-sky SW forcing", material="silica, coagulated, 11 size bins", state="model surface, four seasons",
        cloud="clear", tau="0.08--0.15", reference="model clear-sky forcing", independent="yes for the code", result=sd["all_cases"]["r_clr"]["median"], local=v,
        where=f"daily-mean cosine {b.replace('-', '--')} ({sd['clear_sky_by_mu24'][b]['n']} cases)", p10=sd["all_cases"]["r_clr"]["p10"], p90=sd["all_cases"]["r_clr"]["p90"],
        source=f"seasonal_diagnosis_modelstate{tag}.json all_cases/r_clr, clear_sky_by_mu24")
    # 8. the 28 cases run with the model's code
    m28 = J("model_cases_compare.json")["summary"]
    for q, key in (("SW forcing", "chain_state_over_published"), ("clear-sky SW forcing", "chain_state_over_published_clr")):
        b, v = worst({x: m28[x][key] for x in ("0-15", "15-35", "35-55", "55-90")})
        add(test="model radiation code on 28 sweep cases", who="full chain", quantity=q, material="silica, coagulated", state="model surface and clouds", cloud="model clouds" if "clr" not in key else "clear",
            tau="0.08--0.15", reference="modified scheme, daily call", independent="yes for the code", result=m28["all"][key], local=v, where="injections at " + BL[b], source=f"model_cases_compare.json summary/*/{key}")
    # 9. the line-by-line heating column
    ql = J("validate_q_lbl.json")
    for m in ("silica fresh", "calcite fresh", "dolomite fresh", "alumina fresh"):
        add(test="line-by-line heating column", who="heating observable on the observed scene", quantity="heating per unit extinction", material=m.replace(" fresh", ", fresh PSD"),
            state="one standard atmosphere", cloud="clear", tau="thin", reference="line-by-line column (HITRAN)", independent="yes for the gas column; same particle optics",
            result=ql["observed_scene_form_over_exact"][m]["phys19"], local=None, where="one column", exact_W_m2=ql[m]["exact"], form_W_m2=ql[m]["obs_phys1.9"],
            abs_difference_W_m2=ql[m]["obs_phys1.9"] - ql[m]["exact"], abs_difference_over_silica=(ql[m]["obs_phys1.9"] - ql[m]["exact"]) / ql["silica fresh"]["exact"],
            source="validate_q_lbl.json observed_scene_form_over_exact/*/phys19, <material>/exact, obs_phys1.9")
    # 10. the scene: EPIC bands and the AIRS broadband closure
    ep = J("epic_band_test.json")["bands"]
    for srf in ("ocean", "land"):
        d = {b: ep[b][srf]["median_of_set_medians"] for b in ("340", "388", "443")}; b, v = worst(d)
        add(test="EPIC clear-sky reflectance by band (9 scenes)", who="spectral scene", quantity="clear-sky reflectance, 340--443 nm", material="none", state=f"{srf}, clear pixels", cloud="clear", tau="none",
            reference="DSCOVR/EPIC (official calibration)", independent="yes", result=float(np.median(list(d.values()))), local=v, where=f"{b} nm", by_band=d,
            longer_bands={b: ep[b][srf]["median_of_set_medians"] for b in ("551", "680", "780")}, source=f"epic_band_test.json bands/*/{srf}/median_of_set_medians")
    ai = J("airs_lw_scene.json"); b, v = worst(ai["airs_over_ceres_zonal_all"])
    add(test="AIRS spectral OLR against CERES", who="longwave scene", quantity="broadband OLR", material="none", state="all sky, zonal annual", cloud="all sky", tau="none", reference="CERES EBAF",
        independent="partly (the AIRS spectral fluxes use CERES-based angular models)", result=ai["airs_over_ceres_global_all"], local=v, where=f"latitude {b}", source="airs_lw_scene.json airs_over_ceres_global_all, airs_over_ceres_zonal_all")

    rec = dict(note=__doc__.split("Outputs:")[0].strip(), rows=rows, kernel_over_exact_monitoring_burden=mats, config=cfg.record_meta())
    json.dump(rec, open(OUT / "validation_domain.json", "w"), indent=1)

    def f(x, nd=2):
        if x is None:
            return "--"
        if isinstance(x, (list, tuple)):
            return f"{x[0]:.{nd}f}--{x[1]:.{nd}f}"
        return f"{x:.{nd}f}"
    # round 48: two floats of half the rows each, small type and narrow columns, so that the table fits the page
    def head(part, n):
        cap = (r"\caption{The tested domain of the conversion. Each row is one test of Sect.~\ref{sec:validation} or of the appendices. Ratios are the tested calculation over the reference. "
               r"The last two columns give the global or median ratio and the largest local departure with its location. The layer optical depth is at $448$~nm. The quantity is the shortwave forcing unless the test states another.}"
               if part == 0 else r"\caption{Table~\ref{tab:validation_domain}, continued.}")
        return [r"\begin{table*}[p]", r"\centering", cap, r"\label{tab:validation_domain}" if part == 0 else r"\label{tab:validation_domain_b}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
                r"\begin{tabular}{p{3.6cm}p{1.9cm}p{1.9cm}p{1.9cm}p{0.9cm}p{2.6cm}p{0.9cm}p{2.5cm}}", r"\toprule",
                r"test & tested & material & cloud & $\tau_{448}$ & reference (independent?) & global & largest local \\", r"\midrule"]
    body = []
    for r in rows:
        loc = "--" if r["local"] is None else f"{f(r['local'])} at {r['where']}"
        mat = r["material"].replace("silica, calcite, dolomite, alumina, $d = 0.5~\\mu$m monodisperse", "four materials, $d = 0.5~\\mu$m").replace(", $d = 0.5~\\mu$m monodisperse", ", $d = 0.5~\\mu$m")
        test = r["test"] if r["quantity"].strip().lower() in ("sw forcing", "shortwave forcing") else f"{r['test']} ({r['quantity']})"
        body.append(" & ".join([test, r["who"], mat, r["cloud"], r["tau"], f"{r['reference']} ({r['independent']})", f(r["result"]), loc]) + r" \\")
    h = (len(body) + 1) // 2
    L = head(0, h) + body[:h] + [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""] + head(1, len(body) - h) + body[h:] + [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (OUT / "tables").mkdir(exist_ok=True)
    open(OUT / "tables" / "validation_domain.tex", "w").write("\n".join(L) + "\n")
    for r in rows:
        print(f"{r['test'][:52]:52s} | {r['who'][:26]:26s} | {r['quantity'][:22]:22s} | {r['cloud'][:22]:22s} | {f(r['result'],3):>11s} | {('--' if r['local'] is None else f(r['local'],3)):>6s} {r['where']}")
    print(f"wrote {OUT / 'validation_domain.json'} and tables/validation_domain.tex ({len(rows)} rows)")


if __name__ == "__main__":
    main()
