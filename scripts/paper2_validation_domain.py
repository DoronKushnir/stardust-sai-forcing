"""paper2_validation_domain.py -- round 48 (referee comments 6 and 11): the tested domain of the chain in one table.

One row per test, from the stored records: target quantity, material and size distribution, atmospheric state, cloud, layer
optical depth, the reference and whether it is independent of the chain, the global (or median) result, and the LARGEST LOCAL
departure from the reference with the place where it occurs (latitude band, solar cosine, cloud depth).  Ratios are
chain / reference unless stated.  Nothing is computed here beyond minima, maxima, ratios and differences of stored values.

Round 51 (referee report 2, comments 3, T2, T3): every "largest local" value carries its KIND -- 'band mean' (a daily-integrated,
area-weighted mean over a latitude band), 'bin median' (the median of the individual columns or cases of a bin) or 'single case'
(the extreme individual column or case); where the forcing is a near-zero residual the absolute difference is given with the
ratio; the two EPIC rows name their surface class and calibration; rows for the longwave tests (lw_fdh_column.json, read at run
time) and for the unmixing on the operational scenes (unmix_closure_scenes.json) are added.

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
        kw.setdefault("kind", "band mean")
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
            local=v, where=where, kind="bin median", p10=rec["all"][key]["p10"], p90=rec["all"][key]["p90"], source=f"{src} all, by_mu0, by_lat_band")
    # 3. overcast MODTRAN columns at the scenario burden
    lc = J("modtran_latitude_cloudy_sap_o3b_rab_o3m.json")["bands"]
    for tc in ("5", "20"):
        for who, key in (("adding kernel", "kernel_over_modtran"), ("exact column", "exact_over_modtran")):
            b, v = worst({x: lc[f"tau_c={tc}"][x][key] for x in BANDS})
            kk = key.replace("_over_modtran", ""); bb = lc[f"tau_c={tc}"][b]
            add(test=f"MODTRAN overcast columns, day 91, daily integral", who=who, quantity="SW forcing", material="silica, $d = 0.5~\\mu$m monodisperse",
                state="model reference state, 88 latitudes", cloud=f"stratus, $\\tau_c = {tc}$", tau="0.10", reference="MODTRAN (run in-house)", independent="yes",
                result=lc[f"tau_c={tc}"]["global_le80"][key], local=v, where=BL[b],
                abs=dict(tested=bb[kk], reference=bb["modtran"], difference=bb[kk] - bb["modtran"], unit="W m$^{-2}$ per Tg") if abs(v - 1) > 0.2 else None, source=f"modtran_latitude_cloudy_sap_o3b_rab_o3m.json bands/tau_c={tc}/*/{key}")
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
        dw = json.load(open(OUT / f"modtran_latitude_cloudy_o3b_rab_o3m_b0.1{'' if mw == 'silica' else '_' + mw}.json"))["bands"][f"tau_c={tc}"][bw]
        add(test="exact column, day 91, daily integral, monitoring burden", who="adding kernel", quantity="SW forcing", material="silica, calcite, dolomite, alumina, $d = 0.5~\\mu$m monodisperse",
            state="model reference state, 88 latitudes", cloud=cl, tau="0.006--0.010", reference="exact doubling--adding column", independent="no (same optics and scene)",
            result=[min(g.values()), max(g.values())], local=v, where=f"{BL[bw]}, {mw}", by_material=g,
            abs=dict(tested=dw["kernel"], reference=dw["exact"], difference=dw["kernel"] - dw["exact"], unit="W m$^{-2}$ per Tg") if abs(v - 1) > 0.2 else None,
            by_material_bands={m: mats[m]["bands"][tc] for m in mats}, by_material_mu0={m: mats[m]["by_mu0"][tc] for m in mats},
            source="modtran_latitude_cloudy_o3b_rab_o3m_b0.1[_<material>].json bands, kernel / exact")
    # 5. single columns at fixed angle
    sc = J("rrtmg_column_exact.json")["rows"]
    d = {(r["a_s"], r["mu0"]): r["chain_over_exact"] for r in sc if r["a_s"] <= 0.3}
    (a_, m_), v = worst(d)
    add(test="single column, fixed solar angle", who="adding kernel", quantity="SW forcing", material="silica, fresh PSD", state="gray surface $0$--$0.3$, no ozone", cloud="clear", tau="0.01",
        reference="exact doubling--adding column", independent="no (same optics)", result=float(np.median(list(d.values()))), local=v, where=f"$\\mu_0 = {m_:g}$, surface ${a_:g}$", kind="single case",
        note_bright=dict(rule="surface albedo 0.5, where the forcing passes through zero", min=float(min(r["chain_over_exact"] for r in sc if r["a_s"] == 0.5)),
                         max=float(max(r["chain_over_exact"] for r in sc if r["a_s"] == 0.5))), source="rrtmg_column_exact.json rows chain_over_exact")
    cc = J("rrtmg_column_cloudy.json")
    lo = {k: v["min"] for k, v in cc["scattering_solved_over_exact_summary"].items()}; hi = {k: v["max"] for k, v in cc["scattering_solved_over_exact_summary"].items()}
    low_sun = [x for k in ("mu0=0.05", "mu0=0.1", "mu0=0.2", "mu0=0.3") for x in (lo[k], hi[k])]
    tc5 = cc["results"]["tau_c=5.0|g=0.85|a_s=0.1|frac_above=0.45"]
    d5 = dict(zip([f"{m:g}" for m in tc5["mu0"]], tc5["scattering_solved_over_exact"])); b, v = worst(d5)
    add(test="single overcast column, fixed solar angle", who="kernel, cloud depth solved to the albedo", quantity="SW forcing", material="silica, fresh PSD",
        state="gray surface $0.1$--$0.5$, no ozone", cloud="HG cloud, $\\tau_c = 0.5$--$50$", tau="0.01", reference="exact doubling--adding column", independent="no (same optics)",
        result=float(np.median(tc5["scattering_solved_over_exact"])), local=v, where=f"$\\tau_c = 5$, $\\mu_0 = {b}$", kind="single case",
        all_clouds_low_sun=[float(min(low_sun)), float(max(low_sun))], all_clouds_high_sun=[float(lo["mu0>=0.2"]), float(hi["mu0>=0.2"])],
        source="rrtmg_column_cloudy.json results (tau_c = 5 row) and scattering_solved_over_exact_summary")
    # 6. the equatorial MODTRAN cloudy column (round 51: the extreme case is located in the case list, with its absolute difference)
    mcr = J("modtran_cloudy.json"); mc = mcr["summary"]; cl = [c for c in mcr["cases"] if c["tau_c"] > 0]
    for who, key, fk in (("exact column", "exact_over_modtran", "exact_forcing"), ("kernel, cloud depth solved to the albedo", "kernel_solved_to_modtran_over_modtran", "kernel_solved_to_modtran_forcing")):
        s = mc["cloudy"][key]
        cw = max(cl, key=lambda c: abs(c[fk] / c["modtran_forcing"] - 1.0)); rw = cw[fk] / cw["modtran_forcing"]
        assert abs(rw - (s["min"] if abs(s["min"] - 1) > abs(s["max"] - 1) else s["max"])) < 1e-9
        add(test="MODTRAN equatorial column, fixed solar angle (40 cloudy cases)", who=who, quantity="SW forcing", material="silica, $d = 0.5~\\mu$m monodisperse",
            state="equatorial column, surface $0.1$ and $0.3$", cloud="stratus, $\\tau_c = 1$--$20$", tau="0.10", reference="MODTRAN (run in-house)", independent="yes",
            result=s["median"], local=rw, where=f"$\\tau_c = {cw['tau_c']:g}$, $\\mu_0 = {cw['mu0']:g}$, surface ${cw['a_s']:g}$", kind="single case",
            abs=dict(tested=cw[fk], reference=cw["modtran_forcing"], difference=cw[fk] - cw["modtran_forcing"], unit="W m$^{-2}$"),
            min=s["min"], max=s["max"], source=f"modtran_cloudy.json summary/cloudy/{key} and cases")
    # 7. the two-dimensional sweep
    sw = J(f"validate_srf_model_spectral_lwabove_lwbands_modelstate{tag}.json")
    sd = json.load(open(_PARENT / "outputs" / "validate_srf_model" / f"seasonal_diagnosis_modelstate{tag}.json"))
    for q, key, nm in (("SW forcing", "sw", "ratio_sw"), ("net forcing", "net", "ratio_net"), ("LW term", "lw", "ratio_lw")):
        b, v = worst({x: sw["by_injection_band"][x][key] for x in sw["by_injection_band"]})
        add(test="two-dimensional model sweep (452 cases)", who="full chain", quantity=q, material="silica, coagulated, 11 size bins", state="model surface and clouds, four seasons",
            cloud="model clouds (median $\\tau_c \\approx 1$)", tau="0.08--0.15", reference="model, stratosphere-adjusted forcing, matched zero control",
            independent="yes for the code; its scheme has documented errors", result=sw[nm]["median"], local=v, where="injections at " + BL[b], kind="bin median",
            p10=sw[nm]["p10"], p90=sw[nm]["p90"], source=f"validate_srf_model_spectral_lwabove_lwbands_modelstate{tag}.json {nm}, by_injection_band")
    b, v = worst({k: x["r_clr"] for k, x in sd["clear_sky_by_mu24"].items()})
    add(test="two-dimensional model sweep (452 cases)", who="full chain", quantity="clear-sky SW forcing", material="silica, coagulated, 11 size bins", state="model surface, four seasons",
        cloud="clear", tau="0.08--0.15", reference="model clear-sky forcing", independent="yes for the code", result=sd["all_cases"]["r_clr"]["median"], local=v,
        where=f"daily-mean cosine {b.replace('-', '--')} ({sd['clear_sky_by_mu24'][b]['n']} cases)", kind="bin median", p10=sd["all_cases"]["r_clr"]["p10"], p90=sd["all_cases"]["r_clr"]["p90"],
        source=f"seasonal_diagnosis_modelstate{tag}.json all_cases/r_clr, clear_sky_by_mu24")
    # 8. the 28 cases run with the model's code
    m28 = J("model_cases_compare.json")["summary"]
    for q, key in (("SW forcing", "chain_state_over_published"), ("clear-sky SW forcing", "chain_state_over_published_clr")):
        b, v = worst({x: m28[x][key] for x in ("0-15", "15-35", "35-55", "55-90")})
        add(test="model radiation code on 28 sweep cases", who="full chain", quantity=q, material="silica, coagulated", state="model surface and clouds", cloud="model clouds" if "clr" not in key else "clear",
            tau="0.08--0.15", reference="modified scheme, daily call", independent="yes for the code", result=m28["all"][key], local=v, where="injections at " + BL[b], kind="bin median", source=f"model_cases_compare.json summary/*/{key}")
    # 9. the line-by-line heating column (one column; the six-atmosphere test follows)
    ql = J("validate_q_lbl.json")
    for m in ("silica fresh", "calcite fresh", "dolomite fresh", "alumina fresh"):
        dq = ql[m]["obs_phys1.9"] - ql[m]["exact"]
        add(test="line-by-line heating column", who="heating observable on the observed scene", quantity="heating per unit extinction", material=m.replace(" fresh", ", fresh PSD"),
            state="one standard atmosphere", cloud="clear", tau="thin", reference="line-by-line column (HITRAN)", independent="yes for the gas column; same particle optics",
            result=ql["observed_scene_form_over_exact"][m]["phys19"], local=None, where="one column", kind="single case", exact_W_m2=ql[m]["exact"], form_W_m2=ql[m]["obs_phys1.9"],
            abs=dict(tested=ql[m]["obs_phys1.9"], reference=ql[m]["exact"], difference=dq, unit="W m$^{-2}$ per unit extinction", always=True),
            abs_difference_W_m2=dq, abs_difference_over_silica=dq / ql["silica fresh"]["exact"],
            source="validate_q_lbl.json observed_scene_form_over_exact/*/phys19, <material>/exact, obs_phys1.9")
    # 9b. round 51: the longwave tests of the full-column record (read at run time; it is rerun when its quadrature changes)
    fd = J("lw_fdh_column.json"); cols = fd["columns"]
    for m in ("silica", "calcite", "dolomite", "alumina"):
        sm = fd["summary_local_over_full"][m]["product_166"]
        ex = sm["all_cases_min"] if abs(sm["all_cases_min"] - 1) > abs(sm["all_cases_max"] - 1) else sm["all_cases_max"]
        cw, kw = None, None
        for cn, cc in cols.items():
            for kn, kc in cc["cases"].items():
                if m in kc and "ratio_local_over_full" in kc[m]:
                    for form, val in (kc[m]["ratio_local_over_full"].items() if isinstance(kc[m]["ratio_local_over_full"], dict) else []):
                        if form == "product_166" and abs(val - ex) < 1e-9:
                            cw, kw = cn, kn
        add(test=f"full-column FDH adjustment, line by line ({len(cols)} columns, {sm['n_all']} cases)", who="local longwave adjustment of the model comparison", quantity="adjusted LW forcing",
            material=f"{m}, fresh PSD", state="six model atmospheres, clear and overcast; five vertical distributions", cloud="clear and black cloud top", tau="0.01",
            reference="full-column FDH adjustment, line by line", independent="yes for the adjustment; same particle optics and line data",
            result=sm["shell20_median"], local=ex, where=(f"{cw}, layer `{kw}'" if cw else "one column and vertical distribution"), kind="single case",
            shell20_range=[sm["shell20_min"], sm["shell20_max"]], all_cases_range=[sm["all_cases_min"], sm["all_cases_max"]],
            source=f"lw_fdh_column.json summary_local_over_full/{m}/product_166 (shell20_median; all_cases_min, all_cases_max)")
    # 9b'. round 62: the full-column longwave factor of the product (I - e H, e from the clear columns) on the two overcast columns,
    # which did not enter its construction
    fc = J("lw_full_column.json")["column_tests"]["overcast_test"]
    for m in ("silica", "calcite", "dolomite", "alumina"):
        v = {c: x["form_over_full"] for c, x in fc[m].items()}
        cw = max(v, key=lambda c: abs(v[c] - 1))
        add(test=f"full-column FDH adjustment, line by line ({len(v)} overcast columns)", who="full-column longwave factor of the product", quantity="adjusted LW forcing",
            material=f"{m}, fresh PSD", state="tropical and midlatitude winter atmospheres, shell at 20 km", cloud="black cloud top at 6 km", tau="0.01",
            reference="full-column FDH adjustment, line by line", independent="yes for the cloud; the escape share comes from the clear columns of the same set",
            result=float(np.median(list(v.values()))), local=v[cw], where=cw, kind="single case", all_cases_range=[min(v.values()), max(v.values())],
            source=f"lw_full_column.json column_tests/overcast_test/{m}/*/form_over_full")
    clear6 = [c for c in cols if cols[c].get("cloud_top_km") is None]
    for grp, ms in (("silica, alumina", ("silica", "alumina")), ("calcite, dolomite", ("calcite", "dolomite"))):
        rat = {(c, m): cols[c]["q_hat_20km"][m]["form_190"] / cols[c]["q_hat_20km"][m]["exact"] for c in clear6 for m in ms}
        dif = {(c, m): cols[c]["q_hat_20km"][m]["form_190_minus_exact"] for c in cols for m in ms}
        (cwst, mwst) = max(dif, key=lambda k: abs(dif[k])); q = cols[cwst]["q_hat_20km"][mwst]
        absorbers = grp.startswith("silica")
        (cr, mr), vr = worst(rat)
        add(test=f"line-by-line heating on {len(clear6)} atmospheres" + ("" if absorbers else " (near-zero heating)"), who="heating observable, physical diffusivity", quantity="heating per unit extinction",
            material=f"{grp}, fresh PSD", state="AFGL atmospheres, layer at 20 km" + ("" if absorbers else "; overcast columns included in the absolute difference"), cloud="clear", tau="thin",
            reference="line-by-line column (HITRAN)", independent="yes for the gas column; same particle optics",
            result=(float(np.median(list(rat.values()))) if absorbers else None), local=(vr if absorbers else None), where=(f"{cr}, {mr}" if absorbers else f"{cwst}, {mwst}"), kind="single case",
            abs=dict(tested=q["form_190"], reference=q["exact"], difference=q["form_190_minus_exact"], unit="W m$^{-2}$ per unit extinction", always=True, where=f"{cwst}, {mwst}"),
            ratio_range=[min(rat.values()), max(rat.values())], source="lw_fdh_column.json columns/*/q_hat_20km/<material> (exact, form_190, form_190_minus_exact)")
    # 9c. round 51: the albedo unmixing on the operational scenes
    us = J("unmix_closure_scenes.json"); su = us["summary"]; st = us["setup"]
    for tk, tl in (("tau=0.01", "0.01"), ("tau=0.1", "0.10")):
        ch = su["by_tau"][tk]["chain"]; gm = {m: su["by_material"][tk][m]["chain"]["global"] for m in st["materials"]}
        mw = max(gm, key=lambda k: abs(gm[k])); cx = ch["cells"]["min"] if abs(ch["cells"]["min"]) > abs(ch["cells"]["max"]) else ch["cells"]["max"]
        add(test=f"albedo unmixing on the operational scenes ({len(st['latitudes'])} latitudes $60^\\circ$S--$60^\\circ$N, {len(st['months'])} months)", who="inverse of the layer imprint", quantity="conversion on the recovered albedo pair, residual in percent",
            material="four materials, fresh PSD", state="operational zonal monthly scenes", cloud="operational clouds", tau=tl, reference="exact spectral column on the same scene", independent="no (same optics and scene)",
            result=gm[mw], local=cx, where=f"one latitude and month of {ch['cells']['n']}", kind="single case", percent=True,
            global_name="mean over the sampled latitudes and months, weighted by the cosine of latitude and by the insolation; largest of the four materials (" + mw + ")",
            by_material_pct=gm, cells_pct=ch["cells"], source=f"unmix_closure_scenes.json summary/by_material/{tk}/*/chain/global, summary/by_tau/{tk}/chain/cells")
    # 10. the scene: EPIC bands (round 51: surface class and calibration named per row) and the AIRS broadband closure
    epr = J("epic_band_test.json"); ep = epr["bands"]; uv = {"340": 1.071, "388": 1.061}            # the UV-team factors named in the record's 'calibration'
    assert "1.071 (340)" in epr["calibration"] and "1.061 (388)" in epr["calibration"] and epr["calibration"].startswith("V03")
    for srf in ("ocean", "land"):
        d = {b: ep[b][srf]["median_of_set_medians"] for b in ("340", "388", "443")}; b, v = worst(d)
        add(test=f"EPIC clear-sky reflectance over {srf}, 340--443 nm (9 scenes)", who="spectral scene", quantity="clear-sky reflectance", material="none", state=f"{srf}, clear pixels", cloud="clear", tau="none",
            reference=f"DSCOVR/EPIC, {srf} pixels, V03 calibration factors", independent="yes", result=float(np.median(list(d.values()))), local=v, where=f"{b} nm", kind="bin median", by_band=d,
            with_uv_team_factors={b_: d[b_] / uv[b_] for b_ in uv}, calibration=epr["calibration"],
            longer_bands={b: ep[b][srf]["median_of_set_medians"] for b in ("551", "680", "780")}, source=f"epic_band_test.json bands/*/{srf}/median_of_set_medians, calibration")
    ai = J("airs_lw_scene.json"); b, v = worst(ai["airs_over_ceres_zonal_all"])
    add(test="AIRS spectral OLR against CERES", who="longwave scene", quantity="broadband OLR", material="none", state="all sky, zonal annual", cloud="all sky", tau="none", reference="CERES EBAF",
        independent="shares the CERES scene types only", result=ai["airs_over_ceres_global_all"], local=v, where=f"latitude {b}", kind="band mean", source="airs_lw_scene.json airs_over_ceres_global_all, airs_over_ceres_zonal_all")

    # round 51 (referee report 2, comment 3): the domain of the kernel's error over cloud, with absolute differences
    dom = dict(rule="kernel / exact column at the monitoring burden (1 Tg, day 91, daily integral), latitude-band means of the four materials; "
                    "'abs' = kernel minus exact, W m-2 per Tg, and the same over the magnitude of the clear-sky exact forcing of the same band or of the globe")
    raw = {m: json.load(open(OUT / f"modtran_latitude_cloudy_o3b_rab_o3m_b0.1{'' if m == 'silica' else '_' + m}.json"))["bands"] for m in mats}
    for tc in ("0", "5", "20"):
        bandr = {(m, b): mats[m]["bands"][tc][b] for m in mats for b in BANDS}
        glob = {m: mats[m]["bands"][tc]["global_le80"] for m in mats}
        ad = {(m, b): raw[m][f"tau_c={tc}"][b]["kernel"] - raw[m][f"tau_c={tc}"][b]["exact"] for m in mats for b in BANDS + ("global_le80",)}
        rel = {k: ad[k] / abs(raw[k[0]]["tau_c=0"][k[1]]["exact"]) for k in ad}
        kb = max(bandr, key=lambda k: abs(bandr[k] - 1)); ka = max((k for k in ad if k[1] != "global_le80"), key=lambda k: abs(rel[k]))
        dom[f"tau_c={tc}"] = dict(band_ratio_range=[min(bandr.values()), max(bandr.values())], largest_band_departure_pct=float((bandr[kb] - 1) * 100), largest_band_at=f"{kb[1]}, {kb[0]}",
                                  global_ratio_range=[min(glob.values()), max(glob.values())],
                                  abs_global_W_m2_per_Tg=[min(ad[(m, "global_le80")] for m in mats), max(ad[(m, "global_le80")] for m in mats)],
                                  abs_global_over_clear_sky_forcing_pct=[min(rel[(m, "global_le80")] for m in mats) * 100, max(rel[(m, "global_le80")] for m in mats) * 100],
                                  abs_band_over_clear_sky_forcing_pct=[min(rel[k] for k in rel if k[1] != "global_le80") * 100, max(rel[k] for k in rel if k[1] != "global_le80") * 100],
                                  largest_abs_band=dict(at=f"{ka[1]}, {ka[0]}", kernel=raw[ka[0]][f"tau_c={tc}"][ka[1]]["kernel"], exact=raw[ka[0]][f"tau_c={tc}"][ka[1]]["exact"], difference=ad[ka], over_clear_sky_pct=rel[ka] * 100),
                                  overcast_over_clear_exact_forcing=[min(raw[m][f"tau_c={tc}"]["global_le80"]["exact"] / raw[m]["tau_c=0"]["global_le80"]["exact"] for m in mats),
                                                                     max(raw[m][f"tau_c={tc}"]["global_le80"]["exact"] / raw[m]["tau_c=0"]["global_le80"]["exact"] for m in mats)])
    lcs = J("modtran_latitude_cloudy_sap_o3b_rab_o3m.json")["bands"]
    dom["scenario_burden_silica_against_modtran"] = {f"tau_c={tc}": dict(kernel_band_range=[min(lcs[f"tau_c={tc}"][b]["kernel_over_modtran"] for b in BANDS), max(lcs[f"tau_c={tc}"][b]["kernel_over_modtran"] for b in BANDS)],
                                                                         kernel_global=lcs[f"tau_c={tc}"]["global_le80"]["kernel_over_modtran"]) for tc in ("0", "5", "20")}
    rec = dict(note=__doc__.split("Outputs:")[0].strip(), rows=rows, kernel_over_exact_monitoring_burden=mats, cloud_error_domain=dom, config=cfg.record_meta())
    json.dump(rec, open(OUT / "validation_domain.json", "w"), indent=1)

    def f(x, nd=2):
        if x is None:
            return "--"
        if isinstance(x, (list, tuple)):
            return f"{x[0]:.{nd}f}--{x[1]:.{nd}f}"
        return f"{x:.{nd}f}"
    # round 48: floats of a dozen rows each, small type and narrow columns, so that the table fits the page (round 51: three parts)
    def head(part):
        cap = (r"\caption{The tested domain of the conversion. Each row is one test of Sect.~\ref{sec:validation} or of the appendices. Ratios are the tested calculation over the reference. "
               r"The column `global' gives the global mean or the median over the cases of the test. The column `largest local' gives the largest departure inside the test and states its kind. "
               r"A band mean is a daily-integrated mean over a latitude band. A bin median is the median of the columns or cases of a bin, so single columns depart further. "
               r"A single case is the extreme individual column or case. Where the forcing is a small residual the absolute difference, tested minus reference, follows the ratio. "
               r"The layer optical depth is at $448$~nm. The quantity is the shortwave forcing unless the test states another.}"
               if part == 0 else r"\caption{Table~\ref{tab:validation_domain}, continued.}")
        return [r"\begin{table*}[p]", r"\centering", cap, r"\label{tab:validation_domain}" if part == 0 else r"\label{tab:validation_domain_" + "abc"[part] + "}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
                r"\begin{tabular}{p{3.5cm}p{1.8cm}p{1.8cm}p{1.7cm}p{0.9cm}p{2.5cm}p{1.0cm}p{3.0cm}}", r"\toprule",
                r"test & tested & material & cloud & $\tau_{448}$ & reference (independent?) & global & largest local \\", r"\midrule"]

    def sci(x):
        if abs(x) >= 0.01:
            return f"${x:+.3f}$" if abs(x) < 1 else f"${x:+.2f}$"
        e = int(np.floor(np.log10(abs(x)))); return f"${x / 10 ** e:+.1f}\\times10^{{{e}}}$"
    def m_(x, nd, u=""):                                              # a number in math mode (the minus sign), ranges as text
        return f(x, nd) + u if isinstance(x, (list, tuple)) else f"${f(x, nd)}{u}$"
    body = []
    for r in rows:
        pct = r.get("percent", False); nd = 3 if pct else 2; u = r"\,\%" if pct else ""
        ab = r.get("abs")
        if r["local"] is None and not ab:
            loc = "--"
        else:
            loc = "" if r["local"] is None else f"{m_(r['local'], nd, u)} ({r['kind']}) at {r['where']}"
            if ab:
                loc += ("; " if loc else "") + f"{sci(ab['difference'])} {ab['unit']}" + (f" at {ab['where']}" if r["local"] is None and ab.get("where") else "")
        mat = r["material"].replace("silica, calcite, dolomite, alumina, $d = 0.5~\\mu$m monodisperse", "four materials, $d = 0.5~\\mu$m").replace(", $d = 0.5~\\mu$m monodisperse", ", $d = 0.5~\\mu$m")
        test = r["test"] if r["quantity"].strip().lower() in ("sw forcing", "shortwave forcing") else f"{r['test']} ({r['quantity']})"
        body.append(" & ".join([test, r["who"], mat, r["cloud"], r["tau"], f"{r['reference']} ({r['independent']})", m_(r["result"], nd, u) if r["result"] is not None else "--", loc]) + r" \\")
    n3 = (len(body) + 2) // 3
    L = []
    for part in range(3):
        L += head(part) + body[part * n3:(part + 1) * n3] + [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    L = L[:-1]
    (OUT / "tables").mkdir(exist_ok=True)
    open(OUT / "tables" / "validation_domain.tex", "w").write("\n".join(L) + "\n")
    for r in rows:
        print(f"{r['test'][:52]:52s} | {r['who'][:26]:26s} | {r['quantity'][:22]:22s} | {r['cloud'][:22]:22s} | {f(r['result'],3):>11s} | {('--' if r['local'] is None else f(r['local'],3)):>6s} {r['where']}")
    for tc in ("0", "5", "20"):
        print(f"  cloud-error domain tau_c={tc}:", {k: ([round(x, 4) for x in v] if isinstance(v, list) else (round(v, 3) if isinstance(v, float) else v)) for k, v in dom[f"tau_c={tc}"].items() if k != "largest_abs_band"})
    print("  scenario burden:", dom["scenario_burden_silica_against_modtran"])
    print(f"wrote {OUT / 'validation_domain.json'} and tables/validation_domain.tex ({len(rows)} rows)")


if __name__ == "__main__":
    main()
