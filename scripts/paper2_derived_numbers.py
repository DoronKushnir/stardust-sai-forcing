"""paper2_derived_numbers.py -- scalar keys for the numbers of Paper 2 that the text derives from stored
arrays or from two stored values by a simple rule (round 42: a script behind every number).

A join of existing records, no physics of its own.  Every entry carries its rule.  Blocks:

  particle          Phi k_m per material, the injected size distributions against the single-ratio master
                    curves (exact / fit - 1), the sulfate backgrounds against them, the forcing error of an
                    ignored coagulation state
  shortwave         the conversions relative to silica, broadband over spectral, the one-line estimate of
                    the four-factor section
  longwave          the carried-down longwave factor at the equator and at 60 N, the local
                    longwave-to-shortwave ratio within 60 deg, the top-of-atmosphere curve against the
                    carried-down one (caption bound of the longwave figure), the compact form, the
                    agglomerate rise, the diffusivity systematic per unit tau
  separation        C_spec about its midpoint
  above_layer       the changes of the global conversion from the kernel-variant scene records
                    (spectral_scene_notop, _nosolveo3, _planck_notop; paper2_above_layer_decomposition.py)
  fig3              ratios of the schemes on the day-91 columns
  sweep             the all-sky closure over the clear-sky closure; the closure ladder of Appendix D
                    (medians of the sweep variant records, with the state of each record)
  heating           the retained fraction, the ratios to silica, 4/D, the lofting perturbation

Writes outputs/paper2/derived_numbers.json.
Usage: python scripts/paper2_derived_numbers.py
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np

_PARENT = Path(__file__).resolve().parent.parent
OUT = _PARENT / "outputs" / "paper2"
MATS = ["silica", "calcite", "dolomite", "alumina"]
pc = 100.0


def J(name):
    with open(OUT / name) as fh:
        return json.load(fh)


def _sweep_target(OUT):
    """Round 43: the two targets of the rerun sweep.  Medians of chain/model against the model forcing relative to the reference
    state ('raw', records _rerun2611) and relative to the matched zero-aerosol control (records _rerun2611_az, the paper's),
    and the control's offset itself (zero control minus reference, global mean by season) from the two aggregates in the
    untracked Models/transport_paper_rerun2611/aggregated; where those files are absent the stored block is kept."""
    raw = json.load(open(OUT / "validate_srf_model_spectral_lwabove_lwbands_modelstate_rerun2611.json"))
    az = json.load(open(OUT / "validate_srf_model_spectral_lwabove_lwbands_modelstate_rerun2611_az.json"))
    out = dict(rule=inspect.cleandoc(_sweep_target.__doc__),  # same text on every Python (3.13+ dedents docstrings)
               sw_median=dict(raw=raw["ratio_sw"]["median"], matched_zero=az["ratio_sw"]["median"]),
               net_median=dict(raw=raw["ratio_net"]["median"], matched_zero=az["ratio_net"]["median"]),
               sw_p10_p90=dict(raw=[raw["ratio_sw"]["p10"], raw["ratio_sw"]["p90"]], matched_zero=[az["ratio_sw"]["p10"], az["ratio_sw"]["p90"]]))
    agg = _PARENT / "Models" / "transport_paper_rerun2611" / "aggregated"
    try:
        import netCDF4 as nc
        R = nc.Dataset(agg / "silica_d500_coag_single.nc"); Z = nc.Dataset(agg / "silica_d500_coag_single_az.nc")
        lat = np.asarray(R["lat"][:], float); w = np.cos(np.deg2rad(lat)); w = w / w.sum()
        seasons = [str(x) for x in R["season"][:]]
        off = {}
        for k in ("ASR", "ASRclr", "OLR"):
            d = np.ma.filled(R[k][:], np.nan) - np.ma.filled(Z[k][:], np.nan)      # (A-R) - (A-Z) = Z-R
            g = np.nansum(d * w, axis=-1); ok = np.isfinite(np.ma.filled(R["ASR"][:], np.nan)[..., 0])
            off[k] = {s: float(np.mean(g[i][ok[i]])) for i, s in enumerate(seasons)}
        out["zero_control_minus_reference_W_m2"] = off
    except Exception as e:                                  # the aggregates are not shipped
        prev = OUT / "derived_numbers.json"
        if prev.exists():
            old = json.load(open(prev)).get("sweep", {}).get("target", {})
            if "zero_control_minus_reference_W_m2" in old:
                out["zero_control_minus_reference_W_m2"] = old["zero_control_minus_reference_W_m2"]
        # the aggregates are the model group's data and are not shipped: the stored offset block above is kept
    return out


def main() -> None:
    A = J("block_a_calibrated.json"); g = J("srf_geometry.json"); lw = J("srf_lw.json"); ab = J("lw_above_layer.json")
    mf = J("srf_master_full.json"); q = J("q_profile.json"); p1 = J("part1_numbers.json"); f3 = J("lederer_fig3.json")
    R: dict = {}

    # ------------------------------------------------------------------ particle
    a1 = A["A1"]
    phikm = {m: a1[m]["phi_anchor"] * a1[m]["k_m_449_m2_g"] for m in MATS}
    others = [phikm[m] for m in MATS if m != "alumina"]
    R["particle"] = dict(
        phi_km=dict(rule="Phi(anchor) x k_m(anchor), block A1 [m2 g-1]", **phikm,
                    relative_to_silica={m: phikm[m] / phikm["silica"] for m in MATS},
                    alumina_below_each_other_pct={m: (1 - phikm["alumina"] / phikm[m]) * pc for m in MATS if m != "alumina"},
                    alumina_max_abs_difference_pct=max(abs(1 - phikm["alumina"] / x) for x in others) * pc),
        k_m_max_over_min=max(a1[m]["k_m_449_m2_g"] for m in MATS) / min(a1[m]["k_m_449_m2_g"] for m in MATS),
        phi_max_over_min=max(a1[m]["phi_anchor"] for m in MATS) / min(a1[m]["phi_anchor"] for m in MATS),
        injected_psd_vs_single_ratio_curve=dict(
            rule="exact / fit - 1 per cent (the record stores fit / exact - 1): the injected size distribution against "
                 "the low-index single-ratio curve; 'conversion' from srf_master_full.json master/nominal_vs_fit, "
                 "'phi' from block A3 nominal_vs_master",
            conversion={m: (1.0 / (1.0 + mf["master"]["nominal_vs_fit"][m]["error"]) - 1.0) * pc for m in MATS},
            phi={m: (1.0 / (1.0 + A["A3"]["nominal_vs_master"][m]["error"]) - 1.0) * pc for m in MATS}),
        sulfate_background_vs_single_ratio_curve=dict(
            rule="exact / fit - 1 per cent (negative: below the curve)",
            conversion={k: (1.0 / (1.0 + v["fit_error"]) - 1.0) * pc for k, v in mf["mixtures"]["sulfate_background"].items()},
            phi={k: (1.0 / (1.0 + v["error"]) - 1.0) * pc for k, v in A["A3"]["background_vs_master"].items()
                 if isinstance(v, dict) and "error" in v}),
        ignored_coagulation_error_pct=dict(rule="(raw drift of Phi over N = 1-12) - 1, block A2",
                                           **{m: (A["A2"][m]["raw_drift"] - 1.0) * pc for m in MATS}),
    )

    # ------------------------------------------------------------------ shortwave
    sw = g["global_sw_per_tau_spectral"]; bb = g["global_sw_per_tau_broadband"]
    ft = g["finite_tau_closure_silica"]; S0 = 1361.0
    est = S0 / 4.0 * a1["silica"]["phi_anchor"] * (1.0 - ft["A_glob_insolation_weighted"]) ** 2
    R["shortwave"] = dict(
        relative_to_silica=dict(rule="global shortwave conversion per unit tau over that of silica (srf_geometry.json)",
                                **{m: sw[m] / sw["silica"] for m in MATS}),
        broadband_over_spectral_minus_1_pct=dict(rule="global broadband over spectral conversion - 1", **{m: (bb[m] / sw[m] - 1.0) * pc for m in MATS}),
        one_line_estimate=dict(rule="(S0/4) Phi (1 - A)^2 with the insolation-weighted global all-sky albedo of the closure block; "
                                    "the text rounds the factors (340, 0.26, 0.5) and quotes 44",
                               mean_insolation=S0 / 4.0, one_minus_A_squared=(1.0 - ft["A_glob_insolation_weighted"]) ** 2,
                               estimate_W_m2_per_tau=est, estimate_over_broadband_minus_1_pct=(est / abs(bb["silica"]) - 1.0) * pc,
                               rounded_44_over_broadband_minus_1_pct=(44.0 / abs(bb["silica"]) - 1.0) * pc),
        one_minus_A_prefactor_sensitivity_pct=dict(rule="0.03 / (1 - A): the change of the (1 - A) prefactor alone for an albedo error of 0.03, "
                                                        "at the global albedo and at 0.35-0.4 (the text quotes 4-5)",
                                                   at_global_albedo=0.03 / (1.0 - ft["A_glob_insolation_weighted"]) * pc,
                                                   at_A_0p40=0.03 / 0.60 * pc),
        tau_per_wm2_net=dict(rule="1 / |net conversion per unit tau| (srf_geometry.json per_tg)",
                             **{m: 1.0 / abs(g["per_tg"][m]["net_per_tau_spectral"]) for m in MATS}),
        burden_for_1_wm2_tg=dict(rule="1 / |net per Tg|", **{m: 1.0 / abs(g["per_tg"][m]["net_per_tg_spectral"]) for m in MATS}),
    )

    # ------------------------------------------------------------------ longwave
    lat = np.array(ab["lat"]); s60 = np.abs(lat) <= 60.0
    # round 62: the adopted factor is the full-column adjustment on the observed scene (paper2_lw_adopted.py); the same quantities
    # of the local form of the model comparison are kept under 'local_form', and the masking statistics stay on the local form
    import paper2_lw_adopted as _lwa
    ad = _lwa.adopted()
    Lw = {}
    for m in MATS:
        zl = np.array(ab["fresh"][m]["sarf_masked_zonal"]); toa = np.array(lw["fresh"][m]["sarf_zonal"])
        z = np.asarray(ad["fresh"][m]["zonal"]); zg = ad["fresh"][m]["glob"]; z8 = ad["eq8"][m]["glob"]
        swz = np.abs(np.array(g["zonal"]["srf_spectral"][m])); r = z / swz; rl = zl / swz
        Lw[m] = dict(at_equator=float(np.interp(0.0, lat, z)), at_60N=float(np.interp(60.0, lat, z)), at_60S=float(np.interp(-60.0, lat, z)),
                     at_node_59p5N=float(z[np.argmin(np.abs(lat - 59.5))]), at_node_59p5S=float(z[np.argmin(np.abs(lat + 59.5))]),
                     global_mean=zg,
                     lw_over_sw_local_min_le60_pct=float(r[s60].min() * pc), lw_over_sw_local_max_le60_pct=float(r[s60].max() * pc),
                     lw_over_sw_lat_of_max=float(lat[s60][np.argmax(r[s60])]),
                     toa_over_carried_minus_1_max_le60_pct=float(np.max(np.abs(toa[s60] / zl[s60] - 1.0)) * pc),
                     toa_over_carried_minus_1_global_pct=(ab["fresh"][m]["sarf_unmasked_glob"] / ab["fresh"][m]["sarf_masked_glob"] - 1.0) * pc,
                     exact_below_compact_form_pct=(1.0 - ab["fresh"][m]["sarf_masked_glob"] / ab["fresh"][m]["sarf_masked_simple_glob"]) * pc,
                     eq8_global=z8,
                     eq8_over_fresh_minus_1_pct=(z8 / zg - 1.0) * pc,
                     form=ad["form"],
                     full_over_local_global=zg / ab["fresh"][m]["sarf_masked_glob"],
                     full_over_local_min_le60=float((z[s60] / zl[s60]).min()), full_over_local_max_le60=float((z[s60] / zl[s60]).max()),
                     local_form=dict(at_equator=float(np.interp(0.0, lat, zl)), at_60N=float(np.interp(60.0, lat, zl)),
                                     at_node_59p5N=float(zl[np.argmin(np.abs(lat - 59.5))]), global_mean=ab["fresh"][m]["sarf_masked_glob"],
                                     lw_over_sw_local_min_le60_pct=float(rl[s60].min() * pc), lw_over_sw_local_max_le60_pct=float(rl[s60].max() * pc),
                                     eq8_global=ab["eq8"][m]["sarf_masked_glob"],
                                     eq8_over_fresh_minus_1_pct=(ab["eq8"][m]["sarf_masked_glob"] / ab["fresh"][m]["sarf_masked_glob"] - 1.0) * pc,
                                     net_per_tau=g["per_tg"][m]["net_per_tau_spectral_local"], net_per_tg=g["per_tg"][m]["net_per_tg_spectral_local"],
                                     net_cooling_over_adopted_minus_1_pct=(g["per_tg"][m]["net_per_tau_spectral_local"] / g["per_tg"][m]["net_per_tau_spectral"] - 1.0) * pc))
    D_PHYS, D_MODEL = 1.83, 1.66
    R["longwave"] = dict(
        rule="adopted longwave factor per unit tau [W m-2]: since round 62 the full-column adjustment on the observed scene (lw_full_column.json); 'local_form' is the carried-down local FDH factor of lw_above_layer.json; 'at_equator' and 'at_60N' "
             "interpolated in latitude, 'at_node_59p5N' the 1-deg band 59-60 N that the text quotes as 60 N (as srf_geometry.json 'ranges' does); the local ratio is against the zonal spectral shortwave conversion of srf_geometry.json",
        **Lw,
        silica_over_calcite_global=ad["fresh"]["silica"]["glob"] / ad["fresh"]["calcite"]["glob"],
        diffusivity=dict(rule="D_phys / D_model - 1 on the longwave factor: the factor and the net at D_phys, and the difference per unit tau",
                         D_phys=D_PHYS, D_model=D_MODEL,
                         **{m: dict(lw_at_D_phys=g["per_tg"][m]["lw_per_tau_local"] * D_PHYS / D_MODEL,
                                    net_at_D_phys=g["per_tg"][m]["net_per_tau_spectral_local"] + g["per_tg"][m]["lw_per_tau_local"] * (D_PHYS / D_MODEL - 1.0),
                                    difference_W_m2_per_tau=g["per_tg"][m]["lw_per_tau_local"] * (D_PHYS / D_MODEL - 1.0)) for m in MATS}),
        convention_undercount_alumina_pct=(1.0 - 1.0 / ab["airs_over_piecewise_masked"]["alumina fresh"]) * pc,
        threshold_share_of_smallest_burden_pct=p1["threshold_over_smallest_1W_burden"] * pc,
    )

    # ------------------------------------------------------------------ separation
    c0, c1 = g["C_spec_zonal_range_le60"]["silica"]
    R["separation"] = dict(C_spec_silica_zonal_half_range_over_midpoint_pct=(c1 - c0) / (c1 + c0) * pc,
                           rule="(max - min) / (max + min) of the annual zonal C_spec between 60 S and 60 N",
                           phi_n8_over_fresh=g["G_stability"]["phi_ratio"])

    # ------------------------------------------------------------------ above-layer terms of the kernel
    sc = {k: J(f) for k, f in dict(adopted="spectral_scene.json", no_column_terms="spectral_scene_notop.json",
                                    no_ozone_in_solves="spectral_scene_nosolveo3.json", planck_no_column_terms="spectral_scene_planck_notop.json").items()}
    pops = MATS + ["silica_N8"]
    v = lambda k, m: sc[k][m]["srf_obs_global"]
    R["above_layer"] = dict(
        rule="reduction of the global annual conversion, 1 - adopted / variant, per cent.  'no_column_terms' = the kernel without the four "
             "above-layer terms and the solves without the ozone transmission, measured solar spectrum; 'no_ozone_in_solves' = the "
             "column terms in the kernel only; 'planck_no_column_terms' = the first with the 6000-K Planck weight.  The three variant records are written by "
             "paper2_above_layer_decomposition.py at the present configuration",
        column_terms_and_ozone_in_solves_pct={m: (1 - v("adopted", m) / v("no_column_terms", m)) * pc for m in pops},
        column_terms_in_kernel_pct={m: (1 - v("no_ozone_in_solves", m) / v("no_column_terms", m)) * pc for m in pops},
        ozone_in_solves_pct={m: (1 - v("adopted", m) / v("no_ozone_in_solves", m)) * pc for m in pops},
        measured_spectrum_silica_pct=(1 - v("no_column_terms", "silica") / v("planck_no_column_terms", "silica")) * pc,
        total_silica_pct=(1 - v("adopted", "silica") / v("planck_no_column_terms", "silica")) * pc,
        total_silica_N8_pct=(1 - v("adopted", "silica_N8") / v("planck_no_column_terms", "silica_N8")) * pc,
    )

    # ------------------------------------------------------------------ Fig. 8 columns
    cb = f3["columns"]["bands"]
    run = lambda band, k: cb[band]["run_over_modtran_columns"][k]
    R["fig3"] = dict(
        rule="ratios on the day-91 MODTRAN columns (lederer_fig3.json columns/bands); the runs are those of the model group's code",
        twostream_hourly_deficit_55_75_pct=(1 - run("55-75", "twostream_hourly")) * pc,
        published_excess_pct={b: (run(b, "bypass_daily") - 1) * pc for b in ("0-15", "55-75", "global_le80")},
        published_over_twostream_hourly_global=run("global_le80", "bypass_daily") / run("global_le80", "twostream_hourly"),
        kernel_over_published={b: cb[b]["kernel_over_run"]["bypass_daily"] for b in cb if "kernel_over_run" in cb[b]},
        run_over_published_curve={b: cb[b]["run_over_digitized"] for b in cb if "run_over_digitized" in cb[b]},
    )
    # round 42: the model group's code at fixed solar angle and on the overcast columns
    fx = J("model_scenario_fixed_mu0.json")["fixed_mu0"]
    rr = J("modtran_latitude_cloudy_sap_o3b_rab_o3m.json")["rrtmg"]["bands"]
    R["model_code"] = dict(
        rule="model_scenario_fixed_mu0.json: global mean of the modified scheme over that of the native two-stream aerosol at each fixed "
             "solar cosine, all sky and clear sky; modtran_latitude_cloudy_sap_o3b_rab_o3m.json rrtmg/bands: each scheme over MODTRAN",
        code_versions=J("model_scenario_fixed_mu0.json").get("code_versions"),
        modified_over_native_fixed_mu0={m: v["bypass"]["global_mean"] / v["twostream"]["global_mean"] for m, v in fx.items()},
        modified_over_native_fixed_mu0_clear={m: v["bypass"]["global_mean_clr"] / v["twostream"]["global_mean_clr"] for m, v in fx.items()},
        overcast_columns_over_modtran={c: {b: {k: x for k, x in v.items() if k.endswith("_over_modtran")} for b, v in bb.items()} for c, bb in rr.items()},
    )

    # ------------------------------------------------------------------ the sweep: closure ladder
    def sweep(tag):
        fn = OUT / f"validate_srf_model_{tag}.json"
        if not fn.exists():
            return None
        d = json.load(open(fn))
        return dict(sw=d["ratio_sw"]["median"], net=d["ratio_net"]["median"], record=fn.name, anchor_nm=d.get("config", {}).get("anchor_nm"))
    ladder = [
        ("gray surface, cloud as a lift, daytime-mean angle", "spectral_cloudlift_lwabove_lwbands", "frozen"),
        ("cloud layer at the daytime-mean albedo", "spectral_layermumean_lwabove_lwbands", "frozen"),
        ("cloud-state average, per-bin evaluation, Lambertian-scene bracket", "spectral_eq3_lwabove_lwbands", "frozen"),
        ("adding kernel, scattering cloud with solved spread, gases below the layer", "spectral_gas_lwabove_lwbands", "frozen"),
        ("measured solar spectrum", "spectral_notop_lwabove_lwbands", "regenerated"),
        ("four above-layer terms (the scene solved to the model's reported albedo pair)", "spectral_lwabove_lwbands", "regenerated"),
        ("model cloud cover, pressure and spread, depths scaled to the all-sky albedo", "spectral_lwabove_lwbands_modelcloud", "regenerated"),
        ("model cloud depths", "spectral_lwabove_lwbands_modelcloud_noscale", "regenerated"),
        ("model surface as well (the comparison of the paper)", "spectral_lwabove_lwbands_modelstate", "regenerated"),
    ]
    ms = J("validate_srf_model_spectral_lwabove_lwbands_modelstate" + __import__("paper2_config").SWEEP_TAG + ".json")
    sd = json.load(open(_PARENT / "outputs" / "validate_srf_model" / ("seasonal_diagnosis_modelstate" + __import__("paper2_config").SWEEP_TAG + ".json")))
    clr = sd["all_cases"]["r_clr"]["median"]          # the clear-sky closure of the sweep on the model's state
    R["sweep"] = dict(
        closure_ladder=dict(
            rule="median shortwave and net ratio of chain to model over the 452 cases, one record per step.  'frozen' records are "
                 "states of the chain before the present kernel (rounds 21-32); the present code no longer produces them, and "
                 "rerunning those variants overwrites them with a different state (they are kept as committed).  'regenerated' "
                 "records are written by validate_srf_model.py with the flags or SWEEP_CLOUD setting of their name",
            steps=[dict(step=name, state=state, **(sweep(tag) or dict(missing=tag))) for name, tag, state in ladder],
            paper_sweep=dict(rule="the same scene steps on the sweep of the paper (paper2_config.SWEEP_TAG): the records of the steps with this tag",
                             tag=__import__("paper2_config").SWEEP_TAG,
                             steps=[dict(step=name, **s) for name, tag, state in ladder
                                    for s in [sweep(tag + __import__("paper2_config").SWEEP_TAG)] if s])),
        allsky_over_clear_closure=dict(rule="median all-sky shortwave closure over the median clear-sky closure of the same sweep "
                                            "(seasonal_diagnosis_modelstate.json all_cases r_cur, r_clr)",
                                       clear=clr, allsky=sd["all_cases"]["r_cur"]["median"], value=sd["all_cases"]["r_cur"]["median"] / clr,
                                       cloudy_difference_pct=(1 - sd["all_cases"]["r_cur"]["median"] / clr) * pc),
        equinox_clear_sky=dict(rule="mean of the MAM and SON median clear-sky closures of the sweep, against the kernel-to-model ratio on the "
                                    "day-91 clear-sky columns (lederer_fig3.json columns/bands/global_le80/kernel_over_run/bypass_daily, the modified scheme run with the current code)",
                               sweep=0.5 * (sd["by_season"]["MAM"]["r_clr"] + sd["by_season"]["SON"]["r_clr"]),
                               columns=cb["global_le80"]["kernel_over_run"]["bypass_daily"],
                               difference_pct=(1 - cb["global_le80"]["kernel_over_run"]["bypass_daily"] / (0.5 * (sd["by_season"]["MAM"]["r_clr"] + sd["by_season"]["SON"]["r_clr"]))) * pc),
        target=_sweep_target(OUT),
        expected_model=dict(rule="expected over actual model forcing, and its distance from 1",
                            value=ms["expected_model"]["expected_over_model_sw_median"],
                            unexplained_pct=(1 - ms["expected_model"]["expected_over_model_sw_median"]) * pc),
    )

    # ------------------------------------------------------------------ heating
    pt = q["per_tg"]; lof = q["lofting_silica"]
    R["heating"] = dict(
        retained_fraction_of_net_silica_pct=pt["silica"]["column_heating_W_m2_per_tg"] / abs(g["per_tg"]["silica"]["net_per_tg_spectral"]) * pc,
        rule="column heating per Tg over |net forcing per Tg| (q_profile.json per_tg, srf_geometry.json per_tg)",
        alumina_over_silica=dict(q_hat_global=q["alumina fresh"]["q_hat_glob"] / q["silica fresh"]["q_hat_glob"],
                                 column_heating_per_tg=pt["alumina"]["column_heating_W_m2_per_tg"] / pt["silica"]["column_heating_W_m2_per_tg"],
                                 rate_at_equator_per_tg=pt["alumina"]["dTdt_K_day_eq"] / pt["silica"]["dTdt_K_day_eq"],
                                 rate_global_per_tg=pt["alumina"]["dTdt_K_day_glob"] / pt["silica"]["dTdt_K_day_glob"]),
        four_over_D_phys=4.0 / q["D_abs"],
        carbonate_column_cooling_W_m2_per_tg={m: -pt[m]["column_heating_W_m2_per_tg"] for m in ("calcite", "dolomite")},
        lofting_perturbation_pct=dict(rule="heating tendency of the 10-Tg shell at the equator over a background upwelling of 20-30 m/day",
                                      tendency_m_day=lof["shell_10Tg"]["w_m_day_equator_20km"],
                                      over_30=lof["shell_10Tg"]["w_m_day_equator_20km"] / 30.0 * pc,
                                      over_20=lof["shell_10Tg"]["w_m_day_equator_20km"] / 20.0 * pc),
    )

    R["config"] = A.get("config", {})
    with open(OUT / "derived_numbers.json", "w") as fh:
        json.dump(R, fh, indent=1, default=float)

    def show(o, p=""):
        if isinstance(o, dict):
            for k, x in o.items():
                show(x, p + "/" + str(k))
        elif isinstance(o, list):
            for i, x in enumerate(o):
                show(x, p + f"[{i}]")
        elif isinstance(o, (int, float)):
            print(f"  {p}: {o:.5g}")
    show(R)
    print("wrote outputs/paper2/derived_numbers.json")


if __name__ == "__main__":
    main()
