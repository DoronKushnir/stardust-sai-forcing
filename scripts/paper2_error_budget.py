"""paper2_error_budget.py -- the error budget of the extinction-to-forcing conversion from the records
(Paper 2 Sect. 6.6 and Table 'error_budget'; round 40: a script behind every number).

Reads the records of outputs/paper2/ and writes outputs/paper2/error_budget.json with
  'combined' -- the combined figures quoted in the text, each with its rule:
     particle_known_composition : per material, the quadrature sum of the coagulation-state term (block A2, median
                                  half-spread of Phi conditioned on the colour ratio) and the size-distribution term
                                  (block A3, '<material> alone' median): the "model-independent part";
     composition_blind_low_index: block A3 'pooled low-index' median half-spread;
     blind_full_contamination   : block A4 'blind_mixture', silica, |error| of the master curve at full sulfate share;
     albedo_local_monthly       : srf_maps.json, the interannual albedo term (median within 60 deg);
     albedo_global              : sigma of the global monthly albedo anomaly (0.0015, Seidel et al. 2014) x d ln SRF / dA;
     finite-tau residuals       : second-order term of the closure at 3.7 W m-2; in-layer saturation at the
                                  single-sounding optical depth 1e-3; the unmixing bias x the particle budget;
     layer_in_window_olr_per_wm2: the layer's own longwave forcing per W m-2 of net forcing over the global OLR (Appendix C);
     longwave                   : the sweep residual of the longwave term and its share of the net per material;
                                  the one-sided diffusivity systematic D_phys / D_model - 1 and its share of the net;
  'rows'     -- the numeric cells of the manuscript table, row by row, in the order of the table (per cent unless a ratio).
Usage: python scripts/paper2_error_budget.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_PARENT = Path(__file__).resolve().parent.parent
P = _PARENT / "outputs" / "paper2"
MATS = ("silica", "calcite", "dolomite", "alumina")
SIGMA_A_GLOBAL = 0.0015      # Seidel et al. (2014): standard deviation of the global monthly albedo anomaly
TAU_SOUNDING = 1e-3          # single-sounding optical depth scale
D_MODEL, D_PHYS = 1.66, 1.83  # diffusivity of the model convention and the adopted physical value (Appendix C)


def J(name):
    return json.load(open(P / name))


def main() -> None:
    A = J("block_a_calibrated.json"); g = J("srf_geometry.json"); maps = J("srf_maps.json"); ss = J("spectral_scene.json")["silica"]
    ar = J("above_layer_rayleigh.json"); gas = J("gas_product_test.json"); csa = J("cloud_state_average.json"); airs = J("airs_lw_scene.json")
    led = J("lederer_fig3.json")["columns"]["bands"]["global_le80"]
    mlc = J("modtran_latitude_cloudy_sap_o3b_rab_o3m.json")["bands"]; mon = J("modtran_latitude_cloudy_o3b_rab_o3m_b0.1.json")["bands"]
    sw = J("validate_srf_model_spectral_lwabove_lwbands_modelstate" + __import__("paper2_config").SWEEP_TAG + ".json")
    sd = json.load(open(_PARENT / "outputs" / "validate_srf_model" / ("seasonal_diagnosis_modelstate" + __import__("paper2_config").SWEEP_TAG + ".json")))
    pc = 100.0
    coag = {m: A["A2"][m]["conditioned_median"] * pc for m in MATS}
    psd = {m: A["A3"][f"{m} alone"]["median"] * pc for m in MATS + ("sulfate",)}
    psd90 = {m: A["A3"][f"{m} alone"]["p90"] * pc for m in MATS + ("sulfate",)}
    particle = {m: float(np.hypot(coag[m], psd[m])) for m in MATS}
    # round 41 (the author): the ADOPTED particle terms are those of the three-channel conditioning (448, 756, 1544 nm together;
    # multiband_conditioning.json 'budget_conditioning', estimator stated there): the median absolute error of the estimator
    # with measurement noise at 1 % per channel (the zonal monthly product), and at the single-sounding channel errors for
    # reference.  The single-ratio values above (binned half-spreads of block A at the product's colour ratio) are kept under
    # 'single_ratio'.
    B = J("multiband_conditioning.json")["budget_conditioning"]
    t3 = lambda blk, m, lev, k="mc_median": B[blk][m]["K3"][lev][k] * pc
    coag3 = {lev: {m: t3("a_coagulation", m, lev) for m in MATS} for lev in ("monthly", "sounding")}
    psd3 = {lev: {m: t3("b_within_composition", m, lev) for m in MATS + ("sulfate",)} for lev in ("monthly", "sounding")}
    psd3_90 = {lev: {m: t3("b_within_composition", m, lev, "mc_p90") for m in MATS + ("sulfate",)} for lev in ("monthly", "sounding")}
    particle3 = {lev: {m: float(np.hypot(coag3[lev][m], psd3[lev][m])) for m in MATS} for lev in ("monthly", "sounding")}
    low3 = {lev: B["c_pooled_low_index"]["low_index"]["K3"][lev] for lev in ("monthly", "sounding")}
    # round 41: the single colour ratio with the SAME estimator and statistic as the adopted terms (K2 of the same record), so that
    # one ratio and three channels are compared like for like; the binned half-spreads of block A stay under 'single_ratio'
    t2 = lambda blk, m, lev, k="mc_median": B[blk][m]["K2"][lev][k] * pc
    LEV = ("monthly", "sounding")
    coag2 = {lev: {m: t2("a_coagulation", m, lev) for m in MATS} for lev in LEV}
    psd2 = {lev: {m: t2("b_within_composition", m, lev) for m in MATS + ("sulfate",)} for lev in LEV}
    psd2_90 = {lev: {m: t2("b_within_composition", m, lev, "mc_p90") for m in MATS + ("sulfate",)} for lev in LEV}
    particle2 = {lev: {m: float(np.hypot(coag2[lev][m], psd2[lev][m])) for m in MATS} for lev in LEV}
    low2 = {lev: B["c_pooled_low_index"]["low_index"]["K2"][lev] for lev in LEV}
    bm2 = {lev: B["d_mixtures"]["blind_mixture_with_low_index_family"]["silica fresh"]["K2"][lev] for lev in LEV}
    alu3 = B["c_pooled_low_index"]["alumina_with_low_index_family"]["K3"]
    bm3 = {lev: B["d_mixtures"]["blind_mixture_with_low_index_family"]["silica fresh"]["K3"][lev] for lev in ("monthly", "sounding")}
    part = A["A4"]["partition"]
    one = lambda keys: [part[k]["dphi_mix_rel"] * pc for k in keys]
    sil_alu = one(["silica fresh 1 Tg", "silica N=8 1 Tg", "alumina fresh 1 Tg"]); carb = one(["calcite fresh 1 Tg", "dolomite fresh 1 Tg"])
    dep = [v["dphi_mix_rel"] * pc for k, v in part.items() if "deployment" in k]
    ft = g["finite_tau_scalings_silica"]; fc = g["finite_tau_closure_silica"]
    lw_res = (sw["ratio_lw"]["median"] - 1.0) * pc
    lw_share = {m: g["per_tg"][m]["lw_per_tau"] / abs(g["per_tg"][m]["net_per_tau_spectral"]) for m in MATS}
    d_sys = (D_PHYS / D_MODEL - 1.0) * pc
    # round 62: the product carries the full-column adjusted longwave factor (lw_full_column.json); its construction bracket is the
    # cloud dependence of the escape share, and the local form of the model comparison is kept as a signed difference
    FC = json.load(open(P / "lw_full_column.json"))["states"]
    fc_local_of_lw = {m: (g["per_tg"][m]["lw_per_tau_local"] / g["per_tg"][m]["lw_per_tau"] - 1.0) * pc for m in MATS}
    fc_local_of_net = {m: (g["per_tg"][m]["net_per_tau_spectral_local"] / g["per_tg"][m]["net_per_tau_spectral"] - 1.0) * pc for m in MATS}
    fc_cloud_of_net = {m: abs(FC[m]["net_variants_relative"]["overcast_e"]) * pc for m in MATS}
    fc_cloud_of_lw = {m: abs(FC[m]["variants_relative"]["overcast_e"]) * pc for m in MATS}
    try:
        dis = json.load(open(P / "disort_compare.json"))["calibrated_at_airs_window"]
        fc_disort = dict(top_difference_of_net_silica=dis["top_difference_over_net_full"] * pc,
                         top_ours_over_disort_minus_1=(dis["global"]["all_sky"]["top"]["ours_over_disort"] - 1.0) * pc,
                         column_heating_ours_over_disort_minus_1=(dis["global"]["all_sky"]["heating"]["ours_over_disort"] - 1.0) * pc)
    except Exception:
        fc_disort = {}
    seas = [v["sw"] for v in sw["by_season"].values()]
    r11 = ss["sensitivity_round11"]; rel = lambda k: r11[k]["rel"] * pc
    central = ar["central (ozone above the scattering altitude, Lacis-Hansen profile)"]["silica_conversion"]["rel_change_global"] * pc
    combined = dict(
        particle_known_composition=dict(
            rule="ADOPTED (round 41): three-channel conditioning, hypot(coagulation-state term, size-distribution term), each the median "
                 "absolute estimator error with noise at 1 % per channel (multiband_conditioning.json budget_conditioning a/b, K3 monthly), per cent",
            per_material=particle3["monthly"], range=[min(particle3["monthly"].values()), max(particle3["monthly"].values())],
            at_single_sounding_errors=dict(per_material=particle3["sounding"],
                                           range=[min(particle3["sounding"].values()), max(particle3["sounding"].values())]),
            single_ratio_same_estimator=dict(
                rule="the adopted rule with one colour ratio (K2 of the same record) at 1 % per channel; the like-for-like comparison",
                per_material=particle2["monthly"], range=[min(particle2["monthly"].values()), max(particle2["monthly"].values())],
                at_single_sounding_errors=dict(per_material=particle2["sounding"],
                                               range=[min(particle2["sounding"].values()), max(particle2["sounding"].values())])),
            single_ratio=dict(rule="hypot(A2 conditioned_median, A3 '<material> alone' median): binned half-spreads at the colour ratio of the product",
                              ratio_pair_nm=A.get("config", {}).get("ratio_pair_nm"), per_material=particle,
                              range=[min(particle.values()), max(particle.values())])),
        composition_blind_low_index=dict(
            rule="ADOPTED (round 41): three-channel estimator over the pooled low-index family, median absolute error with noise at 1 % per channel",
            value=low3["monthly"]["mc_median"] * pc, p90=low3["monthly"]["mc_p90"] * pc,
            at_single_sounding_errors=dict(value=low3["sounding"]["mc_median"] * pc, p90=low3["sounding"]["mc_p90"] * pc),
            single_ratio_same_estimator=dict(value=low2["monthly"]["mc_median"] * pc, p90=low2["monthly"]["mc_p90"] * pc,
                                             at_single_sounding_errors=dict(value=low2["sounding"]["mc_median"] * pc, p90=low2["sounding"]["mc_p90"] * pc)),
            alumina_with_low_index_family=dict(rule="the same estimator with the low-index family applied to alumina populations: median absolute "
                                                    "error and median bias at 1 % per channel",
                                               value=alu3["monthly"]["mc_median"] * pc, bias=alu3["monthly"]["bias_median"] * pc),
            single_ratio=dict(rule="block A3 'pooled low-index' median half-spread", value=A["A3"]["pooled low-index"]["median"] * pc,
                              p90=A["A3"]["pooled low-index"]["p90"] * pc)),
        blind_full_contamination=dict(
            rule="ADOPTED (round 41): three-channel estimator, low-index family, on the calibrated quiet background alone (sulfate share 1 of the "
                 "mixed extinction), noise-free error at the 1 % kernel; max over the sulfate share for fresh silica alongside",
            value=abs(bm3["monthly"]["noise_free_error_at_full_contamination"]) * pc, max_over_share=bm3["monthly"]["max_abs_noise_free_error"] * pc,
            at_single_sounding_errors=dict(value=abs(bm3["sounding"]["noise_free_error_at_full_contamination"]) * pc,
                                           max_over_share=bm3["sounding"]["max_abs_noise_free_error"] * pc),
            single_ratio_same_estimator=dict(value=abs(bm2["monthly"]["noise_free_error_at_full_contamination"]) * pc,
                                             max_over_share=bm2["monthly"]["max_abs_noise_free_error"] * pc),
            single_ratio=dict(rule="block A4 'blind_mixture', silica fresh: |master-curve error| at full sulfate share; max over the share",
                              value=abs(A["A4"]["blind_mixture"]["silica fresh"]["error_at_f"][-1]["err"]) * pc,
                              max_over_share=A["A4"]["blind_mixture"]["silica fresh"]["max_abs_error"] * pc)),
        blind_no_contamination=abs(A["A4"]["blind_mixture"]["silica fresh"]["error_at_f"][0]["err"]) * pc,
        alumina_above_low_index_curve=dict(rule="1/(1+offset)-1 of A3 alumina_vs_low_index_curve (offset = curve/exact - 1)",
                                           median=(1 / (1 + A["A3"]["alumina_vs_low_index_curve"]["median_offset"]) - 1) * pc,
                                           injected_psd=(1 / (1 + A["A3"]["alumina_vs_low_index_curve"]["nominal_offset"]) - 1) * pc),
        albedo_local_monthly=maps["interannual_albedo_term_median_le60"]["spectral"] * pc,
        albedo_global=dict(rule="sigma_A (0.0015, Seidel et al. 2014) x dlnSRF_dA", value=SIGMA_A_GLOBAL * ft["dlnSRF_dA"] * pc),
        finite_tau_closure_residual_at_3p7_wm2=dict(rule="second-order term (A_b rbar)^2 at 3.7 W m-2", value=fc["at_3p7_wm2"] ** 2 * pc),
        finite_tau_closure_at_sounding=fc["Ab_rbar_per_tau"] * TAU_SOUNDING * pc,
        saturation_at_sounding=dict(rule="saturation_coeff_per_tau x 1e-3", value=ft["saturation_coeff_per_tau"] * TAU_SOUNDING * pc),
        saturation_at_scenario=[v * pc for v in ft["saturation_at_tau"].values()],
        unmix_bias_per_wm2=ft["unmix_bias_per_wm2"] * pc,
        # round 41: the residual follows the ADOPTED particle budget (three channels, 1 % per channel); the values at the
        # single-sounding errors and with the single colour ratio are kept alongside
        unmix_residual_per_wm2=dict(rule="ADOPTED (round 41): unmix_bias_per_wm2 x the largest particle budget (the error of rbar = Phi tau), "
                                         "the particle budget being particle_known_composition (three channels, 1 % per channel)",
                                    value=ft["unmix_bias_per_wm2"] * max(particle3["monthly"].values()),
                                    at_single_sounding_errors=ft["unmix_bias_per_wm2"] * max(particle3["sounding"].values()),
                                    single_ratio=ft["unmix_bias_per_wm2"] * max(particle.values())),
        longwave_residual_of_lw=lw_res,
        longwave_residual_of_net={m: lw_res * lw_share[m] for m in MATS},
        diffusivity_systematic_of_lw=d_sys,
        diffusivity_systematic_of_net_local_form={m: d_sys * g["per_tg"][m]["lw_per_tau_local"] / abs(g["per_tg"][m]["net_per_tau_spectral_local"]) for m in MATS},
        longwave_form=g["per_tg"]["silica"].get("lw_form", "local"),
        full_column=dict(rule="the adopted longwave factor is the full-column adjustment on the observed scene (lw_full_column.json). 'cloud_of_net': "
                              "|change of the net| when the escape share is taken from the overcast line-by-line columns (the construction bracket); "
                              "'local_form_of_net' and 'local_form_of_lw': the local form with the secant 1.66 (the form of the model comparison) "
                              "relative to the adopted value, signed, per cent; 'disort': the independent discrete-ordinate check of the instantaneous terms",
                         cloud_of_net=fc_cloud_of_net, cloud_of_lw=fc_cloud_of_lw, local_form_of_net=fc_local_of_net, local_form_of_lw=fc_local_of_lw, disort=fc_disort),
        lw_over_sw={m: g["per_tg"][m]["lw_over_sw_spectral"] * pc for m in MATS},
        layer_in_window_olr_per_wm2=dict(
            rule="longwave forcing of the layer per W m-2 of net forcing (lw_per_tau x tau_per_wm2) over the global OLR: the relative "
                 "depression of the outgoing longwave radiation to which a concurrent window temperature would be fitted",
            value={m: g["per_tg"][m]["lw_per_tau"] / abs(g["per_tg"][m]["net_per_tau_spectral"]) / airs["ceres_global_olr_all"] * pc for m in MATS}))
    # round 41: the agreement of the four materials per teragram (half the range over the midpoint), shortwave and net
    def _half_range(key):
        v = [g["per_tg"][m][key] for m in MATS]
        return 0.5 * (max(v) - min(v)) / abs(0.5 * (max(v) + min(v))) * pc
    combined["per_tg_agreement"] = dict(rule="half the range of the four materials over the midpoint, srf_geometry.json per_tg, per cent",
                                        sw_per_tg_spectral=_half_range("sw_per_tg_spectral"), net_per_tg_spectral=_half_range("net_per_tg_spectral"))
    rows = {
        # round 41: both conditionings per row -- three channels at 1 % per channel (adopted), three channels at the
        # single-sounding errors, and one colour ratio with the same estimator at 1 % per channel (K2; the binned half-spreads
        # of block A are a different statistic and stay in combined/.../single_ratio)
        "coagulation state": [min(coag3["monthly"].values()), max(coag3["monthly"].values()),
                              min(coag3["sounding"].values()), max(coag3["sounding"].values()),
                              min(coag2["monthly"].values()), max(coag2["monthly"].values())],
        "size distribution": [min(psd3["monthly"].values()), max(psd3["monthly"].values()), min(psd3_90["monthly"].values()), max(psd3_90["monthly"].values()),
                              min(psd3["sounding"].values()), max(psd3["sounding"].values()),
                              min(psd2["monthly"].values()), max(psd2["monthly"].values()), min(psd2_90["monthly"].values()), max(psd2_90["monthly"].values())],
        "sulfate background": [min(sil_alu), max(sil_alu), min(carb), max(carb), max(dep)],
        "geometry--PSD coupling": [g["G_stability"]["G_ratio_max_abs"] * pc],
        "albedo, global and zonal": [combined["albedo_global"]["value"]],
        "above-layer Rayleigh in the TOA albedo": [central, ar["full_o3_column_lower_bound"]["silica_conversion"]["rel_change_global"] * pc - central,
                                                   ar["no_o3_upper_bound"]["silica_conversion"]["rel_change_global"] * pc - central],
        "albedo, local monthly": [combined["albedo_local_monthly"]],
        "gases below the layer": [(gas["materials"][m]["full"]["ratio_to_no_gas"] - 1) * pc for m in MATS],
        "finite-tau closure": [combined["finite_tau_closure_residual_at_3p7_wm2"]["value"]],
        "in-layer saturation": combined["saturation_at_scenario"] + [combined["saturation_at_sounding"]["value"]],
        "layer in concurrent albedo": [combined["unmix_residual_per_wm2"]["value"], combined["unmix_bias_per_wm2"]],
        "longwave offset and adjustment": [min(combined["lw_over_sw"].values()), max(combined["lw_over_sw"].values()), lw_res,
                                           combined["longwave_residual_of_net"]["silica"], combined["longwave_residual_of_net"]["calcite"], d_sys,
                                           (airs["airs_over_ceres_global_all"] - 1) * pc, (min(airs["airs_over_ceres_zonal_all"].values()) - 1) * pc,
                                           (max(airs["airs_over_ceres_zonal_all"].values()) - 1) * pc,
                                           # round 62 (appended, indices 0-8 unchanged): the full-column construction bracket and the local form
                                           fc_cloud_of_net["silica"], fc_cloud_of_net["alumina"], max(fc_cloud_of_net["calcite"], fc_cloud_of_net["dolomite"]),
                                           fc_local_of_net["silica"], fc_local_of_net["alumina"], fc_local_of_net["calcite"], fc_local_of_net["dolomite"]],
        "spectral scene": [ss["cloud_form_single_tau_vs_spread"] * pc, ss["cloud_form_modis_tau_vs_solved"] * pc, rel("cloud at the surface (observed surface)"),
                           max(abs(rel("cloud pressure -100 hPa")), abs(rel("cloud pressure +100 hPa"))), rel("cloud fraction -0.1"), rel("cloud fraction +0.1"),
                           rel("min-LER surface"), rel("O3 400 DU"), rel("O3 250 DU"),
                           min((csa[m]["state_over_mean_global"] - 1) * pc for m in MATS), max((csa[m]["state_over_mean_global"] - 1) * pc for m in MATS),
                           led["kernel_over_modtran"], mon["tau_c=0"]["global_le80"]["kernel_over_modtran"] / mon["tau_c=0"]["global_le80"]["exact_over_modtran"]],
        "model checks": [led["kernel_over_modtran"], led["exact_complete_over_modtran"], mlc["tau_c=5"]["global_le80"]["kernel_over_modtran"],
                         mlc["tau_c=5"]["global_le80"]["exact_over_modtran"], sw["ratio_sw"]["median"],
                         (max(seas) - min(seas)) / 2 / sw["ratio_sw"]["median"] * pc, sd["all_cases"]["r_clr"]["median"]],
    }
    rec = dict(note="error budget of the conversion assembled from the records; 'combined' = combined figures of the text with their rules, "
                    "'rows' = numeric cells of the manuscript table in table order (per cent unless a ratio)", combined=combined, rows=rows)
    with open(P / "error_budget.json", "w") as fh:
        rec["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
        json.dump(rec, fh, indent=1, default=float)
    print("--- combined figures ---")
    for k, v in combined.items():
        print(f"  {k}: {json.dumps(v, default=float)}")
    print("--- table rows ---")
    for k, v in rows.items():
        print(f"  {k:40s} " + "  ".join(f"{x:.3g}" for x in v))
    print("wrote", P / "error_budget.json")


if __name__ == "__main__":
    main()
