"""paper2_ref6_finite_burden.py -- the net forcing of a globally uniform layer against its
burden, with the finite optical depth carried in the shortwave and in the longwave (fresh injected size distribution).

Inputs (records only):
  srf_geometry.json 'per_tg'          the thin slopes of the product (K_SW, K_LW adopted, optical depth per Tg)
  ref6_finite_burden_sw.json          the finite-depth factor of the shortwave forcing on the operational zonal monthly
                                      scenes: R_exact(tau) of the exact doubling-adding column and R_chain(tau) of the chain's
                                      two factors (in-layer saturation, multiple reflection), latitudes 80S-80N, four months
  ref6_finite_burden_lw.json          the ratio of the adopted longwave term of an isothermal absorbing slab to its thin value
  unmix_closure_scenes.json, error_budget.json, block_a_calibrated.json      for the reach of the closure tests and the
                                      normalisation of the unmixing residual

    SW(M) = K_SW tau R(tau),   LW(M) = K_LW tau R_LW(tau),   tau = M x (tau_448 per Tg),   net = SW + LW

The factors R are ratios of sums over the sampled latitudes and months; they multiply the global annual thin slope of the
product.  Variants: 'exact_sw' normalises the exact column at tau0 = 0.001 (the departure from its own thin limit); '_ref0p0075' at
0.0075 (the exact factor over cloudy scenes rises by 1-2 % between 0.001 and 0.02, because the diffuse light between the
scene and the layer saturates first); '_absolute' is the exact column over the chain's linear kernel on the same scene,
which also carries the kernel's thin-limit offset (2.5 % at 0.001).
Writes outputs/paper2/ref6_finite_burden.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
sys.path.insert(0, str(_THIS.parent)); sys.path.insert(0, str(_PARENT))
REC = _PARENT / "outputs" / "paper2"
J = lambda n: json.load(open(REC / n))
MATS = ("silica", "calcite", "dolomite", "alumina")
F0 = 3.7


def main():
    geo = J("srf_geometry.json"); ptg = geo["per_tg"]
    SW = J("ref6_finite_burden_sw.json"); LW = J("ref6_finite_burden_lw.json")
    UC = J("unmix_closure_scenes.json")["summary"]; EB = J("error_budget.json")["combined"]
    ft = geo["finite_tau_scalings_silica"]; fcl = geo["finite_tau_closure_silica"]
    R = dict(note=__doc__.split("Writes")[0].strip(), forcing_offset_W_m2=F0, materials={})
    t_lw = np.array(LW["tau_448"])
    for m in MATS:
        g = ptg[m]; Ksw = g["sw_per_tau_spectral"]; Klw = g["lw_per_tau"]; tpt = g["tau449_per_tg"]
        M_dep = F0 / abs(g["net_per_tg_spectral"]); t_dep = M_dep * tpt
        B = SW["summary"]["by_material"][m]; ts = np.array(B["tau_448"]); D = B["global"]
        f_ex = PchipInterpolator(np.r_[0.0, ts], np.r_[1.0, D["exact_factor"]])
        f_ch = PchipInterpolator(np.r_[0.0, ts], np.r_[1.0, D["chain_factor_full"]])
        i75 = int(np.argmin(np.abs(ts - 0.0075)))
        f_ex75 = PchipInterpolator(np.r_[0.0, ts], np.r_[1.0, D["exact_factor"]] / D["exact_factor"][i75])      # thin reference at tau = 0.0075 instead of 0.001
        f_abs = PchipInterpolator(ts, 1.0 / np.array(D["chain_linear_over_exact"]), extrapolate=True)           # exact column over the linear kernel (keeps the kernel's thin-limit offset)
        f_sat = PchipInterpolator(np.r_[0.0, ts], np.r_[1.0, D["chain_factor_saturation_only"]])
        f_ref = PchipInterpolator(np.r_[0.0, ts], np.r_[1.0, D["chain_factor_reflection_only"]])
        cur = LW["materials"][m]["curves"]
        f_lw = PchipInterpolator(np.r_[0.0, t_lw], np.r_[1.0, cur["slab"]["L_ratio"]])
        f_lw2 = PchipInterpolator(np.r_[0.0, t_lw], np.r_[1.0, cur["single_secant"]["L_ratio"]])
        f_H = PchipInterpolator(np.r_[0.0, t_lw], np.r_[1.0, cur["slab"]["H_ratio"]])
        f_I = PchipInterpolator(np.r_[0.0, t_lw], np.r_[1.0, cur["slab"]["I_ratio"]])
        one = lambda t: 1.0 + 0.0 * np.asarray(t, float)
        tmax = float(min(ts.max(), t_lw.max()))
        variants = {"exact_sw__slab_lw": (f_ex, f_lw), "chain_factors_sw__slab_lw": (f_ch, f_lw), "exact_sw__linear_lw": (f_ex, one),
                    "exact_sw_ref0p0075__slab_lw": (f_ex75, f_lw), "exact_sw_absolute__slab_lw": (f_abs, f_lw),
                    "linear_sw__slab_lw": (one, f_lw), "exact_sw__single_secant_lw": (f_ex, f_lw2), "chain_factors_sw__linear_lw": (f_ch, one)}

        def net(t, fs, fl):
            return Ksw * t * fs(t) + Klw * t * fl(t)

        V = {}
        for k, (fs, fl) in variants.items():
            sw = float(Ksw * t_dep * fs(t_dep)); lw = float(Klw * t_dep * fl(t_dep)); n_ = sw + lw
            lin_sw = Ksw * t_dep; lin_lw = Klw * t_dep
            h = lambda t: net(t, fs, fl) + F0
            if h(tmax) < 0:
                t_off = brentq(h, 1e-4, tmax); M_off = t_off / tpt
            else:
                t_off = None; M_off = None
            V[k] = dict(sw_W_m2=sw, lw_W_m2=lw, net_W_m2=n_, net_over_linear=n_ / (lin_sw + lin_lw),
                        sw_over_linear=sw / lin_sw, lw_over_linear=lw / lin_lw,
                        d_sw_W_m2=sw - lin_sw, d_lw_W_m2=lw - lin_lw,
                        d_sw_pct_of_linear_net=(sw - lin_sw) / abs(lin_sw + lin_lw) * 100, d_lw_pct_of_linear_net=(lw - lin_lw) / abs(lin_sw + lin_lw) * 100,
                        burden_offsetting_3p7_tg=M_off, tau_448_offsetting_3p7=t_off, burden_over_thin_slope_burden=(M_off / M_dep if M_off else None),
                        beyond_computed_range=(M_off is None))
        # the referee's hand formulas with the record's coefficients
        A_rbar = fcl["Ab_rbar_per_tau"]; c_sat = ft["saturation_coeff_per_tau"]
        hand = dict(coefficients=dict(K_sw=Ksw, K_lw=Klw, saturation_coeff=c_sat, Ab_rbar_per_tau_silica=A_rbar),
                    linear_saturation=Ksw * t_dep * (1 - c_sat * t_dep) / (1 - A_rbar * t_dep) + Klw * t_dep,
                    exponential_saturation=Ksw * t_dep * (-np.expm1(-2 * c_sat * t_dep) / (2 * c_sat * t_dep)) / (1 - A_rbar * t_dep) + Klw * t_dep,
                    note="the 0.8 and 0.077 coefficients are the silica global values of srf_geometry.json; applied to the other materials only for scale")
        # curve on a burden grid
        Mg = np.linspace(0.0, tmax / tpt, 81); tg = Mg * tpt
        curve = dict(burden_tg=Mg.tolist(), tau_448=tg.tolist(), linear_net=((Ksw + Klw) * tg).tolist(),
                     sw_exact=(Ksw * tg * f_ex(tg)).tolist(), sw_chain_factors=(Ksw * tg * f_ch(tg)).tolist(), lw_slab=(Klw * tg * f_lw(tg)).tolist(),
                     net_exact_sw_slab_lw=net(tg, f_ex, f_lw).tolist(), net_chain_sw_slab_lw=net(tg, f_ch, f_lw).tolist(),
                     sw_exact_factor=f_ex(tg).tolist(), sw_chain_factor=f_ch(tg).tolist(), lw_slab_factor=f_lw(tg).tolist(),
                     particle_lw_heating_factor=f_H(tg).tolist(), lw_instantaneous_factor=f_I(tg).tolist())
        # reach of the existing closure tests
        fd = UC["finite_depth"]["tau=0.1"]; bm = UC["by_material"]["tau=0.1"][m]
        reach = dict(tau_448_deployment=t_dep, operational_scene_closure_max_tau=0.10, idealised_closure_max_tau=0.15,
                     deployment_over_operational_max=t_dep / 0.10, deployment_over_idealised_max=t_dep / 0.15,
                     burden_at_operational_max_tg=0.10 / tpt, burden_at_idealised_max_tg=0.15 / tpt,
                     existing_record_at_tau_0p10=dict(
                         source="unmix_closure_scenes.json summary (60S-60N, four months)",
                         chain_full_over_exact_mean=fd["kernel_full_over_exact"]["global_by_material"][m],
                         chain_linear_over_exact_mean=fd["kernel_linear_over_exact"]["global_by_material"][m],
                         chain_full_over_exact_clear_mean=fd["kernel_full_over_exact_clear"]["global_by_material"][m],
                         chain_full_over_exact_cells_all_materials=fd["kernel_full_over_exact"]["cells"],
                         unmix_residual_pct={k: dict(mean=bm[k]["global"], cell_min=bm[k]["cells"]["min"], cell_max=bm[k]["cells"]["max"]) for k in ("none", "gray", "chain")}),
                     this_run_at_deployment_depth=dict(
                         source="ref6_finite_burden_sw.json summary (80S-80N and 60S-60N, four months)",
                         chain_full_over_exact_global=D["at_deployment"]["chain_full_over_exact"],
                         chain_linear_over_exact_global=D["at_deployment"]["chain_linear_over_exact"],
                         chain_factor_over_exact_factor_global=D["at_deployment"]["chain_full_factor_over_exact_factor"],
                         chain_full_over_exact_le60=B["le60"]["at_deployment"]["chain_full_over_exact"],
                         chain_full_over_exact_cells_le60=B["le60"]["at_deployment"]["chain_full_over_exact_cells"],
                         chain_full_over_exact_clear_le60=B["le60"]["at_deployment"]["chain_full_over_exact_clear"],
                         unmix_residual_pct_le60=B["le60"]["at_deployment"]["unmix_residual"],
                         unmix_residual_pct_global=D["at_deployment"]["unmix_residual"]))
        # the unmixing residual of the budget
        pk = EB["particle_known_composition"]; pmax = max(pk["per_material"].values()); pm = pk["per_material"][m]
        net_tau_sil = abs(ptg["silica"]["net_per_tau_spectral"])
        bias_rec_per_wm2 = ft["unmix_bias_per_wm2"] * 100                           # % of SW per W m-2 of silica net forcing
        dA_dep = abs(Ksw) * t_dep / (1361.0 / 4.0)                                   # the imprint of this material at its deployment depth (linear)
        bias_dep_formula = ft["dlnSRF_dA"] * dA_dep * 100                            # % of SW, with the silica log-derivative
        un = (D["at_deployment"]["unmix_residual"] or {})
        unmix = dict(
            record_value_pct_of_sw=EB["unmix_residual_per_wm2"]["value"],
            definition="error_budget.json combined.unmix_residual_per_wm2 = srf_geometry.json finite_tau_scalings_silica.unmix_bias_per_wm2 "
                       "(the bias of skipping the unmixing, % of SW per W m-2 of net forcing: dln|SRF|/dA of the silica global conversion from the "
                       "+-0.03 albedo sensitivity x the albedo imprint |K_SW| tau / (S0/4) of silica at the optical depth of 1 W m-2 of net) x the "
                       "largest monthly particle budget (the fractional error of r = Phi tau; alumina)",
            bias_if_skipped_pct_of_sw_per_wm2=bias_rec_per_wm2, dlnSRF_dA_silica=ft["dlnSRF_dA"], dA_per_wm2_silica=ft["dA_layer_per_wm2"],
            forcing_scale="1 W m-2 of global net forcing of silica: tau_448 = %.4f (%.2f Tg of silica)" % (1 / net_tau_sil, 1 / net_tau_sil / ptg["silica"]["tau449_per_tg"]),
            particle_budget_pct=dict(largest=pmax, this_material=pm),
            linear_scaling_to_3p7_pct_of_sw=EB["unmix_residual_per_wm2"]["value"] * F0,
            at_deployment_same_rule=dict(
                rule="dlnSRF_dA (silica) x |K_SW| tau_dep / (S0/4) of this material x particle budget",
                albedo_imprint=dA_dep, bias_if_skipped_pct_of_sw=bias_dep_formula,
                residual_pct_of_sw_largest_budget=bias_dep_formula * pmax / 100, residual_pct_of_sw_own_budget=bias_dep_formula * pm / 100),
            at_deployment_exact_columns=(None if not un else dict(
                rule="the exact columns of ref6_finite_burden_sw.json at the deployment depth: bias if the unmixing is skipped ('none', mean over "
                     "the sampled latitudes and months) x particle budget; and the residual the chain's own inverse leaves with an exact tau",
                bias_if_skipped_pct_of_sw=un["none"]["global_pct"],
                residual_pct_of_sw_largest_budget=abs(un["none"]["global_pct"]) * pmax / 100, residual_pct_of_sw_own_budget=abs(un["none"]["global_pct"]) * pm / 100,
                chain_inverse_residual_pct=dict(mean=un["chain"]["global_pct"], cell_min=un["chain"]["cell_min_pct"], cell_max=un["chain"]["cell_max_pct"]),
                gray_inverse_residual_pct=dict(mean=un["gray"]["global_pct"], cell_min=un["gray"]["cell_min_pct"], cell_max=un["gray"]["cell_max_pct"]))))
        R["materials"][m] = dict(thin=dict(K_sw_per_tau=Ksw, K_lw_per_tau=Klw, net_per_tg=g["net_per_tg_spectral"], tau448_per_tg=tpt),
                                 thin_slope_deployment=dict(burden_tg=M_dep, tau_448=t_dep), tau_max_computed=tmax,
                                 at_thin_slope_deployment_burden=V, referee_hand_formulas_W_m2=hand,
                                 factors_at_deployment=dict(sw_exact=float(f_ex(t_dep)), sw_chain_full=float(f_ch(t_dep)), sw_chain_saturation_only=float(f_sat(t_dep)),
                                                            sw_chain_reflection_only=float(f_ref(t_dep)), sw_exact_ref0p0075=float(f_ex75(t_dep)), sw_exact_over_linear_kernel=float(f_abs(t_dep)),
                                                            sw_exact_le60=B["le60"]["at_deployment"]["exact_factor"], sw_chain_full_le60=B["le60"]["at_deployment"]["chain_factor_full"],
                                                            sw_exact_clear_state=D["at_deployment"]["exact_factor_clear"], lw_slab=float(f_lw(t_dep)), lw_single_secant=float(f_lw2(t_dep)),
                                                            lw_instantaneous_slab=float(f_I(t_dep)), particle_lw_heating_slab=float(f_H(t_dep))),
                                 lw_band_peak=LW["materials"][m]["band_peak"], closure_reach=reach, unmixing_residual=unmix, curve=curve)
        a = V["exact_sw__slab_lw"]; c = V["chain_factors_sw__slab_lw"]
        print(f"\n{m}: thin-slope deployment {M_dep:.2f} Tg, tau {t_dep:.4f}")
        for k, v in V.items():
            mo = f"{v['burden_offsetting_3p7_tg']:.1f} Tg (x{v['burden_over_thin_slope_burden']:.3f})" if v["burden_offsetting_3p7_tg"] else "beyond range"
            print(f"  {k:30s} net {v['net_W_m2']:+.3f} ({v['net_over_linear']:.3f} of linear)  SW x{v['sw_over_linear']:.4f} ({v['d_sw_W_m2']:+.3f})  "
                  f"LW x{v['lw_over_linear']:.4f} ({v['d_lw_W_m2']:+.3f})  offsets 3.7 at {mo}")
        print(f"  hand formulas: linear saturation {hand['linear_saturation']:+.3f}, exponential {hand['exponential_saturation']:+.3f}")
        print(f"  closure reach: tau_dep / 0.10 = {reach['deployment_over_operational_max']:.2f}, / 0.15 = {reach['deployment_over_idealised_max']:.2f}; "
              f"chain/exact at 0.10 (record) {reach['existing_record_at_tau_0p10']['chain_full_over_exact_mean']:.3f}, at deployment (this run) "
              f"{reach['this_run_at_deployment_depth']['chain_full_over_exact_global']:.3f}")
        print(f"  unmixing: record {unmix['record_value_pct_of_sw']:.5f} %, x3.7 {unmix['linear_scaling_to_3p7_pct_of_sw']:.4f} %, same rule at deployment "
              f"{unmix['at_deployment_same_rule']['residual_pct_of_sw_largest_budget']:.4f} % (bias if skipped {bias_dep_formula:.2f} %)"
              + ("" if not un else f"; exact columns: bias if skipped {un['none']['global_pct']:.2f} %, x budget {abs(un['none']['global_pct']) * pmax / 100:.4f} %, "
                 f"chain inverse residual {un['chain']['global_pct']:+.3f} % (cells {un['chain']['cell_min_pct']:+.2f} to {un['chain']['cell_max_pct']:+.2f})"))
    try:
        R["config"] = __import__("paper2_config").record_meta()
    except Exception:
        pass
    (REC / "ref6_finite_burden.json").write_text(json.dumps(R, indent=1))
    print("\nwrote", REC / "ref6_finite_burden.json")


if __name__ == "__main__":
    main()
