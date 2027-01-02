"""paper2_ref6_global_benchmark.py -- referee report 6, comment 7 (and T5, and the counts of comment 1 from the records).

(1) The global-scene benchmark of paper2_product_uncertainty.py (product_uncertainty.json; the lower panel of Table D1 and the
    product rows of the budget table) recomputed with the LOCAL definition of Table D1.  The published benchmark is the spread
    of F_hat / F - 1 with F the net of EACH state ('F_net' 'std'); the local panel is the spread of the absolute error
    F_hat - F over the net of the injected size distribution.  The experiment is a copy of paper2_product_uncertainty.main
    with the same random-number sequence (seed 48, 400 draws, the seven cases in order), so that the published statistic is
    reproduced and the local-definition statistic is evaluated on the same draws.  Reported separately: one standard
    deviation, twice the standard deviation, and half of the central 95 % range (2.5-97.5 percentiles).
    Totals: random terms in quadrature as in the published record; 'climatology_only' of the published global benchmark
    adds the global albedo term AND the local monthly interannual albedo term (error_budget.json combined
    'albedo_local_monthly'); the total without that local term is given alongside.
(2) T5: the range over the 63 states of the global ratio of longwave to shortwave magnitude (from product_uncertainty.json and
    recomputed here).
(3) Comment 1, from product_uncertainty_local.json: the number of occupied cells meeting 10 % with albedo climatology and 5 %
    with concurrent radiometry, and the cells in which some particle state has a net warming.
(4) Comment 1: the global annual instantaneous forcing per Tg (shortwave plus the instantaneous longwave term I, no adjustment)
    from lw_full_column.json.

Output: outputs/paper2/ref6_global_benchmark.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
sys.path.insert(0, str(_THIS.parent.parent)); sys.path.insert(0, str(_THIS.parent))
import paper2_ref6_common as C

OUT = C.OUT
N_MC = 400


def main() -> None:
    from scipy.interpolate import RegularGridInterpolator
    pu = C.load("pu", "paper2_product_uncertainty.py"); mb, ea, CH, ERR, stats = pu.mb, pu.ea, pu.CH, pu.ERR, pu.stats
    J = C.J
    rng = np.random.default_rng(48)
    M = J("srf_master_full.json"); A4 = J("block_a_calibrated.json")["A4"]; g = J("srf_geometry.json"); B = J("error_budget.json")
    G = J("product_uncertainty.json"); ptg = g["per_tg"]; comb = B["combined"]
    assert G["n_mc"] == N_MC
    blockA = C.load("blocka", "paper2_block_a_calibrated.py"); lw = C.load("srflw", "analyze_srf_lw.py"); airs = C.load("airs", "paper2_airs_lw_scene.py")
    tab_s = ea.build_tables("sulfate"); tab_c = blockA.build_tables_range("sulfate", blockA.COARSE_RAD_RANGE_M, blockA.COARSE_N_RAD, "coarse")
    cal = blockA.two_component_spectrum(tab_s, tab_c, blockA.CAL_QUIET)
    s_b = np.array([ea.k_ext_at(cal, c) / ea.k_ext_at(cal, pu.ANCHOR) for c in CH])
    lam = C.lam_grid(lw); lat = np.arange(-89.5, 90, 1.0); U = airs.scene_U_toa(lam, lat, "all"); wl = np.cos(np.deg2rad(lat))
    U_g = np.nansum(U * wl[:, None], axis=0) / wl.sum()
    rc = C.r_cache()
    n_month = G["sampling"]["per_band_month_within_60deg"]["median"]
    R = dict(note=__doc__.split("Output:")[0].strip(), n_mc=N_MC, seed=48, materials={})

    for m in C.MATS:
        tab = ea.build_tables(m)
        pts = [p for p in M["points"] if p["material"] == m]
        env_p = [p for p in pts if p["family"] == "envelope"]
        i_nom = next(i for i, p in enumerate(pts) if p["family"] == "coag" and p["N"] == 1.0 and abs(p["sigma"] - ea.NOMINAL_SIGMA) < 1e-9)
        nom = pts[i_nom]
        w_t = np.trapezoid(rc[f"{m}|truth"] * U_g[None, :], lam, axis=1); w_f = np.trapezoid(rc[f"{m}|fam"] * U_g[None, :], lam, axis=1)
        w_nom = float(w_t[i_nom])
        lw_t = ptg[m]["lw_per_tau"] * w_t / w_nom
        rr = np.array(sorted({p["rmed_nm"] for p in env_p})); sg = np.array(sorted({p["sigma"] for p in env_p}))
        grid = lambda key: np.array([[next(p[key] for p in env_p if p["rmed_nm"] == a and p["sigma"] == b) for b in sg] for a in rr])
        itp_sc = RegularGridInterpolator((np.log(rr), sg), grid("scene_part"), bounds_error=False, fill_value=None)
        fam = mb._family(tab, C.FAM_RMED, C.FAM_SIGMA)
        xy = np.stack([np.log(np.clip(fam["rmed"], rr[0], rr[-1])), np.clip(fam["sigma"], sg[0], sg[-1])], axis=1)
        c0 = nom["srf_sw_glob"] / (nom["scene_part"] * nom["phi"])
        f_sw = c0 * fam["q"] * itp_sc(xy); f_lw = ptg[m]["lw_per_tau"] * w_f / w_nom
        fq = {"sw": f_sw, "net": f_sw + f_lw, "phi": fam["q"]}
        ka = np.array([p["k_ext_channels"]["448"] for p in pts])
        a_true = np.stack([np.array([p["k_ext_channels"][f"{c:.0f}"] for p in pts]) / ka for c in CH], axis=1)
        truth = {"sw": np.array([p["srf_sw_glob"] for p in pts]), "phi": np.array([p["phi"] for p in pts])}
        truth["net"] = truth["sw"] + lw_t
        tau_tg = A4["tau449_per_tg"][m]; dtau_b = A4["dtau449_per_sounding"][m]; dep = blockA.DEPLOYMENT_TG[m]
        S_fam = np.stack([fam["s"][c] for c in CH[1:]], axis=1)

        def est_all(q, s_obs, Cinv):
            d = S_fam[None, :, :] - s_obs[:, None, :]
            chi2 = np.einsum("nij,jk,nik->ni", d, Cinv, d)
            w = np.exp(-0.5 * (chi2 - chi2.min(axis=1, keepdims=True))); w /= w.sum(axis=1, keepdims=True)
            return w @ q

        def run(level, burden_tg, partition, n_avg=1.0):
            errs = ERR["monthly" if level == "noisefree" else level]; Cm = mb._cov(CH, errs); Cinv = np.linalg.inv(Cm)
            sig = np.array([errs[c] for c in CH]) * (0.0 if level == "noisefree" else 1.0); tau = (burden_tg or 1.0) * tau_tg
            sb = (dtau_b / np.sqrt(n_avg)) / tau if partition else 0.0
            rel = {"sw": [], "net": []}; ab = {"sw": [], "net": []}
            for i in range(len(pts)):
                eps = rng.normal(size=(N_MC, 3)) * sig[None, :]; db = rng.normal(size=N_MC) * sb
                a_obs = np.clip(a_true[i][None, :] * (1 + eps) + db[:, None] * s_b[None, :], 1e-6, None)
                amp = a_obs[:, 0] / a_true[i, 0]; s_obs = np.log(a_obs[:, 1:] / a_obs[:, :1])
                ks = est_all(fq["sw"], s_obs, Cinv) / truth["sw"][i]
                kn = est_all(fq["net"], s_obs, Cinv) / truth["net"][i]
                _ = est_all(fq["phi"], s_obs, Cinv)
                for k, kk in (("sw", ks), ("net", kn)):
                    rel[k].append(kk * amp - 1); ab[k].append((kk * amp - 1) * truth[k][i])
            o = {}
            for k in ("sw", "net"):
                r = stats(np.array(rel[k])); a = np.array(ab[k]) / abs(truth[k][i_nom])            # absolute error over the nominal
                s = stats(a)
                o[k] = dict(published_definition=dict(rule="F_hat / F - 1 with F of each state, per cent", bias=r["bias_mean"], std=r["std"], two_std=2 * r["std"],
                                                      half_width_95=r["half_width_95"], half_width_68=r["half_width_68"], rms=r["rms"]),
                            local_definition=dict(rule="(F_hat - F) over |F of the injected size distribution|, per cent", bias=s["bias_mean"], std=s["std"],
                                                  two_std=2 * s["std"], half_width_95=s["half_width_95"], half_width_68=s["half_width_68"], rms=s["rms"]))
            return o

        cases = [("sounding, no partition error", "sounding", None, False, 1.0), ("sounding, 1 Tg", "sounding", 1.0, True, 1.0),
                 ("sounding, deployment", "sounding", dep, True, 1.0), ("monthly, no partition error", "monthly", None, False, 1.0),
                 ("noise-free", "noisefree", None, False, 1.0), ("monthly, 1 Tg", "monthly", 1.0, True, n_month), ("monthly, deployment", "monthly", dep, True, n_month)]
        Rm = dict(cases={})
        for nm, lev, bur, part, n_avg in cases:
            Rm["cases"][nm] = run(lev, bur, part, n_avg)
        chk = max(abs(Rm["cases"][nm]["net"]["published_definition"]["std"] - G["materials"][m]["cases"][nm]["F_net"]["std"]) for nm, *_ in cases)
        Rm["reproduction_of_published_record_max_abs_difference_of_F_net_std_pct_points"] = float(chk)
        f = abs(ptg[m]["sw_per_tg_spectral"]) / abs(ptg[m]["net_per_tg_spectral"])
        Rm["sw_over_net"] = f; Rm["sw_over_net_nominal_here"] = float(abs(truth["sw"][i_nom]) / abs(truth["net"][i_nom]))
        scen = dict(climatology_only=[comb["albedo_global"]["value"], comb["albedo_local_monthly"]],
                    climatology_without_local_interannual_term=[comb["albedo_global"]["value"]],
                    with_concurrent_radiometry=[comb["albedo_global"]["value"], comb["unmix_residual_per_wm2"]["value"]])
        tot = {}
        for case, lab in (("monthly, deployment", "deployment"), ("monthly, 1 Tg", "at_1tg")):
            tot[lab] = {}
            for dn in ("published_definition", "local_definition"):
                e = Rm["cases"][case]["net"][dn]
                tot[lab][dn] = {}
                for p, ex in scen.items():
                    sc2 = float(np.sum(np.square(np.array(ex) * f)))
                    tot[lab][dn][p] = dict(std_total=float(np.sqrt(e["std"] ** 2 + sc2)), two_std_total=float(2 * np.sqrt(e["std"] ** 2 + sc2)),
                                           particle_half_width_95_with_scene_terms_at_1p96_sigma=float(np.sqrt(e["half_width_95"] ** 2 + 1.96 ** 2 * sc2)),
                                           rms_total=float(np.sqrt(e["std"] ** 2 + e["bias"] ** 2 + sc2)))
            for p in ("climatology_only", "with_concurrent_radiometry"):
                tot[lab]["published_record_of_net_" + p] = G["budget"]["totals"][p][lab][m]["of_net"]
        Rm["totals_of_net_pct"] = tot
        Rm["scene_terms_pct_of_sw"] = dict(albedo_global=comb["albedo_global"]["value"], albedo_local_monthly_interannual=comb["albedo_local_monthly"],
                                           unmix_residual=comb["unmix_residual_per_wm2"]["value"])
        # T5
        ratio = -lw_t / truth["sw"]
        Rm["lw_over_sw_global_range_over_states"] = dict(here=[float(ratio.min()), float(ratio.max())], record=G["materials"][m]["lw_over_sw_range_over_states"])
        R["materials"][m] = Rm
        d = Rm["cases"]["monthly, deployment"]["net"]; t = tot["deployment"]
        print(f"{m:9s} reproduction {chk:.1e} | particle, deployment: published std {d['published_definition']['std']:.2f} hw95 {d['published_definition']['half_width_95']:.2f} | "
              f"local std {d['local_definition']['std']:.2f} 2std {d['local_definition']['two_std']:.2f} hw95 {d['local_definition']['half_width_95']:.2f} | totals clim "
              f"{t['published_definition']['climatology_only']['std_total']:.2f} -> {t['local_definition']['climatology_only']['std_total']:.2f} "
              f"(no local term {t['local_definition']['climatology_without_local_interannual_term']['std_total']:.2f}) radiometry "
              f"{t['published_definition']['with_concurrent_radiometry']['std_total']:.2f} -> {t['local_definition']['with_concurrent_radiometry']['std_total']:.2f} | "
              f"noise-free {Rm['cases']['noise-free']['net']['published_definition']['std']:.2f} -> {Rm['cases']['noise-free']['net']['local_definition']['std']:.2f} | LW/SW {ratio.min():.3f}-{ratio.max():.3f}", flush=True)

    # ---- comment 1 from the records
    L = J("product_uncertainty_local.json"); F = J("lw_full_column.json")
    cnt = {}
    for m in C.MATS:
        cs = {k: c for k, c in L["materials"][m]["cells"].items() if not c.get("no_product")}
        v = lambda p: np.array([c["deployment"]["totals"][p]["abs_over_abs_net_nominal_pct"] for c in cs.values()])
        warm = [k for k, c in cs.items() if c["n_states_net_warming"] > 0]
        warm_all = [k for k, c in L["materials"][m]["cells"].items() if c["n_states_net_warming"] > 0]
        cnt[m] = dict(n_cells_with_product=len(cs), within_10pct_climatology=int(np.sum(v("climatology_only") <= 10.0)),
                      within_5pct_radiometry=int(np.sum(v("with_concurrent_radiometry") <= 5.0)),
                      cells_with_a_warming_state_occupied=warm, n_cells_with_a_warming_state_occupied=len(warm),
                      n_cells_with_a_warming_state_all_48=len(warm_all))
        print(m, {k: v_ for k, v_ in cnt[m].items() if not isinstance(v_, list)})
    R["local_record_counts"] = dict(rule="product_uncertainty_local.json, deployment, total one standard deviation over |nominal net| (Table D1)", **cnt)
    irf = {}
    for m in C.MATS:
        p = F["states"][m]["per_tg"]
        irf[m] = dict(sw_per_tg=p["sw"], I_top_per_tg=p["I_top"], irf_net_per_tg=p["sw"] + p["I_top"], adjusted_net_per_tg=p["net_full"],
                      irf_over_adjusted=(p["sw"] + p["I_top"]) / p["net_full"])
        print(f"{m:9s} global IRF {irf[m]['irf_net_per_tg']:+.4f}  adjusted {p['net_full']:+.4f} W m-2 per Tg")
    R["global_instantaneous_forcing"] = dict(rule="lw_full_column.json per_tg: sw + I_top (annual, global, observed scene), W m-2 per Tg", **irf)
    R["config"] = __import__("paper2_config").record_meta()
    json.dump(R, open(OUT / "ref6_global_benchmark.json", "w"), indent=1, default=float); print("wrote", OUT / "ref6_global_benchmark.json")


if __name__ == "__main__":
    main()
