"""paper2_product_uncertainty.py -- round 48 (referee report 1, comments 1, 2, 8, T1): the uncertainty of the delivered product
by a joint synthetic retrieval-to-product experiment, and the budget of the conversion with every term classified.

Estimand.  The forcing of the injected component, F = K(colours, scene, material) x tau_inj(448 nm), with K the global annual
conversion per unit optical depth at the anchor (shortwave K_SW, and net K_net = K_SW + K_LW), as (a) a zonal monthly mean and
(b) a single sounding.  The scene is held at its climatology here (the scene terms are listed separately in 'budget').

Experiment (per material, composition known).
  truth population   ONE joint population of particle states: the exactly computed points of srf_master_full.json, the
                     coagulation family (N-mers of the injected PSD over the width bracket) AND the single-lognormal envelope,
                     pooled and equally weighted.  The two families are overlapping descriptions of the particle state; they
                     are not added in quadrature.
  measurement        the three channels 448, 756, 1544 nm.  alpha_obs(c) = alpha_inj(c) (1 + eps_c) + delta_b s_b(c), with eps_c
                     independent Gaussian per channel (single sounding: 4, 3, 9 %; monthly: 1 % per channel) and delta_b the error
                     of the background partition: a residual of the calibrated quiet sulfate background (its spectral shape s_b,
                     unit at the anchor) with the standard deviation of the Part-1 mass error of the material expressed as optical
                     depth at the anchor (sigma_M tau_per_tg; block A4 'dtau449_per_sounding').  For the monthly mean delta_b is
                     divided by sqrt(N) with N the number of soundings per 10-degree band and month of the ISS-like orbit.
  estimator          that of analyze_multiband_conditioning.py 'budget_conditioning' (K3): the posterior mean of the conversion
                     over the single-lognormal reference family of the composition, weights exp(-chi2/2) from the two log
                     ratios to the anchor with the covariance of the channel errors (common anchor error included).
  amplitude          tau_hat = alpha_obs(448)/alpha_inj(448) tau_inj: the SAME noisy anchor measurement that enters the colours,
                     so the amplitude/colour covariance is carried.
  product            F_hat / F - 1 = (K_hat / K)(tau_hat / tau) - 1, signed.

The longwave part of K_net per state: the adopted longwave term of the injected PSD (srf_geometry.json per_tg lw_per_tau) scaled
by the absorption per unit anchor extinction of the state against the observed global spectrum (analyze_srf_lw.lw_abs_ratio,
AIRS all-sky scene), interpolated over the envelope points for the reference family.

Assumptions stated plainly (see the record 'assumptions'): the Part-1 mass error is taken WHOLLY as a partition error and added to
the channel noise, which double counts the share of it that is channel noise (conservative); the covariance between the Part-1
mass error and the colours inside the Part-1 retrieval is not available in the records and is represented only through the
spectral shape of the residual background; the population weights are uniform over the stored states.

Outputs: outputs/paper2/product_uncertainty.json
Usage:   python scripts/paper2_product_uncertainty.py [--n-mc 400]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
sys.path.insert(0, str(_PARENT)); sys.path.insert(0, str(_THIS.parent))
OUT = _PARENT / "outputs" / "paper2"


def _load(name, fn):
    sp = importlib.util.spec_from_file_location(name, _THIS.parent / fn)
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m


mb = _load("mbc", "analyze_multiband_conditioning.py")
ea = mb.ext2alb
ANCHOR = ea.ANCHOR_NM
CH = [448.0, 756.0, 1544.0]
MATS = list(ea.SAI_MATERIALS)
ERR = mb.ERR_LEVELS
J = lambda n: json.load(open(OUT / n))


def stats(x) -> dict:
    x = np.asarray(x, float) * 100.0
    p = np.percentile(x, [2.5, 16, 50, 84, 97.5])
    return dict(bias_mean=float(x.mean()), std=float(x.std()), median=float(p[2]), p16=float(p[1]), p84=float(p[3]),
                p2p5=float(p[0]), p97p5=float(p[4]), half_width_68=float(0.5 * (p[3] - p[1])), half_width_95=float(0.5 * (p[4] - p[0])),
                median_abs=float(np.median(np.abs(x))), rms=float(np.sqrt(np.mean(x ** 2))))


def soundings_per_band_month() -> dict:
    """Soundings per 10-degree latitude band and month, ISS-like orbit of Part 1 (sage3.sai_2d.simulate_occultation_latitudes)."""
    from sage3.sai_2d import simulate_occultation_latitudes
    ev = simulate_occultation_latitudes(mission_days=365.0)
    lat = np.asarray(ev.lat_deg); day = np.asarray(ev.day)
    edges = np.arange(-90, 91, 10); mon = np.minimum((day / (365.0 / 12)).astype(int), 11)
    cnt = np.array([[np.sum((lat >= lo) & (lat < lo + 10) & (mon == k)) for k in range(12)] for lo in edges[:-1]])
    band = {f"{lo:+d}..{lo + 10:+d}": dict(per_year=int(c.sum()), per_month_median=float(np.median(c)), per_month_min=int(c.min()),
                                           months_without_sounding=int(np.sum(c == 0))) for lo, c in zip(edges[:-1], cnt)}
    in60 = cnt[3:15]                                             # the twelve bands within 60 degrees
    foot = np.asarray(ev.footprint_half_deg)
    return dict(rule="ISS-like orbit (51.6 deg, 420 km), one year, tangent altitude 20 km; counts per 10-degree band and calendar month",
                events_per_year=int(len(lat)), events_per_day=float(len(lat) / 365.0), lat_min=float(lat.min()), lat_max=float(lat.max()),
                within_20deg_per_year=int(np.sum(np.abs(lat) < 20)), bands=band,
                per_band_month_within_60deg=dict(median=float(np.median(in60)), p10=float(np.percentile(in60, 10)), min=int(in60.min()),
                                                 max=int(in60.max()), empty_band_months=int(np.sum(in60 == 0)), n_band_months=int(in60.size)),
                per_band_month_within_40deg=dict(median=float(np.median(cnt[5:13])), min=int(cnt[5:13].min()),
                                                 empty_band_months=int(np.sum(cnt[5:13] == 0))),
                footprint_half_width_deg_lat=dict(median=float(np.median(foot)), max=float(foot.max()),
                                                  rule="half-length of the limb chord through the 20-24 km layer projected on the meridian"),
                limb_chord_km=dict(rule="2 sqrt(2 R dz): chord through a shell of thickness dz at its tangent altitude",
                                   dz_0p5_km=float(2 * np.sqrt(2 * 6371.0 * 0.5)), dz_1_km=float(2 * np.sqrt(2 * 6371.0 * 1.0)),
                                   dz_4_km=float(2 * np.sqrt(2 * 6371.0 * 4.0))),
                zonal_circumference_km_at=dict(eq=float(2 * np.pi * 6371.0), lat40=float(2 * np.pi * 6371.0 * np.cos(np.deg2rad(40))),
                                               lat60=float(2 * np.pi * 6371.0 * np.cos(np.deg2rad(60)))))


_STRUCT_SNIPPET = """
import json, importlib.util
sp = importlib.util.spec_from_file_location('ea', r'%s'); ea = importlib.util.module_from_spec(sp); sp.loader.exec_module(ea)
o = {}
for m in ('calcite', 'dolomite', 'alumina'):
    s = ea.psd_spectra(ea.build_tables(m), ea.NOMINAL_RMED_NM, ea.NOMINAL_SIGMA); k = lambda c: ea.k_ext_at(s, c)
    o[m] = dict(phi=ea.solar_upscatter_per_tau(s, ea.ANCHOR_NM), k448=k(448.0), r756=k(756.0) / k(448.0), r1544=k(1544.0) / k(448.0))
print('JSON' + json.dumps(o))
"""


def structural_optics() -> dict:
    """A labelled bracket of the optics: the index convention of the uniaxial crystals (two subprocesses, the adopted and the ray-mean)."""
    import os, subprocess
    def one(env):
        out = subprocess.run([sys.executable, "-c", _STRUCT_SNIPPET % str(_THIS.parent / "analyze_extinction_to_albedo.py")],
                             capture_output=True, text=True, env={**os.environ, **env}, cwd=str(_PARENT)).stdout
        return json.loads(next(l for l in out.splitlines() if l.startswith("JSON"))[4:])
    a, b = one({}), one({"UNIAXIAL_CONVENTION": "raymean"})
    return dict(cls="sensitivity bracket (labelled; not in any total)",
                rule="injected PSD; the adopted mean-polarizability index of the uniaxial crystals against the ordinary/extraordinary ray-mean "
                     "index (env UNIAXIAL_CONVENTION=raymean); per cent change of Phi, of the anchor extinction, and of the two colour ratios",
                uniaxial_convention={m: {k: (b[m][k] / a[m][k] - 1) * 100 for k in a[m]} for m in a},
                not_computed=["non-spherical aggregate shape (aggregates are volume-equivalent spheres)", "coatings", "solar-absorbing impurities",
                              "uncertainty of the optical constants of silica and alumina"])


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--n-mc", type=int, default=400)
    ap.add_argument("--structural-only", action="store_true", help="recompute only the structural-optics block of the stored record")
    args = ap.parse_args()
    if args.structural_only:
        R = J("product_uncertainty.json"); R["budget"]["structural optics"] = structural_optics()
        json.dump(R, open(OUT / "product_uncertainty.json", "w"), indent=1, default=float); print("structural block updated"); return
    rng = np.random.default_rng(48)
    from scipy.interpolate import RegularGridInterpolator
    M = J("srf_master_full.json"); A = J("block_a_calibrated.json"); g = J("srf_geometry.json"); B = J("error_budget.json")
    A4 = A["A4"]; ptg = g["per_tg"]
    blockA = _load("blocka", "paper2_block_a_calibrated.py")
    lw = _load("srflw", "analyze_srf_lw.py"); airs = _load("airs", "paper2_airs_lw_scene.py")

    # ---- the residual-background spectral shape (calibrated quiet two-component sulfate) at the three channels, unit at the anchor
    tab_s = ea.build_tables("sulfate"); tab_c = blockA.build_tables_range("sulfate", blockA.COARSE_RAD_RANGE_M, blockA.COARSE_N_RAD, "coarse")
    cal = blockA.two_component_spectrum(tab_s, tab_c, blockA.CAL_QUIET)
    s_b = np.array([ea.k_ext_at(cal, c) / ea.k_ext_at(cal, ANCHOR) for c in CH])

    # ---- longwave weight: absorption per unit anchor extinction against the observed global all-sky spectrum
    lam = np.geomspace(lw.LAM_LW_UM[0] * 1e-6, lw.LAM_LW_UM[1] * 1e-6, lw.N_LAM_LW)
    lat = np.arange(-89.5, 90, 1.0); U = airs.scene_U_toa(lam, lat, "all"); wl = np.cos(np.deg2rad(lat))
    U_g = np.nansum(U * wl[:, None], axis=0) / wl.sum()
    lw_w = lambda mat, rm, sg: float(np.trapezoid(lw.lw_abs_ratio(mat, [(rm, sg, 1.0)], lam) * U_g, lam))

    N_s = soundings_per_band_month()
    n_month = N_s["per_band_month_within_60deg"]["median"]
    R = dict(note=__doc__.split("Outputs:")[0].strip(), n_mc=args.n_mc, channels_nm=CH,
             error_levels={k: {f"{c:.0f}": e for c, e in v.items()} for k, v in ERR.items()},
             coverage="std = one standard deviation; half_width_68 = half of the 16-84 percentile range; half_width_95 = half of the "
                      "2.5-97.5 percentile range; all per cent of the true value, over the truth population and the noise draws",
             assumptions=["the Part-1 mass error is taken wholly as a background-partition error and added to the channel noise "
                          "(double counts the share of it that is channel noise; conservative)",
                          "the covariance between the Part-1 mass error and the colours inside the Part-1 retrieval is not in the records; "
                          "it is represented through the spectral shape of the residual background only",
                          "uniform weights over the stored particle states (63 per material: 36 coagulation, 27 envelope)",
                          "the scene is held at its climatology; the scene terms are in 'budget'",
                          "monthly level: 1 % per channel (the convention of the paper) and the partition error divided by sqrt(N), "
                          f"N = {n_month:.0f} soundings per 10-degree band and month (median within 60 degrees)"],
             sampling=N_s, materials={})

    for m in MATS:
        tab = ea.build_tables(m)
        pts = [p for p in M["points"] if p["material"] == m]
        env_p = [p for p in pts if p["family"] == "envelope"]
        nom = next(p for p in pts if p["family"] == "coag" and p["N"] == 1.0 and abs(p["sigma"] - ea.NOMINAL_SIGMA) < 1e-9)
        # longwave scaling of every truth state, and its interpolant over the envelope grid for the family
        w_nom = lw_w(m, nom["rmed_nm"], nom["sigma"])
        for p in pts:
            p["_lw"] = ptg[m]["lw_per_tau"] * lw_w(m, p["rmed_nm"], p["sigma"]) / w_nom          # W m-2 per unit tau(448), positive
        rr = np.array(sorted({p["rmed_nm"] for p in env_p})); sg = np.array(sorted({p["sigma"] for p in env_p}))
        grid = lambda key: np.array([[next(p[key] for p in env_p if p["rmed_nm"] == a and p["sigma"] == b) for b in sg] for a in rr])
        itp_sc = RegularGridInterpolator((np.log(rr), sg), grid("scene_part"), bounds_error=False, fill_value=None)
        itp_lw = RegularGridInterpolator((np.log(rr), sg), grid("_lw"), bounds_error=False, fill_value=None)
        fam = mb._family(tab, np.geomspace(80.0, 800.0, 41), np.linspace(1.05, 1.60, 12))
        xy = np.stack([np.log(np.clip(fam["rmed"], rr[0], rr[-1])), np.clip(fam["sigma"], sg[0], sg[-1])], axis=1)
        c0 = nom["srf_sw_glob"] / (nom["scene_part"] * nom["phi"])                               # -S0
        f_sw = c0 * fam["q"] * itp_sc(xy)
        # the longwave term of every family member computed directly (no interpolation: with three width nodes an interpolant
        # of the absorption per unit extinction would add an error of its own to the net)
        f_lw = np.array([ptg[m]["lw_per_tau"] * lw_w(m, a, b) / w_nom for a, b in zip(fam["rmed"], fam["sigma"])])
        f_lw_itp = itp_lw(xy)
        fams = {"sw": dict(s=fam["s"], q=f_sw), "net": dict(s=fam["s"], q=f_sw + f_lw), "phi": dict(s=fam["s"], q=fam["q"])}
        ka = np.array([p["k_ext_channels"]["448"] for p in pts])
        a_true = np.stack([np.array([p["k_ext_channels"][f"{c:.0f}"] for p in pts]) / ka for c in CH], axis=1)   # (state, channel), unit anchor
        truth = {"sw": np.array([p["srf_sw_glob"] for p in pts]), "phi": np.array([p["phi"] for p in pts])}
        truth["net"] = truth["sw"] + np.array([p["_lw"] for p in pts])
        is_coag = np.array([p["family"] == "coag" for p in pts])

        tau_tg = A4["tau449_per_tg"][m]; dtau_b = A4["dtau449_per_sounding"][m]
        dep = blockA.DEPLOYMENT_TG[m]
        S_fam = np.stack([fam["s"][c] for c in CH[1:]], axis=1)

        def est_all(q, s_obs, Cinv):
            """mb._estimate for many observations at once (same weights and posterior mean)."""
            d = S_fam[None, :, :] - s_obs[:, None, :]
            chi2 = np.einsum("nij,jk,nik->ni", d, Cinv, d)
            w = np.exp(-0.5 * (chi2 - chi2.min(axis=1, keepdims=True))); w /= w.sum(axis=1, keepdims=True)
            return w @ q
        _t = np.array([[-1.9, -1.4], [-0.3, -1.0]]); _Ci = np.linalg.inv(mb._cov(CH, ERR["monthly"]))
        assert np.allclose(est_all(fams["sw"]["q"], _t, _Ci), [mb._estimate(fams["sw"], CH, t, _Ci)[0] for t in _t], rtol=1e-12)
        Rm = dict(n_states=len(pts), lw_family_interpolation_error_pct=dict(
                      rule="the directly computed longwave term of the family members against its interpolant over the 27 envelope points (not used)",
                      max_abs=float(np.max(np.abs(f_lw_itp / f_lw - 1)) * 100), median_abs=float(np.median(np.abs(f_lw_itp / f_lw - 1)) * 100)), n_coagulation=int(is_coag.sum()), n_envelope=int((~is_coag).sum()),
                  sw_over_net_nominal=float(abs(nom["srf_sw_glob"]) / abs(nom["srf_sw_glob"] + nom["_lw"])),
                  lw_over_sw_range_over_states=[float(np.min(-(truth["net"] - truth["sw"]) / truth["sw"])), float(np.max(-(truth["net"] - truth["sw"]) / truth["sw"]))],
                  sigma_M_per_sounding_tg=A4["sigma_M_per_sounding_tg"][m], deployment_burden_tg=dep, cases={})

        def run(level, burden_tg, partition, n_avg=1.0):
            errs = ERR["monthly" if level == "noisefree" else level]; C = mb._cov(CH, errs); Cinv = np.linalg.inv(C)
            sig = np.array([errs[c] for c in CH]) * (0.0 if level == "noisefree" else 1.0); tau = (burden_tg or 1.0) * tau_tg
            sb = (dtau_b / np.sqrt(n_avg)) / tau if partition else 0.0                           # residual background over the injected anchor extinction
            out = {k: [] for k in ("K_sw", "K_net", "F_sw", "F_net", "amp", "Phi")}
            for i in range(len(pts)):
                eps = rng.normal(size=(args.n_mc, 3)) * sig[None, :]; db = rng.normal(size=args.n_mc) * sb
                a_obs = a_true[i][None, :] * (1 + eps) + db[:, None] * s_b[None, :]
                a_obs = np.clip(a_obs, 1e-6, None)
                amp = a_obs[:, 0] / a_true[i, 0]
                s_obs = np.log(a_obs[:, 1:] / a_obs[:, :1])
                ks = est_all(fams["sw"]["q"], s_obs, Cinv) / truth["sw"][i]
                kn = est_all(fams["net"]["q"], s_obs, Cinv) / truth["net"][i]
                kp = est_all(fams["phi"]["q"], s_obs, Cinv) / truth["phi"][i]
                out["K_sw"].append(ks - 1); out["K_net"].append(kn - 1); out["Phi"].append(kp - 1)
                out["F_sw"].append(ks * amp - 1); out["F_net"].append(kn * amp - 1); out["amp"].append(amp - 1)
            arr = {k: np.array(v).reshape(len(pts), args.n_mc) for k, v in out.items()}
            res = {k: stats(v) for k, v in arr.items()}
            res["corr_K_sw_amplitude"] = float(np.corrcoef(arr["K_sw"].ravel(), arr["amp"].ravel())[0, 1])
            res["F_sw_if_independent_std"] = float(np.hypot(res["K_sw"]["std"], res["amp"]["std"]))
            res["by_family"] = {nm: {k: stats(arr[k][sel]) for k in ("Phi", "K_sw", "K_net", "F_sw", "F_net")} for nm, sel in (("coagulation", is_coag), ("envelope", ~is_coag))}
            res["partition_amplitude_sigma_pct"] = float(sb * 100)
            return res

        cases = [("sounding, no partition error", "sounding", None, False, 1.0),
                 ("sounding, 1 Tg", "sounding", 1.0, True, 1.0),
                 ("sounding, deployment", "sounding", dep, True, 1.0),
                 ("monthly, no partition error", "monthly", None, False, 1.0),
                 ("noise-free", "noisefree", None, False, 1.0),
                 ("monthly, 1 Tg", "monthly", 1.0, True, n_month),
                 ("monthly, deployment", "monthly", dep, True, n_month)]
        for nm, lev, bur, part, n_avg in cases:
            Rm["cases"][nm] = run(lev, bur, part, n_avg)
            c = Rm["cases"][nm]
            print(f"{m:9s} {nm:30s} K_sw bias {c['K_sw']['bias_mean']:+5.2f} std {c['K_sw']['std']:5.2f} | F_sw bias {c['F_sw']['bias_mean']:+5.2f} std "
                  f"{c['F_sw']['std']:5.2f} hw68 {c['F_sw']['half_width_68']:5.2f} hw95 {c['F_sw']['half_width_95']:5.2f} | F_net std {c['F_net']['std']:5.2f} "
                  f"hw95 {c['F_net']['half_width_95']:5.2f} | amp std {c['amp']['std']:5.2f} corr {c['corr_K_sw_amplitude']:+.2f}", flush=True)
        # the amplitude error of the injected component from the partition alone (comment 2)
        sM = A4["sigma_M_per_sounding_tg"][m]
        Rm["partition_amplitude"] = dict(
            rule="sigma_M / burden: the Part-1 single-sounding mass error (threshold_3sigma / 3) over the burden, per cent of the injected "
                 "amount; monthly = divided by sqrt(N) for independent soundings (a shared error component does not average down and is "
                 "not quantified in Part 1)",
            per_sounding_at_1tg_pct=sM * 100, per_sounding_at_deployment_pct=sM / dep * 100,
            monthly_at_1tg_pct=sM / np.sqrt(n_month) * 100, monthly_at_deployment_pct=sM / dep / np.sqrt(n_month) * 100,
            n_soundings_for_1pct_at_1tg=float((sM * 100) ** 2), dphi_mix_pct_block_a4={k: v["dphi_mix_rel"] * 100 for k, v in A4["partition"].items() if k.startswith(m)})
        # present budget numbers (quadrature of medians) for comparison
        pk = B["combined"]["particle_known_composition"]
        Rm["present_budget_quadrature_of_medians_pct"] = dict(monthly=pk["per_material"][m], sounding=pk["at_single_sounding_errors"]["per_material"][m])
        # T1: what coagulation changes
        cg = [p for p in pts if p["family"] == "coag"]
        rng_of = lambda v: float(max(np.abs(v)) / min(np.abs(v)))
        Rm["coagulation_factor"] = dict(rule="largest over smallest over the coagulation family (N = 1-12, widths 1.31-1.60), srf_master_full.json points",
                                        Phi=rng_of([p["phi"] for p in cg]), K_sw=rng_of([p["srf_sw_glob"] for p in cg]),
                                        scene_part=rng_of([p["scene_part"] for p in cg]),
                                        K_net=rng_of([p["srf_sw_glob"] + p["_lw"] for p in cg]),
                                        Phi_injected_width_only=rng_of([p["phi"] for p in cg if abs(p["sigma"] - 1.31) < 1e-9]),
                                        K_sw_injected_width_only=rng_of([p["srf_sw_glob"] for p in cg if abs(p["sigma"] - 1.31) < 1e-9]))
        for p in pts:
            p.pop("_lw", None)
        R["materials"][m] = Rm

    R["budget"] = budget(R, B, g, n_month)
    R["budget"]["structural optics"] = structural_optics()
    R["config"] = __import__("paper2_config").record_meta()
    json.dump(R, open(OUT / "product_uncertainty.json", "w"), indent=1, default=float)
    print("wrote", OUT / "product_uncertainty.json")


def budget(R, B, g, n_month) -> dict:
    """Every row of the budget table classified, in per cent of the shortwave term and of the net, per material."""
    rows = B["rows"]; comb = B["combined"]; ptg = g["per_tg"]
    f = {m: abs(ptg[m]["sw_per_tg_spectral"]) / abs(ptg[m]["net_per_tg_spectral"]) for m in MATS}        # SW/net
    lsh = {m: ptg[m]["lw_per_tau"] / abs(ptg[m]["net_per_tau_spectral"]) for m in MATS}                  # LW/net
    both = lambda sw: {m: dict(of_sw=sw[m] if isinstance(sw, dict) else sw, of_net=(sw[m] if isinstance(sw, dict) else sw) * f[m]) for m in MATS}
    lwterm = lambda of_lw: {m: dict(of_lw=of_lw, of_net=of_lw * lsh[m], of_sw=of_lw * lsh[m] / f[m]) for m in MATS}
    mc = lambda case, key, st: {m: R["materials"][m]["cases"][case][key][st] for m in MATS}
    T = {}
    T["particle state and amplitude (joint experiment)"] = dict(
        cls="random", averages_down="the channel-noise and partition parts; the family-mismatch bias does not",
        monthly_deployment=dict(std=dict(sw=mc("monthly, deployment", "F_sw", "std"), net=mc("monthly, deployment", "F_net", "std")),
                                bias=dict(sw=mc("monthly, deployment", "F_sw", "bias_mean"), net=mc("monthly, deployment", "F_net", "bias_mean")),
                                half_width_95=dict(sw=mc("monthly, deployment", "F_sw", "half_width_95"), net=mc("monthly, deployment", "F_net", "half_width_95"))),
        monthly_1tg=dict(std=dict(sw=mc("monthly, 1 Tg", "F_sw", "std"), net=mc("monthly, 1 Tg", "F_net", "std")),
                         half_width_95=dict(sw=mc("monthly, 1 Tg", "F_sw", "half_width_95"), net=mc("monthly, 1 Tg", "F_net", "half_width_95"))),
        sounding_deployment=dict(std=dict(sw=mc("sounding, deployment", "F_sw", "std"), net=mc("sounding, deployment", "F_net", "std"))),
        sounding_1tg=dict(std=dict(sw=mc("sounding, 1 Tg", "F_sw", "std"), net=mc("sounding, 1 Tg", "F_net", "std"))))
    T["albedo, local monthly (climatology only)"] = dict(cls="random", note="interannual standard deviation of the monthly cell albedo term; removed by "
                                                         "concurrent broadband radiometry", value=both(comb["albedo_local_monthly"]))
    T["albedo, global and zonal"] = dict(cls="random", value=both(comb["albedo_global"]["value"]))
    T["layer in concurrent albedo, residual"] = dict(cls="random", note="per W m-2 of forcing, with concurrent radiometry only; see the closure test of "
                                                     "the closure test of the unmixing (paper2_unmix_closure.py) for the validity of the inverse", value=both(comb["unmix_residual_per_wm2"]["value"]))
    T["layer in concurrent albedo, if not unmixed"] = dict(cls="systematic bias (signed, known, removed by the unmixing)", value=both(comb["unmix_bias_per_wm2"]),
                                                           note="per W m-2 of forcing")
    T["in-layer saturation"] = dict(cls="systematic bias (signed, known, applied)", at_scenario_burdens_pct_of_sw=comb["saturation_at_scenario"],
                                    at_sounding_scale=both(comb["saturation_at_sounding"]["value"]))
    T["finite-tau closure"] = dict(cls="systematic bias (signed, known, applied)", residual_at_3p7_wm2=both(comb["finite_tau_closure_residual_at_3p7_wm2"]["value"]))
    ss = rows["spectral scene"]
    T["cloud form"] = dict(cls="sensitivity bracket", low=both(ss[0]), high=both(ss[1]))
    T["cloud pressure +-100 hPa"] = dict(cls="sensitivity bracket", value=both(ss[3]))
    T["cloud fraction +-0.1"] = dict(cls="sensitivity bracket", low=both(ss[5]), high=both(ss[4]))
    T["surface spectral shape"] = dict(cls="sensitivity bracket", value=both(ss[6]))
    T["ozone column 250-400 DU"] = dict(cls="sensitivity bracket", low=both(ss[7]), high=both(ss[8]))
    T["above-layer column in the TOA albedo"] = dict(cls="sensitivity bracket", central=both(rows["above-layer Rayleigh in the TOA albedo"][0]),
                                                     low=both(rows["above-layer Rayleigh in the TOA albedo"][1]), high=both(rows["above-layer Rayleigh in the TOA albedo"][2]))
    T["kernel against MODTRAN, clear sky, global"] = dict(cls="systematic bias (measured against a reference, at ten times the monitoring burden)",
                                                          value=both((rows["model checks"][0] - 1) * 100), exact_column=both((rows["model checks"][1] - 1) * 100))
    T["kernel against MODTRAN, overcast tau_c = 5, global"] = dict(cls="systematic bias (measured against a reference, at ten times the monitoring burden)",
                                                                   value=both((rows["model checks"][2] - 1) * 100), exact_column=both((rows["model checks"][3] - 1) * 100))
    T["geometry-PSD coupling"] = dict(cls="sensitivity bracket (of the separated form only; the product integrates the full expression)", value=both(rows["geometry--PSD coupling"][0]))
    T["longwave: difference from the model sweep"] = dict(cls="sensitivity bracket (a difference between two calculations, not a bound on either)",
                                                         value=lwterm(comb["longwave_residual_of_lw"]))
    T["longwave: broadband closure of the observed scene"] = dict(cls="sensitivity bracket", value=lwterm(rows["longwave offset and adjustment"][6]))
    # round 62: the product carries the full-column adjusted longwave factor (paper2_lw_adopted.py); the diffusivity convention of the
    # local form is no longer a bias of the product.  Its place is taken by the construction bracket of the full-column factor (the
    # cloud dependence of the escape share) and, as a signed difference outside every total, by the local form of the model comparison.
    fc = comb["full_column"]
    T["longwave: full-column adjustment, cloud dependence of the escape share"] = dict(
        cls="sensitivity bracket", value={m: dict(of_lw=fc["cloud_of_lw"][m], of_net=fc["cloud_of_net"][m], of_sw=fc["cloud_of_net"][m] / f[m]) for m in MATS})
    T["longwave: local form of the model comparison (D = 1.66)"] = dict(
        cls="signed difference from the adopted full-column value (the net cooling of the local form is LARGER by of_net); in no total",
        code_convention="analyze_lw_above_layer.py: local adjustment with D_LW = 1.66 (the convention of the model radiation code); the adopted "
                        "factor is paper2_lw_full_column.py with the physical secant 1.90",
        value={m: dict(of_lw=fc["local_form_of_lw"][m], of_net=fc["local_form_of_net"][m]) for m in MATS})
    if fc.get("disort"):
        T["longwave: independent discrete-ordinate check (silica)"] = dict(cls="difference between two calculations, not a bound on either", **fc["disort"])
    # totals: random terms in quadrature (one standard deviation); brackets as an envelope, kept apart
    def tot(case, with_radiometry):
        out = {}
        for m in MATS:
            part = R["materials"][m]["cases"][case]
            rsw = [part["F_sw"]["std"], comb["albedo_global"]["value"]] + ([comb["unmix_residual_per_wm2"]["value"]] if with_radiometry else [comb["albedo_local_monthly"]])
            sw = float(np.sqrt(np.sum(np.square(rsw))))
            # net: the particle term measured on the net; the scene terms act on the shortwave part and are scaled by SW/net
            rn = [part["F_net"]["std"]] + [x * f[m] for x in rsw[1:]]
            out[m] = dict(of_sw=sw, of_net=float(np.sqrt(np.sum(np.square(rn)))), coverage_2sigma_of_net=float(2 * np.sqrt(np.sum(np.square(rn)))))
        return out
    br_lo = lambda m: -np.sqrt(ss[0] ** 2 + ss[3] ** 2 + ss[5] ** 2 + ss[7] ** 2)
    br_hi = lambda m: np.sqrt(ss[1] ** 2 + ss[3] ** 2 + ss[4] ** 2 + ss[6] ** 2 + ss[8] ** 2)
    T["totals"] = dict(
        rule="random terms combined in quadrature, one standard deviation (coverage 68 %; x2 for 95 %), for the forcing of the injected component "
             "in a 10-degree band and month at the deployment burden and at 1 Tg; the sensitivity brackets are NOT confidence intervals and are "
             "given apart (root sum of squares of the one-sided scene brackets, as an indicative envelope); signed known corrections are not included",
        climatology_only=dict(deployment=tot("monthly, deployment", False), at_1tg=tot("monthly, 1 Tg", False)),
        with_concurrent_radiometry=dict(deployment=tot("monthly, deployment", True), at_1tg=tot("monthly, 1 Tg", True)),
        scene_bracket_envelope={m: dict(of_sw=[float(br_lo(m)), float(br_hi(m))], of_net=[float(br_lo(m) * f[m]), float(br_hi(m) * f[m])]) for m in MATS},
        longwave_bracket_of_net={m: float(comb["longwave_residual_of_lw"] * lsh[m]) for m in MATS},
        full_column_cloud_bracket_of_net={m: float(fc["cloud_of_net"][m]) for m in MATS},
        local_form_signed_difference_of_net={m: float(fc["local_form_of_net"][m]) for m in MATS})
    T["sw_over_net"] = f; T["lw_over_net"] = lsh
    return T


if __name__ == "__main__":
    main()
