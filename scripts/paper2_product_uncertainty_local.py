"""paper2_product_uncertainty_local.py -- round 51 (referee report 2, comment 2): the joint retrieval-to-product experiment of
paper2_product_uncertainty.py propagated through latitude/month cells, so that the result is the uncertainty of the stated
estimand (the forcing of the injected component in a 10-degree latitude band and a month) and not a global-scene benchmark.

Operating domain.  Twelve 10-degree bands between 60S and 60N, four months (January, April, July, October): 48 cells.

Per cell and material:
  shortwave truth    the LOCAL conversion of every particle state of the joint population (the 63 states per material of
                     srf_master_full.json: 36 coagulation, 27 envelope), computed exactly on the zonal monthly operational scene
                     (analyze_spectral_scene_correction.srf_month, the scene form of paper2_srf_master_full.py), averaged over
                     the band.  Stage 1 (--points, parallel) caches them in outputs/paper2/product_uncertainty_local_points.npz.
  reference family   the single-lognormal family of the composition (41 x 12 states).  Its local shortwave conversion is
                     -S0 Phi x (local scene part), the scene part interpolated in (ln r_med, sigma_g) over the 27 envelope
                     states of the cell (the same construction as the global benchmark).  The interpolation residual on the
                     36 coagulation states, which are off the envelope grid, is measured per cell and stored
                     ('scene_part_interpolation_residual_pct').
  longwave           the LOCAL monthly term of every truth state and family member, in one of two forms (--lw-form):
                     spectral (adopted, default)  the explicit spectral form L = I - e H on the monthly scene of the band,
                       the construction of paper2_lw_full_column.py by latitude (terms of paper2_ref6_lw_monthly.py --terms,
                       outputs/paper2/ref6_lw_monthly_terms.npz; see its docstring): I the instantaneous term and H the
                       layer heating of the state against the monthly zonal AIRS all-sky spectrum carried to the layer,
                       the layer temperature annual.  e is the adopted FRESH-particle value of the latitude
                       (lw_full_column.json, states/<material>/e_zone) on BOTH sides: it is the value the product applies,
                       and the retrieval does not return a state-resolved e.  --truth-e state gives the simulated truth
                       the e of each particle state (ref6_e_states.json) while the estimator keeps the fresh value; that
                       variant is written to its own record.
                     proxy (the form of the records up to referee report 6, kept runnable)  the adopted zonal ANNUAL
                       longwave term of the injected PSD (paper2_lw_adopted, full-column factor) times the absorption per
                       unit anchor extinction of the state against the zonal AIRS all-sky spectrum of the band and month,
                       over that of the injected PSD against the annual spectrum of the band.
  net normalisation  local: K_net = K_SW + K_LW of the cell and state.
  sampling           the number N of soundings of the Part-1 orbit (ISS-like) in that band and calendar month.  Channel errors:
                     the single-sounding errors (4, 3, 9 %) over sqrt(N); partition error over sqrt(N).  A band-month without a
                     sounding has no product and is counted.  ('convention_1pct': the same cells with the 1 % per channel of the
                     global benchmark, deployment burden, for comparison.)
  estimator, amplitude, product    as in paper2_product_uncertainty.py.

Reported per cell: bias, standard deviation and half of the central 95 % range of the shortwave and net product in per cent of
the truth of each state, AND the absolute error in W m-2 per unit optical depth and per Tg (a zonally uniform layer of 1 Tg);
the totals of the two products (albedo climatology alone with the interannual albedo term of that latitude; concurrent
radiometry).  Reported over the domain: the distribution over cells.

State prior (--prior).  wide (default): the 63 states and the full reference family, as above.  coagulation (round 71): every
material is assumed to lie on its coagulation sequence.  The simulated states are the 36 coagulation states (12 stages at
each of the widths 1.31, 1.45, 1.60) and the reference family is restricted to the median radii of the sequence and the
widths 1.31-1.60 (the same restriction as the 'narrow_prior' family of paper2_monitoring_target.py).  The composition is
known from Part 1, so the two colours only place the layer along the sequence.  Written to product_uncertainty_local_coag.json.

Outputs: outputs/paper2/product_uncertainty_local.json (spectral form, fresh e: the record of Table D1);
         product_uncertainty_local_proxy_replay.json (--lw-form proxy; the archived record of the proxy form is
         product_uncertainty_local_proxy.json and is not overwritten); product_uncertainty_local_e_state.json (--truth-e state)
Usage:   python scripts/paper2_product_uncertainty_local.py --points [--jobs 6]     (stage 1, ~40 min on 6 cores)
         python scripts/paper2_ref6_lw_monthly.py --terms                           (the longwave terms of the spectral form)
         python scripts/paper2_product_uncertainty_local.py [--n-mc 200] [--lw-form spectral|proxy] [--truth-e fresh|state]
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
PTS = OUT / "product_uncertainty_local_points.npz"
MONTHS = [0, 3, 6, 9]; MONTH_NAMES = ["January", "April", "July", "October"]
BANDS = [(lo, lo + 10) for lo in range(-60, 60, 10)]
MATS = ["silica", "calcite", "dolomite", "alumina"]
J = lambda n: json.load(open(OUT / n))


def _load(name, fn):
    sp = importlib.util.spec_from_file_location(name, _THIS.parent / fn)
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m


def states():
    M = J("srf_master_full.json")
    return [(p["material"], p["rmed_nm"], p["sigma"]) for p in M["points"] if p["material"] in MATS]


_G = {}


def _one(key):
    """Local shortwave conversion of one particle state: (month, latitude) [W m-2 per unit tau(448)]."""
    import warnings; warnings.simplefilter("ignore")
    if not _G:
        ss = _load("ss", "analyze_spectral_scene_correction.py"); mf = _load("mf", "paper2_srf_master_full.py")
        c = ss.load_ceres_albedos()
        _G.update(ss=ss, scene=mf.SCENE, c=c, geom=ss.month_geometry(c["lat"]), aux=ss.load_scene_aux())
    ss, c = _G["ss"], _G["c"]
    mat, rmed, sigma = key
    tab = ss.material_tables(mat, rmed, sigma)
    out = []
    for m in MONTHS:
        mu_c, W = _G["geom"][ss.MONTHS[m]]
        out.append(ss.srf_month(tab, mu_c, W, c["A_all"][m], _G["scene"], c["A_clr"][m], aux=ss.aux_month(_G["aux"], m)))
    return key, np.array(out), c["lat"]


def points(jobs: int) -> None:
    import multiprocessing as mp
    keys = states()
    have = dict(np.load(PTS, allow_pickle=False)) if PTS.exists() else {}
    todo = [k for k in keys if f"{k[0]}|{k[1]:.3f}|{k[2]:.3f}" not in have]
    print(f"{len(keys)} states, {len(todo)} to compute", flush=True)
    with mp.get_context("spawn").Pool(jobs) as pool:
        for i, (k, y, lat) in enumerate(pool.imap_unordered(_one, todo)):
            have[f"{k[0]}|{k[1]:.3f}|{k[2]:.3f}"] = y; have["lat"] = lat
            if i % 6 == 0 or i == len(todo) - 1:
                np.savez_compressed(PTS, **have); print(f"  {i + 1}/{len(todo)}", flush=True)
    np.savez_compressed(PTS, **have)


def orbit_counts() -> np.ndarray:
    """Soundings of the ISS-like orbit of Part 1 per band of BANDS and calendar month: (band, 12)."""
    from sage3.sai_2d import simulate_occultation_latitudes
    ev = simulate_occultation_latitudes(mission_days=365.0)
    lat = np.asarray(ev.lat_deg); mon = np.minimum((np.asarray(ev.day) / (365.0 / 12)).astype(int), 11)
    return np.array([[np.sum((lat >= lo) & (lat < hi) & (mon == k)) for k in range(12)] for lo, hi in BANDS])


def main(args) -> None:
    from scipy.interpolate import RegularGridInterpolator
    pu = _load("pu", "paper2_product_uncertainty.py"); mb = pu.mb; ea = pu.ea; stats = pu.stats
    CH = pu.CH; ERRS = mb.ERR_LEVELS["sounding"]
    rng = np.random.default_rng(51)
    M = J("srf_master_full.json"); A4 = J("block_a_calibrated.json")["A4"]; g = J("srf_geometry.json"); B = J("error_budget.json")
    import paper2_lw_adopted as _lwa
    LW_ADOPTED = _lwa.adopted(); LWZ = J("lw_above_layer.json")
    assert np.allclose(LW_ADOPTED["lat"], LWZ["lat"])
    maps = J("srf_maps.json"); G = J("product_uncertainty.json")
    blockA = _load("blocka", "paper2_block_a_calibrated.py")
    SPECTRAL = args.lw_form == "spectral"; E_STATE = SPECTRAL and args.truth_e == "state"
    assert SPECTRAL or args.truth_e == "fresh", "--truth-e state needs --lw-form spectral"
    out_name = ("product_uncertainty_local_e_state.json" if E_STATE else "product_uncertainty_local.json") if SPECTRAL else "product_uncertainty_local_proxy_replay.json"
    COAG = args.prior == "coagulation"
    if COAG:
        assert SPECTRAL and not E_STATE, "--prior coagulation is defined for the adopted spectral form with the fresh e"
        out_name = "product_uncertainty_local_coag.json"
    P = np.load(PTS); lat = P["lat"]; wl = np.cos(np.deg2rad(lat))
    bsel = [(lat >= lo) & (lat < hi) for lo, hi in BANDS]
    bmean = lambda y: np.array([np.sum(y[..., b] * wl[b], axis=-1) / wl[b].sum() for b in bsel])       # (band, ...) from (..., lat)
    counts = orbit_counts()
    # residual-background shape
    tab_s = ea.build_tables("sulfate"); tab_c = blockA.build_tables_range("sulfate", blockA.COARSE_RAD_RANGE_M, blockA.COARSE_N_RAD, "coarse")
    cal = blockA.two_component_spectrum(tab_s, tab_c, blockA.CAL_QUIET)
    s_b = np.array([ea.k_ext_at(cal, c) / ea.k_ext_at(cal, ea.ANCHOR_NM) for c in CH])
    if SPECTRAL:
        # the explicit spectral monthly form: the cached terms I and H of every state and family member (paper2_ref6_lw_monthly.py)
        import paper2_ref6_lw_monthly as lwm
        assert lwm.BANDS == BANDS and lwm.MONTHS == MONTHS
        T = np.load(lwm.TERMS); FULL = J("lw_full_column.json")
        assert np.allclose(T["lat"], lat)
        ES = J("ref6_e_states.json") if E_STATE else None
    else:
        # the proxy: the zonal AIRS all-sky spectrum per band, annual and the four months
        lw = _load("srflw", "analyze_srf_lw.py"); airs = _load("airs", "paper2_airs_lw_scene.py")
        lam = np.geomspace(lw.LAM_LW_UM[0] * 1e-6, lw.LAM_LW_UM[1] * 1e-6, lw.N_LAM_LW)
        U_ann = bmean(airs.scene_U_toa(lam, lat, "all").T).reshape(len(BANDS), -1)                            # (band, lam)
        U_mon = np.array([bmean(airs.scene_U_toa(lam, lat, "all", months=[m]).T) for m in MONTHS])           # (month, band, lam)
    ia_lat = np.array(maps["interannual_albedo_term"]["lat"]); ia = np.array(maps["interannual_albedo_term"]["srf_error_spectral"]) * 100
    ia_band = np.array([np.sum(np.interp(lat[b], ia_lat, ia) * wl[b]) / wl[b].sum() for b in bsel])     # % of SW, per band
    alb_glob = B["combined"]["albedo_global"]["value"]; unmix = B["combined"]["unmix_residual_per_wm2"]["value"]
    n_ref = G["sampling"]["per_band_month_within_60deg"]["median"]

    R = dict(note=__doc__.split("Outputs:")[0].strip(), n_mc=args.n_mc, months=MONTH_NAMES, bands=[f"{lo:+d}..{hi:+d}" for lo, hi in BANDS],
             soundings_per_band_month=dict(rule="ISS-like orbit of Part 1, one year; rows = bands, columns = the four months",
                                           counts=counts[:, MONTHS].tolist(), all_twelve_months=counts.tolist(),
                                           empty_cells=int(np.sum(counts[:, MONTHS] == 0)), n_cells=int(counts[:, MONTHS].size)),
             interannual_albedo_term_pct_of_sw_by_band=ia_band.tolist(),
             coverage="std = one standard deviation; half_width_95 = half of the 2.5-97.5 percentile range; per cent of the truth of each "
                      "state; abs = W m-2 per unit optical depth at 448 nm, and per Tg for a zonally uniform layer; the pooled-state spread is "
                      "an ensemble error distribution over the particle states and the noise, not wholly random measurement noise",
             global_scene_benchmark=dict(rule="paper2_product_uncertainty.py (product_uncertainty.json): the same experiment on the global annual "
                                              "conversion, 1 per cent per channel, N = %.0f; kept as a benchmark" % n_ref,
                                         totals=G["budget"]["totals"]),
             materials={})

    for m in MATS:
        tab = ea.build_tables(m)
        pts = [p for p in M["points"] if p["material"] == m]
        env_i = [i for i, p in enumerate(pts) if p["family"] == "envelope"]; coag_i = [i for i, p in enumerate(pts) if p["family"] == "coag"]
        i_nom = next(i for i, p in enumerate(pts) if p["family"] == "coag" and p["N"] == 1.0 and abs(p["sigma"] - ea.NOMINAL_SIGMA) < 1e-9)
        Ksw = np.array([bmean(P[f"{m}|{p['rmed_nm']:.3f}|{p['sigma']:.3f}"]) for p in pts])              # (state, band, month)
        chk = float(np.sum(np.mean(np.array([P[f"{m}|{pts[i_nom]['rmed_nm']:.3f}|{pts[i_nom]['sigma']:.3f}"]]), axis=(0, 1)) * wl) / wl.sum())
        phi = np.array([p["phi"] for p in pts]); S0 = -pts[i_nom]["srf_sw_glob"] / (pts[i_nom]["scene_part"] * pts[i_nom]["phi"])
        fam = mb._family(tab, np.geomspace(80.0, 800.0, 41), np.linspace(1.05, 1.60, 12))
        rr = np.array(sorted({pts[i]["rmed_nm"] for i in env_i})); sg = np.array(sorted({pts[i]["sigma"] for i in env_i}))
        eidx = {(pts[i]["rmed_nm"], pts[i]["sigma"]): i for i in env_i}
        xy_f = np.stack([np.log(np.clip(fam["rmed"], rr[0], rr[-1])), np.clip(fam["sigma"], sg[0], sg[-1])], axis=1)
        xy_c = np.stack([np.log([pts[i]["rmed_nm"] for i in coag_i]), [pts[i]["sigma"] for i in coag_i]], axis=1)
        lwz = bmean(np.asarray(LW_ADOPTED["fresh"][m]["zonal"]))                                            # (band,) adopted zonal annual term (round 62: full-column factor)
        if SPECTRAL:
            assert np.allclose(np.stack([fam["rmed"], fam["sigma"]], axis=1), np.array(lwm.C.family_states()))
            ez = lwm.fresh_e_zone(FULL, m)                                                                  # adopted fresh e of the three zones
            LWS = lwm.longwave_forms(T, m, i_nom, lwz, ez)
            lw_t = LWS["truth"]["spectral"]; lw_f = LWS["fam"]["spectral"]                                  # (state, band, month)
            if E_STATE:
                ezs = np.array([ES["materials"][m]["e_zone_state"][z] for z in lwm.ZN]).T                  # (state, zone)
                lw_t = lwm.spectral_lw(T[f"{m}|truth|I"], T[f"{m}|truth|H"], ezs)
        else:
            # longwave absorption per unit anchor extinction of every truth state and family member (independent of the cell)
            r_t = np.array([lw.lw_abs_ratio(m, [(p["rmed_nm"], p["sigma"], 1.0)], lam) for p in pts])
            r_f = np.array([lw.lw_abs_ratio(m, [(a, b, 1.0)], lam) for a, b in zip(fam["rmed"], fam["sigma"])])
        S_fam = np.stack([fam["s"][c] for c in CH[1:]], axis=1)
        rm_c = np.array([pts[i]["rmed_nm"] for i in coag_i])
        fmask = ((fam["rmed"] >= rm_c.min() - 1e-6) & (fam["rmed"] <= rm_c.max() + 1e-6) & (fam["sigma"] >= ea.NOMINAL_SIGMA - 0.03)) if COAG else np.ones(len(fam["rmed"]), bool)
        st_i = coag_i if COAG else list(range(len(pts)))                                                    # the simulated states
        ka = np.array([p["k_ext_channels"]["448"] for p in pts])
        a_true = np.stack([np.array([p["k_ext_channels"][f"{c:.0f}"] for p in pts]) / ka for c in CH], axis=1)
        tau_tg = A4["tau449_per_tg"][m]; dtau_b = A4["dtau449_per_sounding"][m]; dep = blockA.DEPLOYMENT_TG[m]

        def est_all(q, s_obs, Cinv):
            d = S_fam[None, :, :] - s_obs[:, None, :]
            chi2 = np.einsum("nij,jk,nik->ni", d, Cinv, d)
            chi2 = np.where(fmask[None, :], chi2, np.inf)
            w = np.exp(-0.5 * (chi2 - chi2.min(axis=1, keepdims=True))); w /= w.sum(axis=1, keepdims=True)
            return w @ q

        def run(t_sw, t_net, f_sw, f_net, errs, sb, noise=1.0):
            C = mb._cov(CH, errs); Cinv = np.linalg.inv(C); sig = np.array([errs[c] for c in CH])
            E = {k: [] for k in ("sw", "net", "sw_abs", "net_abs")}
            for i in st_i:
                n_d = args.n_mc if noise else 1
                eps = rng.normal(size=(n_d, 3)) * sig[None, :] * noise; db = rng.normal(size=n_d) * sb * noise
                a_obs = np.clip(a_true[i][None, :] * (1 + eps) + db[:, None] * s_b[None, :], 1e-6, None)
                amp = a_obs[:, 0] / a_true[i, 0]; s_obs = np.log(a_obs[:, 1:] / a_obs[:, :1])
                Fs = est_all(f_sw, s_obs, Cinv) * amp; Fn = est_all(f_net, s_obs, Cinv) * amp
                E["sw"].append(Fs / t_sw[i] - 1); E["net"].append(Fn / t_net[i] - 1); E["sw_abs"].append(Fs - t_sw[i]); E["net_abs"].append(Fn - t_net[i])
            return {k: np.array(v) for k, v in E.items()}

        cells = {}
        for ib, bn in enumerate(R["bands"]):
            for im, mn in enumerate(MONTH_NAMES):
                N = int(counts[ib, MONTHS[im]])
                t_sw = Ksw[:, ib, im]
                sc_t = t_sw / (-S0 * phi)                                                                  # local scene part of each state
                grid = np.array([[sc_t[eidx[(a, b)]] for b in sg] for a in rr])
                itp = RegularGridInterpolator((np.log(rr), sg), grid, bounds_error=False, fill_value=None)
                res_itp = itp(xy_c) / sc_t[coag_i] - 1
                f_sw = -S0 * fam["q"] * itp(xy_f)
                if SPECTRAL:
                    t_lw = lw_t[:, ib, im]; f_lw = lw_f[:, ib, im]
                else:
                    w_nom = np.trapezoid(r_t[i_nom] * U_ann[ib], lam)
                    t_lw = lwz[ib] * np.trapezoid(r_t * U_mon[im, ib][None, :], lam, axis=1) / w_nom
                    f_lw = lwz[ib] * np.trapezoid(r_f * U_mon[im, ib][None, :], lam, axis=1) / w_nom
                t_net = t_sw + t_lw; f_net = f_sw + f_lw
                c = dict(n_soundings=N, K_sw_nominal=float(t_sw[i_nom]), K_lw_nominal=float(t_lw[i_nom]), K_net_nominal=float(t_net[i_nom]),
                         sw_over_net_nominal=float(abs(t_sw[i_nom]) / abs(t_net[i_nom])),
                         lw_over_sw_states=[float(np.min((-t_lw / t_sw)[st_i])), float(np.max((-t_lw / t_sw)[st_i]))],
                         n_states_net_warming=int(np.sum(t_net[st_i] >= 0)), min_abs_net_over_sw=float(np.min((np.abs(t_net) / np.abs(t_sw))[st_i])),
                         net_per_tg_nominal_W_m2=float(t_net[i_nom] * tau_tg),
                         scene_part_interpolation_residual_pct=dict(max_abs=float(np.max(np.abs(res_itp)) * 100), rms=float(np.sqrt(np.mean(res_itp ** 2)) * 100)),
                         interannual_albedo_pct_of_sw=float(ia_band[ib]))
                if N == 0:
                    c["no_product"] = True; cells[f"{bn} {mn}"] = c; continue
                errsN = {ch: e / np.sqrt(N) for ch, e in ERRS.items()}
                def summarize(E):
                    o = {}
                    for k in ("sw", "net"):
                        s_ = stats(E[k]); a = E[k + "_abs"]; pa = np.percentile(a, [2.5, 97.5])
                        o[k] = dict(bias=s_["bias_mean"], std=s_["std"], half_width_68=s_["half_width_68"], half_width_95=s_["half_width_95"],
                                    median_abs=s_["median_abs"], abs_std_per_tau=float(a.std()), abs_half_width_95_per_tau=float(0.5 * (pa[1] - pa[0])),
                                    abs_bias_per_tau=float(a.mean()), abs_std_per_tg=float(a.std() * tau_tg), abs_half_width_95_per_tg=float(0.5 * (pa[1] - pa[0]) * tau_tg))
                    return o
                fn = abs(t_sw[i_nom]) / abs(t_net[i_nom])
                def totals(o):
                    out = {}
                    for nm, extra in (("climatology_only", [alb_glob, ia_band[ib]]), ("with_concurrent_radiometry", [alb_glob, unmix])):
                        sw = float(np.sqrt(o["sw"]["std"] ** 2 + np.sum(np.square(extra))))
                        net = float(np.sqrt(o["net"]["std"] ** 2 + np.sum(np.square(np.array(extra) * fn))))
                        # absolute: the scene terms act on the shortwave part of the nominal state
                        ab = float(np.sqrt(o["net"]["abs_std_per_tg"] ** 2 + np.sum(np.square(np.array(extra) / 100 * abs(t_sw[i_nom]) * tau_tg))))
                        out[nm] = dict(of_sw=sw, of_net=net, abs_per_tg=ab, abs_over_abs_net_nominal_pct=float(ab / abs(t_net[i_nom] * tau_tg) * 100))
                    return out
                for nm, bur in (("deployment", dep), ("at_1tg", 1.0)):
                    E = run(t_sw, t_net, f_sw, f_net, errsN, (dtau_b / np.sqrt(N)) / (bur * tau_tg))
                    c[nm] = summarize(E); c[nm]["totals"] = totals(c[nm])
                E = run(t_sw, t_net, f_sw, f_net, mb.ERR_LEVELS["monthly"], (dtau_b / np.sqrt(n_ref)) / (dep * tau_tg))
                c["convention_1pct_deployment"] = summarize(E); c["convention_1pct_deployment"]["totals"] = totals(c["convention_1pct_deployment"])
                c["noise_free"] = summarize(run(t_sw, t_net, f_sw, f_net, errsN, 0.0, noise=0.0))   # the estimator alone, kernel at the cell's channel errors
                cells[f"{bn} {mn}"] = c
            print(f"{m} band {bn} done", flush=True)
        # noise-free estimator error per cell (estimator kernel at the cell's channel errors, no noise drawn)
        def dist(path, sel=lambda c: True):
            v = []
            for c in cells.values():
                if c.get("no_product") or not sel(c): continue
                x = c
                for k in path: x = x[k]
                v.append(x)
            v = np.array(v)
            return dict(n=int(len(v)), median=float(np.median(v)), min=float(v.min()), max=float(v.max()), p10=float(np.percentile(v, 10)), p90=float(np.percentile(v, 90)))
        dom = {}
        dom["noise_free"] = dict(sw_std=dist(("noise_free", "sw", "std")), net_std=dist(("noise_free", "net", "std")), net_abs_std_per_tg=dist(("noise_free", "net", "abs_std_per_tg")))
        for bur in ("deployment", "at_1tg", "convention_1pct_deployment"):
            dom[bur] = dict(sw_std=dist((bur, "sw", "std")), net_std=dist((bur, "net", "std")), sw_hw95=dist((bur, "sw", "half_width_95")),
                            net_hw95=dist((bur, "net", "half_width_95")), net_abs_std_per_tg=dist((bur, "net", "abs_std_per_tg")),
                            net_abs_hw95_per_tg=dist((bur, "net", "abs_half_width_95_per_tg")),
                            totals={p: {k: dist((bur, "totals", p, k)) for k in ("of_sw", "of_net", "abs_per_tg", "abs_over_abs_net_nominal_pct")}
                                    for p in ("climatology_only", "with_concurrent_radiometry")})
            for p, thr in (("climatology_only", 10.0), ("with_concurrent_radiometry", 5.0)):
                v = [(k, c[bur]["totals"][p]["of_net"]) for k, c in cells.items() if not c.get("no_product")]
                dom[bur]["totals"][p]["fraction_of_cells_within_%g_pct_of_net" % thr] = float(np.mean([x <= thr for _, x in v]))
                dom[bur]["totals"][p]["fraction_within_%g_pct_of_net_2sigma" % thr] = float(np.mean([2 * x <= thr for _, x in v]))
                dom[bur]["totals"][p]["cells_exceeding"] = {k: round(x, 2) for k, x in v if x > thr}
                va = [(k, c[bur]["totals"][p]["abs_over_abs_net_nominal_pct"]) for k, c in cells.items() if not c.get("no_product")]
                dom[bur]["totals"][p]["fraction_within_%g_pct_abs_over_nominal_net" % thr] = float(np.mean([x <= thr for _, x in va]))
        dom["sw_over_net_nominal"] = dist(("sw_over_net_nominal",)); dom["net_per_tg_nominal_W_m2"] = dist(("net_per_tg_nominal_W_m2",))
        dom["scene_part_interpolation_residual_rms_pct"] = dist(("scene_part_interpolation_residual_pct", "rms"))
        dom["n_cells_with_product"] = int(sum(1 for c in cells.values() if not c.get("no_product"))); dom["n_cells"] = len(cells)
        dom["cells_with_a_warming_state"] = [k for k, c in cells.items() if c["n_states_net_warming"] > 0]
        R["materials"][m] = dict(domain=dom, cells=cells, deployment_burden_tg=dep, tau449_per_tg=tau_tg,
                                 check_nominal_four_month_global_mean_K_sw=chk, K_sw_glob_annual_record=pts[i_nom]["srf_sw_glob"])
        d = dom["deployment"]
        print(f"{m}: SW std {d['sw_std']['median']:.2f} ({d['sw_std']['min']:.2f}-{d['sw_std']['max']:.2f})  net std {d['net_std']['median']:.2f} "
              f"({d['net_std']['min']:.2f}-{d['net_std']['max']:.2f})  clim net {d['totals']['climatology_only']['of_net']['median']:.1f} "
              f"({d['totals']['climatology_only']['of_net']['min']:.1f}-{d['totals']['climatology_only']['of_net']['max']:.1f})  radiometry net "
              f"{d['totals']['with_concurrent_radiometry']['of_net']['median']:.1f} ({d['totals']['with_concurrent_radiometry']['of_net']['min']:.1f}-"
              f"{d['totals']['with_concurrent_radiometry']['of_net']['max']:.1f})", flush=True)
    R["config"] = dict(__import__("paper2_config").record_meta())
    R["config"]["lw_form"] = args.lw_form
    R["config"]["lw_truth_e"] = ("state (ref6_e_states.json); estimator fresh" if E_STATE else "fresh (lw_full_column.json), both sides") if SPECTRAL else "not used (annual adopted factor)"
    R["config"]["seed"] = 51
    R["config"]["state_prior"] = ("coagulation: the 36 coagulation states; reference family restricted to the median radii of the sequence and the widths 1.31-1.60"
                                  if COAG else "wide: the 63 states (36 coagulation, 27 envelope) and the full reference family")
    R["config"]["lw_form_rule"] = ("spectral: L = I - e H on the monthly scene of the band, terms of ref6_lw_monthly_terms.npz; "
                                   "proxy: adopted annual zonal factor times the ratio of absorption-weighted outgoing spectra (archived record "
                                   "product_uncertainty_local_proxy.json)")
    json.dump(R, open(OUT / out_name, "w"), indent=1, default=float)
    print("wrote", OUT / out_name)




if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--points", action="store_true"); ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--n-mc", type=int, default=200)
    ap.add_argument("--lw-form", choices=("spectral", "proxy"), default="spectral", help="longwave of truth and estimator (default: the explicit spectral monthly form)")
    ap.add_argument("--truth-e", choices=("fresh", "state"), default="fresh", help="spectral form: e of the simulated truth (the estimator always uses the fresh value)")
    ap.add_argument("--prior", choices=("wide", "coagulation"), default="wide", help="assumed particle states and reference family")
    args = ap.parse_args()
    if args.points:
        points(args.jobs)
    else:
        main(args)
