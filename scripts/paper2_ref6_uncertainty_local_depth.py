"""paper2_ref6_uncertainty_local_depth.py -- the local uncertainty experiment
(paper2_product_uncertainty_local.py, Table D1) with the layer depth of the deployment burden carried through the
simulated state and the estimator.  The existing script and its records are not changed; its main() is one function, so
the cell loop is copied here and three variants are evaluated on the SAME noise draws:

  linear                     the archived experiment (truth and estimator linear in the optical depth); replay check
  depth_truth                the truth carries the finite depth with the chain's own factors, the estimator stays linear
  depth_both                 truth and estimator carry the finite depth with the chain's own factors (self-consistent)
  exact_truth                the truth carries the finite depth of the EXACT doubling-adding column (stage --exact), the
                             estimator stays linear (the product as it stands, applied at the deployment burden)
  exact_truth_depth_est      the same exact truth, the estimator with the chain's factors (the chain's finite-depth
                             treatment judged against an independent truth)

Exact truth (stage --exact).  For every particle state the exact column of paper2_ref6_finite_burden_sw.py (the forward
model of the closure test on the operational scene) is run at tau0 = 0.001 and at tau_dep, at one latitude per band (its
centre), and the truth is the cached linear conversion times g_exact = [F(tau_dep)/tau_dep] / [F(tau0)/tau0].

Finite depth, shortwave.  Stage 1 (--points) computes, for each of the 63 particle states per material, the chain's
forcing of a layer of the deployment optical depth tau_dep = (thin-slope deployment burden) x (tau_448 per Tg of the
injected size distribution) on the zonal monthly operational scene: the in-layer saturation per solar-zenith bin and
wavelength (srf_month(tau_layer=tau_dep)) and the multiple-reflection factor 1 / (1 - A Phi tau_dep)
(paper2_layer_imprint.layer_forcing).  It is evaluated at every fifth latitude of the 1-degree grid (two per band) and
divided by the cached linear conversion at the same latitudes: g(state, band, month).  Truth: K_SW g.  Estimator: the
family member's linear conversion times g interpolated over the 27 envelope states (as the scene part is), with the
departure from one scaled by the measured amplitude, 1 + (g - 1) tau_meas / tau_dep.

Finite depth, longwave.  The experiment scales the adopted zonal term by the absorption of the state against the AIRS
spectrum of the cell.  The thin absorptance D_a r tau is replaced by the slab absorptance a(r tau) of
paper2_ref6_finite_burden_lw.py (limb-darkened field of secant 1.90) in that integral: s(state, band, month), computed
directly for every truth state and family member, and scaled with the measured amplitude like g.

Scene inversion.  NOT carried per draw: the albedo pair is the layer-free climatological pair for truth and estimator
(with concurrent radiometry the chain's inverse would have to be iterated per draw and cell).  Its residual at the
deployment depth against the exact column is in ref6_finite_burden.json (closure_reach ... unmix_residual) and is
reported beside the table, not inside it.  The finite-depth truth is the chain's own factors, not the exact column.

Longwave form (--lw-form).  proxy (default; the record ref6_uncertainty_local_depth.json of referee report 6): the adopted
annual zonal term scaled by the absorption against the monthly spectrum, as above; its linear variant replays the archived
proxy record product_uncertainty_local_proxy.json.  spectral: the thin-layer longwave of truth and estimator is the explicit
spectral monthly form L = I - e H with the fresh e (the adopted form of paper2_product_uncertainty_local.py, terms of
paper2_ref6_lw_monthly.py), and the slab factor s of each state and cell, computed as above against the outgoing spectrum of
the cell, multiplies it; the linear variant replays product_uncertainty_local.json; written to
ref6_uncertainty_local_depth_spectral.json.

Statistics as in Table D1 (paper2_product_uncertainty_table.py): per cell, the standard deviation of the shortwave
product in % of the shortwave truth of each state, the absolute net error in % of the net of the injected size
distribution in the cell (of the same variant's truth), the totals with the scene terms; medians and ranges over cells.
Biases alongside.

Usage:  python scripts/paper2_ref6_uncertainty_local_depth.py --points --jobs 3
        python scripts/paper2_ref6_uncertainty_local_depth.py --exact --jobs 3
        python scripts/paper2_ref6_uncertainty_local_depth.py [--n-mc 200] [--lw-form proxy|spectral]
Writes outputs/paper2/ref6_uncertainty_local_depth_points.npz and outputs/paper2/ref6_uncertainty_local_depth.json
(proxy) or ref6_uncertainty_local_depth_spectral.json (spectral).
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
PTS_LIN = OUT / "product_uncertainty_local_points.npz"
PTS = OUT / "ref6_uncertainty_local_depth_points.npz"
PTS_X = OUT / "ref6_uncertainty_local_depth_exact.npz"
TAU0 = 0.001
LAT_X = np.arange(-55.0, 55.1, 10.0)
MONTHS = [0, 3, 6, 9]; MONTH_NAMES = ["January", "April", "July", "October"]
BANDS = [(lo, lo + 10) for lo in range(-60, 60, 10)]
MATS = ["silica", "calcite", "dolomite", "alumina"]
LAT_STEP, LAT_OFFSET = 5, 2
J = lambda n: json.load(open(OUT / n))


def _load(name, fn):
    sp = importlib.util.spec_from_file_location(name, _THIS.parent / fn)
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m


def tau_dep():
    g = J("srf_geometry.json")["per_tg"]
    return {m: 3.7 / abs(g[m]["net_per_tg_spectral"]) * g[m]["tau449_per_tg"] for m in MATS}


def states():
    M = J("srf_master_full.json")
    return [(p["material"], p["rmed_nm"], p["sigma"]) for p in M["points"] if p["material"] in MATS]


def lat_index(lat):
    sel = np.where(np.abs(lat) < 60.0)[0]
    return sel[LAT_OFFSET::LAT_STEP]


_G = {}


def _one(key):
    import warnings; warnings.simplefilter("ignore")
    if not _G:
        ss = _load("ss", "analyze_spectral_scene_correction.py"); mf = _load("mf", "paper2_srf_master_full.py")
        import paper2_layer_imprint as li
        c = ss.load_ceres_albedos()
        assert mf.SCENE == "spectral_obs"
        _G.update(ss=ss, li=li, c=c, geom=ss.month_geometry(c["lat"]), aux=ss.load_scene_aux(), td=tau_dep(), idx=lat_index(c["lat"]))
    ss, li, c, idx = _G["ss"], _G["li"], _G["c"], _G["idx"]
    mat, rmed, sigma = key
    tab = ss.material_tables(mat, rmed, sigma)
    tau = _G["td"][mat]
    n_all = len(c["lat"])
    out = []
    for m in MONTHS:
        mu_c, W = _G["geom"][ss.MONTHS[m]]
        aux_m = ss.aux_month(_G["aux"], m)
        aux = {k: (v[idx] if isinstance(v, np.ndarray) and v.shape[:1] == (n_all,) else v) for k, v in aux_m.items()}
        F = li.layer_forcing(tab, mu_c, W[idx], c["A_all"][m][idx], c["A_clr"][m][idx], tau, aux, True, True, specscene=ss)
        out.append(F["all"] / tau)
    return key, np.array(out), idx


def points(jobs: int) -> None:
    import multiprocessing as mp
    keys = states()
    have = dict(np.load(PTS, allow_pickle=False)) if PTS.exists() else {}
    todo = [k for k in keys if f"{k[0]}|{k[1]:.3f}|{k[2]:.3f}" not in have]
    print(f"{len(keys)} states, {len(todo)} to compute", flush=True)
    with mp.get_context("spawn").Pool(jobs) as pool:
        for i, (k, y, idx) in enumerate(pool.imap_unordered(_one, todo)):
            have[f"{k[0]}|{k[1]:.3f}|{k[2]:.3f}"] = y; have["lat_idx"] = idx
            if i % 12 == 0 or i == len(todo) - 1:
                np.savez_compressed(PTS, **have); print(f"  {i + 1}/{len(todo)}", flush=True)
    np.savez_compressed(PTS, **have)


def _exact(arg):
    mon, mat = arg
    sw = _load("ref6sw", "paper2_ref6_finite_burden_sw.py")
    td = tau_dep()[mat]
    st = [(m_, r_, s_, [TAU0, td]) for m_, r_, s_ in states() if m_ == mat]
    _, M = sw.month_worker((mon, LAT_X, False, st))
    out = {}
    for m_, r_, s_, _ in st:
        k = f"{m_}|{r_:.3f}|{s_:.3f}"
        f0 = np.array(M["forcing_exact_W_m2"][f"{k}|{TAU0:g}"], float) / TAU0; fd = np.array(M["forcing_exact_W_m2"][f"{k}|{td:g}"], float) / td
        out[k] = fd / f0
    return mon, mat, out, np.array(M["lat"])


def exact(jobs: int) -> None:
    import multiprocessing as mp
    have = {}
    tasks = [(mo + 1, m) for m in MATS for mo in MONTHS]
    with mp.get_context("spawn").Pool(jobs) as pool:
        for mon, mat, out, lat in pool.imap_unordered(_exact, tasks):
            for k, v in out.items():
                have.setdefault(k, {})[mon] = v
            have["lat"] = lat
            print(f"exact columns: {mat} month {mon} done", flush=True)
    sav = {k: np.array([v[mo + 1] for mo in MONTHS]) for k, v in have.items() if k != "lat"}       # (month, band)
    np.savez_compressed(PTS_X, lat=have["lat"], **sav)
    print("wrote", PTS_X)


def main(args) -> None:
    from scipy.interpolate import RegularGridInterpolator
    pl = _load("pl", "paper2_product_uncertainty_local.py")
    flw = _load("flw", "paper2_ref6_finite_burden_lw.py")
    pu = _load("pu", "paper2_product_uncertainty.py"); mb = pu.mb; ea = pu.ea
    CH = pu.CH; ERRS = mb.ERR_LEVELS["sounding"]
    rng = np.random.default_rng(51)
    M = J("srf_master_full.json"); A4 = J("block_a_calibrated.json")["A4"]; B = J("error_budget.json")
    import paper2_lw_adopted as _lwa
    LW_ADOPTED = _lwa.adopted()
    SPECTRAL = args.lw_form == "spectral"
    arch_name = "product_uncertainty_local.json" if SPECTRAL else "product_uncertainty_local_proxy.json"
    maps = J("srf_maps.json"); ARCH = J(arch_name)
    assert ARCH["config"].get("lw_form", "proxy") == args.lw_form, "the archived record is not of the requested longwave form"
    if SPECTRAL:
        import paper2_ref6_lw_monthly as lwm
        assert lwm.BANDS == BANDS and lwm.MONTHS == MONTHS
        T = np.load(lwm.TERMS); FULL = J("lw_full_column.json")
    FB = J("ref6_finite_burden.json") if (OUT / "ref6_finite_burden.json").exists() else None
    blockA = _load("blocka", "paper2_block_a_calibrated.py"); lw = _load("srflw", "analyze_srf_lw.py"); airs = _load("airs", "paper2_airs_lw_scene.py")
    P = np.load(PTS_LIN); PD = np.load(PTS); PX = np.load(PTS_X); lat = P["lat"]; wl = np.cos(np.deg2rad(lat)); idx = PD["lat_idx"]
    bsel = [(lat >= lo) & (lat < hi) for lo, hi in BANDS]
    bmean = lambda y: np.array([np.sum(y[..., b] * wl[b], axis=-1) / wl[b].sum() for b in bsel])
    lat_s = lat[idx]; wl_s = wl[idx]; bsel_s = [(lat_s >= lo) & (lat_s < hi) for lo, hi in BANDS]
    bsum_s = lambda y: np.array([np.sum(y[..., b] * wl_s[b], axis=-1) for b in bsel_s])                  # (band, month)
    counts = pl.orbit_counts()
    tab_s = ea.build_tables("sulfate"); tab_c = blockA.build_tables_range("sulfate", blockA.COARSE_RAD_RANGE_M, blockA.COARSE_N_RAD, "coarse")
    cal = blockA.two_component_spectrum(tab_s, tab_c, blockA.CAL_QUIET)
    s_b = np.array([ea.k_ext_at(cal, c) / ea.k_ext_at(cal, ea.ANCHOR_NM) for c in CH])
    lam = np.geomspace(lw.LAM_LW_UM[0] * 1e-6, lw.LAM_LW_UM[1] * 1e-6, lw.N_LAM_LW)
    U_ann = bmean(airs.scene_U_toa(lam, lat, "all").T).reshape(len(BANDS), -1)
    U_mon = np.array([bmean(airs.scene_U_toa(lam, lat, "all", months=[m]).T) for m in MONTHS])
    ia_lat = np.array(maps["interannual_albedo_term"]["lat"]); ia = np.array(maps["interannual_albedo_term"]["srf_error_spectral"]) * 100
    ia_band = np.array([np.sum(np.interp(lat[b], ia_lat, ia) * wl[b]) / wl[b].sum() for b in bsel])
    alb_glob = B["combined"]["albedo_global"]["value"]; unmix = B["combined"]["unmix_residual_per_wm2"]["value"]
    TD = tau_dep(); D_A = 1.90
    VAR = ("linear", "depth_truth", "depth_both", "exact_truth", "exact_truth_depth_est")

    R = dict(note=__doc__.split("Usage:")[0].strip(), n_mc=args.n_mc, months=MONTH_NAMES, bands=[f"{lo:+d}..{hi:+d}" for lo, hi in BANDS],
             latitudes_of_the_depth_factor=lat_s.tolist(), latitudes_of_the_exact_columns=PX["lat"].tolist(), variants=VAR, unmix_term_pct_of_sw_record=unmix, lw_form=args.lw_form, archived_record=arch_name, materials={})

    for m in MATS:
        tab = ea.build_tables(m)
        pts = [p for p in M["points"] if p["material"] == m]
        env_i = [i for i, p in enumerate(pts) if p["family"] == "envelope"]; coag_i = [i for i, p in enumerate(pts) if p["family"] == "coag"]
        i_nom = next(i for i, p in enumerate(pts) if p["family"] == "coag" and p["N"] == 1.0 and abs(p["sigma"] - ea.NOMINAL_SIGMA) < 1e-9)
        key = lambda p: f"{m}|{p['rmed_nm']:.3f}|{p['sigma']:.3f}"
        Ksw = np.array([bmean(P[key(p)]) for p in pts])                                                  # (state, band, month)
        # the depth factor of each state: chain forcing with the factors over the linear conversion, same latitudes
        g_t = np.array([bsum_s(PD[key(p)]) / bsum_s(P[key(p)][:, idx]) for p in pts])                    # (state, band, month)
        g_x = np.array([PX[key(p)].T for p in pts])                                                      # (state, band, month) exact
        phi = np.array([p["phi"] for p in pts]); S0 = -pts[i_nom]["srf_sw_glob"] / (pts[i_nom]["scene_part"] * pts[i_nom]["phi"])
        fam = mb._family(tab, np.geomspace(80.0, 800.0, 41), np.linspace(1.05, 1.60, 12))
        rr = np.array(sorted({pts[i]["rmed_nm"] for i in env_i})); sg = np.array(sorted({pts[i]["sigma"] for i in env_i}))
        eidx = {(pts[i]["rmed_nm"], pts[i]["sigma"]): i for i in env_i}
        xy_f = np.stack([np.log(np.clip(fam["rmed"], rr[0], rr[-1])), np.clip(fam["sigma"], sg[0], sg[-1])], axis=1)
        xy_c = np.stack([np.log([pts[i]["rmed_nm"] for i in coag_i]), [pts[i]["sigma"] for i in coag_i]], axis=1)
        r_t = np.array([lw.lw_abs_ratio(m, [(p["rmed_nm"], p["sigma"], 1.0)], lam) for p in pts])
        r_f = np.array([lw.lw_abs_ratio(m, [(a, b, 1.0)], lam) for a, b in zip(fam["rmed"], fam["sigma"])])
        tau_d = TD[m]
        a_t = flw.absorptance(r_t * tau_d, D_A) / (D_A * tau_d); a_f = flw.absorptance(r_f * tau_d, D_A) / (D_A * tau_d)     # slab absorptance per unit tau over D_a
        lwz = bmean(np.asarray(LW_ADOPTED["fresh"][m]["zonal"]))
        if SPECTRAL:
            assert np.allclose(np.stack([fam["rmed"], fam["sigma"]], axis=1), np.array(lwm.C.family_states()))
            LWS = lwm.longwave_forms(T, m, i_nom, lwz, lwm.fresh_e_zone(FULL, m))                        # (state, band, month)
        S_fam = np.stack([fam["s"][c] for c in CH[1:]], axis=1)
        ka = np.array([p["k_ext_channels"]["448"] for p in pts])
        a_true = np.stack([np.array([p["k_ext_channels"][f"{c:.0f}"] for p in pts]) / ka for c in CH], axis=1)
        tau_tg = A4["tau449_per_tg"][m]; dtau_b = A4["dtau449_per_sounding"][m]; dep = blockA.DEPLOYMENT_TG[m]
        assert abs(dep * tau_tg / tau_d - 1) < 1e-9
        unmix_dep = FB["materials"][m]["unmixing_residual"]["at_deployment_same_rule"]["residual_pct_of_sw_largest_budget"] if FB else None

        def weights(s_obs, Cinv):
            d = S_fam[None, :, :] - s_obs[:, None, :]
            chi2 = np.einsum("nij,jk,nik->ni", d, Cinv, d)
            w = np.exp(-0.5 * (chi2 - chi2.min(axis=1, keepdims=True))); w /= w.sum(axis=1, keepdims=True)
            return w

        cells = {}
        for ib, bn in enumerate(R["bands"]):
            for im, mn in enumerate(MONTH_NAMES):
                N = int(counts[ib, MONTHS[im]])
                if N == 0:
                    cells[f"{bn} {mn}"] = dict(no_product=True, n_soundings=0); continue
                t_sw = Ksw[:, ib, im]; g = g_t[:, ib, im]; gx = g_x[:, ib, im]
                sc_t = t_sw / (-S0 * phi)
                itp = RegularGridInterpolator((np.log(rr), sg), np.array([[sc_t[eidx[(a, b)]] for b in sg] for a in rr]), bounds_error=False, fill_value=None)
                itg = RegularGridInterpolator((np.log(rr), sg), np.array([[g[eidx[(a, b)]] for b in sg] for a in rr]), bounds_error=False, fill_value=None)
                f_sw = -S0 * fam["q"] * itp(xy_f); g_f = itg(xy_f)
                res_g = itg(xy_c) / g[coag_i] - 1
                w_nom = np.trapezoid(r_t[i_nom] * U_ann[ib], lam)
                Um = U_mon[im, ib][None, :]
                t_lw = lwz[ib] * np.trapezoid(r_t * Um, lam, axis=1) / w_nom
                f_lw = lwz[ib] * np.trapezoid(r_f * Um, lam, axis=1) / w_nom
                if SPECTRAL:
                    t_lw = LWS["truth"]["spectral"][:, ib, im]; f_lw = LWS["fam"]["spectral"][:, ib, im]
                s_t = np.trapezoid(a_t * Um, lam, axis=1) / np.trapezoid(r_t * Um, lam, axis=1)             # slab over thin, truth states
                s_f = np.trapezoid(a_f * Um, lam, axis=1) / np.trapezoid(r_f * Um, lam, axis=1)
                truth = dict(linear=(t_sw, t_sw + t_lw), depth_truth=(t_sw * g, t_sw * g + t_lw * s_t), depth_both=(t_sw * g, t_sw * g + t_lw * s_t),
                             exact_truth=(t_sw * gx, t_sw * gx + t_lw * s_t), exact_truth_depth_est=(t_sw * gx, t_sw * gx + t_lw * s_t))
                f_net = f_sw + f_lw
                d_sw = f_sw * (g_f - 1.0); d_net = d_sw + f_lw * (s_f - 1.0)                                # the depth terms of the estimator, at tau_dep
                errsN = {ch: e / np.sqrt(N) for ch, e in ERRS.items()}
                C = mb._cov(CH, errsN); Cinv = np.linalg.inv(C); sig = np.array([errsN[c] for c in CH]); sb = (dtau_b / np.sqrt(N)) / (dep * tau_tg)
                E = {v: {k: [] for k in ("sw", "sw_abs", "net_abs")} for v in VAR}
                for i in range(len(pts)):
                    eps = rng.normal(size=(args.n_mc, 3)) * sig[None, :]; db = rng.normal(size=args.n_mc) * sb
                    a_obs = np.clip(a_true[i][None, :] * (1 + eps) + db[:, None] * s_b[None, :], 1e-6, None)
                    amp = a_obs[:, 0] / a_true[i, 0]; s_obs = np.log(a_obs[:, 1:] / a_obs[:, :1])
                    w = weights(s_obs, Cinv)
                    Fs_lin = (w @ f_sw) * amp; Fn_lin = (w @ f_net) * amp
                    Fs_dep = Fs_lin + (w @ d_sw) * amp ** 2; Fn_dep = Fn_lin + (w @ d_net) * amp ** 2
                    for v, (Fs, Fn) in dict(linear=(Fs_lin, Fn_lin), depth_truth=(Fs_lin, Fn_lin), depth_both=(Fs_dep, Fn_dep),
                                            exact_truth=(Fs_lin, Fn_lin), exact_truth_depth_est=(Fs_dep, Fn_dep)).items():
                        ts, tn = truth[v][0][i], truth[v][1][i]
                        E[v]["sw"].append(Fs / ts - 1); E[v]["sw_abs"].append(Fs - ts); E[v]["net_abs"].append(Fn - tn)
                c = dict(n_soundings=N, depth_factor_sw_exact_nominal=float(gx[i_nom]), depth_factor_sw_exact_states=[float(gx.min()), float(gx.max())],
                         net_nominal_exact_depth_per_tau=float(truth["exact_truth"][1][i_nom]), depth_factor_sw_nominal=float(g[i_nom]), depth_factor_lw_nominal=float(s_t[i_nom]),
                         depth_factor_sw_states=[float(g.min()), float(g.max())], depth_factor_lw_states=[float(s_t.min()), float(s_t.max())],
                         depth_factor_interpolation_residual_rms_pct=float(np.sqrt(np.mean(res_g ** 2)) * 100),
                         net_nominal_linear_per_tau=float(truth["linear"][1][i_nom]), net_nominal_depth_per_tau=float(truth["depth_both"][1][i_nom]))
                for v in VAR:
                    sw = np.array(E[v]["sw"]) * 100; na = np.array(E[v]["net_abs"])
                    tsn, tnn = abs(truth[v][0][i_nom]), abs(truth[v][1][i_nom])
                    o = dict(sw_std=float(sw.std()), sw_bias=float(sw.mean()), net_std_pct=float(na.std() / tnn * 100), net_bias_pct=float(na.mean() / tnn * 100 * np.sign(truth[v][1][i_nom])),
                             net_rms_pct=float(np.sqrt(np.mean(na ** 2)) / tnn * 100))
                    for nm, extra in (("climatology_only", [alb_glob, ia_band[ib]]), ("with_concurrent_radiometry", [alb_glob, unmix]),
                                      ("with_concurrent_radiometry_unmix_at_deployment", [alb_glob, unmix_dep if unmix_dep is not None else unmix])):
                        sc = float(np.sum(np.square(np.array(extra) / 100 * tsn)))
                        o["total_" + nm] = float(np.sqrt(na.std() ** 2 + sc) / tnn * 100)
                        o["total_with_bias_" + nm] = float(np.sqrt(np.mean(na ** 2) + sc) / tnn * 100)
                    c[v] = o
                cells[f"{bn} {mn}"] = c
            print(f"{m} band {bn} done", flush=True)
        ok = [c for c in cells.values() if not c.get("no_product")]

        def dist(fn):
            v = np.array([fn(c) for c in ok]); return dict(n=int(len(v)), median=float(np.median(v)), min=float(v.min()), max=float(v.max()))
        dom = {}
        for v in VAR:
            dom[v] = {k: dist(lambda c, k=k, v=v: c[v][k]) for k in ok[0][v]}
            dom[v]["cells_within_10pct_climatology"] = int(sum(c[v]["total_climatology_only"] <= 10 for c in ok))
            dom[v]["cells_within_5pct_radiometry"] = int(sum(c[v]["total_with_concurrent_radiometry"] <= 5 for c in ok))
            dom[v]["cells_within_10pct_climatology_with_bias"] = int(sum(c[v]["total_with_bias_climatology_only"] <= 10 for c in ok))
            dom[v]["cells_within_5pct_radiometry_with_bias"] = int(sum(c[v]["total_with_bias_with_concurrent_radiometry"] <= 5 for c in ok))
        dom["depth_factor_sw_exact_nominal"] = dist(lambda c: c["depth_factor_sw_exact_nominal"])
        dom["net_exact_depth_over_linear_nominal"] = dist(lambda c: c["net_nominal_exact_depth_per_tau"] / c["net_nominal_linear_per_tau"])
        dom["depth_factor_sw_nominal"] = dist(lambda c: c["depth_factor_sw_nominal"]); dom["depth_factor_lw_nominal"] = dist(lambda c: c["depth_factor_lw_nominal"])
        dom["depth_factor_interpolation_residual_rms_pct"] = dist(lambda c: c["depth_factor_interpolation_residual_rms_pct"])
        dom["net_depth_over_linear_nominal"] = dist(lambda c: c["net_nominal_depth_per_tau"] / c["net_nominal_linear_per_tau"])
        # the archived record, same statistics (check of the replay)
        ac = [c for c in ARCH["materials"][m]["cells"].values() if not c.get("no_product")]
        nn = lambda c: abs(c["net_per_tg_nominal_W_m2"])
        med = lambda fn: float(np.median([fn(c) for c in ac]))
        dom["archived_record_medians"] = dict(sw_std=med(lambda c: c["deployment"]["sw"]["std"]), sw_bias=med(lambda c: c["deployment"]["sw"]["bias"]),
                                              net_std_pct=med(lambda c: c["deployment"]["net"]["abs_std_per_tg"] / nn(c) * 100),
                                              total_climatology_only=med(lambda c: c["deployment"]["totals"]["climatology_only"]["abs_over_abs_net_nominal_pct"]),
                                              total_with_concurrent_radiometry=med(lambda c: c["deployment"]["totals"]["with_concurrent_radiometry"]["abs_over_abs_net_nominal_pct"]))
        R["materials"][m] = dict(domain=dom, cells=cells, deployment_burden_tg=dep, tau_448_deployment=tau_d, unmix_term_at_deployment_pct_of_sw=unmix_dep)
        for v in VAR:
            d = dom[v]
            print(f"{m:9s} {v:22s} SW std {d['sw_std']['median']:.2f} bias {d['sw_bias']['median']:+.2f} | net std {d['net_std_pct']['median']:.2f} bias {d['net_bias_pct']['median']:+.2f} | "
                  f"clim {d['total_climatology_only']['median']:.2f} ({d['total_climatology_only']['min']:.2f}-{d['total_climatology_only']['max']:.2f}) rad "
                  f"{d['total_with_concurrent_radiometry']['median']:.2f} ({d['total_with_concurrent_radiometry']['min']:.2f}-{d['total_with_concurrent_radiometry']['max']:.2f}) | "
                  f"with bias: clim {d['total_with_bias_climatology_only']['median']:.2f} rad {d['total_with_bias_with_concurrent_radiometry']['median']:.2f}", flush=True)
        print(f"{m:9s} archived     " + json.dumps({k: round(v, 2) for k, v in dom["archived_record_medians"].items()}), flush=True)
    try:
        R["config"] = __import__("paper2_config").record_meta()
    except Exception:
        pass
    out = OUT / ("ref6_uncertainty_local_depth_spectral.json" if SPECTRAL else "ref6_uncertainty_local_depth.json")
    json.dump(R, open(out, "w"), indent=1, default=float)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--points", action="store_true"); ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--n-mc", type=int, default=200); ap.add_argument("--exact", action="store_true")
    ap.add_argument("--lw-form", choices=("proxy", "spectral"), default="proxy"); args = ap.parse_args()
    if args.points:
        points(args.jobs)
    elif args.exact:
        exact(args.jobs)
    else:
        main(args)
