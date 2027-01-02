"""paper2_ref6_lw_monthly.py -- the explicit monthly spectral longwave of every particle
state, cell and material against the scaled proxy of paper2_product_uncertainty_local.py, and the joint retrieval-to-product
experiment of that script rerun with common random numbers under either longwave on either side.

Longwave of a state in a cell (10-degree band, month), per unit optical depth at 448 nm:

  proxy      (the published experiment)  the adopted ANNUAL zonal factor of the injected size distribution times
             int r_state U_toa(band, month) / int r_fresh U_toa(band, annual), r the absorption per unit anchor extinction;
  spectral   L = I - e H on the monthly scene, the construction of paper2_lw_full_column.py by latitude:
               I = int tbar r [1.90 U - 2 pi B(T)] dl,  H = int r [1.90 (U + W) - 4 pi B(T)] dl,
             U the monthly zonal AIRS all-sky spectrum carried to the layer through the same above-layer slab (tbar, W),
             T the ANNUAL layer temperature of the latitude, e the adopted FRESH-particle value of the latitude
             (lw_full_column.json), averaged over the band with cosine weights;
  spectral, e of the state   the same with e of each particle state from the line-by-line columns
             (paper2_ref6_e_states.py, ref6_e_states.json), assigned to latitude as the adopted one;
  instantaneous   I alone (no adjustment).

Experiment: a copy of paper2_product_uncertainty_local.main with the same random-number sequence (seed 51 reproduces
product_uncertainty_local_proxy.json, the archived record of the proxy form, for the configuration 'proxy/proxy', and the
adopted record product_uncertainty_local.json for 'spectral/spectral' with the denominator pct_own); every configuration (estimator / simulated truth) is
evaluated on the SAME draws.  Statistics per cell: bias, standard deviation and RMS of the absolute error pooled over the 63
states and the draws, in per cent of (i) the Table-D1 denominator, the proxy net of the injected size distribution in the
cell, and (ii) the nominal net of the truth of the configuration; the two products add the scene terms of the published
record (albedo climatology alone: global albedo term and the interannual term of the band; concurrent radiometry: global
albedo term and the unmixing residual) in quadrature to the standard deviation; rms_total^2 = bias^2 + std_total^2.

Outputs: outputs/paper2/ref6_lw_monthly_terms.npz (the longwave terms), outputs/paper2/ref6_lw_monthly_seed<seed>.json
Usage:   python scripts/paper2_ref6_lw_monthly.py --terms
         python scripts/paper2_ref6_lw_monthly.py [--seed 51] [--n-mc 200]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
sys.path.insert(0, str(_THIS.parent.parent)); sys.path.insert(0, str(_THIS.parent))
import paper2_ref6_common as C

OUT = C.OUT
TERMS = OUT / "ref6_lw_monthly_terms.npz"
# the published proxy record, archived when the spectral form was adopted in paper2_product_uncertainty_local.py
PUB_NAME = "product_uncertainty_local_proxy.json"
MATS = C.MATS
MONTHS = [0, 3, 6, 9]; MONTH_NAMES = ["January", "April", "July", "October"]
BANDS = [(lo, lo + 10) for lo in range(-60, 60, 10)]
BAND_NAMES = [f"{lo:+d}..{hi:+d}" for lo, hi in BANDS]
D_A = 1.90
ZN = ("tropical", "midlatitude", "subarctic"); NODES = (15.0, 45.0, 60.0)


def terms() -> None:
    """I and H (by zone weight of e) of every state and family member, per band, annual and the four months; the proxy integrals."""
    qp = C.load("qp", "analyze_q_profile.py"); srflw, ext2alb = qp.srflw, qp.ext2alb
    lwm = qp.lwab_module(); airs = lwm.airs
    P = np.load(OUT / "product_uncertainty_local_points.npz"); lat = P["lat"]; wl = np.cos(np.deg2rad(lat))
    bsel = [(lat >= lo) & (lat < hi) for lo, hi in BANDS]
    lam, tbar, wdown = qp.above_slab(20.0)
    lam_c = C.lam_grid(srflw)
    T0 = srflw.t_layer(lat)
    B = np.array([np.pi * ext2alb.planck_B(lam, float(t)) for t in T0])                     # (lat, lam)
    ok = tbar >= lwm.TBAR_MIN
    cz = np.array([np.interp(np.abs(lat), NODES, np.eye(3)[k]) for k in range(3)])          # (zone, lat): e(lat) = sum_z cz e_z
    # trapezoid weights on lam and the linear interpolation operator lam_c -> lam (qp.on_grid: zero outside)
    wt = np.zeros_like(lam); wt[1:] += 0.5 * np.diff(lam); wt[:-1] += 0.5 * np.diff(lam)
    Mint = np.array([np.interp(lam, lam_c, np.eye(len(lam_c))[j], left=0.0, right=0.0) for j in range(len(lam_c))])    # (lam_c, lam)
    bm = lambda y: np.array([np.sum(y[b] * wl[b, None], axis=0) / wl[b].sum() for b in bsel])    # (band, lam) from (lat, lam)
    KI, KH, UT = [], [], []
    lamp = C.lam_grid(srflw)                                                                 # the grid of the proxy (the published script)
    for months in (None, [0], [3], [6], [9]):
        U_toa = airs.scene_U_toa(lam, lat, "all", months=months)
        U = np.where(ok[None, :], (U_toa - wdown[None, :]) / np.where(ok, tbar, 1.0)[None, :], B)
        aI = tbar[None, :] * (D_A * U - 2.0 * B); aH = D_A * (U + wdown[None, :]) - 4.0 * B
        KI.append((bm(aI) * wt[None, :]) @ Mint.T)                                            # (band, lam_c)
        KH.append(np.array([(bm(cz[k][:, None] * aH) * wt[None, :]) @ Mint.T for k in range(3)]))   # (zone, band, lam_c)
        Up = airs.scene_U_toa(lamp, lat, "all", months=months)
        UT.append(np.array([np.sum(Up[b] * wl[b, None], axis=0) / wl[b].sum() for b in bsel]))   # (band, lam_c) TOA spectrum of the proxy
        print("scene", months, flush=True)
    KI = np.array(KI); KH = np.array(KH); UT = np.array(UT)                                  # (t, band, lam_c), (t, zone, band, lam_c)
    wp = np.zeros_like(lamp); wp[1:] += 0.5 * np.diff(lamp); wp[:-1] += 0.5 * np.diff(lamp)
    rc = C.r_cache(); out = dict(lat=lat, T_layer=T0)
    for m in MATS:
        for kind in ("truth", "fam"):
            r = rc[f"{m}|{kind}"]                                                            # (state, lam_c)
            out[f"{m}|{kind}|I"] = np.einsum("sl,tbl->stb", r, KI)                           # (state, t, band)
            out[f"{m}|{kind}|H"] = np.einsum("sl,tzbl->stzb", r, KH)                         # (state, t, zone, band)
            out[f"{m}|{kind}|P"] = np.einsum("sl,tbl->stb", r * wp[None, :], UT)             # proxy integral int r U_toa
    np.savez_compressed(TERMS, **out); print("wrote", TERMS)


def fresh_e_zone(full: dict, m: str) -> np.ndarray:
    """The adopted fresh-particle e of the three zones (lw_full_column.json)."""
    return np.array([full["states"][m]["e_zone"][z] for z in ZN])


def _mo(x):
    return np.moveaxis(x[:, 1:], 1, 2)                                                                    # (state, t, band) -> (state, band, month)


def spectral_lw(I, H, e):
    """L = I - e H, (state, band, month); e per zone (3,) or per state and zone (state, 3)."""
    return _mo(I - np.einsum("z,stzb->stb", e, H)) if np.ndim(e) == 1 else _mo(I - np.einsum("sz,stzb->stb", e, H))


def longwave_forms(T, m: str, i_nom: int, lwz: np.ndarray, ez: np.ndarray) -> dict:
    """The longwave per unit optical depth of every truth state and family member of material m, (state, band, month), from
    the cached terms T (stage --terms): 'proxy' (the adopted annual zonal factor lwz of the band scaled by the ratio of
    absorption-weighted outgoing spectra), 'spectral' (L = I - e H on the monthly scene with the fresh e of the zones, ez)
    and 'irf' (I alone).  Shared with paper2_product_uncertainty_local.py."""
    It, Ht, Pt = T[f"{m}|truth|I"], T[f"{m}|truth|H"], T[f"{m}|truth|P"]
    If, Hf, Pf = T[f"{m}|fam|I"], T[f"{m}|fam|H"], T[f"{m}|fam|P"]
    w_nom = Pt[i_nom, 0]                                                                                  # (band,) annual proxy integral of the injected PSD
    LW = dict(truth={}, fam={})
    LW["truth"]["proxy"] = lwz[None, :, None] * _mo(Pt) / w_nom[None, :, None]
    LW["fam"]["proxy"] = lwz[None, :, None] * _mo(Pf) / w_nom[None, :, None]
    LW["truth"]["spectral"] = spectral_lw(It, Ht, ez); LW["fam"]["spectral"] = spectral_lw(If, Hf, ez)
    LW["truth"]["irf"] = _mo(It); LW["fam"]["irf"] = _mo(If)
    return LW


def main(args) -> None:
    from scipy.interpolate import RegularGridInterpolator
    pu = C.load("pu", "paper2_product_uncertainty.py"); mb = pu.mb; ea = pu.ea
    CH = pu.CH; ERRS = mb.ERR_LEVELS["sounding"]
    loc = C.load("loc", "paper2_product_uncertainty_local.py")
    rng = np.random.default_rng(args.seed)
    J = C.J
    M = J("srf_master_full.json"); A4 = J("block_a_calibrated.json")["A4"]; Bud = J("error_budget.json")
    import paper2_lw_adopted as _lwa
    LW_ADOPTED = _lwa.adopted(); FULL = J("lw_full_column.json")
    maps = J("srf_maps.json"); G = J("product_uncertainty.json"); PUB = J(PUB_NAME)
    blockA = C.load("blocka", "paper2_block_a_calibrated.py")
    P = np.load(OUT / "product_uncertainty_local_points.npz"); lat = P["lat"]; wl = np.cos(np.deg2rad(lat))
    bsel = [(lat >= lo) & (lat < hi) for lo, hi in BANDS]
    bmean = lambda y: np.array([np.sum(y[..., b] * wl[b], axis=-1) / wl[b].sum() for b in bsel])
    counts = loc.orbit_counts()
    tab_s = ea.build_tables("sulfate"); tab_c = blockA.build_tables_range("sulfate", blockA.COARSE_RAD_RANGE_M, blockA.COARSE_N_RAD, "coarse")
    cal = blockA.two_component_spectrum(tab_s, tab_c, blockA.CAL_QUIET)
    s_b = np.array([ea.k_ext_at(cal, c) / ea.k_ext_at(cal, ea.ANCHOR_NM) for c in CH])
    ia_lat = np.array(maps["interannual_albedo_term"]["lat"]); ia = np.array(maps["interannual_albedo_term"]["srf_error_spectral"]) * 100
    ia_band = np.array([np.sum(np.interp(lat[b], ia_lat, ia) * wl[b]) / wl[b].sum() for b in bsel])
    alb_glob = Bud["combined"]["albedo_global"]["value"]; unmix = Bud["combined"]["unmix_residual_per_wm2"]["value"]
    n_ref = G["sampling"]["per_band_month_within_60deg"]["median"]
    T = np.load(TERMS)
    ES = J("ref6_e_states.json") if (OUT / "ref6_e_states.json").exists() else None
    occ = [(ib, im) for ib in range(len(BANDS)) for im in range(4) if counts[ib, MONTHS[im]] > 0]

    R = dict(note=__doc__.split("Outputs:")[0].strip(), seed=args.seed, n_mc=args.n_mc, months=MONTH_NAMES, bands=BAND_NAMES,
             n_cells_with_product=len(occ),
             denominators="pct_D1: per cent of |proxy net of the injected size distribution in the cell| (the denominator of Table D1); "
                          "pct_own: per cent of |nominal net of the truth of the configuration in the cell|",
             configurations={"proxy/proxy": "published experiment (estimator proxy, truth proxy)",
                             "proxy/spectral": "estimator proxy, truth spectral L = I - e H (fresh e)",
                             "spectral/spectral": "estimator and truth spectral (fresh e)",
                             "spectral/spectral_e_state": "estimator spectral with the fresh e, truth spectral with the e of each state",
                             "proxy/spectral_e_state": "estimator proxy, truth spectral with the e of each state",
                             "spectral/spectral_column_state": "estimator spectral with the fresh e, truth spectral times the full-column/form ratio of each state on the line-by-line columns",
                             "proxy/spectral_column_state": "estimator proxy, truth as in the previous line",
                             "irf/irf": "instantaneous: shortwave plus I, monthly spectra on both sides"},
             materials={})
    if ES is None:
        for k in ("spectral/spectral_e_state", "proxy/spectral_e_state", "spectral/spectral_column_state", "proxy/spectral_column_state"):
            R["configurations"].pop(k)

    def pstats(x):
        x = np.asarray(x, float); a = np.abs(x)
        return dict(mean=float(x.mean()), std=float(x.std()), rms=float(np.sqrt(np.mean(x ** 2))), median_abs=float(np.median(a)),
                    p95_abs=float(np.percentile(a, 95)), max_abs=float(a.max()), min=float(x.min()), max=float(x.max()), n=int(x.size))

    for m in MATS:
        tab = ea.build_tables(m)
        pts = [p for p in M["points"] if p["material"] == m]
        env_i = [i for i, p in enumerate(pts) if p["family"] == "envelope"]; coag_i = [i for i, p in enumerate(pts) if p["family"] == "coag"]
        i_nom = next(i for i, p in enumerate(pts) if p["family"] == "coag" and p["N"] == 1.0 and abs(p["sigma"] - ea.NOMINAL_SIGMA) < 1e-9)
        Ksw = np.array([bmean(P[f"{m}|{p['rmed_nm']:.3f}|{p['sigma']:.3f}"]) for p in pts])              # (state, band, month)
        phi = np.array([p["phi"] for p in pts]); S0 = -pts[i_nom]["srf_sw_glob"] / (pts[i_nom]["scene_part"] * pts[i_nom]["phi"])
        fam = mb._family(tab, C.FAM_RMED, C.FAM_SIGMA)
        assert np.allclose(np.stack([fam["rmed"], fam["sigma"]], axis=1), np.array(C.family_states()))
        rr = np.array(sorted({pts[i]["rmed_nm"] for i in env_i})); sg = np.array(sorted({pts[i]["sigma"] for i in env_i}))
        eidx = {(pts[i]["rmed_nm"], pts[i]["sigma"]): i for i in env_i}
        xy_f = np.stack([np.log(np.clip(fam["rmed"], rr[0], rr[-1])), np.clip(fam["sigma"], sg[0], sg[-1])], axis=1)
        lwz = bmean(np.asarray(LW_ADOPTED["fresh"][m]["zonal"]))                                           # (band,) adopted annual
        S_fam = np.stack([fam["s"][c] for c in CH[1:]], axis=1)
        ka = np.array([p["k_ext_channels"]["448"] for p in pts])
        a_true = np.stack([np.array([p["k_ext_channels"][f"{c:.0f}"] for p in pts]) / ka for c in CH], axis=1)
        tau_tg = A4["tau449_per_tg"][m]; dtau_b = A4["dtau449_per_sounding"][m]; dep = blockA.DEPLOYMENT_TG[m]

        # ---- the longwave of every truth state and family member: (state, band, month)
        ez = fresh_e_zone(FULL, m)                                                                        # adopted fresh e per zone
        It, Ht = T[f"{m}|truth|I"], T[f"{m}|truth|H"]
        LW = longwave_forms(T, m, i_nom, lwz, ez)
        spec = spectral_lw
        ann_spec = (It[i_nom, 0] - ez @ Ht[i_nom, 0])                                                     # (band,) annual spectral, injected PSD
        ann_check = dict(rule="annual spectral L of the injected PSD per band over the adopted annual zonal factor of the band, minus one",
                         max_abs=float(np.max(np.abs(ann_spec / lwz - 1))), values=(ann_spec / lwz - 1).tolist())
        if ES is not None:
            ezs = np.array([ES["materials"][m]["e_zone_state"][z] for z in ZN]).T                         # (state, zone)
            LW["truth"]["spectral_e_state"] = spec(It, Ht, ezs)
            # the state dependence of the adjustment without a division by the heating: the spectral value times the ratio of the
            # full-column value to the fresh-e form on the line-by-line columns (relative to the injected PSD), zone values
            # interpolated to the centre of the band
            qz = np.array([ES["materials"][m]["full_over_form_zone_state"][z] for z in ZN]).T            # (state, zone)
            cb = np.array([np.interp(abs(0.5 * (lo + hi)), NODES, np.eye(3)[k]) for k in range(3) for lo, hi in BANDS]).reshape(3, len(BANDS))
            LW["truth"]["spectral_column_state"] = LW["truth"]["spectral"] * (qz @ cb)[:, :, None]
        configs = [("proxy/proxy", "proxy", "proxy"), ("proxy/spectral", "proxy", "spectral"), ("spectral/spectral", "spectral", "spectral")]
        if ES is not None:
            configs += [("spectral/spectral_e_state", "spectral", "spectral_e_state"), ("proxy/spectral_e_state", "proxy", "spectral_e_state"),
                        ("spectral/spectral_column_state", "spectral", "spectral_column_state"), ("proxy/spectral_column_state", "proxy", "spectral_column_state")]
        configs += [("irf/irf", "irf", "irf")]
        fam_keys = sorted({c[1] for c in configs})

        # ---- item 1: the two monthly longwave calculations on the same states (no retrieval)
        den = np.abs(Ksw[i_nom] + LW["truth"]["proxy"][i_nom])                                            # (band, month) D1 denominator per tau
        sel = np.array([[counts[ib, MONTHS[im]] > 0 for im in range(4)] for ib in range(len(BANDS))])
        def paired(a, b):
            d = (LW["truth"][a] - LW["truth"][b]) / den[None] * 100                                       # (state, band, month) % of nominal net
            dd = d[:, sel]                                                                                # (state, 46)
            fam_of = np.array([p["family"] for p in pts])
            o = dict(all_states=pstats(dd), coagulation=pstats(dd[fam_of == "coag"]), envelope=pstats(dd[fam_of == "envelope"]),
                     fresh=dict(**pstats(dd[i_nom]), by_cell={f"{BAND_NAMES[ib]} {MONTH_NAMES[im]}": float(d[i_nom, ib, im]) for ib, im in occ}),
                     per_cell_over_states={f"{BAND_NAMES[ib]} {MONTH_NAMES[im]}": dict(mean=float(d[:, ib, im].mean()), std=float(d[:, ib, im].std()),
                                                                                        rms=float(np.sqrt(np.mean(d[:, ib, im] ** 2))), max_abs=float(np.abs(d[:, ib, im]).max()))
                                           for ib, im in occ},
                     by_month={MONTH_NAMES[im]: pstats(d[:, sel[:, im], im]) for im in range(4)},
                     per_state_over_cells_mean=dd.mean(axis=1).tolist(), per_state_over_cells_std=dd.std(axis=1).tolist())
            k = np.unravel_index(np.argmax(np.abs(d) * sel[None]), d.shape)
            o["location_of_max"] = dict(state=dict(family=pts[k[0]]["family"], rmed_nm=pts[k[0]]["rmed_nm"], sigma=pts[k[0]]["sigma"]),
                                        cell=f"{BAND_NAMES[k[1]]} {MONTH_NAMES[k[2]]}", value=float(d[k]))
            # variance decomposition of the difference: state and cell
            o["variance_share"] = dict(between_cells=float(dd.mean(axis=0).var() / dd.var()), between_states=float(dd.mean(axis=1).var() / dd.var()))
            return o
        paired_rec = dict(rule="(first minus second) longwave of the same state and cell, per cent of |proxy net of the injected PSD in the cell|; "
                               "63 states x 46 occupied cells",
                          spectral_minus_proxy=paired("spectral", "proxy"), annual_normalisation_check=ann_check)
        if ES is not None:
            paired_rec["spectral_e_state_minus_spectral"] = paired("spectral_e_state", "spectral")
            paired_rec["spectral_e_state_minus_proxy"] = paired("spectral_e_state", "proxy")
            paired_rec["spectral_column_state_minus_spectral"] = paired("spectral_column_state", "spectral")
            paired_rec["spectral_column_state_minus_proxy"] = paired("spectral_column_state", "proxy")
        irf_den = np.abs(Ksw[i_nom] + LW["truth"]["irf"][i_nom])
        paired_rec["cells_with_a_state_of_net_warming"] = {
            k: [f"{BAND_NAMES[ib]} {MONTH_NAMES[im]}" for ib, im in occ if np.any(Ksw[:, ib, im] + LW["truth"][k][:, ib, im] >= 0)] for k in LW["truth"]}

        def weights_of(s_obs, Cinv):
            d = S_fam[None, :, :] - s_obs[:, None, :]
            chi2 = np.einsum("nij,jk,nik->ni", d, Cinv, d)
            w = np.exp(-0.5 * (chi2 - chi2.min(axis=1, keepdims=True))); w /= w.sum(axis=1, keepdims=True)
            return w

        def run(t_sw, t_net, f_sw, f_net, errs, sb, noise=1.0):
            """t_net: {truth key: (state,)}, f_net: {family key: (member,)}; the draws are those of the published script."""
            Cm = mb._cov(CH, errs); Cinv = np.linalg.inv(Cm); sig = np.array([errs[c] for c in CH])
            E = {c[0]: [] for c in configs}; E["sw_rel"] = []; E["net_rel_pub"] = []
            for i in range(len(pts)):
                n_d = args.n_mc if noise else 1
                eps = rng.normal(size=(n_d, 3)) * sig[None, :] * noise; db = rng.normal(size=n_d) * sb * noise
                a_obs = np.clip(a_true[i][None, :] * (1 + eps) + db[:, None] * s_b[None, :], 1e-6, None)
                amp = a_obs[:, 0] / a_true[i, 0]; s_obs = np.log(a_obs[:, 1:] / a_obs[:, :1])
                w = weights_of(s_obs, Cinv)
                Fs = (w @ f_sw) * amp; Fn = {k: (w @ f_net[k]) * amp for k in fam_keys}
                E["sw_rel"].append(Fs / t_sw[i] - 1); E["net_rel_pub"].append(Fn["proxy"] / t_net["proxy"][i] - 1)
                for name, fk, tk in configs:
                    E[name].append(Fn[fk] - t_net[tk][i])
            return {k: np.array(v) for k, v in E.items()}

        cells = {}
        for ib, bn in enumerate(BAND_NAMES):
            for im, mn in enumerate(MONTH_NAMES):
                N = int(counts[ib, MONTHS[im]])
                t_sw = Ksw[:, ib, im]
                sc_t = t_sw / (-S0 * phi)
                grid = np.array([[sc_t[eidx[(a, b)]] for b in sg] for a in rr])
                itp = RegularGridInterpolator((np.log(rr), sg), grid, bounds_error=False, fill_value=None)
                f_sw = -S0 * fam["q"] * itp(xy_f)
                t_net = {k: t_sw + v[:, ib, im] for k, v in LW["truth"].items()}
                f_net = {k: f_sw + v[:, ib, im] for k, v in LW["fam"].items()}
                c = dict(n_soundings=N, K_sw_nominal=float(t_sw[i_nom]), K_net_nominal={k: float(v[i_nom]) for k, v in t_net.items()},
                         K_lw_nominal={k: float(v[i_nom, ib, im]) for k, v in LW["truth"].items()},
                         n_states_net_warming={k: int(np.sum(v >= 0)) for k, v in t_net.items()})
                if N == 0:
                    c["no_product"] = True; cells[f"{bn} {mn}"] = c; continue
                errsN = {ch: e / np.sqrt(N) for ch, e in ERRS.items()}
                d1 = abs(t_net["proxy"][i_nom])
                def summarize(E):
                    o = {}
                    pub = E["net_rel_pub"] * 100
                    o["_published_form"] = dict(net_std=float(pub.std()), net_abs_std_per_tau=float(E["proxy/proxy"].std()), sw_std=float((E["sw_rel"] * 100).std()))
                    for name, fk, tk in configs:
                        a = E[name]; own = abs(t_net[tk][i_nom]); pa = np.percentile(a, [2.5, 97.5])
                        bias, std, hw = float(a.mean()), float(a.std()), float(0.5 * (pa[1] - pa[0]))
                        q = dict(abs_bias_per_tau=bias, abs_std_per_tau=std, abs_half_width_95_per_tau=hw, den_D1_per_tau=float(d1), den_own_per_tau=float(own))
                        for dn, dv in (("pct_D1", d1), ("pct_own", own)):
                            r = dict(bias=bias / dv * 100, std=std / dv * 100, rms=float(np.hypot(bias, std)) / dv * 100, half_width_95=hw / dv * 100)
                            for p, extra in (("climatology_only", [alb_glob, ia_band[ib]]), ("with_concurrent_radiometry", [alb_glob, unmix])):
                                sc = np.sqrt(np.sum(np.square(np.array(extra) / 100 * abs(t_sw[i_nom]))))
                                st = float(np.hypot(std, sc))
                                r[p] = dict(std_total=st / dv * 100, rms_total=float(np.hypot(st, bias)) / dv * 100)
                            q[dn] = r
                        o[name] = q
                    return o
                for nm, bur in (("deployment", dep), ("at_1tg", 1.0)):
                    c[nm] = summarize(run(t_sw, t_net, f_sw, f_net, errsN, (dtau_b / np.sqrt(N)) / (bur * tau_tg)))
                # the two remaining runs of the published script, in its order, so that the random-number sequence is the same
                c["convention_1pct_deployment"] = summarize(run(t_sw, t_net, f_sw, f_net, mb.ERR_LEVELS["monthly"], (dtau_b / np.sqrt(n_ref)) / (dep * tau_tg)))
                c["noise_free"] = summarize(run(t_sw, t_net, f_sw, f_net, errsN, 0.0, noise=0.0))
                cells[f"{bn} {mn}"] = c
            print(f"{m} band {bn} done", flush=True)

        live = {k: c for k, c in cells.items() if not c.get("no_product")}
        def dom(bur, name, dn):
            g = lambda f: np.array([f(c[bur][name][dn]) for c in live.values()])
            o = {}
            b = g(lambda r: r["bias"]); o["bias"] = dict(median=float(np.median(b)), min=float(b.min()), max=float(b.max()), max_abs=float(np.abs(b).max()))
            for k in ("std", "rms"):
                v = g(lambda r: r[k]); o[k] = dict(median=float(np.median(v)), min=float(v.min()), max=float(v.max()))
            for p, thr in (("climatology_only", 10.0), ("with_concurrent_radiometry", 5.0)):
                q = {}
                for k in ("std_total", "rms_total"):
                    v = g(lambda r: r[p][k])
                    q[k] = dict(median=float(np.median(v)), min=float(v.min()), max=float(v.max()), cell_of_max=list(live)[int(np.argmax(v))],
                                n_cells_within_threshold=int(np.sum(v <= thr)))
                q["threshold_pct"] = thr; o[p] = q
            return o
        domain = {bur: {name: {dn: dom(bur, name, dn) for dn in ("pct_D1", "pct_own")} for name, _, _ in configs}
                  for bur in ("deployment", "at_1tg", "convention_1pct_deployment", "noise_free")}
        # reproduction of the published record by the configuration proxy/proxy
        rep = None
        if m in PUB["materials"]:
            pc = PUB["materials"][m]["cells"]; dif = []
            for k, c in live.items():
                for bur in ("deployment", "at_1tg"):
                    dif.append(abs(c[bur]["_published_form"]["net_abs_std_per_tau"] / pc[k][bur]["net"]["abs_std_per_tau"] - 1))
                    dif.append(abs(c[bur]["proxy/proxy"]["pct_D1"]["with_concurrent_radiometry"]["std_total"]
                                   - pc[k][bur]["totals"]["with_concurrent_radiometry"]["abs_over_abs_net_nominal_pct"]))
                    dif.append(abs(c[bur]["proxy/proxy"]["pct_D1"]["climatology_only"]["std_total"]
                                   - pc[k][bur]["totals"]["climatology_only"]["abs_over_abs_net_nominal_pct"]))
            rep = dict(rule="proxy/proxy of this run against " + PUB_NAME + ", over the occupied cells, deployment and 1 Tg: largest "
                            "relative difference of the absolute standard deviation and largest difference of the two totals in percentage points",
                       max_difference=float(max(dif)))
        R["materials"][m] = dict(paired_longwave=paired_rec, domain=domain, cells=cells, reproduction_of_published_record=rep,
                                 deployment_burden_tg=dep, tau448_per_tg=tau_tg,
                                 e_zone_fresh=dict(zip(ZN, ez.tolist())))
        d = domain["deployment"]
        for name, _, _ in configs:
            x = d[name]["pct_D1"]; bur = "deployment"
            if name == "irf/irf":
                x = domain["at_1tg"][name]["pct_own"]; bur = "1 Tg, own denominator"
            print(f"{m:9s} {name:26s} [{bur}] bias med {x['bias']['median']:+.2f} maxabs {x['bias']['max_abs']:.2f} | radiometry std {x['with_concurrent_radiometry']['std_total']['median']:.2f}/"
                  f"{x['with_concurrent_radiometry']['std_total']['max']:.2f} rms {x['with_concurrent_radiometry']['rms_total']['median']:.2f}/{x['with_concurrent_radiometry']['rms_total']['max']:.2f} "
                  f"n<=5 {x['with_concurrent_radiometry']['std_total']['n_cells_within_threshold']}/{x['with_concurrent_radiometry']['rms_total']['n_cells_within_threshold']} | clim std "
                  f"{x['climatology_only']['std_total']['median']:.2f}/{x['climatology_only']['std_total']['max']:.2f} rms {x['climatology_only']['rms_total']['median']:.2f}/"
                  f"{x['climatology_only']['rms_total']['max']:.2f} n<=10 {x['climatology_only']['std_total']['n_cells_within_threshold']}/{x['climatology_only']['rms_total']['n_cells_within_threshold']}", flush=True)
        sp = paired_rec["spectral_minus_proxy"]
        print(f"{m:9s} spectral-proxy: all {json.dumps({k: round(v, 3) for k, v in sp['all_states'].items()})}\n          fresh median|d| {sp['fresh']['median_abs']:.3f} "
              f"50-60N Jan {sp['fresh']['by_cell'].get('+50..+60 January')}  annual check {ann_check['max_abs']:.2e}  reproduction {rep and rep['max_difference']:.2e}", flush=True)
    R["config"] = __import__("paper2_config").record_meta()
    out = OUT / f"ref6_lw_monthly_seed{args.seed}.json"
    json.dump(R, open(out, "w"), indent=1, default=float); print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--terms", action="store_true")
    ap.add_argument("--seed", type=int, default=51); ap.add_argument("--n-mc", type=int, default=200); args = ap.parse_args()
    terms() if args.terms else main(args)
