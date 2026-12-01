"""
paper2_scene_verification.py -- verification of the spectral scene of
Paper 2 (Sect. 3.1) against data that do not enter the chain's broadband
closure (round 11, 2026-10-14).

Three checks:

 A. Clear-sky closure of the observed surface + exact Rayleigh model.  The
    chain scales the TEMIS spectral surface LER by a factor c so that the
    modelled clear-sky broadband albedo reproduces the CERES clear-sky
    value.  With c = 1 the model is a prediction of the CERES clear-sky
    albedo from independent data (GOME-2 surface LER, Rayleigh scattering);
    the distribution of c per 1-deg cell and month, by surface class, is
    the closure test.  (c < 1: LER + Rayleigh brighter than CERES clear
    sky, e.g. residual aerosol in the LER or the SWIR extension; c > 1:
    darker, e.g. tropospheric aerosol in the CERES clear-sky flux.)

 B. Spectral shape against DSCOVR/EPIC.  Yang et al. (2018, Remote Sens.
    10, 254) report the sunlit-disk mean reflectance <R>_2 (cosine-of-view
    weighted, SZA < 78 deg) at 340, 443, 680, 780 nm: daily means 0.35,
    0.28, 0.22, 0.25 for 20-31 July 2016 (their Sect. 3.1.1).  EPIC views
    the Earth at 2-12 deg phase angle, so <R>_2 is a near-backscatter
    reflectance, not the spherical albedo: for the Rayleigh part the
    single-scattering backscatter reflectance exceeds the plane albedo by
    the factor P(180)/(4 mu0 beta_R) = 0.75/mu0; clouds and vegetation add
    a 5-15 % hot-spot enhancement (Marshak et al. 2021) that is NOT
    modelled here.  The check therefore compares the spectral SHAPE: the
    model's disk-mean reflectance with the Rayleigh backscatter factor,
    for July, against the four EPIC values, and reports the ratio per
    band.  A proper band-by-band test needs the EPIC L1B/MAIAC products
    (Earthdata login), which this script does not have.

 C. The Rayleigh model itself: the thin-layer forms used until round 10
    against the exact doubling tables, as plane and spherical albedos and
    as the global Rayleigh-only broadband albedo.

Writes outputs/paper2/scene_verification.json (+ scene_verification_cells.npz,
the per-cell data of the figure; `--figure-only` re-draws from them) and
figures/scene_verification.png (the PAPER2 wrapper redirects the figure).
Usage: python scripts/paper2_scene_verification.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))
sys.path.insert(0, str(_THIS.parent))


def _load(name: str, fname: str):
    spec = importlib.util.spec_from_file_location(name, _THIS.parent / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ss = _load("specscene", "analyze_spectral_scene_correction.py")
srfmaps = _load("srfmaps", "analyze_srf_maps.py")
ea = ss.ext2alb
srfgeo = ss.srfgeo
rx = ss.rx
from sage3.atmosphere import xsec_ozone_serdyuchenko  # noqa: E402

OUT = _PARENT / "outputs" / "paper2" / "scene_verification.json"
FIG = _PARENT / "figures" / "scene_verification.png"
LAT_CHUNK = 15
EPIC_NM = np.array([340.0, 443.0, 680.0, 780.0])
EPIC_JULY_2016 = np.array([0.35, 0.28, 0.22, 0.25])      # Yang et al. 2018, <R>_2 daily means, 20-31 July 2016
EPIC_ANNUAL_APPROX = np.array([0.375, 0.29, 0.22, 0.245])  # read off their Fig. 2a (Aug 2015 - Aug 2016), +-0.01
EPIC_FLUXWEIGHTED_2016 = 0.298     # Herman & Ziemke (2026, EGUsphere preprint): 317.5-779.5 nm solar-flux-weighted, 2016
SZA_MAX_DEG = 78.0
CLOUD_HOTSPOT = 1.10               # near-backscatter enhancement of cloud reflectance (Marshak et al. 2021: 5-15 %)


def closure_per_cell(tab: dict, c: dict, aux: dict) -> dict:
    """Solve the observed scene per cell and month; return the surface scale
    c, the unscaled prediction of the clear-sky albedo, and classes."""
    lat, lon = c["lat"], c["lon"]
    n_lat, n_lon = len(lat), len(lon)
    geom = ss.month_geometry(lat)
    c_scale = np.full((12, n_lat, n_lon), np.nan)
    A_pred1 = np.full_like(c_scale, np.nan)
    A_ray = np.full_like(c_scale, np.nan)
    r_cld = np.full_like(c_scale, np.nan)
    lit_all = np.zeros_like(c_scale, dtype=bool)
    t0 = time.time()
    for m, tag in enumerate(ss.MONTHS):
        mu_c, W = geom[tag]
        for i0 in range(0, n_lat, LAT_CHUNK):
            i1 = min(i0 + LAT_CHUNK, n_lat)
            nl = i1 - i0
            W_big = np.repeat(W[i0:i1], n_lon, axis=0)
            A_row = np.nan_to_num(c["A_clim"][m, i0:i1].reshape(-1), nan=0.0)
            Ac_row = np.nan_to_num(c["A_clr_clim"][m, i0:i1].reshape(-1), nan=0.0)
            aux_row = dict(f_cld=aux["f_cld"][m, i0:i1].reshape(-1), p_cld=aux["p_cld"][m, i0:i1].reshape(-1),
                           ler=aux["ler"][m, i0:i1].reshape(nl * n_lon, -1),
                           lat=np.repeat(np.asarray(aux["lat"], float)[i0:i1], n_lon), month=m + 1)   # round 32
            d: dict = {}
            ss.srf_month(tab, mu_c, W_big, A_row, "spectral_obs", Ac_row, aux=aux_row, diag=d)
            ok = (np.isfinite(c["A_clr_clim"][m, i0:i1]).reshape(-1) & ~aux["ler_missing"][m, i0:i1].reshape(-1)
                  & (d["mean_mu"] > 1e-3) & (Ac_row > 0.0))
            c_scale[m, i0:i1] = np.where(ok, d["c_scale"], np.nan).reshape(nl, n_lon)
            A_pred1[m, i0:i1] = np.where(ok, d["A_clr_pred_unscaled"], np.nan).reshape(nl, n_lon)
            A_ray[m, i0:i1] = np.where(ok, d["A_rayleigh_only"], np.nan).reshape(nl, n_lon)
            r_cld[m, i0:i1] = np.where(ok, d["r_cloud"], np.nan).reshape(nl, n_lon)
            lit_all[m, i0:i1] = ok.reshape(nl, n_lon)
        print(f"  closure month {m + 1:2d} [{time.time() - t0:.0f} s]", flush=True)
    # surface classes from the GOME-2 snow/ice/water flag fractions
    snow = np.nan_to_num(aux["snow"], nan=0.0)
    water = np.nan_to_num(aux["water"], nan=0.0)
    cls = np.full(c_scale.shape, 1, dtype=np.int8)         # 0 ocean, 1 land, 2 snow/ice, 3 mixed
    cls[water >= 0.9] = 0
    cls[snow >= 0.5] = 2
    cls[(water < 0.9) & (water > 0.1) & (snow < 0.5)] = 3
    return dict(c_scale=c_scale, A_pred1=A_pred1, A_ray=A_ray, r_cld=r_cld, lit=lit_all, cls=cls)


def class_stats(x: np.ndarray, cls: np.ndarray, lit: np.ndarray, w: np.ndarray) -> dict:
    out = {}
    for k, name in ((None, "all"), (0, "ocean"), (1, "land"), (2, "snow_ice"), (3, "coast_mixed")):
        sel = lit & np.isfinite(x) & (True if k is None else (cls == k))
        if sel.sum() == 0:
            continue
        v, ww = x[sel], w[sel]
        order = np.argsort(v)
        cw = np.cumsum(ww[order]) / ww.sum()
        q = lambda p: float(v[order][np.searchsorted(cw, p)])
        out[name] = dict(n=int(sel.sum()), weighted_mean=float(np.sum(v * ww) / np.sum(ww)),
                         median=q(0.5), p10=q(0.1), p90=q(0.9))
    return out


def epic_comparison(tab: dict, c: dict, aux: dict, month_idx: list[int]) -> dict:
    """Model TOA spectral albedo at the EPIC bands, and the EPIC-like
    sunlit-disk means of the EPIC 'reflectance' R = pi I / F = BRF x mu0
    (the EPIC convention, verified against the level-1B images in
    scripts/paper2_epic_band_test.py): <R>_1 = pixel mean (disk area
    element ~ mu0), <R>_2 = cos(VZA)-weighted, SZA < 78 deg, at exact
    backscatter (mu = mu0, dphi = 0).  Clear part: exact Rayleigh BRF
    (three Fourier modes) over the scaled surface LER; cloudy part: the
    Lambertian cloud layer of the zonal solve under the exact BRF of the
    above-cloud column, cloud hot-spot factor 1.0 and 1.1."""
    lat = c["lat"]
    geom = ss.month_geometry(lat)
    lam = tab["lam"]
    sig_o3 = np.nan_to_num(xsec_ozone_serdyuchenko(lam), nan=0.0)
    tau_o3_col = sig_o3 * ss.O3_DU * ss.DU_M2
    tau_tot = ss.rayleigh_tau(lam)
    f_above = np.exp(-ss.Z_LAYER_KM / ss.H_RAYLEIGH_KM)
    w_lat = np.cos(np.deg2rad(lat))
    mu_min = np.cos(np.deg2rad(SZA_MAX_DEG))
    acc = {k: np.zeros(len(lam)) for k in ("num_sph", "num_R1_h10", "num_R1_h11", "num_R2_h10", "num_R1_h10_le60")}
    den = dict(sph=0.0, R1=0.0, R2=0.0, R1_le60=0.0)
    for m in month_idx:
        mu_c, W = geom[ss.MONTHS[m]]
        d: dict = {}
        ss.srf_month(tab, mu_c, W, np.nan_to_num(c["A_zonal"][m], nan=0.0), "spectral_obs",
                     np.nan_to_num(c["A_clr_zonal"][m], nan=0.0), aux=ss.aux_month(aux, m), diag=d)
        mu_s = np.clip(mu_c, 0.02, None)
        A_b = d["A_lam"]
        r_a = rx.plane_albedo(mu_s[:, None], (tau_tot * f_above)[None, :])
        rbar_a = rx.spherical_albedo(tau_tot * f_above)
        A_toa = r_a[None] + A_b * (1.0 - r_a[None]) * (1.0 - rbar_a[None, None, :]) / (1.0 - A_b * rbar_a[None, None, :])
        t_o3 = np.exp(-tau_o3_col[None, None, :] * (2.0 / mu_s[None, :, None]))      # two-way at backscatter
        A_toa = A_toa * np.exp(-tau_o3_col[None, None, :] * (1.0 / mu_s[None, :, None] + 2.0))   # spherical albedo with ozone
        # backscatter BRF of the scene per latitude, mu-bin and wavelength
        am = ss.aux_month(aux, m)
        L = np.where(np.isfinite(am["ler"]), am["ler"], 1.0)                           # (lat, lam)
        a_eff = np.clip(d["c_scale"][:, None] * L, 0.0, ss.LER_MAX)
        f = d["f_cloud"][:, None, None]
        p_c = np.asarray(am["p_cld"])
        frac_ab = np.clip((p_c / ss.P_SURF_HPA - f_above) / (1.0 - f_above), 0.0, 1.0)
        tau_ab = tau_tot[None, :] * (1.0 - f_above) * frac_ab[:, None] + tau_tot[None, :] * f_above   # above cloud incl. above layer
        tau_be = tau_tot[None, :] - tau_ab
        rbar3 = rx.spherical_albedo(tau_be)
        A3 = rbar3 + a_eff * (1.0 - rbar3) ** 2 / (1.0 - a_eff * rbar3)
        brf_clr = rx.brf_over_lambertian(mu_s[None, :, None], mu_s[None, :, None], 0.0, tau_tot[None, None, :], a_eff[:, None, :])
        Rm = {}
        for hs in (1.0, 1.1):
            rc = np.clip(d["r_cloud"][:, None] * hs, 0.0, 0.98)
            A23 = rc + (1.0 - rc) ** 2 * A3 / (1.0 - rc * A3)
            brf_cld = rx.brf_over_lambertian(mu_s[None, :, None], mu_s[None, :, None], 0.0, tau_ab[:, None, :], A23[:, None, :])
            Rm[hs] = ((1.0 - f) * brf_clr + f * brf_cld) * t_o3 * mu_s[None, :, None]   # R = BRF x mu0
        Wmu = W * mu_c[None, :]
        wl = np.where(np.isfinite(c["A_zonal"][m]), w_lat, 0.0)
        sel = (mu_c >= mu_min).astype(float)
        acc["num_sph"] += np.einsum("n,nb,nbl->l", wl, Wmu, A_toa)
        den["sph"] += float(np.sum(wl * Wmu.sum(1)))
        acc["num_R1_h10"] += np.einsum("n,nb,nbl->l", wl, Wmu * sel[None, :], Rm[1.0])
        acc["num_R1_h11"] += np.einsum("n,nb,nbl->l", wl, Wmu * sel[None, :], Rm[1.1])
        den["R1"] += float(np.sum(wl * (Wmu * sel[None, :]).sum(1)))
        Wmu2 = Wmu * mu_c[None, :]
        acc["num_R2_h10"] += np.einsum("n,nb,nbl->l", wl, Wmu2 * sel[None, :], Rm[1.0])
        den["R2"] += float(np.sum(wl * (Wmu2 * sel[None, :]).sum(1)))
        w60 = np.where(np.abs(lat) <= 60, wl, 0.0)
        acc["num_R1_h10_le60"] += np.einsum("n,nb,nbl->l", w60, Wmu * sel[None, :], Rm[1.0])
        den["R1_le60"] += float(np.sum(w60 * (Wmu * sel[None, :]).sum(1)))
    A_sph = acc["num_sph"] / den["sph"]
    R1 = acc["num_R1_h10"] / den["R1"]
    R1h = acc["num_R1_h11"] / den["R1"]
    R2 = acc["num_R2_h10"] / den["R2"]
    R1_60 = acc["num_R1_h10_le60"] / den["R1_le60"]
    lam_nm = lam * 1e9
    at = lambda y: np.interp(EPIC_NM, lam_nm, y)
    s_l = ea.solar_spectrum(lam)
    band = (lam_nm >= 317.5) & (lam_nm <= 779.5)
    vis = float(np.trapezoid((s_l * A_sph)[band], lam[band]) / np.trapezoid(s_l[band], lam[band]))
    return dict(lam_nm=lam_nm.tolist(), A_spherical=A_sph.tolist(), R1_disk=R1.tolist(), R1_disk_hotspot11=R1h.tolist(),
                R2_disk=R2.tolist(), R1_disk_le60=R1_60.tolist(),
                vis_fluxweighted_spherical_317_780=vis,
                epic_nm=EPIC_NM.tolist(), model_A_spherical_at_epic=at(A_sph).tolist(),
                model_R1_at_epic=at(R1).tolist(), model_R1_hotspot11_at_epic=at(R1h).tolist(),
                model_R2_at_epic=at(R2).tolist(), model_R1_le60_at_epic=at(R1_60).tolist())


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print("CERES per-cell pair + observed scene inputs ...")
    c = srfmaps.load_ceres()
    aux_c = ss.load_scene_aux(per_cell=True)
    aux_z = ss.load_scene_aux()
    tab = ss.material_tables("silica", ea.NOMINAL_RMED_NM, ea.NOMINAL_SIGMA)
    lat, lon = c["lat"], c["lon"]
    res: dict = {"ler_variant": ss.LER_VARIANT, "swir_extension": ss.SWIR_EXTENSION,
                 "rayleigh_exact": bool(ss.RAYLEIGH_EXACT)}

    # ---- A. clear-sky closure ----
    print("A. clear-sky closure per cell ...")
    cl = closure_per_cell(tab, c, aux_c)
    w = np.broadcast_to(np.cos(np.deg2rad(lat))[None, :, None], cl["c_scale"].shape)
    rel = cl["A_pred1"] / np.where(np.isfinite(c["A_clr_clim"]), c["A_clr_clim"], np.nan) - 1.0
    res["closure"] = dict(
        c_scale=class_stats(cl["c_scale"], cl["cls"], cl["lit"], w),
        predicted_over_ceres_clear_minus_1=class_stats(rel, cl["cls"], cl["lit"], w),
        rayleigh_only_albedo=class_stats(cl["A_ray"], cl["cls"], cl["lit"], w),
        cloud_reflectance_solved=class_stats(cl["r_cld"], cl["cls"], cl["lit"], w),
        note="c_scale: factor on the GOME-2 mode-LER that reproduces the CERES clear-sky albedo per cell/month; "
             "predicted_over_ceres: unscaled LER + exact-Rayleigh prediction against CERES clear-sky (below-layer values)")
    for k, v in res["closure"]["c_scale"].items():
        print(f"  c_scale {k:9s}: weighted mean {v['weighted_mean']:.3f}, median {v['median']:.3f}, "
              f"10-90 % {v['p10']:.3f}-{v['p90']:.3f} (n={v['n']})")
    for k, v in res["closure"]["predicted_over_ceres_clear_minus_1"].items():
        print(f"  pred/CERES-1 {k:9s}: weighted mean {v['weighted_mean']:+.3f}, median {v['median']:+.3f}, "
              f"10-90 % {v['p10']:+.3f}..{v['p90']:+.3f}")

    # ---- B. EPIC spectral shape (literature disk means; the pixel-level test is scripts/paper2_epic_band_test.py) ----
    print("B. EPIC comparison ...")
    ep_jul = epic_comparison(tab, c, aux_z, [6])
    ep_ann = epic_comparison(tab, c, aux_z, list(range(12)))
    res["epic"] = dict(
        reference="Yang, Marshak, Varnai, Knyazikhin (2018), Remote Sens. 10, 254: <R>_2 daily means 20-31 July 2016 (text); "
                  "annual values read off their Fig. 2a (+-0.01); R = pi I / F = BRF x mu0 (EPIC convention)",
        epic_nm=EPIC_NM.tolist(), epic_july_2016=EPIC_JULY_2016.tolist(), epic_annual_approx=EPIC_ANNUAL_APPROX.tolist(),
        july=ep_jul, annual=ep_ann,
        ratio_model_R2_over_epic_july=(np.array(ep_jul["model_R2_at_epic"]) / EPIC_JULY_2016).tolist(),
        ratio_model_R2_over_epic_annual=(np.array(ep_ann["model_R2_at_epic"]) / EPIC_ANNUAL_APPROX).tolist(),
        ratio_model_R2_hotspot11_over_epic_july=(np.array(ep_jul["model_R1_hotspot11_at_epic"]) / EPIC_JULY_2016).tolist(),
        caveat="cloud reflectance Lambertian (hot spot 1.0 / 1.1 bracket); the per-pixel test with our own level-1B images is in epic_band_test.json")
    for i, nm in enumerate(EPIC_NM):
        print(f"  {nm:5.0f} nm: EPIC July {EPIC_JULY_2016[i]:.3f} | model <R>_2 {ep_jul['model_R2_at_epic'][i]:.3f} "
              f"(ratio {res['epic']['ratio_model_R2_over_epic_july'][i]:.3f}), <R>_1 {ep_jul['model_R1_at_epic'][i]:.3f}, spherical albedo {ep_jul['model_A_spherical_at_epic'][i]:.3f}"
              f" | annual: EPIC ~{EPIC_ANNUAL_APPROX[i]:.3f}, model <R>_2 {ep_ann['model_R2_at_epic'][i]:.3f}")
    res["epic"]["fluxweighted_317_780"] = dict(model_spherical_annual=ep_ann["vis_fluxweighted_spherical_317_780"], epic_2016=EPIC_FLUXWEIGHTED_2016,
                                               note="EPIC value is Herman & Ziemke's albedo estimate, not directly comparable at the few-percent level")

    # ---- C. Rayleigh model ----
    print("C. Rayleigh thin-layer forms vs exact ...")
    tab_c = {}
    for tau in (0.05, 0.1, 0.3, 1.0):
        for mu0 in (1.0, 0.6, 0.3, 0.1):
            tab_c[f"tau {tau} mu0 {mu0}"] = dict(exact=float(rx.plane_albedo(mu0, tau)),
                                                 thin=float(1.0 - np.exp(-0.5 * tau / mu0)))
    for tau in (0.1, 0.3, 1.0):
        tab_c[f"spherical tau {tau}"] = dict(exact=float(rx.spherical_albedo(tau)), thin=float(1.0 - np.exp(-tau)))
    # global Rayleigh-only broadband albedo (below-layer column), both forms
    geom = ss.month_geometry(lat)
    lam = tab["lam"]
    s_l = ea.solar_spectrum(lam)
    s_l /= np.trapezoid(s_l, lam)
    tau_rb = ss.rayleigh_tau(lam) * (1.0 - np.exp(-ss.Z_LAYER_KM / ss.H_RAYLEIGH_KM))
    beta_R = ss._BETA_R
    num = {"exact": 0.0, "thin": 0.0}
    den = 0.0
    w_lat = np.cos(np.deg2rad(lat))
    for tag in ss.MONTHS:
        mu_c, W = geom[tag]
        mu_s = np.clip(mu_c, 0.02, None)
        bR = np.interp(mu_c, srfgeo.MU0_GRID, beta_R)
        r_ex = rx.plane_albedo(mu_s[:, None], tau_rb[None, :])
        r_th = 1.0 - np.exp(-bR[:, None] * tau_rb[None, :] / mu_s[:, None])
        Wmu = W * mu_c[None, :]
        for key, r in (("exact", r_ex), ("thin", r_th)):
            num[key] += float(np.sum(w_lat[:, None] * Wmu * np.trapezoid(s_l[None, :] * r, lam, axis=1)[None, :]))
        den += float(np.sum(w_lat[:, None] * Wmu))
    res["rayleigh"] = dict(table=tab_c, global_rayleigh_only_broadband_albedo_below_layer={k: v / den for k, v in num.items()},
                           solar_weighted_tau_below_layer=float(np.trapezoid(s_l * tau_rb, lam)))
    print(f"  global Rayleigh-only broadband albedo (below-layer column): exact {num['exact'] / den:.4f}, "
          f"thin {num['thin'] / den:.4f}")

    with OUT.open("w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(f"wrote {OUT}")

    # ---- figure (data cached for --figure-only) ----
    cmean = np.nanmean(np.where(cl["lit"], cl["c_scale"], np.nan), axis=0)
    hist = {}
    for k, name in CLASS_NAMES.items():
        sel = cl["lit"] & np.isfinite(cl["c_scale"]) & (cl["cls"] == k)
        hist[name] = (cl["c_scale"][sel], w[sel])
    np.savez_compressed(CELLS, lat=lat, lon=lon, cmean=cmean,
                        **{f"c_{n}": v[0] for n, v in hist.items()}, **{f"w_{n}": v[1] for n, v in hist.items()})
    make_figure(lat, lon, cmean, hist, ep_jul)


CLASS_NAMES = {0: "ocean", 1: "land", 2: "snow/ice", 3: "coast/mixed"}
CELLS = _PARENT / "outputs" / "paper2" / "scene_verification_cells.npz"


def make_figure(lat, lon, cmean, hist, ep_jul) -> None:
    """Paper figure (round 13: body font, no titles, map centred on the
    Greenwich meridian with units, density panel labelled as a pdf, model
    grid points marked in the spectral panel)."""
    from paper2_style import DOUBLE_IN, letter, legend_height_in
    # round 37: two panels side by side at full width, the map (2:1) and the density; the former panel (c),
    # the July disk means against Yang et al. (2018), duplicated panel (b) of the EPIC figure and is dropped
    W = DOUBLE_IN
    m_l, m_r, m_t, xl_h, yl_w = 0.62, 0.08, 0.10, 0.50, 0.62
    cb_w = 0.75                                                  # colour bar with its label
    pan_w = 1.75
    map_w = W - m_l - cb_w - yl_w - pan_w - m_r
    map_h = map_w / 2.0
    leg_h = legend_height_in(4, 4)
    H = m_t + map_h + xl_h + leg_h
    fig = plt.figure(figsize=(W, H))
    y0 = (xl_h + leg_h) / H
    ax_map = fig.add_axes([m_l / W, y0, map_w / W, map_h / H])
    ax_cb = fig.add_axes([(m_l + map_w + 0.08) / W, y0, 0.12 / W, map_h / H])
    ax_b = fig.add_axes([(m_l + map_w + cb_w + yl_w) / W, y0, pan_w / W, map_h / H])
    # (a) map, longitude -180..180 so the Atlantic sits in the centre
    ax = ax_map
    lon_c = np.where(lon > 180.0, lon - 360.0, lon)
    order = np.argsort(lon_c)
    # round 43 (the author: the colour scale must reach the maximum of the map): the scale spans the full range of the
    # map, logarithmic and centred on c = 1 (the ocean cells sit at c ~ 2-8, which a linear 0.4-1.6 scale saturated)
    from matplotlib.colors import TwoSlopeNorm
    lc = np.log10(cmean)
    norm = TwoSlopeNorm(vmin=float(np.nanmin(lc)), vcenter=0.0, vmax=float(np.nanmax(lc)))
    im = ax.pcolormesh(lon_c[order], lat, lc[:, order], norm=norm, cmap="RdBu_r", shading="auto")
    print(f"map of c: min {np.nanmin(cmean):.3f}, max {np.nanmax(cmean):.3f}")
    ax.set_xlim(-180, 180); ax.set_ylim(-90, 90)
    ax.set_xticks(np.arange(-180, 181, 60)); ax.set_yticks(np.arange(-90, 91, 30))
    ax.set_xlabel("longitude [$^\\circ$E]"); ax.set_ylabel("latitude [$^\\circ$N]")
    cb = fig.colorbar(im, cax=ax_cb)
    _t = [v for v in (0.5, 1.0, 2.0, 4.0, 7.0) if np.nanmin(cmean) <= v <= np.nanmax(cmean)]
    cb.set_ticks(np.log10(_t)); cb.set_ticklabels([f"{v:g}" for v in _t]); cb.minorticks_off()
    cb.set_label("surface scale $c$")
    letter(ax, "(a)", color="k")
    # (b) area-weighted pdf of c by surface class
    ax = ax_b
    for name, col in (("ocean", "k"), ("land", "C3"), ("snow/ice", "C7"), ("coast/mixed", "C1")):
        cvals, wv = hist[name]
        # round 43 (the author: the axis must include all c values): logarithmic axis over the whole range of the solves,
        # density per unit ln c (unit integral over the axis); solves at the lower bound (c < 0.1) are outside
        edges = np.logspace(-1, np.log10(20.0), 70)
        hh, _ = np.histogram(cvals, bins=edges, weights=wv)
        hh = hh / (np.sum(wv) * np.diff(np.log(edges)))
        ax.stairs(hh, edges, color=col, label=name, lw=1.0)
        print(f"pdf of c, {name}: range {np.nanmin(cvals):.3g}-{np.nanmax(cvals):.3g}, weight below 0.1: {np.sum(wv[cvals < 0.1]) / np.sum(wv):.2e}, "
              f"above 20: {np.sum(wv[cvals > 20]) / np.sum(wv):.2e}")
    ax.axvline(1.0, color="k", lw=0.6, ls=":")
    ax.set_xscale("log"); ax.set_xlim(0.1, 20.0)
    ax.set_xticks([0.1, 1, 10]); ax.set_xticklabels(["0.1", "1", "10"])
    ax.set_xlabel("surface scale $c$"); ax.set_ylabel("density per $\\ln c$")
    letter(ax, "(b)")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower right", bbox_to_anchor=(1.0, 0.0), ncol=4, frameon=False, handlelength=1.0)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, dpi=300)
    print(f"figure -> {FIG}")


def figure_only() -> None:
    """Re-draw the figure from the cached cells and the JSON record."""
    z = np.load(CELLS)
    hist = {n: (z[f"c_{n}"], z[f"w_{n}"]) for n in CLASS_NAMES.values()}
    with OUT.open() as fh:
        ep_jul = json.load(fh)["epic"]["july"]
    make_figure(z["lat"], z["lon"], z["cmean"], hist, ep_jul)


if __name__ == "__main__":
    import sys
    figure_only() if "--figure-only" in sys.argv else main()
