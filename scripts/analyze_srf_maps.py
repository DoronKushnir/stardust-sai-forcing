"""
analyze_srf_maps.py — CERES-EBAF albedo in the SRF chain, and the
(lat, lon)-resolved SRF maps for the monitoring concept.

Default physics: the SPECTRAL scene of correction (iv) plus above-layer
O3 (see analyze_spectral_scene_correction.py and Notes Sec. on the
extinction-to-SRF validation) — Rayleigh below the 20-km layer, a
per-cell surface albedo solved so the broadband CLEAR-sky albedo
reproduces the CERES clear-sky climatology (toa_sw_clr_c_mon), the
cloudy fraction as full below-layer Rayleigh over a grey cloud top
(the Rayleigh-over-cloud two-component form, the central cloud form of
the correction study), and O3 Chappuis attenuation of the
doubly-traversed beam (0.55 x 300 DU).

Computes:

  1. Zonal SRF per unit tau_meas with the CERES monthly albedo pair
     (all-sky + clear-sky), spectral chain; the broadband CERES-vs-
     North (1981) comparison is retained to show the albedo-model
     insensitivity of the global mean (North supplies no clear-sky
     pair, so that comparison is broadband by construction).
  2. The (lat, lon) SRF-per-tau map, spectral chain evaluated PER CELL:
     each 1x1-deg cell enters the scene model only through its
     broadband (A_clr, A_all) pair, so per-cell evaluation is exact —
     no zonal shortcut is taken for the albedo; only the mu-histograms
     are zonal (they are functions of latitude alone).
  3. The albedo error term of the SRF budget: interannual variability
     of the monthly ALL-SKY albedo at the Waxman-scale local average
     (1 month x 10-deg sector), propagated through the spectral chain
     (perturbing A_all at fixed A_clr — cloud variability).

Uses the silica ensemble beta(mu_0, lambda) tables cached by
analyze_srf_geometry.py and the spectral-scene machinery of
analyze_spectral_scene_correction.py (imported, not duplicated).

Usage:  python scripts/analyze_srf_maps.py
"""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))

_spec = importlib.util.spec_from_file_location(
    "srfgeo", _THIS.parent / "analyze_srf_geometry.py")
srfgeo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(srfgeo)
ext2alb = srfgeo.ext2alb

_spec2 = importlib.util.spec_from_file_location(
    "specscene", _THIS.parent / "analyze_spectral_scene_correction.py")
specscene = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(specscene)

# CERES EBAF file: external_data/CERES/ (not shipped; see data/PROVENANCE.md).
_CERES_NAME = "CERES_EBAF-TOA_Ed4.2.1_Subset_200003-202507b.nc"
_CERES_CANDIDATES = [_PARENT / "external_data" / "CERES" / _CERES_NAME]
CERES_PATH = str(next((c for c in _CERES_CANDIDATES if c.exists()), _CERES_CANDIDATES[0]))
START_YEAR, START_MONTH = 2000, 3
SOLAR_MIN_W_M2 = 12.0        # below this, monthly-mean albedo is undefined
N_LON_SECTORS = 36           # 10-deg sectors ~ 1000 km at the equator
LAT_CHUNK = 15               # per-cell spectral evaluation, lats per chunk
SCENE = specscene.SCENE_CENTRAL  # round 11: observed scene (MODIS cloud layer + TEMIS spectral surface, exact Rayleigh)

S0 = srfgeo.S0_W_M2
ANCHOR_NM = srfgeo.ANCHOR_NM
MONTHS = [f"M{m:02d}" for m in range(1, 13)]

FIG_DIR = _PARENT / "figures"


# ---------------------------------------------------------------------------
# CERES loading: all-sky AND clear-sky albedo climatologies
# ---------------------------------------------------------------------------

def load_ceres() -> dict:
    """Monthly all-sky/clear-sky albedo climatology, zonal means, and
    local interannual variability from the CERES EBAF subset."""
    d = nc.Dataset(CERES_PATH)
    lat = d.variables["lat"][:].filled(np.nan)
    lon = d.variables["lon"][:].filled(np.nan)
    sw = d.variables["toa_sw_all_mon"][:].filled(np.nan)     # (t, lat, lon)
    sw_clr = d.variables["toa_sw_clr_c_mon"][:].filled(np.nan)
    sol = d.variables["solar_mon"][:].filled(np.nan)
    d.close()
    # the file's valid_min/max cannot be auto-applied (dtype clash), so
    # unmasked fill values survive .filled(); remove them explicitly
    ok = lambda x: np.where((x >= 0.0) & (x < 2000.0), x, np.nan)
    sw, sw_clr, sol = ok(sw), ok(sw_clr), ok(sol)

    n_t = sw.shape[0]
    cal_month = (np.arange(n_t) + (START_MONTH - 1)) % 12    # 0..11

    dark = sol < SOLAR_MIN_W_M2
    A = np.where(dark, np.nan, sw / np.where(dark, np.nan, sol))

    A_clim = np.full((12, len(lat), len(lon)), np.nan)
    A_clr_clim = np.full_like(A_clim, np.nan)
    A_zonal = np.full((12, len(lat)), np.nan)
    A_clr_zonal = np.full((12, len(lat)), np.nan)
    sig_sector = np.full((12, len(lat)), np.nan)   # median 10-deg-sector
    #                                                interannual std (all-sky)
    for m in range(12):
        sel = cal_month == m
        sw_m, swc_m, sol_m = sw[sel], sw_clr[sel], sol[sel]
        with np.errstate(invalid="ignore"):
            # climatological cell albedo as ratio of summed fluxes
            den_c = np.nansum(sol_m, axis=0)
            lit_c = den_c > SOLAR_MIN_W_M2
            A_clim[m] = np.where(lit_c, np.nansum(sw_m, axis=0)
                                 / np.where(lit_c, den_c, 1.0), np.nan)
            A_clr_clim[m] = np.where(lit_c, np.nansum(swc_m, axis=0)
                                     / np.where(lit_c, den_c, 1.0), np.nan)
            den = np.nansum(den_c, axis=-1)
            n_cells = np.sum(np.isfinite(sol_m), axis=(0, -1))
            lit = den > SOLAR_MIN_W_M2 * np.maximum(n_cells, 1)
            A_zonal[m] = np.where(
                lit, np.nansum(np.nansum(sw_m, axis=0), axis=-1)
                / np.where(lit, den, 1.0), np.nan)
            A_clr_zonal[m] = np.where(
                lit, np.nansum(np.nansum(swc_m, axis=0), axis=-1)
                / np.where(lit, den, 1.0), np.nan)
            # 10-deg-longitude sector means per year -> std across years
            sw_s = sw_m.reshape(sw_m.shape[0], len(lat), N_LON_SECTORS, -1)
            sol_s = sol_m.reshape(sol_m.shape[0], len(lat), N_LON_SECTORS, -1)
            sw_sec = np.nansum(sw_s, axis=-1)
            sol_sec = np.nansum(sol_s, axis=-1)
            A_sec = np.where(sol_sec > SOLAR_MIN_W_M2 * sw_s.shape[-1] / 2,
                             sw_sec / sol_sec, np.nan)       # (yr, lat, sec)
            sig = np.nanstd(A_sec, axis=0, ddof=1)           # (lat, sec)
            sig_sector[m] = np.nanmedian(sig, axis=-1)
    # true global albedo: insolation-and-area-weighted ratio of sums
    w_area = np.cos(np.deg2rad(lat))[None, :, None]
    a_global = float(np.nansum(sw * w_area) / np.nansum(sol * w_area))
    a_clr_global = float(np.nansum(sw_clr * w_area) / np.nansum(sol * w_area))
    out = dict(lat=lat, lon=lon, A_clim=A_clim, A_clr_clim=A_clr_clim,
               A_zonal=A_zonal, A_clr_zonal=A_clr_zonal,
               sig_sector=sig_sector, a_global=a_global,
               a_clr_global=a_clr_global, below_layer=False)
    if specscene.APPLY_ABOVE_LAYER_RAYLEIGH:
        # convert the TOA pair to the below-layer pair (per cell, zonal):
        # the above-layer Rayleigh reflectance depends on latitude and month
        # only, the inversion on the cell's own albedo
        out.update(A_clim_toa=A_clim.copy(), A_clr_clim_toa=A_clr_clim.copy(),
                   A_zonal_toa=A_zonal.copy(), A_clr_zonal_toa=A_clr_zonal.copy())
        geom = specscene.month_geometry(lat)
        for m, tag in enumerate(MONTHS):
            mu_c, W = geom[tag]
            r, rb = specscene.above_layer_rayleigh(mu_c, W)
            A_clim[m] = specscene.below_layer_albedo(out["A_clim_toa"][m], r[:, None], rb)
            A_clr_clim[m] = specscene.below_layer_albedo(out["A_clr_clim_toa"][m], r[:, None], rb)
            A_zonal[m] = specscene.below_layer_albedo(out["A_zonal_toa"][m], r, rb)
            A_clr_zonal[m] = specscene.below_layer_albedo(out["A_clr_zonal_toa"][m], r, rb)
        out["below_layer"] = True
    return out


# ---------------------------------------------------------------------------
# Broadband month-resolved SRF (kept for the North comparison)
# ---------------------------------------------------------------------------

def monthly_terms(ens: dict, beta_mu: np.ndarray, lat_deg: np.ndarray):
    """term1[m, lat] = int s_l w_l (k_l/k_0) <beta_l>_m dl and
    term2[m, lat] = 2 <mu>_m int s_l w_l (k_l/k_0) beta_bar_l dl, so that
    SRF_m = -S0 (1-A) (term1 - A * term2)  [broadband chain]."""
    lam = ens["lam_m"]
    s_l = ext2alb.solar_spectrum(lam)
    s_l = s_l / np.trapezoid(s_l, lam)
    k_ratio = ens["k_ext"] / np.interp(ANCHOR_NM * 1e-9, lam, ens["k_ext"])
    spec_w = s_l * ens["omega"] * k_ratio

    term1 = np.empty((12, len(lat_deg)))
    term2 = np.empty_like(term1)
    bbar_int = np.trapezoid(spec_w * ens["beta_bar"], lam)
    for m, tag in enumerate(MONTHS):
        mu_c, W = srfgeo.mu_weights(lat_deg, tag)
        B = np.array([np.interp(mu_c, srfgeo.MU0_GRID, beta_mu[:, j])
                      for j in range(len(lam))])              # (lam, bins)
        mean_beta = W @ B.T                                    # (lat, lam)
        mean_mu = W @ mu_c
        term1[m] = np.trapezoid(spec_w[None, :] * mean_beta, lam, axis=1)
        term2[m] = 2.0 * mean_mu * bbar_int
    return term1, term2


def srf_from_terms(term1: np.ndarray, term2: np.ndarray,
                   A: np.ndarray) -> np.ndarray:
    """Broadband SRF per unit tau_meas (comparison baseline only)."""
    A = np.nan_to_num(A, nan=0.0)   # dark cells have term1 = term2 = 0
    return -S0 * (1.0 - A) * (term1 - A * term2)


# ---------------------------------------------------------------------------
# Spectral month-resolved SRF: zonal and per-cell
# ---------------------------------------------------------------------------

def spectral_zonal(tab: dict, geom: dict, A12: np.ndarray,
                   A_clr12: np.ndarray, aux: dict | None = None) -> np.ndarray:
    """Monthly zonal spectral SRF per unit tau (12, lat)."""
    out = np.empty_like(A12)
    for m, tag in enumerate(MONTHS):
        mu_c, W = geom[tag]
        aux_m = None if aux is None else specscene.aux_month(aux, m)
        out[m] = specscene.srf_month(tab, mu_c, W, A12[m], SCENE,
                                     np.nan_to_num(A_clr12[m], nan=0.0), aux=aux_m)
    return out


def spectral_map(tab: dict, geom: dict, A_clim: np.ndarray,
                 A_clr_clim: np.ndarray, aux: dict | None = None) -> np.ndarray:
    """Monthly (12, lat, lon) spectral SRF per unit tau, evaluated per
    cell. Cells enter the scene model only through their broadband
    (A_clr, A_all) pair; the mu-histogram is zonal. Chunked over
    latitude to bound memory."""
    n_m, n_lat, n_lon = A_clim.shape
    out = np.zeros((n_m, n_lat, n_lon))
    for m, tag in enumerate(MONTHS):
        mu_c, W = geom[tag]
        for i0 in range(0, n_lat, LAT_CHUNK):
            i1 = min(i0 + LAT_CHUNK, n_lat)
            nl = i1 - i0
            W_big = np.repeat(W[i0:i1], n_lon, axis=0)   # (nl*n_lon, bins)
            A_row = A_clim[m, i0:i1].reshape(-1)
            Ac_row = np.nan_to_num(A_clr_clim[m, i0:i1].reshape(-1), nan=0.0)
            aux_row = None if aux is None else dict(
                f_cld=aux["f_cld"][m, i0:i1].reshape(-1), p_cld=aux["p_cld"][m, i0:i1].reshape(-1),
                t_cld=aux["t_cld"][m, i0:i1].reshape(-1),                       # round 28: the MODIS cloud optical depth
                ler=aux["ler"][m, i0:i1].reshape(nl * n_lon, -1),
                lat=np.repeat(np.asarray(aux["lat"], float)[i0:i1], n_lon), month=m + 1)   # round 32: water-vapour climatology
            srf = specscene.srf_month(tab, mu_c, W_big, A_row, SCENE, Ac_row, aux=aux_row)
            out[m, i0:i1] = srf.reshape(nl, n_lon)
    return out


MAP_CACHE = _PARENT / "outputs" / "paper2" / "srf_maps_cache.npz"   # round 40: the per-cell monthly map (the 7-h step)


def main() -> None:
    t0 = time.time()
    FIG_DIR.mkdir(exist_ok=True)
    # round 40 (a script and a record behind every number): --recompute rebuilds the per-cell map instead of reading
    # the cache; --zonal-only writes the zonal statistics into srf_maps.json (merged with the stored map keys) and
    # skips the map and the figure
    RECOMPUTE = "--recompute" in sys.argv
    ZONAL_ONLY = "--zonal-only" in sys.argv
    import json as _json
    _mj = _PARENT / "outputs" / "paper2" / "srf_maps.json"
    MAPS_JSON = _json.load(_mj.open()) if _mj.exists() else {}
    at = lambda arr: {f"{lt:+d}": float(arr[int(np.argmin(np.abs(lat - lt)))]) for lt in (-60, -30, 0, 30, 60)}
    print("Loading CERES EBAF (all-sky + clear-sky) ...")
    c = load_ceres()
    lat = c["lat"]
    aux_z = specscene.load_scene_aux()                 # zonal
    aux_c = specscene.load_scene_aux(per_cell=True)    # per 1-deg cell

    glob_w = np.cos(np.deg2rad(lat))
    ann_zonal_A = np.nanmean(c["A_zonal"], axis=0)
    print(f"  CERES global albedo (insolation-weighted): "
          f"{c['a_global']:.3f} all-sky, {c['a_clr_global']:.3f} clear-sky")

    print("Silica ensemble + beta(mu_0) tables ...")
    ens = srfgeo.ensemble_phase("silica", srfgeo.NOMINAL_RMED_NM,
                                srfgeo.NOMINAL_SIGMA)
    beta_mu = srfgeo.beta_of_mu0(ens)
    term1, term2 = monthly_terms(ens, beta_mu, lat)
    tab = specscene.material_tables("silica", srfgeo.NOMINAL_RMED_NM,
                                    srfgeo.NOMINAL_SIGMA)
    geom = specscene.month_geometry(lat)

    gm = lambda y: float(np.sum(np.nan_to_num(y, nan=0.0) * glob_w)
                         / np.sum(glob_w))

    # ---- zonal SRF: spectral (primary) + broadband CERES-vs-North ----
    srf_zonal_bb_m = srf_from_terms(term1, term2, c["A_zonal"])   # (12, lat)
    srf_zonal_bb = srf_zonal_bb_m.mean(axis=0)
    A_north = srfgeo.below_layer_north_albedo(lat, *srfgeo.mu_weights(lat, "annual"))
    srf_north = srf_from_terms(term1, term2, A_north[None, :]).mean(axis=0)

    print("Zonal spectral SRF (12 months) ...")
    srf_zonal_sp_m = spectral_zonal(tab, geom, c["A_zonal"],
                                    c["A_clr_zonal"], aux=aux_z)
    srf_zonal_sp = srf_zonal_sp_m.mean(axis=0)

    g_bb, g_north, g_sp = gm(srf_zonal_bb), gm(srf_north), gm(srf_zonal_sp)
    print("\n--- Zonal annual SRF per unit tau_meas(449), silica ---")
    print(f"{'lat':>6s} {'A_CERES':>8s} {'SRF_spec':>10s} {'SRF_bb':>10s} "
          f"{'SRF_North_bb':>12s}")
    for lt in [-60, -30, 0, 30, 60]:
        i = np.argmin(np.abs(lat - lt))
        print(f"{lt:6.0f} {ann_zonal_A[i]:8.3f} {srf_zonal_sp[i]:10.2f} "
              f"{srf_zonal_bb[i]:10.2f} {srf_north[i]:12.2f}")
    print(f"global {c['a_global']:8.3f} {g_sp:10.2f} {g_bb:10.2f} "
          f"{g_north:12.2f}")
    print(f"  broadband CERES/North = {g_bb / g_north:.3f} (albedo-model "
          f"insensitivity; North has no clear-sky pair -> broadband only)")
    print(f"  spectral global C_map = {g_sp / g_bb:.3f} "
          f"(zonal-correction sanity: ~0.72)")
    MAPS_JSON["ceres_global_albedo_insolation_weighted"] = dict(all_sky=c["a_global"], clear_sky=c["a_clr_global"])
    MAPS_JSON["zonal_annual"] = dict(lat=[float(x) for x in lat], A_ceres=[float(x) for x in ann_zonal_A],
                                     srf_spectral=[float(x) for x in srf_zonal_sp], srf_broadband=[float(x) for x in srf_zonal_bb],
                                     srf_north_broadband=[float(x) for x in srf_north],
                                     at_lat=dict(A_ceres=at(ann_zonal_A), srf_spectral=at(srf_zonal_sp),
                                                 srf_broadband=at(srf_zonal_bb), srf_north_broadband=at(srf_north)),
                                     broadband_ceres_over_north_global=g_bb / g_north, C_spec_global=g_sp / g_bb)
    MAPS_JSON["global_sw_per_tau"] = dict(spectral=g_sp, broadband=g_bb, north_broadband=g_north)

    # round 40: the zonal profile with a gray Lambertian cloud in place of the scattering cloud (the statement of
    # Sect. 3 that a Lambertian cloud keeps the profile flatter): modulation = (max - min) / (max + min) of the
    # annual zonal conversion within 60 deg and within 30 deg
    def modulation(y, lim):   # half the range over the mean within the band, as modulation_pm_pct_le60 of srf_geometry.json
        s = np.abs(y[np.abs(lat) <= lim]); return float((s.max() - s.min()) / 2 / np.mean(s))
    _cf = specscene.CLOUD_FORM
    specscene.CLOUD_FORM = "lambertian"
    try:
        srf_zonal_lam = spectral_zonal(tab, geom, c["A_zonal"], c["A_clr_zonal"], aux=aux_z).mean(axis=0)
    finally:
        specscene.CLOUD_FORM = _cf
    MAPS_JSON["cloud_form_zonal_modulation"] = dict(
        note="(max-min)/2/mean of |annual zonal SRF_SW per tau| within the band, silica; scattering = the adopted cloud, lambertian = gray Lambertian cloud",
        scattering=dict(le60=modulation(srf_zonal_sp, 60), le30=modulation(srf_zonal_sp, 30), global_mean=g_sp),
        lambertian=dict(le60=modulation(srf_zonal_lam, 60), le30=modulation(srf_zonal_lam, 30), global_mean=gm(srf_zonal_lam),
                        srf_spectral=[float(x) for x in srf_zonal_lam], at_lat=at(srf_zonal_lam)))
    print("  zonal modulation (max-min)/2/mean, scattering vs Lambertian cloud:", MAPS_JSON["cloud_form_zonal_modulation"]["scattering"],
          {k: v for k, v in MAPS_JSON["cloud_form_zonal_modulation"]["lambertian"].items() if k not in ("srf_spectral",)})

    # round 40: the effect of a 2 % step of the clear-sky albedo at fixed all-sky albedo (the steps of the CERES clear-sky
    # albedo at the edges of the geostationary coverage, Appendix B): relative change of the annual zonal conversion
    srf_clr_step = spectral_zonal(tab, geom, c["A_zonal"], c["A_clr_zonal"] * 1.02, aux=aux_z).mean(axis=0)
    with np.errstate(invalid="ignore"):
        d_step = srf_clr_step / srf_zonal_sp - 1.0
    _nat = (lat >= 0) & (lat <= 45)
    MAPS_JSON["clear_sky_albedo_step_2pct"] = dict(
        note="relative change of the annual zonal SRF_SW per tau (silica) for the clear-sky albedo raised by 2 % at fixed all-sky albedo",
        median_0_45N=float(np.nanmedian(d_step[_nat])), min_0_45N=float(np.nanmin(d_step[_nat])), max_0_45N=float(np.nanmax(d_step[_nat])),
        median_le60=float(np.nanmedian(d_step[np.abs(lat) <= 60])), at_lat=at(d_step))
    print("  clear-sky albedo +2 % at fixed all-sky albedo:", MAPS_JSON["clear_sky_albedo_step_2pct"])

    # ---- interannual albedo variability -> SRF error at the local scale ---
    # cloud variability: perturb the ALL-SKY albedo at fixed clear-sky
    print("\nInterannual propagation (spectral chain) ...")
    srf_hi_sp_m = spectral_zonal(tab, geom, c["A_zonal"] + c["sig_sector"],
                                 c["A_clr_zonal"], aux=aux_z)
    with np.errstate(invalid="ignore"):
        frac_m = np.abs(srf_hi_sp_m - srf_zonal_sp_m) / np.abs(srf_zonal_sp_m)
    frac_ann = np.nanmedian(frac_m, axis=0)
    srf_hi_bb = srf_from_terms(term1, term2, c["A_zonal"] + c["sig_sector"])
    with np.errstate(invalid="ignore"):
        frac_bb = np.nanmedian(np.abs(srf_hi_bb - srf_zonal_bb_m)
                               / np.abs(srf_zonal_bb_m), axis=0)
    band = np.abs(lat) <= 60
    sig_med = np.nanmedian(c["sig_sector"], axis=0)
    print("--- Albedo interannual variability (1 month x 10-deg sector) ---")
    for lt in [-60, -30, 0, 30, 60]:
        i = np.argmin(np.abs(lat - lt))
        print(f"  lat {lt:+3.0f}: sigma_A = "
              f"{np.nanmedian(c['sig_sector'][:, i]):.4f} "
              f"-> SRF error {frac_ann[i] * 100:4.1f}% (bb "
              f"{frac_bb[i] * 100:4.1f}%)")
    print(f"  median over |lat|<=60: spectral "
          f"{np.nanmedian(frac_ann[band]) * 100:.1f}%, broadband "
          f"{np.nanmedian(frac_bb[band]) * 100:.1f}%")
    MAPS_JSON["interannual_albedo_term_median_le60"] = dict(spectral=float(np.nanmedian(frac_ann[band])),
                                                           broadband=float(np.nanmedian(frac_bb[band])))
    MAPS_JSON["interannual_albedo_term"] = dict(
        note="1-sigma interannual change of the monthly all-sky albedo of 10-deg longitude sectors (median over sectors) and "
             "the median over months of the relative SRF_SW change it causes",
        lat=[float(x) for x in lat], sigma_A=[float(x) for x in sig_med], srf_error_spectral=[float(x) for x in frac_ann],
        srf_error_broadband=[float(x) for x in frac_bb],
        at_lat=dict(sigma_A=at(sig_med), srf_error_spectral=at(frac_ann), srf_error_broadband=at(frac_bb)),
        sigma_A_range_at_listed_lats=[float(min(at(sig_med).values())), float(max(at(sig_med).values()))])
    if ZONAL_ONLY:
        with _mj.open("w") as fh:
            MAPS_JSON["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
            _json.dump(MAPS_JSON, fh, indent=1, default=float)
        print(f"  wrote {_mj} (zonal statistics only; map keys kept as stored)")
        return

    # ---- (lat, lon) maps: spectral (primary) + broadband (contrast ref) ----
    print("\nPer-cell spectral map (12 months x 180 lat x 360 lon) ...")
    t1 = time.time()
    if MAP_CACHE.exists() and not RECOMPUTE:
        srf_map_sp_m = np.load(MAP_CACHE)["srf_map_sp_m"]
        print(f"  read from {MAP_CACHE} (use --recompute after any change of the scene, the kernel or the inputs)")
    else:
        srf_map_sp_m = spectral_map(tab, geom, c["A_clim"], c["A_clr_clim"], aux=aux_c)
        np.savez_compressed(MAP_CACHE, srf_map_sp_m=srf_map_sp_m, lat=lat, lon=c["lon"])
        print(f"  ({time.time() - t1:.0f} s; cached in {MAP_CACHE})")
    srf_map_sp = srf_map_sp_m.mean(axis=0)
    srf_map_bb = srf_from_terms(term1[:, :, None], term2[:, :, None],
                                c["A_clim"]).mean(axis=0)

    def lon_stats(srf_map):
        with np.errstate(invalid="ignore"):
            spread = (np.nanstd(srf_map, axis=1)
                      / np.abs(np.nanmean(srf_map, axis=1)))
        return spread

    spread_sp = lon_stats(srf_map_sp)
    spread_bb = lon_stats(srf_map_bb)
    band = np.abs(lat) <= 60
    # longitude structure of the spectral factor itself: C(phi, lon) = SRF_sp / SRF_bb per cell
    with np.errstate(invalid="ignore", divide="ignore"):
        C_map = np.where(np.abs(srf_map_bb) > 1e-3, srf_map_sp / srf_map_bb, np.nan)
    spread_C = lon_stats(C_map)
    C_zonal_of_map = np.nanmean(C_map, axis=1)
    print("\n--- Longitude spread of the spectral factor C_spec (annual, per cell) ---")
    for lt in [-60, -30, 0, 30, 60]:
        i = np.argmin(np.abs(lat - lt))
        print(f"  lat {lt:+3.0f}: C mean {C_zonal_of_map[i]:.3f}, std/mean {spread_C[i] * 100:4.1f}%, "
              f"range {np.nanmin(C_map[i]):.3f}..{np.nanmax(C_map[i]):.3f}")
    print(f"  median over |lat|<=60: {np.nanmedian(spread_C[band]) * 100:.1f}%, "
          f"max {np.nanmax(spread_C[band]) * 100:.1f}%; C range over all cells |lat|<=60: "
          f"{np.nanmin(C_map[band]):.3f}..{np.nanmax(C_map[band]):.3f}")
    MAPS_JSON["C_spec_longitude_at_lat"] = {f"{lt:+d}": dict(mean=float(C_zonal_of_map[i]), spread=float(spread_C[i]),
                                                               cell_min=float(np.nanmin(C_map[i])), cell_max=float(np.nanmax(C_map[i])))
                                            for lt in (-60, -30, 0, 30, 60) for i in [int(np.argmin(np.abs(lat - lt)))]}
    MAPS_JSON["C_spec_longitude"] = dict(
        spread_median_le60=float(np.nanmedian(spread_C[band])), spread_max_le60=float(np.nanmax(spread_C[band])),
        cell_min_le60=float(np.nanmin(C_map[band])), cell_max_le60=float(np.nanmax(C_map[band])),
        p05_le60=float(np.nanpercentile(C_map[band], 5)), p95_le60=float(np.nanpercentile(C_map[band], 95)))
    print("\n--- Longitude structure of SRF per unit tau (annual) ---")
    print("            spectral        broadband")
    for lt in [-60, -30, 0, 30, 60]:
        i = np.argmin(np.abs(lat - lt))
        row = srf_map_sp[i]
        print(f"  lat {lt:+3.0f}: {spread_sp[i] * 100:5.1f}%  "
              f"(range {np.nanmin(row):7.2f} .. {np.nanmax(row):7.2f})   "
              f"{spread_bb[i] * 100:5.1f}%")
    print(f"  median over |lat|<=60: spectral "
          f"{np.nanmedian(spread_sp[band]) * 100:.1f}%, broadband "
          f"{np.nanmedian(spread_bb[band]) * 100:.1f}%")

    MAPS_JSON["srf_longitude_spread_median_le60"] = dict(spectral=float(np.nanmedian(spread_sp[band])),
                                                        broadband=float(np.nanmedian(spread_bb[band])))
    _in75 = np.abs(lat) <= 75
    MAPS_JSON["srf_longitude_structure"] = dict(
        note="annual per-cell SRF_SW per unit tau: spread = std over longitude / |zonal mean|; cell_min/max = range along the latitude circle",
        lat=[float(x) for x in lat], spread_spectral=[float(x) for x in spread_sp], spread_broadband=[float(x) for x in spread_bb],
        at_lat={f"{lt:+d}": dict(spread_spectral=float(spread_sp[i]), spread_broadband=float(spread_bb[i]),
                                 cell_min=float(np.nanmin(srf_map_sp[i])), cell_max=float(np.nanmax(srf_map_sp[i])))
                for lt in (-60, -30, 0, 30, 60) for i in [int(np.argmin(np.abs(lat - lt)))]},
        spread_spectral_max_le75=float(np.nanmax(spread_sp[_in75])), interannual_max_le75=float(np.nanmax(frac_ann[_in75])))
    with _mj.open("w") as fh:
        MAPS_JSON["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
        _json.dump(MAPS_JSON, fh, indent=1, default=float)
    print(f"  wrote {_mj}")

    # ---------------- figure (paper grade: map + the two longitude terms;
    # body font and size, true full-text width) ----
    from paper2_style import apply as _style, DOUBLE_IN, letter, legend_height_in, legend_under
    _style()
    leg_h = legend_height_in(2, 1)
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_IN, 0.44 * DOUBLE_IN + leg_h),
                             gridspec_kw=dict(width_ratios=[1.45, 1]))
    ax = axes[0]
    im = ax.pcolormesh(c["lon"], lat, srf_map_sp, cmap="magma_r", shading="auto", rasterized=True)
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label(f"$\\langle\\mathrm{{SRF_{{SW}}}}\\rangle_\\mathrm{{yr}}/\\tau_\\mathrm{{meas}}({ext2alb.ANCHOR_LABEL})$ [W m$^{{-2}}$]")
    ax.set_xlabel("longitude [deg]")
    ax.set_ylabel("latitude [deg]")
    ax.set_xlim(float(np.min(c["lon"])), float(np.max(c["lon"])))
    ax.set_xticks([0, 90, 180, 270, 360]); ax.set_yticks([-60, -30, 0, 30, 60])
    letter(ax, "(a)", color="w")

    ax = axes[1]
    ax.plot(lat, spread_sp * 100, "k-", lw=1.6, label="longitude spread")
    ax.plot(lat, frac_ann * 100, "r-", lw=1.6, label="interannual albedo term")
    ax.set_xlabel("latitude [deg]")
    ax.set_ylabel("relative effect on $\\mathrm{SRF_{SW}}$ [%]")
    ax.set_xlim(-75, 75); ax.set_xticks([-60, -30, 0, 30, 60])
    ax.set_ylim(0, 20)   # the author, round 37
    _in = np.abs(lat) <= 75
    print(f"panel (b) within |lat|<=75: longitude spread max {np.nanmax(spread_sp[_in]) * 100:.1f} %, interannual max {np.nanmax(frac_ann[_in]) * 100:.1f} %; latitudes above 20 %: spread {lat[_in & (spread_sp * 100 > 20)]}, interannual {lat[_in & (frac_ann * 100 > 20)]}")
    letter(ax, "(b)")
    h, l = ax.get_legend_handles_labels()
    fig.tight_layout(rect=(0, leg_h / fig.get_size_inches()[1], 1, 1))
    legend_under(fig, axes[1], h, l, ncol=1)
    out = FIG_DIR / "srf_maps.png"
    fig.savefig(out)
    print(f"\nSaved -> {out}")
    print(f"total runtime: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
