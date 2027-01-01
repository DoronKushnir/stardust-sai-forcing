"""
analyze_srf_geometry.py — B1+B2: the geometry and scene factors of the
occultation -> SRF chain,

    SRF_SW(phi) = -S0 * G(phi) * C_spec(phi; material, PSD) * Phi * tau_meas.

Block A (analyze_extinction_to_albedo.py) established the model-independent
conversion Phi from measured extinction to solar-band upscatter albedo for
isotropic incidence.  This script computes the remaining SW factors:

B1 (pure Mie + astronomy -- still model-independent in the climate sense):
    beta(mu_0, lambda): the direct-beam backscattered fraction of the
    PSD-ensemble phase function for solar zenith cosine mu_0,
        beta(mu_0) = (1/2pi) int_0^1 dmu int_0^pi dphi P(cos Theta),
        cos Theta = -mu mu_0 + sqrt(1-mu^2) sqrt(1-mu_0^2) cos phi,
    exactly diurnally and annually averaged at each latitude (no effective-mu
    approximation; this is the "3D reference" mode of Lederer Fig. 3).
    Internal check: int_0^1 beta(mu) dmu = beta_bar (WG76 identity).

B2 (scene input): the scene below the layer enters SPECTRALLY.  The
    instantaneous first-order forcing per wavelength is
        RF_inst = -F_lambda * omega tau (1-A_lambda) [beta_lambda(mu_0)
                                        - 2 A_lambda beta_bar_lambda mu_0],
    and the scene albedo A_lambda(phi, mu_0) is blue-bright (Rayleigh)
    exactly where the SAI materials scatter best, so the broadband
    (1-A) closure would overstate |SRF| by ~20-30% (verified against
    MODTRAN via scripts/reproduce_lederer_fig3.py).  The scene model
    (shared with scripts/analyze_spectral_scene_correction.py):
    below-layer Rayleigh inside the diurnal mu-average, surface albedo
    solved to reproduce the CERES EBAF clear-sky broadband albedo,
    clouds as a grey component matched to the CERES all-sky/clear-sky
    pair (Rayleigh-over-cloud central form), and above-layer O3
    (Chappuis) attenuating the doubly-traversed beam.  CERES supplies
    both albedos; no other external input enters.

    Bookkeeping: G(phi) is defined with the BROADBAND scene, so it stays
    purely geometric and PSD-insensitive; the spectral physics is the
    separate factor C_spec(phi) = SRF[spectral]/SRF[broadband], which is
    latitude-flat and folds into the Phi side of the factorization
    (conditioned on the same colour ratio that fixes the PSD).  The
    quoted conversions are the product.  The North et al. (1981)
    analytic albedo is kept as a transparent baseline for comparison.

Output: SRF_SW(phi) per unit measured extinction optical depth
tau_meas(449 nm) with the spectral scene (annual + solstice seasons),
the broadband and North comparisons, C_spec(phi), the global means and
per-Tg conversions, and the PSD-robustness of G (fresh vs coagulated).

B3 (LW offset + stratospheric adjustment) is computed as its own local
factor by analyze_srf_lw.py; its global values (+8.0 silica, +2.9
calcite, W m^-2 per unit tau) are folded into the net numbers printed
here.

Usage:  python scripts/analyze_srf_geometry.py
"""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))

import miepython

from sage3.psd import LognormalPSD

# Reuse Block-A machinery (tables, PSD integration, constants).
_spec = importlib.util.spec_from_file_location(
    "ext2alb", _THIS.parent / "analyze_extinction_to_albedo.py")
ext2alb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ext2alb)

S0_W_M2 = 1361.0
OBLIQUITY_RAD = np.deg2rad(23.44)
T_SUN_K = ext2alb.T_SUN_K
ANCHOR_NM = ext2alb.ANCHOR_NM
NOMINAL_RMED_NM = ext2alb.NOMINAL_RMED_NM
NOMINAL_SIGMA = ext2alb.NOMINAL_SIGMA

N_LAM_GEO = 36          # SW wavelengths for the geometry calculation
N_THETA = 1200          # phase-function angular grid
N_RQUAD = 41            # radius quadrature nodes for the ensemble
MU0_GRID = np.concatenate([[0.01], np.linspace(0.05, 1.0, 20)])
N_MU_Q = 160            # mu nodes of the beta(mu_0) double integral
N_PHI_Q = 160           # phi nodes of the beta(mu_0) double integral

LAT_DEG = np.arange(-87.5, 88.0, 5.0)
N_DAYS = 73             # 5-day sampling of the year
# Paper 2 round 26 (the author): the Earth-Sun distance factor (r0/r)^2 of each
# day, 1 + 2e cos(2 pi (d - 3)/365) with e = 0.0167 (perihelion ~3 Jan), is
# carried in the solar-angle weights, so that S0 mu0 W is the insolation of
# the day; annual mean 1.0000, +3.4 % in early January, -3.4 % in early July.
DISTANCE_FACTOR = True
ECCENTRICITY = 0.0167
PERIHELION_DOY = 3.0


def distance_factor(doy):
    """(r0/r)^2 of the Earth-Sun distance on day-of-year doy (circular-orbit
    expansion to first order in the eccentricity)."""
    return 1.0 + 2.0 * ECCENTRICITY * np.cos(2.0 * np.pi * (np.asarray(doy, float) - PERIHELION_DOY) / 365.0)
N_HOURS = 241           # hour-angle samples per day
N_MU_BINS = 40          # mu histogram resolution for the weights

FIG_DIR = _PARENT / "figures"
CACHE_DIR = ext2alb.CACHE_DIR


def north_albedo(lat_rad: np.ndarray) -> np.ndarray:
    """North et al. (1981) annual-mean zonal albedo: 0.319 + 0.202 P2(sin phi)."""
    x = np.sin(lat_rad)
    p2 = 0.5 * (3.0 * x**2 - 1.0)
    return 0.319 + 0.202 * p2


# ---------------------------------------------------------------------------
# B1: ensemble phase function and beta(mu_0, lambda)
# ---------------------------------------------------------------------------

def ensemble_phase(material: str, rmed_nm: float, sigma: float) -> dict:
    """PSD-ensemble phase function P_ens(theta, lambda) plus k_ext(lambda),
    beta_bar(lambda), cached on disk."""
    cache = CACHE_DIR / (f"srfgeo_{ext2alb.cache_material(material)}_r{rmed_nm:.0f}_s{sigma:.2f}"
                         f"_l{N_LAM_GEO}_t{N_THETA}.npz")
    if cache.exists():
        d = np.load(cache)
        return {k: d[k] for k in d.files}

    ri = ext2alb.MATERIALS[material]["loader"]()
    lam_m = np.geomspace(0.25e-6, 4.0e-6, N_LAM_GEO)
    psd = LognormalPSD(rmed_nm * 1e-9, sigma, n0_m3=1.0)
    # radius quadrature: +-4 geometric sigmas around r_med
    lnr0, lns = np.log(rmed_nm * 1e-9), np.log(sigma)
    r_m = np.exp(np.linspace(lnr0 - 4 * lns, lnr0 + 4 * lns, N_RQUAD))
    theta = np.linspace(0.0, np.pi, N_THETA)
    mu_t = np.cos(theta)
    m_arr = ri(lam_m)

    P_ens = np.empty((N_LAM_GEO, N_THETA))
    k_ext = np.empty(N_LAM_GEO)
    beta_bar = np.empty(N_LAM_GEO)
    omega = np.empty(N_LAM_GEO)
    t0 = time.time()
    for j, (lam, m) in enumerate(zip(lam_m, m_arr)):
        x = 2.0 * np.pi * r_m / lam
        m_mpy = complex(m.real, -abs(m.imag))
        qe, qs, _, _ = miepython.efficiencies_mx(m_mpy, x)
        w_geom = np.pi * r_m**2 * psd.dn_dr(r_m)
        P = np.empty((N_RQUAD, N_THETA))
        for i, xi in enumerate(x):
            pm = miepython.phase_matrix(m_mpy, float(xi), mu_t, norm="4pi")
            P[i] = pm[0, 0, :]
        w_sca = qs * w_geom
        P_j = np.trapezoid(P * w_sca[:, None], r_m, axis=0)
        k_sca_j = np.trapezoid(w_sca, r_m)
        P_j /= k_sca_j
        # renormalise so (1/2) int P dmu = 1 (guards quadrature error)
        norm = -0.5 * np.trapezoid(P_j, mu_t)   # mu_t is decreasing
        P_ens[j] = P_j / norm
        k_ext[j] = np.trapezoid(qe * w_geom, r_m)
        omega[j] = k_sca_j / k_ext[j]
        beta_bar[j] = np.trapezoid(P_ens[j] * theta * np.sin(theta),
                                   theta) / (4.0 * np.pi) * 2.0
        if (j + 1) % 12 == 0:
            print(f"  {material}: lambda {j + 1}/{N_LAM_GEO} "
                  f"({time.time() - t0:.0f} s)")
    out = dict(lam_m=lam_m, theta=theta, P_ens=P_ens, k_ext=k_ext,
               beta_bar=beta_bar, omega=omega)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


def beta_of_mu0(ens: dict) -> np.ndarray:
    """beta(mu_0, lambda) by direct double quadrature of the azimuthally
    averaged phase function over the upward hemisphere."""
    theta = ens["theta"]
    mu_q = np.linspace(0.0, 1.0, N_MU_Q)          # outgoing (upward)
    phi_q = np.linspace(0.0, np.pi, N_PHI_Q)      # azimuth (symmetric)
    smu = np.sqrt(1.0 - mu_q**2)
    beta = np.empty((len(MU0_GRID), ens["P_ens"].shape[0]))
    for a, mu0 in enumerate(MU0_GRID):
        smu0 = np.sqrt(1.0 - mu0**2)
        # cos Theta on the (mu, phi) grid; incoming direction has cosine -mu0
        cos_t = (-mu_q[:, None] * mu0
                 + smu[:, None] * smu0 * np.cos(phi_q)[None, :])
        th = np.arccos(np.clip(cos_t, -1.0, 1.0))
        for j in range(ens["P_ens"].shape[0]):
            Pv = np.interp(th, theta, ens["P_ens"][j])
            inner = np.trapezoid(Pv, phi_q, axis=1) / np.pi
            beta[a, j] = 0.5 * np.trapezoid(inner, mu_q)
    return beta


# ---------------------------------------------------------------------------
# Astronomy: annual/diurnal mu-weight histograms per latitude
# ---------------------------------------------------------------------------

def mu_weights(lat_deg: np.ndarray, season: str = "annual"):
    """W[phi, mu_bin]: time-fraction density of daylight solar zenith cosine.

    <X>_24h(phi) = sum_bins X(mu_bin) W[phi, bin]; the daylight fraction and
    polar day/night are included (W sums to the daylight fraction of the
    period).  season: 'annual', 'DJF', 'JJA', or 'M01'..'M12' (calendar
    month).
    """
    days = np.arange(N_DAYS) * (365.0 / N_DAYS)
    month_edges = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    if season == "DJF":
        keep = (days >= 334) | (days < 59)
    elif season == "JJA":
        keep = (days >= 151) & (days < 243)
    elif season.startswith("M"):
        m = int(season[1:]) - 1
        keep = (days >= month_edges[m]) & (days < month_edges[m + 1])
    else:
        keep = np.ones_like(days, dtype=bool)
    days = days[keep]
    decl = OBLIQUITY_RAD * np.sin(2.0 * np.pi * (days - 81.0) / 365.0)
    dfac = distance_factor(days) if DISTANCE_FACTOR else np.ones_like(days)

    edges = np.linspace(0.0, 1.0, N_MU_BINS + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    W = np.zeros((len(lat_deg), N_MU_BINS))
    for i, lat in enumerate(np.deg2rad(lat_deg)):
        for d, fd in zip(decl, dfac):
            cos_h0 = -np.tan(lat) * np.tan(d)
            if cos_h0 >= 1.0:
                continue                      # polar night
            h0 = np.pi if cos_h0 <= -1.0 else np.arccos(cos_h0)
            h = np.linspace(-h0, h0, N_HOURS)
            mu = np.sin(lat) * np.sin(d) + np.cos(lat) * np.cos(d) * np.cos(h)
            mu = np.clip(mu, 0.0, 1.0)
            hist, _ = np.histogram(mu, bins=edges)
            # each day contributes measure 2 h0 / (2 pi) spread over samples,
            # times the day's Earth-Sun distance factor (round 26)
            W[i] += fd * hist * (2.0 * h0 / (2.0 * np.pi)) / N_HOURS
        W[i] /= len(decl)
    return centers, W


# ---------------------------------------------------------------------------
# SRF per unit measured optical depth
# ---------------------------------------------------------------------------

def srf_per_tau(ens: dict, beta_mu: np.ndarray, lat_deg: np.ndarray,
                season: str = "annual") -> np.ndarray:
    """SRF_SW(phi) per unit tau_meas(ANCHOR) [W m^-2], from
    RF = -F_l omega tau_l (1-alpha) [beta_l(mu_0) - 2 alpha beta_bar_l mu_0]
    averaged over the diurnal/annual cycle."""
    lam = ens["lam_m"]
    s_l = ext2alb.solar_spectrum(lam)
    s_l = s_l / np.trapezoid(s_l, lam)            # unit-integral spectrum
    k_ratio = ens["k_ext"] / np.interp(ANCHOR_NM * 1e-9, lam, ens["k_ext"])

    mu_c, W = mu_weights(lat_deg, season)
    # beta_l(mu) interpolated onto histogram centers: (n_lam, n_bins)
    B = np.array([np.interp(mu_c, MU0_GRID, beta_mu[:, j])
                  for j in range(len(lam))])
    mean_beta = W @ B.T                            # (n_lat, n_lam)
    mean_mu = W @ mu_c                             # (n_lat,)

    alpha = below_layer_north_albedo(lat_deg, mu_c, W)
    integrand = (s_l[None, :] * ens["omega"][None, :] * k_ratio[None, :]
                 * (1.0 - alpha[:, None])
                 * (mean_beta - 2.0 * alpha[:, None]
                    * ens["beta_bar"][None, :] * mean_mu[:, None]))
    return -S0_W_M2 * np.trapezoid(integrand, lam, axis=1)


def global_mean(lat_deg: np.ndarray, y: np.ndarray) -> float:
    w = np.cos(np.deg2rad(lat_deg))
    return float(np.sum(y * w) / np.sum(w))


_SS_CACHE = None


def _load_specscene():
    """Lazy-load the shared spectral-scene machinery (it imports this
    module itself, so the import must not happen at module level)."""
    global _SS_CACHE
    if _SS_CACHE is None:
        spec = importlib.util.spec_from_file_location(
            "specscene", _THIS.parent / "analyze_spectral_scene_correction.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _SS_CACHE = mod
    return _SS_CACHE


def below_layer_north_albedo(lat_deg: np.ndarray, mu_c: np.ndarray, W: np.ndarray) -> np.ndarray:
    """North et al. (1981) TOA albedo converted to the below-layer albedo
    with the same above-layer Rayleigh removal as the CERES pair (round 10)."""
    alpha = north_albedo(np.deg2rad(lat_deg))
    ss = _load_specscene()
    if ss.APPLY_ABOVE_LAYER_RAYLEIGH:
        r_ab, rbar_ab = ss.above_layer_rayleigh(mu_c, W)
        alpha = ss.below_layer_albedo(alpha, r_ab, rbar_ab)
    return alpha


# Global FDH longwave factor per unit tau_meas(449) [W m^-2]: read from the
# JSON written by analyze_srf_lw.py (above-layer-masked values), with the
# historical silica/calcite constants as a fallback.
_LW_MASKED_JSON = _PARENT / "outputs" / "paper2" / "lw_above_layer.json"
_LW_JSON = _PARENT / "outputs" / "paper2" / "srf_lw.json"
LW_PER_TAU = {"silica": 8.0, "calcite": 2.9}
LW_SOURCE = "fallback constants"
import json as _json
if _LW_MASKED_JSON.exists():
    with _LW_MASKED_JSON.open() as _fh:
        _lw = _json.load(_fh)
    LW_PER_TAU = {m: v["sarf_masked_glob"] for m, v in _lw["fresh"].items()}
    LW_SOURCE = "lw_above_layer.json (above-layer-masked FDH factor)"
elif _LW_JSON.exists():
    with _LW_JSON.open() as _fh:
        _lw = _json.load(_fh)
    LW_PER_TAU = {m: v["sarf_glob"] for m, v in _lw["fresh"].items()}
    LW_SOURCE = "srf_lw.json (transparent-above FDH factor)"
# Round 62: the product carries the full-column adjusted longwave factor on the observed scene
# (paper2_lw_adopted.py; LW_FORM=local restores the local form).  The local form with the secant 1.66
# stays the form of the model comparison and is written alongside ('*_local' keys of per_tg).
LW_PER_TAU_LOCAL = dict(LW_PER_TAU)
LW_FORM = "local"
try:
    import sys as _sys
    _sys.path.insert(0, str(_THIS.parent))
    import paper2_lw_adopted as _lwa
    _ad = _lwa.adopted()
    LW_FORM = _ad["form"]
    if LW_FORM == "full":
        LW_PER_TAU = {m: v["glob"] for m, v in _ad["fresh"].items()}
        LW_SOURCE = "lw_full_column.json (full-column adjusted factor on the observed scene)"
except Exception as _e:
    print("paper2_lw_adopted not available, local longwave factor kept:", _e)
_LBL_JSON = _PARENT / "outputs" / "paper2" / "validate_q_lbl.json"
LW_SCENE_CAL = {}
LW_SCENE = _lw.get("scene", "piecewise") if "_lw" in dir() else "piecewise"
# Round 15: with the observed AIRS/CERES scene (lw_above_layer.json "scene": "airs")
# the single-column line-by-line calibration of the piecewise convention is
# superseded (the observed scene reproduces it to a few percent); it is applied
# only when the longwave factor comes from the piecewise convention.
if _LBL_JSON.exists() and LW_SCENE != "airs":
    with _LBL_JSON.open() as _fh:
        _lb = _json.load(_fh)["lw_factor_scene_check"]
    LW_SCENE_CAL = {k.split(" ")[0]: v["masked_ratio"] for k, v in _lb.items() if k.endswith(" fresh")}
RHO_KG_M3 = {m: ext2alb.MATERIALS[m]["rho_kg_m3"] for m in ext2alb.SAI_MATERIALS}
SAI = ext2alb.SAI_MATERIALS
COL = ext2alb.MATERIAL_COLORS
SCENE_CENTRAL = "spectral_obs"                  # round 11: observed scene (MODIS cloud layer + TEMIS spectral surface, exact Rayleigh)
OUT_JSON = _PARENT / "outputs" / "paper2" / "srf_geometry.json"


def main() -> None:
    t_start = time.time()
    FIG_DIR.mkdir(exist_ok=True)
    ss = _load_specscene()

    print("CERES zonal monthly albedos (all-sky + clear-sky) ...")
    c = ss.load_ceres_albedos()
    lat, A_all, A_clr = c["lat"], c["A_all"], c["A_clr"]
    aux = ss.load_scene_aux()          # MODIS cloud fraction/pressure + spectral surface LER (zonal)

    print("Ensembles + beta(mu_0, lambda) tables ...")
    rmed_coag = NOMINAL_RMED_NM * 8.0 ** (1.0 / 3.0)
    tabs = {m: ss.material_tables(m, NOMINAL_RMED_NM, NOMINAL_SIGMA)
            for m in SAI}
    tabs["silica_N8"] = ss.material_tables("silica", rmed_coag, 1.45)
    R: dict = {"materials": SAI, "lw_per_tau_used": LW_PER_TAU, "lw_source": LW_SOURCE, "lw_form": LW_FORM, "lw_per_tau_local": LW_PER_TAU_LOCAL}
    print(f"LW factors from {LW_SOURCE}: {LW_PER_TAU}")
    ens = {k: t["ens"] for k, t in tabs.items()}
    beta_mu = {k: t["beta_mu"] for k, t in tabs.items()}
    geom = ss.month_geometry(lat)

    # ---- internal validation: int beta(mu) dmu vs beta_bar ----
    print("\n--- B1 validation: int_0^1 beta(mu) dmu vs beta_bar (WG76) ---")
    for k, e in ens.items():
        bint = np.trapezoid(beta_mu[k], MU0_GRID, axis=0) / (MU0_GRID[-1]
                                                             - MU0_GRID[0])
        lam_um = e["lam_m"] * 1e6
        sel = [np.argmin(np.abs(lam_um - w)) for w in (ext2alb.ANCHOR_NM * 1e-3, 0.756, 2.0)]
        for j in sel:
            print(f"  {k:10s} lam={lam_um[j]:5.2f} um : "
                  f"int beta dmu = {bint[j]:.4f}   beta_bar = "
                  f"{e['beta_bar'][j]:.4f}   "
                  f"ratio {bint[j] / e['beta_bar'][j]:.3f}")
        print(f"  {k:10s} beta(mu->0, anchor) = {beta_mu[k][0, sel[0]]:.3f} "
              "(limit 0.5)")

    # ---- SRF per unit tau_meas: spectral scene (default physics) ----
    def season_srf(tab, months_idx, scene, dA_all=0.0):
        vals = []
        for m in months_idx:
            mu_c, W = geom[f"M{m + 1:02d}"]
            A_bb = A_all[m] + dA_all
            A_cl = None if scene == "broadband" else A_clr[m]
            aux_m = ss.aux_month(aux, m) if scene == "spectral_obs" else None
            vals.append(ss.srf_month(tab, mu_c, W, A_bb, scene, A_cl, aux=aux_m))
        return np.mean(vals, axis=0)

    ALL_M = range(12)
    print("\nSRF per unit tau (spectral scene + broadband comparison) ...")
    srf_sp, srf_bb = {}, {}
    for k in list(SAI) + ["silica_N8"]:
        srf_sp[k] = season_srf(tabs[k], ALL_M, SCENE_CENTRAL)
        srf_bb[k] = season_srf(tabs[k], ALL_M, "broadband")
    srf_djf = season_srf(tabs["silica"], [11, 0, 1], SCENE_CENTRAL)
    srf_jja = season_srf(tabs["silica"], [5, 6, 7], SCENE_CENTRAL)
    srf_north = srf_per_tau(ens["silica"], beta_mu["silica"], lat, "annual")

    A_ann = np.nanmean(A_all, axis=0)
    cols = list(SAI) + ["silica_N8"]
    print(f"\n{'lat':>6s}  {'A_all':>6s}  " + "  ".join(f"{k:>9s}" for k in cols)
          + f"  {'sil. bb':>9s}   [W/m2 per unit tau, spectral scene]")
    for lt in [-75, -60, -45, -30, -15, 0, 15, 30, 45, 60, 75]:
        i = np.argmin(np.abs(lat - lt))
        print(f"{lt:6.0f}  {A_ann[i]:6.3f}  "
              + "  ".join(f"{srf_sp[k][i]:9.2f}" for k in cols)
              + f"  {srf_bb['silica'][i]:9.2f}")
    g_sp = {k: global_mean(lat, v) for k, v in srf_sp.items()}
    g_bb = {k: global_mean(lat, v) for k, v in srf_bb.items()}
    print(f"global  {'':6s}  " + "  ".join(f"{g_sp[k]:9.2f}" for k in cols)
          + f"  {g_bb['silica']:9.2f}")
    R["zonal"] = {"lat": lat.tolist(), "A_all_annual": A_ann.tolist(),
                  "srf_spectral": {k: v.tolist() for k, v in srf_sp.items()},
                  "srf_broadband": {k: v.tolist() for k, v in srf_bb.items()},
                  "silica_DJF": srf_djf.tolist(), "silica_JJA": srf_jja.tolist()}
    R["global_sw_per_tau_spectral"] = g_sp
    R["global_sw_per_tau_broadband"] = g_bb
    R["global_sw_per_tau_north_baseline_silica"] = global_mean(lat, srf_north)
    R["ranges"] = {}
    for k in cols:
        R["ranges"][k] = {}
        for band, sel in (("abs_lat_le_30", np.abs(lat) <= 30),
                          ("abs_lat_le_60", np.abs(lat) <= 60),
                          ("at_60", np.abs(np.abs(lat) - 60) < 1.0)):
            R["ranges"][k][band] = dict(
                spectral_min=float(srf_sp[k][sel].min()), spectral_max=float(srf_sp[k][sel].max()),
                broadband_min=float(srf_bb[k][sel].min()), broadband_max=float(srf_bb[k][sel].max()),
                weakest_lat=float(lat[sel][np.argmax(srf_sp[k][sel])]))
        lit = np.abs(lat) <= 60
        R["ranges"][k]["modulation_pm_pct_le60"] = float(
            (srf_sp[k][lit].max() - srf_sp[k][lit].min()) / 2 / abs(np.mean(srf_sp[k][lit])) * 100)
        print(f"  {k:10s} |lat|<=30: {srf_sp[k][np.abs(lat) <= 30].min():.1f} .. "
              f"{srf_sp[k][np.abs(lat) <= 30].max():.1f};  |lat|<=60: "
              f"{srf_sp[k][lit].min():.1f} .. {srf_sp[k][lit].max():.1f}; "
              f"ratio to silica (global) {g_sp[k] / g_sp['silica']:.3f}")
    print(f"  broadband globals (CERES): " + ", ".join(f"{k} {g_bb[k]:.2f}" for k in SAI)
          + f"; North baseline {global_mean(lat, srf_north):.2f}")

    # C_spec + cross-check against the standalone correction script
    C = {k: srf_sp[k] / srf_bb[k] for k in srf_sp}
    gC = {k: g_sp[k] / g_bb[k] for k in srf_sp}
    print("\n--- C_spec globals (this run) vs "
          "outputs/spectral_scene_correction.csv ---")
    csv_path = _PARENT / "outputs" / "spectral_scene_correction.csv"
    if csv_path.exists():
        import csv as _csv
        with open(csv_path) as fh:
            rows = list(_csv.DictReader(fh))
        for k in srf_sp:
            col = f"C_allsky_raycloud_{k}"
            c_csv = np.array([float(r[col]) for r in rows])
            lat_csv = np.array([float(r["lat"]) for r in rows])
            g_csv = global_mean(lat_csv, c_csv * np.interp(
                lat_csv, lat, srf_bb[k])) / global_mean(
                lat_csv, np.interp(lat_csv, lat, srf_bb[k]))
            flag = "" if abs(gC[k] / g_csv - 1.0) < 0.01 else "  <-- FLAG"
            print(f"  {k:10s} C = {gC[k]:.3f}  csv {g_csv:.3f}{flag}")
    else:
        print("  (csv not found -- skipped)")

    # per-Tg global numbers + LW fold
    print("\n--- global conversions (spectral scene; broadband in "
          "parentheses) ---")
    tau_tg = {}
    R["per_tg"] = {}
    for k in SAI:
        tab_m = ext2alb.build_tables(k)
        sp = ext2alb.psd_spectra(tab_m, NOMINAL_RMED_NM, NOMINAL_SIGMA)
        km = ext2alb.mass_ext_efficiency(sp, ANCHOR_NM, RHO_KG_M3[k])
        tau_tg[k] = km * 1e12 / 5.101e14
        if k not in LW_PER_TAU:
            print(f"  {k}: SW/tau {g_sp[k]:7.2f} ({g_bb[k]:7.2f}); SW/Tg "
                  f"{g_sp[k] * tau_tg[k]:7.3f}; (no LW factor available)")
            R["per_tg"][k] = dict(k_m_449=km, tau449_per_tg=tau_tg[k],
                                  sw_per_tg_spectral=g_sp[k] * tau_tg[k],
                                  sw_per_tg_broadband=g_bb[k] * tau_tg[k])
            continue
        net_sp = g_sp[k] + LW_PER_TAU[k]
        net_bb = g_bb[k] + LW_PER_TAU[k]
        # line-by-line scene calibration of the LW factor (validate_q_lbl.py:
        # LBL fluxes vs the piecewise scene, masked, clear US-standard column)
        c_lbl = LW_SCENE_CAL.get(k)
        if c_lbl is not None:
            R["per_tg"].setdefault("_lbl_calibrated", {})[k] = dict(
                lw_scene_cal=c_lbl, lw_per_tau=LW_PER_TAU[k] * c_lbl,
                net_per_tau_spectral=g_sp[k] + LW_PER_TAU[k] * c_lbl,
                net_per_tg_spectral=(g_sp[k] + LW_PER_TAU[k] * c_lbl) * tau_tg[k],
                lw_over_sw_spectral=-LW_PER_TAU[k] * c_lbl / g_sp[k])
            print(f"  {k}: LBL scene calibration x{c_lbl:.3f} -> LW/tau {LW_PER_TAU[k] * c_lbl:.2f}, "
                  f"net/tau {g_sp[k] + LW_PER_TAU[k] * c_lbl:.2f}, net/Tg "
                  f"{(g_sp[k] + LW_PER_TAU[k] * c_lbl) * tau_tg[k]:.3f}, LW/SW "
                  f"{-LW_PER_TAU[k] * c_lbl / g_sp[k]:.1%}")
        R["per_tg"][k] = dict(k_m_449=km, tau449_per_tg=tau_tg[k],
                              sw_per_tg_spectral=g_sp[k] * tau_tg[k],
                              sw_per_tg_broadband=g_bb[k] * tau_tg[k],
                              lw_per_tau=LW_PER_TAU[k],
                              net_per_tau_spectral=net_sp, net_per_tau_broadband=net_bb,
                              net_per_tg_spectral=net_sp * tau_tg[k],
                              net_per_tg_broadband=net_bb * tau_tg[k],
                              lw_over_sw_spectral=-LW_PER_TAU[k] / g_sp[k],
                              lw_over_sw_broadband=-LW_PER_TAU[k] / g_bb[k],
                              lw_form=LW_FORM, sw_per_tau_spectral=g_sp[k],
                              lw_per_tau_local=LW_PER_TAU_LOCAL[k],
                              net_per_tau_spectral_local=g_sp[k] + LW_PER_TAU_LOCAL[k],
                              net_per_tg_spectral_local=(g_sp[k] + LW_PER_TAU_LOCAL[k]) * tau_tg[k],
                              lw_over_sw_spectral_local=-LW_PER_TAU_LOCAL[k] / g_sp[k],
                              net_adopted_over_local=(g_sp[k] + LW_PER_TAU[k]) / (g_sp[k] + LW_PER_TAU_LOCAL[k]))
        print(f"  {k}: SW/tau {g_sp[k]:7.2f} ({g_bb[k]:7.2f});  "
              f"SW/Tg {g_sp[k] * tau_tg[k]:7.3f} "
              f"({g_bb[k] * tau_tg[k]:7.3f})  [k_m tau/Tg = "
              f"{tau_tg[k]:.5f}]")
        print(f"  {k}: net/tau {net_sp:7.2f} ({net_bb:7.2f});  "
              f"net/Tg {net_sp * tau_tg[k]:7.3f} "
              f"({net_bb * tau_tg[k]:7.3f});  LW/SW "
              f"{-LW_PER_TAU[k] / g_sp[k] * 100:.1f}% "
              f"({-LW_PER_TAU[k] / g_bb[k] * 100:.1f}%)")

    # geometry-factor stability (broadband G -- the geometric statement)
    print("\n--- G(phi) [broadband] PSD stability + C_spec PSD spread ---")
    tab_sil = ext2alb.build_tables("silica")
    sp_sil = ext2alb.psd_spectra(tab_sil, NOMINAL_RMED_NM, NOMINAL_SIGMA)
    phi_fresh = ext2alb.solar_upscatter_per_tau(sp_sil, ANCHOR_NM)
    sp_n8 = ext2alb.psd_spectra(tab_sil, rmed_coag, 1.45)
    phi_n8 = ext2alb.solar_upscatter_per_tau(sp_n8, ANCHOR_NM)
    G_fresh = srf_bb["silica"] / (-S0_W_M2 * phi_fresh)
    G_n8 = srf_bb["silica_N8"] / (-S0_W_M2 * phi_n8)
    lit = np.abs(lat) <= 85.0
    dev = G_n8[lit] / G_fresh[lit] - 1.0
    print(f"  Phi(anchor): fresh {phi_fresh:.3f}, N=8 {phi_n8:.3f} "
          f"(x{phi_n8 / phi_fresh:.2f})")
    print(f"  G ratio N=8/fresh - 1: median {np.median(dev) * 100:.1f}%, "
          f"max |dev| {np.max(np.abs(dev)) * 100:.1f}%")
    print("  C_spec globals: " + ", ".join(f"{k} {gC[k]:.3f}" for k in cols)
          + " (PSD/material factor; folds into Phi via the colour ratio)")
    R["C_spec_global"] = gC
    R["C_spec_zonal_range_le60"] = {k: [float(C[k][np.abs(lat) <= 60].min()),
                                        float(C[k][np.abs(lat) <= 60].max())] for k in cols}
    # monthly C_spec(phi, month): is the latitude flatness an annual-mean artefact?
    print("\n--- C_spec month by month (|lat| <= 60, daylit cells) ---")
    R["C_spec_monthly"] = {}
    band60 = np.abs(lat) <= 60
    for k in cols:
        Cm = np.full((12, len(lat)), np.nan)
        for m in ALL_M:
            mu_c, W = geom[f"M{m + 1:02d}"]
            sp_m = ss.srf_month(tabs[k], mu_c, W, A_all[m], SCENE_CENTRAL, A_clr[m], aux=ss.aux_month(aux, m))
            bb_m = ss.srf_month(tabs[k], mu_c, W, A_all[m], "broadband")
            ok = np.abs(bb_m) > 1e-3
            Cm[m, ok] = sp_m[ok] / bb_m[ok]
        sel = Cm[:, band60]
        # month-to-month spread at fixed latitude, and the overall range
        with np.errstate(invalid="ignore"):
            spread_lat = (np.nanmax(sel, axis=0) - np.nanmin(sel, axis=0)) / np.nanmean(sel, axis=0)
        month_range = [[float(np.nanmin(Cm[m, band60])), float(np.nanmax(Cm[m, band60]))] for m in ALL_M]
        R["C_spec_monthly"][k] = dict(
            overall_min=float(np.nanmin(sel)), overall_max=float(np.nanmax(sel)),
            month_to_month_spread_at_fixed_lat_median=float(np.nanmedian(spread_lat)),
            month_to_month_spread_at_fixed_lat_max=float(np.nanmax(spread_lat)),
            # round 40: where the largest month-to-month spread sits, and the months of the smallest and largest C there
            month_to_month_spread_max_lat=float(lat[band60][int(np.nanargmax(spread_lat))]),
            month_to_month_spread_max_month_of_min=int(np.nanargmin(sel[:, int(np.nanargmax(spread_lat))])) + 1,
            month_to_month_spread_max_month_of_max=int(np.nanargmax(sel[:, int(np.nanargmax(spread_lat))])) + 1,
            per_month_range=month_range)
        print(f"  {k:10s}: all months |lat|<=60 range {np.nanmin(sel):.3f}..{np.nanmax(sel):.3f}; "
              f"month-to-month spread at fixed lat median {np.nanmedian(spread_lat) * 100:.1f}%, "
              f"max {np.nanmax(spread_lat) * 100:.1f}%")
    # does the broadband-geometric G depend on composition?  G_k = SRF_bb,k / (-S0 Phi_k)
    print("\n--- G(phi) by material (ratio to silica, |lat| <= 85) ---")
    R["G_material_spread"] = {}
    G_by = {}
    for k in SAI:
        tab_m = ext2alb.build_tables(k)
        sp = ext2alb.psd_spectra(tab_m, NOMINAL_RMED_NM, NOMINAL_SIGMA)
        G_by[k] = srf_bb[k] / (-S0_W_M2 * ext2alb.solar_upscatter_per_tau(sp, ANCHOR_NM))
    lit85 = np.abs(lat) <= 85.0
    for k in SAI:
        d = G_by[k][lit85] / G_by["silica"][lit85] - 1.0
        R["G_material_spread"][k] = dict(median=float(np.median(d)), max_abs=float(np.max(np.abs(d))),
                                         global_ratio=float(global_mean(lat, G_by[k]) / global_mean(lat, G_by["silica"])))
        print(f"  {k:9s}: G/G_silica - 1: median {np.median(d) * 100:+.1f}%, max |dev| {np.max(np.abs(d)) * 100:.1f}%, "
              f"global {R['G_material_spread'][k]['global_ratio']:.3f}")
    R["G_stability"] = dict(phi_fresh=phi_fresh, phi_n8=phi_n8, phi_ratio=phi_n8 / phi_fresh,
                            G_ratio_median=float(np.median(dev)), G_ratio_max_abs=float(np.max(np.abs(dev))))

    # albedo sensitivity: spectral chain vs broadband chain
    print("\n--- albedo sensitivity, silica (dA on the all-sky albedo) ---")
    R["albedo_sensitivity_silica"] = {}
    for dA in (+0.03, -0.03):
        s_sp = season_srf(tabs["silica"], ALL_M, SCENE_CENTRAL, dA_all=dA)
        s_bb = season_srf(tabs["silica"], ALL_M, "broadband", dA_all=dA)
        R["albedo_sensitivity_silica"][f"{dA:+.2f}"] = dict(
            spectral=global_mean(lat, s_sp) / g_sp['silica'] - 1,
            broadband=global_mean(lat, s_bb) / g_bb['silica'] - 1)
        print(f"  A_all {dA:+.2f}: spectral "
              f"{(global_mean(lat, s_sp) / g_sp['silica'] - 1) * 100:+.1f}%"
              f"   broadband "
              f"{(global_mean(lat, s_bb) / g_bb['silica'] - 1) * 100:+.1f}%")

    # finite-tau closure scale with the corrected net
    mu_c_a, W_a = mu_weights(lat, "annual")
    ins_w = np.cos(np.deg2rad(lat)) * (W_a @ mu_c_a)
    A_glob = float(np.nansum(A_ann * ins_w) / np.sum(ins_w))
    net_tau = g_sp["silica"] + LW_PER_TAU["silica"]
    ar_per_wm2 = A_glob * phi_fresh / abs(net_tau)
    print(f"\n  finite-tau closure: A_b rbar = {A_glob:.3f} x "
          f"{phi_fresh:.3f} tau = {A_glob * phi_fresh:.4f} tau "
          f"(insolation-weighted A); per W/m2 of net forcing "
          f"(tau = {1 / abs(net_tau):.4f}/W/m2): {ar_per_wm2 * 100:.2f}%; "
          f"at 3.7 W/m2: {ar_per_wm2 * 3.7 * 100:.1f}%")
    R["finite_tau_closure_silica"] = dict(A_glob_insolation_weighted=A_glob,
                                          Ab_rbar_per_tau=A_glob * phi_fresh,
                                          per_wm2=ar_per_wm2, at_3p7_wm2=ar_per_wm2 * 3.7,
                                          tau_per_wm2=1 / abs(net_tau))
    # round 33b: the other finite-burden scalings Sect. 3.3 / 3.4 quote, on the same
    # net conversion (Notes 06c: in-layer saturation x/2 ~ 0.8 tau after diurnal
    # weighting; the layer's albedo imprint dA = |SRF_SW| / (S0/4) per W/m2 of net
    # forcing, times the chain's log-derivative to the all-sky albedo from the
    # +-0.03 sensitivity above, is the bias of skipping the unmixing).
    sat_coeff = 0.8
    sens = R["albedo_sensitivity_silica"]
    dln_dA = 0.5 * (abs(sens["+0.03"]["spectral"]) + abs(sens["-0.03"]["spectral"])) / 0.03
    dA_per_wm2 = abs(g_sp["silica"]) / abs(net_tau) / (S0_W_M2 / 4.0)
    unmix_per_wm2 = dln_dA * dA_per_wm2
    R["finite_tau_scalings_silica"] = dict(
        saturation_coeff_per_tau=sat_coeff,
        saturation_per_wm2=sat_coeff / abs(net_tau),
        saturation_at_tau=dict(tau_0p08=sat_coeff * 0.08, tau_0p15=sat_coeff * 0.15),
        dA_layer_per_wm2=dA_per_wm2, dlnSRF_dA=dln_dA,
        unmix_bias_per_wm2=unmix_per_wm2, unmix_bias_at_3p7_wm2=unmix_per_wm2 * 3.7,
        naive_combined_per_wm2=unmix_per_wm2 + ar_per_wm2,
        naive_combined_at_3p7_wm2=(unmix_per_wm2 + ar_per_wm2) * 3.7)
    print(f"  saturation x/2 ~ {sat_coeff} tau: {sat_coeff / abs(net_tau) * 100:.2f}% per W/m2; "
          f"{sat_coeff * 0.08 * 100:.1f}-{sat_coeff * 0.15 * 100:.1f}% at tau 0.08-0.15")
    print(f"  layer albedo imprint dA = {dA_per_wm2:.2e} per W/m2; dln|SRF|/dA = {dln_dA:.2f}; "
          f"unmixing skipped: {unmix_per_wm2 * 100:.2f}% per W/m2, {unmix_per_wm2 * 370:.1f}% at 3.7 W/m2; "
          f"with the closure term {(unmix_per_wm2 + ar_per_wm2) * 100:.2f}% per W/m2")
    import json as _json
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w") as fh:
        R["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
        _json.dump(R, fh, indent=1, default=float)
    print(f"  wrote {OUT_JSON}")

    # ---------------- figures (paper grade; body font and size, true
    # full-text width; legends under their own panels) ----------------
    from paper2_style import apply as _style, DOUBLE_IN, letter, legend_height_in, legend_under
    _style()

    # Figure 1: (a) the annual-mean SW SRF per unit tau_meas against latitude
    # (the result of the explicit SW expression with the CERES pair),
    # (b) the direct-beam beta(mu0) that makes the profile flat.
    leg_h = legend_height_in(7, 2)
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_IN, 0.56 * DOUBLE_IN + leg_h),
                             gridspec_kw=dict(width_ratios=[1.5, 1]))
    ax = axes[0]
    for k in SAI:
        ax.plot(lat, srf_sp[k], color=COL[k], lw=1.8, label=k)
    ax.plot(lat, srf_bb["silica"], color=COL["silica"], ls="--", lw=1.1,
            alpha=0.8, label="silica, broadband $A$")
    ax.plot(lat, srf_djf, color=COL["silica"], ls="-.", lw=1.0, label="silica, DJF")
    ax.plot(lat, srf_jja, color=COL["silica"], ls=":", lw=1.3, label="silica, JJA")
    ax.axhline(g_sp["silica"], color=COL["silica"], lw=0.8, alpha=0.5)
    ax.set_xlabel("latitude [deg]")
    ax.set_ylabel(f"$\\langle\\mathrm{{SRF_{{SW}}}}\\rangle_\\mathrm{{yr}}/\\tau_\\mathrm{{meas}}({ext2alb.ANCHOR_LABEL})$ [W m$^{{-2}}$]")
    ax.set_xlim(-90, 90); ax.set_xticks([-60, -30, 0, 30, 60])
    ax.set_ylim(-95, 2)
    letter(ax, "(a)")
    h1, l1 = ax.get_legend_handles_labels()

    ax = axes[1]
    e = ens["silica"]
    lam_um = e["lam_m"] * 1e6
    for w_um, color in [(ext2alb.ANCHOR_NM * 1e-3, "tab:blue"), (ext2alb.RATIO_PAIR[1] * 1e-3, "tab:red")]:
        j_ = np.argmin(np.abs(lam_um - w_um))
        ax.plot(MU0_GRID, beta_mu["silica"][:, j_], color=color, lw=1.6,
                label=f"$\\beta(\\mu_0)$, {w_um:.2f} µm")
        ax.axhline(e["beta_bar"][j_], color=color, ls="--", lw=1)
    ax.plot([], [], color="k", ls="--", lw=1, label="$\\bar\\beta$")
    ax.set_xlabel("$\\mu_0$")
    ax.set_ylabel("backscattered fraction")
    ax.set_xlim(0, 1)
    ax.legend(loc="upper right")
    letter(ax, "(b)")
    fig.tight_layout(rect=(0, leg_h / fig.get_size_inches()[1], 1, 1))
    legend_under(fig, axes[0], h1, l1, ncol=2)
    fig.savefig(FIG_DIR / "srf_geometry.png")
    plt.close(fig)

    # Figure 2: the scene factors -- CERES inputs and the PSD stability of G / flatness of C_spec
    leg_h = legend_height_in(7, 1)
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_IN, 0.50 * DOUBLE_IN + leg_h))
    ax = axes[0]
    ax.plot(lat, A_ann, "k-", lw=1.6, label="$A_b$, CERES all-sky (below-layer)")
    ax.plot(lat, np.nanmean(A_clr, axis=0), "k--", lw=1.3, label="CERES clear-sky (below-layer)")
    ax.plot(lat, below_layer_north_albedo(lat, *mu_weights(lat, "annual")), color="r", ls=":", lw=1.4,
            label="North et al. (1981), below-layer")
    mu_c, W_ann = mu_weights(lat, "annual")
    ax.plot(lat, W_ann @ mu_c, "tab:green", lw=1.6, label="$\\langle\\mu_0\\rangle_\\mathrm{yr}$")
    # (the daylight fraction, sum of W, is exactly 1/2 at every latitude in
    # this circular-orbit geometry and is no longer plotted)
    ax.set_xlabel("latitude [deg]")
    ax.set_ylabel("annual-mean below-layer albedo, $\\langle\\mu_0\\rangle_\\mathrm{yr}$")
    ax.set_xlim(-90, 90); ax.set_xticks([-60, 0, 60]); ax.set_xticks([-30, 30], minor=True)
    ax.set_ylim(0, 0.8)
    letter(ax, "(a)")
    ha, la = ax.get_legend_handles_labels()

    ax = axes[1]
    ax.plot(lat, G_fresh, color=COL["silica"], lw=1.8, label="$G$, fresh silica")
    ax.plot(lat, G_n8, color=COL["silica_N8"], ls="--", lw=1.5, label="$G$, silica $N{=}8$")
    ax.set_xlabel("latitude [deg]")
    ax.set_ylabel("$\\langle G\\rangle_\\mathrm{yr}(\\varphi)$")
    ax.set_xlim(-90, 90); ax.set_xticks([-60, 0, 60]); ax.set_xticks([-30, 30], minor=True)
    axr = ax.twinx()
    for k in cols:
        axr.plot(lat, C[k], color=COL[k], ls=":", lw=1.4,
                 label=f"$C_\\mathrm{{spec}}$, {k.replace('_N8', ' $N{=}8$')}")
    axr.set_ylabel("$\\langle C_\\mathrm{spec}\\rangle_\\mathrm{yr}(\\varphi)$")
    axr.set_ylim(0.5, 1.05)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = axr.get_legend_handles_labels()
    letter(ax, "(b)")
    fig.tight_layout(rect=(0, leg_h / fig.get_size_inches()[1], 1, 1))
    legend_under(fig, axes[0], ha, la, ncol=1)
    legend_under(fig, axes[1], h1 + h2, l1 + l2, ncol=1)
    fig.savefig(FIG_DIR / "srf_scene_factors.png")
    print(f"\nSaved -> {FIG_DIR / 'srf_geometry.png'} and srf_scene_factors.png")
    print(f"runtime: {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
