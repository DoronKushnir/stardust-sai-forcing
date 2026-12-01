"""
validate_srf_model.py — end-to-end cross-check of the extinction-to-SRF
factorization against the 2-D+RRTMG model (Notes Sec. 12.7).

The check: apply the local factorization (SW geometry/albedo chain of
analyze_srf_geometry/maps + the FDH longwave factor of analyze_srf_lw)
to the model's OWN per-bin aerosol fields, and compare the predicted
zonal/global SARF against the SARF the model itself computed, case by
case, for the silica_d500_coag_single seasonal sweep (4 seasons x ~113
injection cells, n_rrtmg = 20 warmstart set).

Inputs (Models/transport_paper/, provided by the model group):
  preprocessed_seasonal/silica_d500_coag_single/<case>.nc
      per-bin aerosol mass mixing ratio (8 mass-doubling bins, mass-
      equivalent-sphere diameters 500..2520 nm, rho = 2200 kg/m3) on the
      model's 90-lat x 50-lev grid — the exact field fed to RRTMG;
  preprocessed_seasonal/silica_d500_coag_single/radius_mapping.npz
      bin -> mass-equivalent radius [m];
  output/sarf_seasonal_n50/silica_d500_coag_single/<case>.nc
      the perturbed equilibrium state (ASR/OLR per lat + forcing_W_m2);
  ref/n_rrtmg_test/model_ref_..._{DJF,MAM,JJA,SON}_n_rrtmg20.nc
      the matching no-aerosol references (scene albedo + OLR).

Method, per case:
  tau_ext/sca/abs(lambda, lat) from per-bin column number densities and
  per-bin Mie cross sections (narrow-lognormal ensembles at the mapped
  radii, reusing the Block-A/B machinery and caches);
  SW:  SRF(lat) = -S0 (1-A)(T1 - A*T2) / (1 - A rbar)      [Eq. closure]
       with A(lat) the MODEL's reference TOA albedo for the season and
       T1/T2 the season-averaged beam/diffuse upscatter integrals;
       with --spectral-scene the albedo is spectral and (Paper 2 round 21,
       --scene-form sect3, the default) built from the model's own
       all-sky/clear-sky pair exactly as the operational scene of Sect. 3 /
       App. A2 is built from the CERES pair (see SCENE_FORMS below);
  LW:  SARF(lat) = int tau_abs U_lambda dlambda (FDH, transparent above)
       with T_win(lat) fitted to the MODEL's reference zonal OLR.
  Model target: (ASR - OLR)_pert - (ASR - OLR)_ref, zonal + global.

Usage:  python3 scripts/validate_srf_model.py [--limit N] [--season DJF]
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))

from sage3.mie import mie_efficiencies
from sage3.psd import LognormalPSD

_spec = importlib.util.spec_from_file_location(
    "srfgeo", _THIS.parent / "analyze_srf_geometry.py")
srfgeo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(srfgeo)
ext2alb = srfgeo.ext2alb
_spec_ss = importlib.util.spec_from_file_location(
    "specscene", Path(__file__).resolve().parent / "analyze_spectral_scene_correction.py")
specscene = importlib.util.module_from_spec(_spec_ss)
_spec_ss.loader.exec_module(specscene)

S0 = srfgeo.S0_W_M2
ANCHOR_NM = ext2alb.ANCHOR_NM

MODELS = _PARENT / "Models" / "transport_paper"
# round 42: the sweep set.  Default: the July 2026 sweep (Models/transport_paper, the published model code).
# SWEEP_SET=rerun2611: the model group's rerun of 20-21 Nov 2026 (campaign seasonal_sarf_campaign_20261120; direct-beam fix,
# radius-interpolation fix, refined optical tables, seasonal coefficient dates, new transport, 11 size bins), fetched by
# paper2_sweep_fetch_rerun2611.py into Models/transport_paper_rerun2611 in the same layout.  Its reference states are byte-identical
# to the July ones (SHA-256 recorded in each job's provenance), so REF_TPL and the model's cloud dump are unchanged.
# SWEEP_TARGET=raw (default; perturbed - reference, the convention of the July aggregate) | matched_zero (the zero-aerosol
# control of the same protocol subtracted pointwise, A-Z, the convention of the model group's manuscript tables).
import os as _os_set
SWEEP_SET = _os_set.environ.get("SWEEP_SET", "")
SWEEP_TARGET = _os_set.environ.get("SWEEP_TARGET", "raw")
assert SWEEP_SET in ("", "rerun2611") and SWEEP_TARGET in ("raw", "matched_zero")
MODELS_SET = _PARENT / "Models" / "transport_paper_rerun2611" if SWEEP_SET == "rerun2611" else MODELS
SET_TAG = ("_" + SWEEP_SET if SWEEP_SET else "") + ("_az" if SWEEP_TARGET == "matched_zero" else "")
PREP_DIR = MODELS_SET / "preprocessed_seasonal" / "silica_d500_coag_single"
SARF_DIR = MODELS_SET / "output" / "sarf_seasonal_n50" / "silica_d500_coag_single"
REF_TPL = (MODELS / "ref" / "n_rrtmg_test" /
           "model_ref_era5ref_minimal_notransp_{s}_n_rrtmg20.nc")

RHO_KG_M3 = 2200.0            # particle_density_kg_m3 attr of the inputs
G_ACC = 9.81
SIGMA_BIN = 1.06              # narrow lognormal standing in for each bin
LAM_LW_UM = (4.0, 50.0)
N_LAM_LW = 200
T_CO2 = 220.0
D_LW = 1.66                   # RRTMG diffusivity (thin-layer secant; was 2)
DT_FIR = 35.0
SEASON_MONTHS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5),
                 "JJA": (6, 7, 8), "SON": (9, 10, 11)}

OUT_DIR = _PARENT / "outputs" / "validate_srf_model"
FIG_DIR = _PARENT / "figures"

# above-layer LW masking tables (scripts/analyze_lw_above_layer.py)
LW_ABOVE_NODES_KM = [16.0, 18.0, 20.0, 22.0, 25.0, 28.0]
LW_ABOVE_TPL = str(ext2alb.CACHE_DIR / "lw_above_z{z:.0f}_s0.05.npz")

# Spectral-scene forms (Paper 2 round 21, 2026-10-21).  'sect3': the sweep
# scene is built the way the operational scene of Sect. 3 / App. A2 is built
# from the CERES pair, here from the model's own below-layer all-sky /
# clear-sky albedo pair: a gray Lambertian reflector solved so the doubling
# Rayleigh column over it reproduces the clear-sky albedo (gray because the
# model's surface albedo is one broadband value per latitude), a gray
# Lambertian cloud layer at the MODIS effective cloud pressure with the
# MODIS cloud fraction (season means of the monthly zonal climatology that
# accompanies the CERES record, the operational scene's inputs), the
# Rayleigh column split above and below the cloud, the cloud reflectance
# solved so the all-sky albedo is reproduced with that fraction, and the
# albedo and the above-layer ozone transmission evaluated per solar-zenith
# bin inside the diurnal integral (Eq. srf_sw_explicit).  'layer_mumean':
# the same scene collapsed to its daytime-mean spectral albedo before the
# integral (isolates the cloud-layer change from the per-bin evaluation).
# 'lift': the round-11 form the sweep used until round 20 (gray surface
# solved to the clear-sky albedo on the daytime-mean Rayleigh reflectance,
# the cloud as the wavelength-independent lift A - A_clr, ozone at the
# daytime-mean cosine).
SCENE_FORMS = ("sect3", "layer_mumean", "lift")
R_CLOUD_FALLBACK = 0.55       # cloud reflectance where nothing constrains it (polar night, f = 0)
# round 22: the chain evaluates the forcing as the cloud-fraction-weighted
# average over the clear and cloudy states (specscene.CLOUD_STATE_AVERAGE);
# the sweep follows the operational chain
CLOUD_STATE_AVERAGE = specscene.CLOUD_STATE_AVERAGE
# round 25: the adding kernel (specscene.KERNEL, scripts/adding_kernel.py)
# replaces the Eq. 3 bracket; 'eq3' keeps the round 21-24 evaluation
KERNEL = specscene.KERNEL
ak = specscene.ak
# round 32: water-vapour and mixed-gas absorption below the layer
# (scripts/gas_absorption.py, MODTRAN-derived band transmittances); the
# reflectors are darkened by the two-way transmittance, the layer's own
# backscatter is not.  Central since round 32 (--no-gas turns it off).
GAS_ABSORPTION = True
_spec_gas = importlib.util.spec_from_file_location("gasabs", _THIS.parent / "gas_absorption.py")
gasabs = importlib.util.module_from_spec(_spec_gas)
_spec_gas.loader.exec_module(gasabs)

# round 23 (the author: a scene comparison made for the model): emulate the
# spectral resolution of the model's RRTMG-SW column by replacing every
# wavelength-dependent factor of the chain (scene albedo per state and
# solar-zenith bin, above-layer ozone transmission, per-bin scattering
# cross section, upscatter fractions) by its solar-weighted mean over the
# 14 RRTMG shortwave bands before the integral; the within-band correlation
# between the blue-peaked scattering and the blue-bright scene is what the
# model cannot carry.  --sw-bands sets SW_BAND_AVERAGE.
RRTMG_SW_EDGES_CM = np.array([820, 2600, 3250, 4000, 4650, 5150, 6150, 7700, 8050,
                              12850, 16000, 22650, 29000, 38000, 50000], float)
SW_BAND_AVERAGE = False


def rrtmg_band_mean(x: np.ndarray, lam_m: np.ndarray, s_l: np.ndarray) -> np.ndarray:
    """Replace x(..., lam) by its solar-weighted mean within each RRTMG SW
    band (piecewise constant on the lam grid; a band with fewer than two
    grid points keeps the point values)."""
    nu = 1e-2 / lam_m
    idx = np.clip(np.searchsorted(RRTMG_SW_EDGES_CM, nu) - 1, 0, len(RRTMG_SW_EDGES_CM) - 2)
    # trapezoid weights of the grid, so the band mean is consistent with the
    # chain's trapezoid integral over lambda
    dl = np.empty_like(lam_m)
    dl[1:-1] = 0.5 * (lam_m[2:] - lam_m[:-2])
    dl[0], dl[-1] = 0.5 * (lam_m[1] - lam_m[0]), 0.5 * (lam_m[-1] - lam_m[-2])
    out = np.array(x, dtype=float, copy=True)
    for b in np.unique(idx):
        m = idx == b
        if m.sum() < 2:
            continue
        w = s_l[m] * dl[m]
        w = w / w.sum()
        out[..., m] = np.tensordot(x[..., m], w, axes=([-1], [0]))[..., None]
    return out
MU_FLOOR = 0.05               # floor on the 24-h mean cosine in the saturation exponent


def lw_above_tables(lam_coarse: np.ndarray) -> list[dict] | None:
    """Per-altitude-node above-layer flux transmission tbar and downwelling
    W_down, bin-averaged from the fine LBL grid onto the coarse LW grid
    (tbar is line-structured; the aerosol/U side is smooth, so cell means
    are the correct coarse-grid representation)."""
    from sage3.atmosphere import us_standard_atmosphere
    z_nodes = np.array(LW_ABOVE_NODES_KM)
    prof = us_standard_atmosphere(z_nodes * 1e3)
    edges = np.empty(len(lam_coarse) + 1)
    edges[1:-1] = 0.5 * (lam_coarse[1:] + lam_coarse[:-1])
    edges[0] = lam_coarse[0] - (edges[1] - lam_coarse[0])
    edges[-1] = lam_coarse[-1] + (lam_coarse[-1] - edges[-2])
    _H, _C, _K = 6.62607015e-34, 2.99792458e8, 1.380649e-23
    nodes = []
    for zk, p_pa in zip(LW_ABOVE_NODES_KM, prof.pressure_pa):
        path = Path(LW_ABOVE_TPL.format(z=zk))
        if not path.exists():
            return None
        d = np.load(path)
        nu = d["nu"]
        lam_f = (1.0e-2 / nu)[::-1]
        gases = [k[4:] for k in d.files if k.startswith("tau_")]
        tau_tot = sum(d[f"tau_{g}"] for g in gases)
        with np.errstate(invalid="ignore", divide="ignore"):
            t_dw = (sum(d[f"tau_{g}"] * d[f"trep_{g}"] for g in gases)
                    / np.where(tau_tot > 0, tau_tot, 1.0))
        t_dw = np.where(tau_tot > 1e-12, t_dw, 230.0)[::-1]
        tbar_f = np.exp(-D_LW * tau_tot)[::-1]
        B_dw = np.pi * (2.0 * _H * _C**2 / lam_f**5) / np.expm1(
            _H * _C / (lam_f * _K * t_dw))
        wdown_f = (1.0 - tbar_f) * B_dw
        idx = np.clip(np.searchsorted(edges, lam_f) - 1, 0,
                      len(lam_coarse) - 1)
        cnt = np.bincount(idx, minlength=len(lam_coarse)).astype(float)
        cnt[cnt == 0] = np.nan
        tbar_c = np.bincount(idx, weights=tbar_f,
                             minlength=len(lam_coarse)) / cnt
        wdown_c = np.bincount(idx, weights=wdown_f,
                              minlength=len(lam_coarse)) / cnt
        # outside the LBL range (none for 4-50 um) treat as transparent
        tbar_c = np.where(np.isnan(tbar_c), 1.0, tbar_c)
        wdown_c = np.where(np.isnan(wdown_c), 0.0, wdown_c)
        nodes.append(dict(z_km=zk, p_hpa=p_pa / 100.0,
                          tbar=tbar_c, wdown=wdown_c))
    return nodes


# ---------------------------------------------------------------------------
# Per-bin optics (SW ensemble tables via srfgeo caches; LW cross sections)
# ---------------------------------------------------------------------------

def bin_optics(radii_m: np.ndarray) -> dict:
    """Per-bin SW ensemble tables + beta(mu0) + LW absorption cross
    sections. All cross sections are per particle [m^2]."""
    lam_lw = np.geomspace(LAM_LW_UM[0] * 1e-6, LAM_LW_UM[1] * 1e-6, N_LAM_LW)
    ri = ext2alb.MATERIALS["silica"]["loader"]()
    m_lw = ri(lam_lw)

    bins = []
    for r_b in radii_m:
        r_nm = r_b * 1e9
        ens = srfgeo.ensemble_phase("silica", r_nm, SIGMA_BIN)
        cache = ext2alb.CACHE_DIR / (f"valsrf_beta_mu_r{r_nm:.0f}"
                                     f"_s{SIGMA_BIN:.2f}.npz")
        if cache.exists():
            beta_mu = np.load(cache)["beta_mu"]
        else:
            beta_mu = srfgeo.beta_of_mu0(ens)
            np.savez_compressed(cache, beta_mu=beta_mu)

        # LW absorption cross section per particle over the narrow PSD
        lnr0, lns = np.log(r_b), np.log(SIGMA_BIN)
        r = np.exp(np.linspace(lnr0 - 4 * lns, lnr0 + 4 * lns, 25))
        psd = LognormalPSD(r_b, SIGMA_BIN, n0_m3=1.0)
        w_geom = np.pi * r**2 * psd.dn_dr(r)
        sig_abs = np.empty(N_LAM_LW)
        for j, (lam, m) in enumerate(zip(lam_lw, m_lw)):
            x = 2.0 * np.pi * r / lam
            _, _, qa = mie_efficiencies(x, complex(m))
            sig_abs[j] = np.trapezoid(qa * w_geom, r)
        kern = ak.Kernel(ens, f"silica_r{r_nm:.0f}_s{SIGMA_BIN:.2f}",
                         top=specscene.above_layer_top(ens["lam_m"]))         # round 25; round 33: with the above-layer column
        bins.append(dict(r_m=r_b, ens=ens, beta_mu=beta_mu, sig_abs=sig_abs, kernel=kern))
    return dict(bins=bins, lam_sw=bins[0]["ens"]["lam_m"], lam_lw=lam_lw)


# ---------------------------------------------------------------------------
# Scene per season: model reference albedo, OLR -> T_win, mu-weights
# ---------------------------------------------------------------------------

def rayleigh_beta(mu0: np.ndarray) -> np.ndarray:
    """Beam upscatter fraction of the Rayleigh phase function
    P = 3/4 (1 + cos^2), by the same double quadrature as beta_of_mu0."""
    mu_q = np.linspace(0.0, 1.0, 161)
    phi_q = np.linspace(0.0, np.pi, 161)
    smu = np.sqrt(1.0 - mu_q ** 2)
    out = np.empty(len(mu0))
    for a, m0 in enumerate(mu0):
        sm0 = np.sqrt(max(0.0, 1.0 - m0 ** 2))
        cos_t = -mu_q[:, None] * m0 + smu[:, None] * sm0 * np.cos(phi_q)
        P = 0.75 * (1.0 + cos_t ** 2)
        inner = np.trapezoid(P, phi_q, axis=1) / np.pi
        out[a] = 0.5 * np.trapezoid(inner, mu_q)
    return out

def piecewise_U(lam_m: np.ndarray, t_win: float) -> np.ndarray:
    nu_cm = 1e-2 / lam_m
    out = np.pi * ext2alb.planck_B(lam_m, t_win - DT_FIR)
    m_win = (nu_cm >= 800.0) & (nu_cm <= 1250.0)
    out[m_win] = np.pi * ext2alb.planck_B(lam_m[m_win], t_win)
    m_co2 = (nu_cm >= 600.0) & (nu_cm < 800.0)
    out[m_co2] = np.pi * ext2alb.planck_B(lam_m[m_co2], T_CO2)
    return out


def fit_t_win(olr: float, lam_fit: np.ndarray) -> float:
    lo, hi = 150.0, 340.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if np.trapezoid(piecewise_U(lam_fit, mid), lam_fit) < olr:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def model_cloud_fields(season: str, lat: np.ndarray, n_mc: int = 20000):
    """Round 34 (the chain's sweep scene on the model's own clouds, SWEEP_CLOUD=model): the cloud
    field the two-dimensional model's radiation sees (outputs/paper2/model_cloud_dump.npz, written
    on the VM by paper2_model_cloud_dump.py: the ERA5 climatology per level, cldfrac and the water
    paths RRTMG takes as in-cloud, r_liq = r_ice = 14 um), reduced to the four numbers the chain's
    scene uses.  The model overlaps its levels randomly (icld = 1), so the total cover is
    1 - prod(1 - cf_k) and a cloudy sub-column carries the sum of the levels drawn; visible
    optical depth per level 1.5 LWP / r_liq + IWP (3.448e-3 + 2.431 / r_ice) (the RRTMG liquid
    and Ebert-Curry ice forms).  Returns cover, the optical-depth-weighted cloud pressure [hPa],
    the mean optical depth of the cloudy sub-columns and the standard deviation of its logarithm
    (Monte Carlo over n_mc sub-columns), per latitude."""
    z = np.load(_PARENT / "outputs" / "paper2" / "model_cloud_dump.npz")
    lat_m, lev = z["lat"], z["lev"]
    cf = np.clip(z[f"{season}_cldfrac"], 0.0, 1.0)
    tk = 1.5 * z[f"{season}_clwp"] / z[f"{season}_r_liq"] + z[f"{season}_ciwp"] * (3.448e-3 + 2.431 / z[f"{season}_r_ice"])
    cover = 1.0 - np.prod(1.0 - cf, axis=1)
    et = (cf * tk).sum(axis=1)
    t_cond = et / np.maximum(cover, 1e-9)
    p_c = (cf * tk * lev[None, :]).sum(axis=1) / np.maximum(et, 1e-12)
    rng = np.random.default_rng(34)
    sig = np.zeros(len(lat_m))
    for i in range(len(lat_m)):
        t = ((rng.random((n_mc, len(lev))) < cf[i][None, :]) * tk[i][None, :]).sum(axis=1)
        t = t[t > 0]
        sig[i] = float(np.log(t).std()) if len(t) > 10 else 0.0
    return (np.interp(lat, lat_m, cover), np.interp(lat, lat_m, p_c), np.interp(lat, lat_m, t_cond), np.interp(lat, lat_m, sig))


def cloud_fields(season: str, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MODIS cloud area fraction and cloud effective pressure [hPa] of the
    operational scene (the retrievals that accompany the CERES record; the
    same variables specscene.load_scene_aux reads), as a monthly zonal
    climatology averaged over the season's three months (pressure weighted
    by the cloud fraction) and interpolated to the model latitudes."""
    d = nc.Dataset(specscene.CERES_PATH)
    lat_c = d.variables["lat"][:].filled(np.nan)
    f = d.variables["cldarea_total_daynight_mon"][:].filled(np.nan) / 100.0
    p = d.variables["cldpress_total_daynight_mon"][:].filled(np.nan)
    t = d.variables["cldtau_total_day_mon"][:].filled(np.nan)          # round 28: MODIS daytime cloud optical depth
    d.close()
    f = np.where((f >= 0.0) & (f <= 1.0), f, np.nan)
    p = np.where((p > 0.0) & (p < 1100.0), p, np.nan)
    t = np.where((t > 0.0) & (t < 500.0), t, np.nan)
    cal_month = (np.arange(f.shape[0]) + (specscene.START_MONTH - 1)) % 12 + 1
    sel = np.isin(cal_month, SEASON_MONTHS[season])
    fs, ps, ts = f[sel], p[sel], t[sel]
    both = np.isfinite(fs) & np.isfinite(ps)
    both_t = np.isfinite(fs) & np.isfinite(ts)
    with np.errstate(invalid="ignore"):
        f_z = np.nanmean(fs, axis=(0, 2))                               # (lat_c,)
        wsum = np.where(both, fs, 0.0).sum(axis=(0, 2))
        p_z = np.where(wsum > 0, np.where(both, fs * ps, 0.0).sum(axis=(0, 2))
                       / np.where(wsum > 0, wsum, 1.0), np.nan)
        wt = np.where(both_t, fs, 0.0).sum(axis=(0, 2))
        t_z = np.where(wt > 0, np.where(both_t, fs * ts, 0.0).sum(axis=(0, 2)) / np.where(wt > 0, wt, 1.0), np.nan)
    f_z = np.nan_to_num(f_z, nan=0.0)
    p_z = np.where(np.isfinite(p_z), p_z, 700.0)
    t_z = np.where(np.isfinite(t_z), t_z, specscene.TAU_C_FALLBACK)
    return np.interp(lat, lat_c, f_z), np.interp(lat, lat_c, p_z), np.interp(lat, lat_c, t_z)


def sw_scene_terms(W: np.ndarray, mu_c: np.ndarray, A_mu: np.ndarray,
                   t_o3_mu: np.ndarray, B_tabs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Diurnal-integral weights of the shortwave chain for a spectral scene
    given per solar-zenith bin, A_mu (lat, bin, lam) -- Eq. srf_sw_explicit
    evaluated as the operational scene evaluates it:
      WB1[b, n, l] = sum_m W[n,m] t_o3[m,l] (1 - A[n,m,l]) beta_b(mu_m, l)
      G2[n, l]     = sum_m W[n,m] t_o3[m,l] (1 - A[n,m,l]) A[n,m,l] mu_m
    (B_tabs[b] is beta_b on (lam, bin)).  The forcing per unit column is then
    -S0 int s_l [sum_b N_b sig_b w_b WB1_b - 2 G2 sum_b N_b sig_b w_b bbar_b] dl."""
    one_minus = t_o3_mu[None, :, :] * (1.0 - A_mu)                     # (n, m, l)
    WB1 = np.array([np.einsum("nm,nml,lm->nl", W, one_minus, B) for B in B_tabs])
    G2 = np.einsum("nm,nml,m->nl", W, one_minus * A_mu, mu_c)
    return WB1, G2


import os as _os_mc
MODEL_CLOUD = _os_mc.environ.get("SWEEP_CLOUD", "modis") in ("model", "model_noscale", "model_state")
MODEL_CLOUD_NOSCALE = _os_mc.environ.get("SWEEP_CLOUD", "modis") in ("model_noscale", "model_state")
MODEL_STATE = _os_mc.environ.get("SWEEP_CLOUD", "modis") == "model_state"   # also the model's own surface albedo instead of the solve to its clear-sky albedo   # the model's own depths, its all-sky albedo not imposed
SD_SUFFIX = ("_modelstate" if MODEL_STATE else "") + SET_TAG                              # the seasonal diagnosis of the same scene (its clear-sky closure)
#      # round 34: the scene on the model's own clouds


def model_excess_factors() -> dict:
    """Round 29 (the author: an estimate of what the cloud effect should be, to plot in
    Fig. 10): the two-dimensional model's documented shortwave excess over the
    chain, assembled from the fixed-angle records.  Cloudy sky: the two-stream
    cloud column's ratio to the exact column, R(mu0, tau_c) from
    rrtmg_column/rrtmg_out.json ('cloudy') over rrtmg_column_cloudy.json
    ('exact'; tau_c 5, 20, 50 at frac_above 0.45, surface 0.1; clouds thinner
    than 5 take the tau_c = 5 curve), times the bypass's excess over the native
    two-stream aerosol in cloudy sky, B, from the one-scenario test
    (model_scenario_compare.json: all-sky 1.25 and clear-sky 1.18 ratios,
    B = 2 x 1.25 - 1.18 for a cloudy share of one half).  Clear sky: the
    sweep's own measured clear-sky closure (seasonal_diagnosis.json, median
    chain/model), not a prediction.  Returns dict(R=callable(mu, tau_c), B,
    clear_closure, note)."""
    import json as _json
    cl = _json.load(open(_PARENT / "outputs" / "paper2" / "rrtmg_column_cloudy.json"))["results"]
    vm = _json.load(open(_PARENT / "outputs" / "paper2" / "rrtmg_column" / "rrtmg_out.json"))["cloudy"]
    tcs, mu0s, table = [], None, []
    for key, r in sorted(cl.items(), key=lambda kv: float(kv[0].split("|")[0].split("=")[1])):
        if "frac_above=0.45" not in key or "a_s=0.1|" not in key:
            continue
        tc = float(key.split("|")[0].split("=")[1])
        rr = [vm.get(f"tau_c={tc}|mu0={m}", {}).get("total") for m in r["mu0"]]
        if not all(x is not None for x in rr):
            continue
        # round 34 (the author: "if we know the reason for the difference, why not include it in the
        # expected model's form?"): EXPECTED_REF=chain scores the two-stream cloud column against the
        # chain's own cloudy column at the same fixed angles (the scattering cloud solved to the scene
        # albedo, 'chain_scattering_solved') instead of the exact column, so the chain's measured error
        # over cloud is inside the expected model as well: expected cloudy state = chain x (two-stream
        # / chain) x bypass excess = the exact column x (chain's error) x (model's errors) / (chain's error)
        import os as _os
        ref_key = "chain_scattering_solved" if _os.environ.get("EXPECTED_REF", "exact") == "chain" else "exact"
        tcs.append(tc); mu0s = np.array(r["mu0"]); table.append(np.array(rr) / np.array(r[ref_key]))
    tcs = np.array(tcs); table = np.array(table)                                # (n_tc, n_mu0)
    ltc = np.log(tcs)

    def R(mu, tau_c):
        """(lat, m) excess of the two-stream cloud column for cloud depth tau_c (lat,) at cosines mu (m,)"""
        lt = np.clip(np.log(np.clip(np.asarray(tau_c, float), tcs[0], tcs[-1])), ltc[0], ltc[-1])
        k = np.clip(np.searchsorted(ltc, lt) - 1, 0, len(tcs) - 2)
        fr = (lt - ltc[k]) / (ltc[k + 1] - ltc[k])
        rows = (1 - fr)[:, None] * table[k] + fr[:, None] * table[k + 1]           # (lat, n_mu0)
        return np.array([np.interp(mu, mu0s, row) for row in rows])               # (lat, m)

    cmp_ = _json.load(open(_PARENT / "outputs" / "paper2" / "model_scenario_compare.json"))["ratios"]
    b_all, b_clr = cmp_["bypass_hourly_over_twostream_hourly"], cmp_["bypass_hourly_over_twostream_hourly_clr"]
    # round 34: the 28-case run of the model's code (outputs/paper2/model_cases_compare.json): the published scheme (the bypass
    # at its daily call) over the native two-stream aerosol called hourly, medians over the cases, all-sky and clear-sky
    mc = _PARENT / "outputs" / "paper2" / "model_cases_compare.json"
    if mc.exists():
        sm = _json.load(open(mc))["summary"]["all"]
        b_all, b_clr = sm["published_over_twostream_hourly"], sm["published_over_twostream_hourly_clr"]
    B = 2.0 * b_all - b_clr
    # round 31: the bypass's excess over the native two-stream aerosol per fixed
    # solar cosine, from the fixed-angle run of their code (model_scenario_fixed_mu0.json:
    # every latitude at the same cosine; all-sky ratio of the cosine-weighted global dASR);
    # the daily-integrated constant B is kept as the fallback
    fx = _PARENT / "outputs" / "paper2" / "model_scenario_fixed_mu0.json"
    B_mu = None
    if fx.exists():
        d = _json.load(open(fx))["fixed_mu0"]
        mus = np.array(sorted(float(k) for k in d))
        vals = np.array([d[f"{m:.2f}"]["bypass"]["global_mean"] / d[f"{m:.2f}"]["twostream"]["global_mean"] for m in mus])
        B_mu = (mus, vals)
    sd = OUT_DIR / f"seasonal_diagnosis{SD_SUFFIX}.json"
    clear_closure = _json.load(open(sd))["all_cases"]["r_clr"]["median"] if sd.exists() else 0.95
    return dict(R=R, B=float(B), B_mu=B_mu, clear_closure=float(clear_closure), tau_c_grid=tcs.tolist(), mu0_grid=mu0s.tolist(),
                table=table.tolist(), bypass_all=b_all, bypass_clr=b_clr)


def sw_forcing(N_col: np.ndarray, scene: dict, opt: dict,
               terms: tuple | None = None, mu_floor: float = MU_FLOOR,
               expected_model: dict | None = None) -> np.ndarray:
    """Shortwave forcing per latitude [W m^-2] of the per-bin column number
    densities N_col (8, lat) on the scene (broadband, daytime-mean spectral,
    or per-bin spectral = 'sect3').  terms = (WB1, G2, A_mean) evaluates the
    'sect3' form on another scene state (the cloud states of the seasonal
    diagnosis) in place of the scene's own.  Finite-tau closure and in-layer
    saturation as before (see predict_case)."""
    lam_sw = opt["lam_sw"]
    s_l = ext2alb.solar_spectrum(lam_sw)                                        # round 33: the measured solar spectrum
    sig_ext = np.array([b["ens"]["k_ext"] for b in opt["bins"]])
    omega = np.array([b["ens"]["omega"] for b in opt["bins"]])
    bbar = np.array([b["ens"]["beta_bar"] for b in opt["bins"]])
    if SW_BAND_AVERAGE:
        # RRTMG-band emulation of the aerosol optics: band-mean scattering
        # cross section and band-mean diffuse upscatter (as the products the
        # chain uses); the 'omega' factor is folded into sig_ext
        sig_sca_b = rrtmg_band_mean(sig_ext * omega, lam_sw, s_l)
        bb_b = rrtmg_band_mean(sig_ext * omega * bbar, lam_sw, s_l)
        sig_ext, omega, bbar = sig_sca_b, np.ones_like(omega), bb_b / np.where(sig_sca_b > 0, sig_sca_b, 1.0)

    # SW: T1 = int s <beta> tau_sca ; T2 = 2 <mu> int s bbar tau_sca.
    # In-layer beam saturation (matches the model's Beer-Lambert bypass,
    # r_mu = 1 - exp(-beta omega tau / mu)): scale each term by
    # f(u) = (1 - e^-u)/u at the effective slant exponent. Vanishes at
    # monitoring-scale tau; a few-% to ~20% at scenario burdens.
    def f_sat(u):
        u = np.clip(u, 1e-12, None)
        return -np.expm1(-u) / u

    t1_int = np.einsum("bl,bnl,bn->nl", sig_ext * omega, scene["WB"], N_col)
    mu_eff = np.clip(scene["mean_mu"], mu_floor, None)
    u_beam = t1_int / mu_eff[:, None]                      # <beta> w tau / mu
    bb_int = N_col.T @ (sig_ext * omega * bbar)            # (lat, lam)
    bb_sat = bb_int * f_sat(2.0 * bb_int)                  # diffuse secant 2
    rbar = np.trapezoid(s_l[None, :] * bb_sat, lam_sw, axis=1)
    if scene.get("form") == "sect3" and KERNEL == "adding" and (terms is None or terms[0] == "kernel"):
        # round 25: adding kernel.  Per bin b the layer optical depth at
        # (lat, lam) is N_b sig_ext,b(lam); the forcing of a state is
        # -S0 int s sum_b N_b sig_b [sum_m W mu_m t_o3 dR_b] dlambda, with the
        # in-layer saturation at the 24-h mean exponent and the finite-tau
        # closure as before
        def on_kernel(dR, A_mean):
            wmu = scene["W"] * scene["mu_c"][None, :]                                   # (lat, m)
            # round 26: the in-layer beam saturation per solar-zenith bin,
            # u = beta_b(mu) w_b tau_b(lam) / mu, instead of one factor at the
            # floored 24-h mean cosine (the terminator inflation of round 20)
            tau_b = N_col[:, :, None] * (sig_ext * omega)[:, None, :]                     # (8, lat, lam) scattering optical depth per bin
            u = np.einsum("bnl,blm->bnml", tau_b, np.array(scene["B_tabs"])) / scene["mu_c"][None, None, :, None]
            per_bin = np.einsum("nm,ml,bnml,bnml->bnl", wmu, scene.get("t_down_mu", scene["t_o3_mu"]), dR, f_sat(u))   # (8, lat, lam); round 33: t_down
            t1k = np.einsum("bl,bnl,bn->nl", sig_ext, per_bin, N_col)                    # (lat, lam)
            integ = s_l[None, :] * t1k
            return -S0 * np.trapezoid(integ, lam_sw, axis=1) / (1.0 - A_mean * rbar)

        if terms is not None:
            return on_kernel(terms[1], terms[2])
        f = scene["f_cld"]
        if expected_model is not None:
            # round 29: what the model is expected to give, from its documented errors:
            # the clear state at the sweep's measured clear-sky closure, the cloudy
            # state scaled per solar-zenith bin by the two-stream cloud column's
            # excess over the exact column and by the bypass's cloudy excess
            if expected_model.get("B_mu") is not None and expected_model.get("use_B_mu", False):
                # the per-angle bypass factors (fixed-angle run of their code) composed angle by
                # angle with the overcast column's R double-count the low-Sun excess (the two
                # tests are on different columns): kept for the record, not used by default
                mus, vals = expected_model["B_mu"]
                Bm = np.interp(scene["mu_c"], mus, vals)[None, :]                             # (1, m)
            else:
                Bm = expected_model["B"]
            E = expected_model["R"](scene["mu_c"], scene["tau_cloud"]) * Bm                  # (lat, m)
            dR_cld_E = scene["dR_cld"] * E[None, :, :, None]
            return ((1.0 - f) * on_kernel(scene["dR_clr"], scene["A_clr_fit"]) / expected_model["clear_closure"]
                    + f * on_kernel(dR_cld_E, scene["A_cld_fit"]))
        return ((1.0 - f) * on_kernel(scene["dR_clr"], scene["A_clr_fit"])
                + f * on_kernel(scene["dR_cld"], scene["A_cld_fit"]))
    if terms is not None or scene.get("form") == "sect3":
        # per-bin spectral scene: the albedo and the ozone transmission sit
        # inside the diurnal integral (sw_scene_terms); the saturation factor
        # is applied at the 24-h mean exponent as in the other forms
        def on(t):
            WB1, G2, A_mean = t
            t1w = np.einsum("bl,bnl,bn->nl", sig_ext * omega, WB1, N_col)
            integ = s_l[None, :] * (t1w * f_sat(u_beam) - 2.0 * G2 * bb_sat)
            return -S0 * np.trapezoid(integ, lam_sw, axis=1) / (1.0 - A_mean * rbar)

        if terms is not None:
            return on(terms)
        if CLOUD_STATE_AVERAGE:
            f = scene["f_cld"]
            return (1.0 - f) * on(scene["terms_clr"]) + f * on(scene["terms_cld"])
        return on(scene["terms_mean"])
    A = scene["A"]
    if scene["A_lam"] is not None:
        # spectral scene: per-lambda (1 - A_lam) + above-layer O3; reduces
        # exactly to the broadband branch for A_lam = A, t_o3 = 1
        A_lam, t_o3 = scene["A_lam"], scene["t_o3"]
        integ = (s_l[None, :] * t_o3 * (1.0 - A_lam)
                 * (t1_int * f_sat(u_beam)
                    - A_lam * 2.0 * scene["mean_mu"][:, None] * bb_sat))
        return (-S0 * np.trapezoid(integ, lam_sw, axis=1)
                / (1.0 - scene["A_lam_mean"] * rbar))
    T1 = np.trapezoid(s_l[None, :] * t1_int * f_sat(u_beam), lam_sw, axis=1)
    T2 = 2.0 * scene["mean_mu"] * rbar
    return -S0 * (1.0 - A) * (T1 - A * T2) / (1.0 - A * rbar)


def season_scene(season: str, opt: dict, spectral: bool = False,
                 with_o3: bool = True, lw_nodes: list[dict] | None = None,
                 scene_form: str = "sect3") -> dict:
    """Model reference scene + astronomy for one season.  scene_form (with
    spectral=True): one of SCENE_FORMS."""
    if scene_form not in SCENE_FORMS:
        raise ValueError(scene_form)
    d = nc.Dataset(REF_TPL.with_name(REF_TPL.name.format(s=season)))
    lat = d.variables["lat"][:].filled(np.nan)
    lev_b = d.variables["lev_bounds"][:].filled(np.nan)      # mb, 51 edges
    sw_dn = d.variables["SW_flux_down"][:].filled(np.nan)[:, 0]   # TOA
    sw_up = d.variables["SW_flux_up"][:].filled(np.nan)[:, 0]
    sw_dn_c = d.variables["SW_flux_down_clr"][:].filled(np.nan)[:, 0]
    sw_up_c = d.variables["SW_flux_up_clr"][:].filled(np.nan)[:, 0]
    olr = d.variables["OLR"][:].filled(np.nan)[:, 0]
    olr_clr = d.variables["OLRclr"][:].filled(np.nan)[:, 0]
    asr = d.variables["ASR"][:].filled(np.nan)[:, 0]
    q_ref = d.variables["q"][:].filled(0.0)                   # (lat, lev) specific humidity [kg/kg]
    d.close()

    lit = sw_dn > 5.0
    A = np.where(lit, sw_up / np.where(lit, sw_dn, 1.0), 0.0)
    lit_c = sw_dn_c > 5.0
    A_clr = np.where(lit_c, sw_up_c / np.where(lit_c, sw_dn_c, 1.0), 0.0)

    # season-averaged mu-weight histograms on the model latitudes
    W = None
    for m in SEASON_MONTHS[season]:
        mu_c, Wm = srfgeo.mu_weights(lat, f"M{m:02d}")
        W = Wm if W is None else W + Wm
    W /= len(SEASON_MONTHS[season])

    # the model's TOA albedo also contains the Rayleigh column above the
    # layer; the chain needs the below-layer pair (same conversion as for
    # CERES, specscene.APPLY_ABOVE_LAYER_RAYLEIGH)
    if specscene.APPLY_ABOVE_LAYER_RAYLEIGH:
        r_ab, rbar_ab = specscene.above_layer_rayleigh(mu_c, W)
        A = np.where(lit, specscene.below_layer_albedo(A, r_ab, rbar_ab), 0.0)
        A_clr = np.where(lit_c, specscene.below_layer_albedo(A_clr, r_ab, rbar_ab), 0.0)
    dA_cld = np.clip(A - A_clr, 0.0, None)

    # two-component clear/cloud scene: piecewise spectrum fitted to the
    # CLEAR-sky OLR, with the cloud deficit (OLRclr - OLR) taken out of
    # the window band preferentially — clouds dim the window, not the
    # CO2/far-IR bands that originate above them.
    lam_fit = np.geomspace(1e-6, 200e-6, 500)
    lam_lw = opt["lam_lw"]
    nu_cm = 1e-2 / lam_lw
    m_win = (nu_cm >= 800.0) & (nu_cm <= 1250.0)
    t_win = np.array([fit_t_win(o, lam_fit) for o in olr_clr])
    U = np.array([piecewise_U(lam_lw, tw) for tw in t_win])
    w_clr = np.trapezoid(np.where(m_win, U, 0.0), lam_lw, axis=1)
    c = np.clip(1.0 - (olr_clr - olr) / np.where(w_clr > 0, w_clr, 1.0),
                0.0, 1.0)
    U = np.where(m_win[None, :], U * c[:, None], U)

    # per-bin <beta>(lat, lam): W @ beta(mu_c, lam), precomputed per season
    lam_sw = opt["lam_sw"]
    WB = np.empty((len(opt["bins"]), len(lat), len(lam_sw)))
    for b, bo in enumerate(opt["bins"]):
        B = np.array([np.interp(mu_c, srfgeo.MU0_GRID, bo["beta_mu"][:, j])
                      for j in range(len(lam_sw))])           # (lam, mu_c)
        WB[b] = W @ B.T
    mean_mu = W @ mu_c

    scene = dict(lat=lat, dp_pa=np.diff(lev_b) * 100.0, A=A, U=U,
                 olr_ref=olr, asr_ref=asr, WB=WB, mean_mu=mean_mu,
                 A_lam=None, A_lam_mean=None, t_o3=None,
                 lev_c_hpa=0.5 * (lev_b[:-1] + lev_b[1:]),
                 M_lw=None, node_p=None)

    if lw_nodes is not None:
        # per-node (D/2) int tbar sig_abs (U - W_down) dlambda -> (node, lat, bin)
        sig_abs = np.array([b["sig_abs"] for b in opt["bins"]])   # (8, lam)
        M = []
        for nd in lw_nodes:
            integ = (sig_abs[None, :, :] * nd["tbar"][None, None, :]
                     * (U[:, None, :] - nd["wdown"][None, None, :]))
            M.append((D_LW / 2.0) * np.trapezoid(integ, lam_lw, axis=2))
        scene["M_lw"] = np.array(M)                    # (n_node, lat, 8)
        scene["node_p"] = np.array([nd["p_hpa"] for nd in lw_nodes])

    if not spectral:
        return scene

    # ---- spectral scene ---------------------------------------------------
    from sage3.atmosphere import xsec_ozone_serdyuchenko
    scene["form"] = scene_form
    lam_um = lam_sw * 1e6
    tau_ray = (0.008569 * lam_um ** -4
               * (1.0 + 0.0113 * lam_um ** -2 + 0.00013 * lam_um ** -4))
    f_below = 1.0 - np.exp(-specscene.Z_LAYER_KM / specscene.H_RAYLEIGH_KM)
    tau_rb = tau_ray * f_below                        # below-20-km fraction
    mu_s = np.clip(mu_c, 0.02, None)
    daylight = W.sum(axis=1)                          # (n_lat,)
    day_ok = daylight > 1e-6
    s_l = ext2alb.solar_spectrum(lam_sw)                                        # round 33: the measured solar spectrum
    sig_o3 = (np.nan_to_num(xsec_ozone_serdyuchenko(lam_sw), nan=0.0)
              if with_o3 else np.zeros_like(lam_sw))   # m^2 / molecule
    tau_o3 = sig_o3 * (specscene.O3_ABOVE_FRAC * specscene.O3_DU * specscene.DU_M2)   # 55% of 300 DU above
    # round 33: with the above-layer column in the kernel the scene solves see the two-way transmission of the whole
    # ozone column (as the observed albedo does), and the beam is attenuated to the layer by the kernel's t_down
    top_on = specscene.ABOVE_LAYER_COLUMN and KERNEL == "adding" and with_o3 and scene_form == "sect3"
    t_sc = (specscene.ozone_scene_transmission(lam_sw, mu_s)[None] if top_on else 1.0)   # (1, m, l)
    mu_day = np.clip(np.where(day_ok, mean_mu / np.where(
        day_ok, daylight, 1.0), 0.05), 0.05, None)

    if scene_form == "lift":
        # ---- round-11 form (until round 20): Rayleigh-blue clear-sky albedo
        # on the daytime-mean reflectance over a gray surface + gray cloud
        # lift + above-layer O3 Chappuis attenuation at the daytime-mean cosine
        beta_R = rayleigh_beta(mu_c)
        if specscene.RAYLEIGH_EXACT:
            r_ray_mu = specscene.rx.plane_albedo(mu_s[:, None], tau_rb[None, :])
        else:
            r_ray_mu = 1.0 - np.exp(-beta_R[:, None] * tau_rb[None, :] / mu_s[:, None])
        r_ray = np.where(day_ok[:, None],
                         (W @ r_ray_mu) / np.where(day_ok, daylight, 1.0)[:, None],
                         0.0)                             # (n_lat, n_lam)
        rbar_ray = (specscene.rx.spherical_albedo(tau_rb) if specscene.RAYLEIGH_EXACT
                    else 1.0 - np.exp(-tau_rb))           # diffuse

        # A_s(lat) by bisection so the s_l-weighted clear-part albedo matches
        # the model's A_clr (solar-spectrum weighting only: the mu-weighting
        # is already inside <r_ray>, and the target A_clr is itself a
        # season-mean broadband ratio).
        def clear_lam(A_s):
            As = A_s[:, None]
            return r_ray + As * (1.0 - r_ray) * (1.0 - rbar_ray[None, :]) \
                / (1.0 - As * rbar_ray[None, :])

        lo = np.zeros(len(lat))
        hi = np.full(len(lat), 0.97)
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            bb = np.trapezoid(s_l[None, :] * clear_lam(mid), lam_sw, axis=1)
            low = bb < A_clr
            lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
        A_lam = clear_lam(0.5 * (lo + hi)) + dA_cld[:, None]  # grey cloud lift
        scene["A_lam"] = A_lam
        scene["A_lam_mean"] = np.trapezoid(s_l[None, :] * A_lam, lam_sw, axis=1)
        scene["t_o3"] = np.exp(-tau_o3[None, :] * (1.0 / mu_day[:, None] + 2.0))
        return scene

    # ---- 'sect3' / 'layer_mumean': the construction of App. A2 on the
    # model's own below-layer pair, per solar-zenith bin.  Clear state: the
    # doubling Rayleigh column over a gray reflector A_s solved so the
    # insolation-weighted broadband albedo reproduces A_clr (Eq.
    # a_s_from_A_clr with L_lambda = 1).  Cloudy state: Rayleigh above the
    # cloud over a gray Lambertian cloud of reflectance r_c over the Rayleigh
    # column below the cloud and the surface (Eq. A_clr applied twice), with
    # the MODIS cloud pressure and fraction, r_c solved so the two-state
    # albedo reproduces A.
    r_ray_mu = specscene.rx.plane_albedo(mu_s[:, None], tau_rb[None, :])      # (m, l)
    rbar_ray = specscene.rx.spherical_albedo(tau_rb)                            # (l,)
    Wmu = W * mu_c[None, :]                                                     # (n, m)
    lit = mean_mu > 1e-4
    n = len(lat)

    def broadband(A_mu):                              # (n, m, l) -> (n,) insolation-weighted
        return np.trapezoid(s_l[None, :] * np.einsum("nm,nml->nl", Wmu, A_mu), lam_sw, axis=1)

    # round 32: gas absorption below the layer; D_s darkens the surface's
    # reflection (full column), D_c the cloud's (the column above the cloud)
    if GAS_ABSORPTION:
        G = gasabs.GasTable(lam_sw, s_l)
        lo_e = np.minimum(lev_b[:-1], lev_b[1:]) * 100.0; hi_e = np.maximum(lev_b[:-1], lev_b[1:]) * 100.0   # Pa
        W_col = (q_ref * (hi_e - lo_e)[None, :]).sum(axis=1) / 9.80665 / 10.0                                 # g cm-2
        D_s = G.darkening(mu_s[None, :], W_col[:, None], 1.0)                                                 # (n, m, l)
    else:
        G = None; W_col = None; D_s = None

    def clear_spec(A_s):                              # (n,) -> (n, m, l)
        As = A_s[:, None, None]
        A_ = (r_ray_mu[None] + As * (1.0 - r_ray_mu[None]) * (1.0 - rbar_ray[None, None, :])
              / (1.0 - As * rbar_ray[None, None, :]))
        return t_sc * (A_ if D_s is None else r_ray_mu[None] + D_s * (A_ - r_ray_mu[None]))

    lo, hi = np.zeros(n), np.full(n, specscene.LER_MAX)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        low = broadband(clear_spec(mid)) < A_clr * mean_mu
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    A_s = np.where(lit, 0.5 * (lo + hi), 0.0)
    A_s_solved = A_s.copy()
    if MODEL_STATE:
        # round 34: the model's state itself, no solve: its surface albedo (the gray albedo its radiation takes) and its clouds;
        # the model's albedo pair comes from one call at the daily-mean cosine and is brighter than the same state gives over the day
        zc = np.load(_PARENT / "outputs" / "paper2" / "model_cloud_dump.npz")
        A_s = np.where(lit, np.interp(lat, zc["lat"], zc[f"{season}_albedo"]), 0.0)
    A_clr_mu = clear_spec(A_s)

    f_cld, p_cld, t_cld = cloud_fields(season, lat)
    sig_model = None
    if MODEL_CLOUD:
        f_cld, p_cld, t_cld, sig_model = model_cloud_fields(season, lat)
    frac_ab = np.clip((p_cld / specscene.P_SURF_HPA
                       - np.exp(-specscene.Z_LAYER_KM / specscene.H_RAYLEIGH_KM)) / f_below, 0.0, 1.0)
    tau_ab = tau_rb[None, :] * frac_ab[:, None]                                 # (n, l) Rayleigh above the cloud
    tau_be = tau_rb[None, :] - tau_ab
    r1 = specscene.rx.plane_albedo(mu_s[None, :, None], tau_ab[:, None, :])     # (n, m, l)
    rbar1 = specscene.rx.spherical_albedo(tau_ab)[:, None, :]
    rbar3 = specscene.rx.spherical_albedo(tau_be)                               # (n, l)
    As_l = A_s[:, None]
    A3 = rbar3 + As_l * (1.0 - rbar3) ** 2 / (1.0 - As_l * rbar3)
    if GAS_ABSORPTION:
        above = np.clip((p_cld[:, None] * 100.0 - lo_e[None, :]) / (hi_e - lo_e)[None, :], 0.0, 1.0)
        W_above = (q_ref * (hi_e - lo_e)[None, :] * above).sum(axis=1) / 9.80665 / 10.0
        D_c = G.darkening(mu_s[None, :], W_above[:, None], (p_cld / specscene.P_SURF_HPA)[:, None])          # (n, m, l)
    else:
        W_above = None; D_c = None

    def cloudy_spec(rc):                              # (n,) -> (n, m, l)
        rc2 = rc[:, None]
        A23 = (rc2 + (1.0 - rc2) ** 2 * A3 / (1.0 - rc2 * A3))[:, None, :]
        A_ = r1 + (1.0 - r1) * (1.0 - rbar1) * A23 / (1.0 - A23 * rbar1)
        return t_sc * (A_ if D_c is None else r1 + D_c * (A_ - r1))

    def cld_alb(tc):                                  # the scattering cloud's stack albedo, gas-darkened
        A_ = K0.cloud_albedo(mu_c, tc, tau_rb[None, :], frac_ab, As_l)
        return t_sc * (A_ if D_c is None else r1 + D_c * (A_ - r1))

    fc = f_cld[:, None, None]
    # round 27: with the adding kernel the cloud is a scattering (doubling, HG)
    # cloud of solved optical depth (specscene.CLOUD_FORM); the Eq.-3 bracket
    # keeps the Lambertian cloud of solved reflectance
    scattering = KERNEL == "adding" and specscene.CLOUD_FORM == "scattering"
    tau_c = None
    if scattering:
        K0 = opt["bins"][0]["kernel"]                 # the stack albedo is material independent
        lo, hi = np.full(n, np.log(ak.TAU_C_GRID[0])), np.full(n, np.log(ak.TAU_C_GRID[-1]))
        for _ in range(26):
            mid = 0.5 * (lo + hi)
            low = broadband((1.0 - fc) * A_clr_mu + fc * cld_alb(np.exp(mid))) < A * mean_mu
            lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
        tau_c = np.where(lit & (f_cld > 1e-3), np.exp(0.5 * (lo + hi)), specscene.TAU_C_FALLBACK)
        sigma_c = None; tau_nodes = None; n_fallback = 0
        if specscene.CLOUD_SPREAD == "lognormal":
            # round 28: lognormal optical depths with the MODIS mean, log-spread solved (as the operational scene)
            z_q, w_q = specscene.lognormal_nodes()
            t_obs = np.clip(t_cld, ak.TAU_C_GRID[0], ak.TAU_C_GRID[-1])
            active = lit & (f_cld > 1e-3)
            fallback = active & (tau_c > t_obs); n_fallback = int(fallback.sum())
            t_mean = np.where(fallback, tau_c, t_obs)

            def cloudy_dist(sig):
                nodes = specscene.lognormal_tau_nodes(t_mean, sig, z_q)
                return sum(w_q[i] * cld_alb(nodes[:, i]) for i in range(len(w_q)))

            if MODEL_CLOUD:
                # the model's cover, pressure and sub-column depth distribution (mean and log-spread); one
                # factor on the depths solved so the all-sky albedo is reproduced (1 if the chain's cloud
                # of the model's water path had the model's albedo)
                n_fallback = 0
                lo, hi = np.full(n, np.log(0.02)), np.full(n, np.log(200.0))
                for _ in range(24):
                    mid = 0.5 * (lo + hi)
                    nodes = specscene.lognormal_tau_nodes(t_obs * np.exp(mid), sig_model, z_q)
                    low = broadband((1.0 - fc) * A_clr_mu + fc * sum(w_q[i] * cld_alb(nodes[:, i]) for i in range(len(w_q)))) < A * mean_mu
                    lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
                tau_scale = np.where(active, np.exp(0.5 * (lo + hi)), 1.0)
                if MODEL_CLOUD_NOSCALE:
                    tau_scale = np.ones(n)
                t_mean = np.clip(t_obs * tau_scale, ak.TAU_C_GRID[0], ak.TAU_C_GRID[-1])
                lo = hi = np.where(active, sig_model, 0.0); fallback = np.zeros(n, bool)
            else:
                tau_scale = None
                lo, hi = np.zeros(n), np.full(n, specscene.SIGMA_MAX)
                for _ in range(18):
                    mid = 0.5 * (lo + hi)
                    bright = broadband((1.0 - fc) * A_clr_mu + fc * cloudy_dist(mid)) > A * mean_mu
                    lo, hi = np.where(bright, mid, lo), np.where(bright, hi, mid)
            sigma_c = np.where(active & ~fallback, 0.5 * (lo + hi), 0.0)
            tau_nodes = specscene.lognormal_tau_nodes(t_mean, sigma_c, z_q)
            tau_c = t_mean
            r_c = sum(w_q[i] * ak.cloud_spherical_albedo(tau_nodes[:, i]) for i in range(len(w_q)))
            A_cld_mu = cloudy_dist(sigma_c)
        else:
            r_c = ak.cloud_spherical_albedo(tau_c)
            A_cld_mu = cld_alb(tau_c)
    else:
        lo, hi = np.zeros(n), np.full(n, specscene.LER_MAX)
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            low = broadband((1.0 - fc) * A_clr_mu + fc * cloudy_spec(mid)) < A * mean_mu
            lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
        r_c = np.where(lit & (f_cld > 1e-3), 0.5 * (lo + hi), R_CLOUD_FALLBACK)
        A_cld_mu = cloudy_spec(r_c)
    A_mu = (1.0 - fc) * A_clr_mu + fc * A_cld_mu
    t_o3_mu = np.exp(-tau_o3[None, :] * (1.0 / mu_s[:, None] + 2.0))          # (m, l)
    # round 33: the beam attenuation to the layer for the kernel with the above-layer column (its tables carry the escape)
    K_top = opt["bins"][0]["kernel"] if KERNEL == "adding" else None
    t_down_mu = K_top.t_down(mu_c) if (K_top is not None and K_top.top is not None and with_o3) else t_o3_mu
    B_tabs = [np.array([np.interp(mu_c, srfgeo.MU0_GRID, bo["beta_mu"][:, j])
                        for j in range(len(lam_sw))]) for bo in opt["bins"]]   # (lam, m) per bin
    if SW_BAND_AVERAGE:
        # RRTMG-band emulation: scene states, ozone and beta per bin as band means
        A_mu, A_clr_mu, A_cld_mu, t_o3_mu, t_down_mu = (rrtmg_band_mean(x, lam_sw, s_l)
                                                        for x in (A_mu, A_clr_mu, A_cld_mu, t_o3_mu, t_down_mu))
        B_tabs = [rrtmg_band_mean(B.T, lam_sw, s_l).T for B in B_tabs]
    den = np.where(lit, mean_mu, 1.0)
    scene.update(mu_c=mu_c, W=W, B_tabs=B_tabs, t_o3_mu=t_o3_mu, t_down_mu=t_down_mu, lit=lit,
                 A_mu=A_mu, A_clr_mu=A_clr_mu, A_cld_mu=A_cld_mu,
                 f_cld=f_cld, p_cld=p_cld, t_cld=t_cld, r_cloud=r_c, tau_cloud=tau_c, A_surface=A_s,
                 sigma_cloud=sigma_c, n_fallback=n_fallback, A_s_solved=A_s_solved,
                 tau_scale=(tau_scale if (scattering and specscene.CLOUD_SPREAD == "lognormal") else None), model_cloud=MODEL_CLOUD,
                 cloud_form="scattering" if scattering else "lambertian",
                 cloud_spread=(specscene.CLOUD_SPREAD if scattering else "single"),
                 gas=GAS_ABSORPTION, W_h2o=W_col, W_h2o_above_cloud=W_above,
                 frac_rayleigh_above_cloud=frac_ab,
                 A_clr_fit=np.where(lit, broadband(A_clr_mu) / den, 0.0),
                 A_cld_fit=np.where(lit, broadband(A_cld_mu) / den, 0.0),
                 A_all_fit=np.where(lit, broadband(A_mu) / den, 0.0),
                 A_clr_target=A_clr, A_all_target=A)
    if scene_form == "sect3":
        WB1, G2 = sw_scene_terms(W, mu_c, A_mu, t_o3_mu, B_tabs)
        WB1c, G2c = sw_scene_terms(W, mu_c, A_clr_mu, t_o3_mu, B_tabs)
        WB1d, G2d = sw_scene_terms(W, mu_c, A_cld_mu, t_o3_mu, B_tabs)
        scene.update(WB1=WB1, G2=G2, A_mean=scene["A_all_fit"],
                     terms_mean=(WB1, G2, scene["A_all_fit"]),
                     terms_clr=(WB1c, G2c, scene["A_clr_fit"]),
                     terms_cld=(WB1d, G2d, scene["A_cld_fit"]))
        # round 25: the adding kernel per bin and state, dR per unit layer
        # optical depth at (lat, mu bin, lam).  Clear state: the below-layer
        # Rayleigh column over the gray reflector A_s; cloudy state: the
        # above-cloud column over the Lambertian cloud-plus-below reflector A23.
        A23 = r_c[:, None] + (1.0 - r_c[:, None]) ** 2 * A3 / (1.0 - r_c[:, None] * A3)       # (lat, lam)
        a_clr = np.broadcast_to(A_s[:, None], (n, len(lam_sw)))
        tau_clr = np.broadcast_to(tau_rb[None, :], (n, len(lam_sw)))
        scene["dR_clr"] = np.array([bo["kernel"].delta_R(mu_c, tau_clr, a_clr) for bo in opt["bins"]])   # (8, lat, m, lam)
        if scattering and sigma_c is not None:
            scene["dR_cld"] = np.array([sum(w_q[i] * bo["kernel"].delta_R_cloud(mu_c, tau_nodes[:, i], tau_rb[None, :], frac_ab, As_l)
                                            for i in range(len(w_q))) for bo in opt["bins"]])
        else:
            scene["dR_cld"] = np.array([bo["kernel"].delta_R_cloud(mu_c, tau_c, tau_rb[None, :], frac_ab, As_l) if scattering
                                        else bo["kernel"].delta_R(mu_c, tau_ab, A23) for bo in opt["bins"]])
        if GAS_ABSORPTION:
            # dR_gas = dR_black + D (dR - dR_black): the stack with a black reflector under its Rayleigh
            dR0 = np.array([bo["kernel"].delta_R(mu_c, tau_clr, np.zeros_like(a_clr)) for bo in opt["bins"]])
            scene["dR_clr"] = dR0 + D_s[None] * (scene["dR_clr"] - dR0)
            dR0 = np.array([bo["kernel"].delta_R(mu_c, tau_ab, np.zeros_like(tau_ab)) for bo in opt["bins"]])
            scene["dR_cld"] = dR0 + D_c[None] * (scene["dR_cld"] - dR0)
        return scene

    # 'layer_mumean': the same scene collapsed to its daytime-mean spectral
    # albedo (time-weighted over daylight, as the 'lift' form's Rayleigh
    # reflectance) and evaluated on the daytime-mean path of the 'lift' form
    A_lam = np.where(day_ok[:, None],
                     np.einsum("nm,nml->nl", W, A_mu) / np.where(day_ok, daylight, 1.0)[:, None], 0.0)
    scene["A_lam"] = A_lam
    scene["A_lam_mean"] = np.trapezoid(s_l[None, :] * A_lam, lam_sw, axis=1)
    scene["t_o3"] = np.exp(-tau_o3[None, :] * (1.0 / mu_day[:, None] + 2.0))
    return scene


# ---------------------------------------------------------------------------
# Per-case prediction and model target
# ---------------------------------------------------------------------------

def predict_case(prep_nc: Path, scene: dict, opt: dict,
                 radii_m: np.ndarray, bin_names: list[str]) -> dict:
    d = nc.Dataset(prep_nc)
    mmr = np.array([d.variables[n][:].filled(0.0) for n in bin_names])
    d.close()                                              # (8, lat, lev)

    m_b = RHO_KG_M3 * (4.0 / 3.0) * np.pi * radii_m**3
    # column number density per bin [m^-2]
    N_col = (mmr * scene["dp_pa"][None, None, :]).sum(axis=2) / G_ACC \
        / m_b[:, None]                                     # (8, lat)

    lam_sw, lam_lw = opt["lam_sw"], opt["lam_lw"]
    sig_ext = np.array([b["ens"]["k_ext"] for b in opt["bins"]])
    sig_abs = np.array([b["sig_abs"] for b in opt["bins"]])

    tau_ext = N_col.T @ sig_ext                            # (lat, lam_sw)
    tau449 = np.array([np.interp(ANCHOR_NM * 1e-9, lam_sw, t)
                       for t in tau_ext])

    srf_sw = sw_forcing(N_col, scene, opt)
    srf_sw_expected = (sw_forcing(N_col, scene, opt, expected_model=scene.get("expected_model"))
                       if scene.get("expected_model") is not None else None)
    srf_sw_expected_bmu = (sw_forcing(N_col, scene, opt, expected_model=dict(scene["expected_model"], use_B_mu=True))
                           if scene.get("expected_model") is not None and scene["expected_model"].get("B_mu") is not None else None)

    if scene["M_lw"] is not None:
        # LW with above-layer masking: per-level column mapped to the
        # nearest altitude node, (D/2) int tbar tau_abs (U - W_down) dl
        N_lev = (mmr * scene["dp_pa"][None, None, :]) / G_ACC \
            / m_b[:, None, None]                           # (8, lat, lev)
        node_idx = np.argmin(np.abs(
            np.log(scene["lev_c_hpa"])[None, :]
            - np.log(scene["node_p"])[:, None]), axis=0)   # (lev,)
        srf_lw = np.zeros(N_col.shape[1])
        for k in range(len(scene["node_p"])):
            sel = node_idx == k
            if sel.any():
                Nk = N_lev[:, :, sel].sum(axis=2)          # (8, lat)
                srf_lw += np.einsum("bn,nb->n", Nk, scene["M_lw"][k])
    else:
        # LW (FDH, transparent above): int tau_abs U dlambda
        tau_abs_lw = N_col.T @ sig_abs                     # (lat, lam_lw)
        srf_lw = (D_LW / 2.0) * np.trapezoid(tau_abs_lw * scene["U"],
                                             lam_lw, axis=1)

    burden_kg = float(np.sum(
        (N_col * m_b[:, None]).sum(axis=0) * cell_area(scene["lat"])))
    return dict(srf_sw=srf_sw, srf_lw=srf_lw, net=srf_sw + srf_lw, srf_sw_expected=srf_sw_expected, srf_sw_expected_bmu=srf_sw_expected_bmu,
                tau449=tau449, burden_Tg=burden_kg / 1e9)


def cell_area(lat: np.ndarray) -> np.ndarray:
    """Area of each 2-deg zonal band [m^2]."""
    R = 6.371e6
    edges = np.deg2rad(np.concatenate([[lat[0] - 1.0],
                                       0.5 * (lat[1:] + lat[:-1]),
                                       [lat[-1] + 1.0]]))
    return 2.0 * np.pi * R**2 * np.abs(np.diff(np.sin(edges)))


AGG_NC = (_PARENT / "Models" / "Aggregated data" / "aggregated_seasonal_n20"
          / "silica_d500_coag_single.nc")
if SWEEP_SET == "" and SWEEP_TARGET == "matched_zero":   # the July aggregate minus the same zero controls (paper2_sweep_build_july_az.py)
    AGG_NC = _PARENT / "Models" / "transport_paper_rerun2611" / "aggregated" / "july2026_silica_d500_coag_single_az.nc"
if SWEEP_SET == "rerun2611":                       # same format, written by paper2_sweep_build_rerun_aggregate.py from the campaign's products
    AGG_NC = MODELS_SET / "aggregated" / ("silica_d500_coag_single_az.nc" if SWEEP_TARGET == "matched_zero" else "silica_d500_coag_single.nc")


def load_aggregated() -> dict:
    """Zonal TOA anomaly profiles (perturbed - season-matched reference,
    computed by the model's own aggregator with the correct warmstart
    pairing — the raw ref NCs carry McICA seed offsets)."""
    d = nc.Dataset(AGG_NC)
    out = dict(
        season=[s for s in d.variables["season"][:]],
        lev_inj=d.variables["lev_inj"][:].filled(-1),
        lat_inj=d.variables["lat_inj"][:].filled(-999),
        dasr=d.variables["ASR"][:].filled(np.nan),
        dolr=d.variables["OLR"][:].filled(np.nan),
        forcing=d.variables["forcing_W_m2"][:].filled(np.nan))
    d.close()
    return out


def model_target(case_nc: Path, agg: dict) -> dict:
    d = nc.Dataset(case_nc)
    f_attr = float(d.getncattr("forcing_W_m2"))
    mass = float(d.getncattr("total_mass_Tg"))
    inj_lat = int(d.getncattr("inj_lat_deg"))
    inj_lev = int(d.getncattr("inj_plev_hPa"))
    d.close()
    season = case_nc.stem.rsplit("_", 1)[1]
    i_s = agg["season"].index(season)
    i_v = int(np.argmin(np.abs(agg["lev_inj"] - inj_lev)))
    i_l = int(np.argmin(np.abs(agg["lat_inj"] - inj_lat)))
    dasr = agg["dasr"][i_s, i_v, i_l]              # SW component (zonal)
    dolr = agg["dolr"][i_s, i_v, i_l]              # -LW component (zonal)
    if SWEEP_TARGET == "matched_zero":             # round 42: the file attribute is the raw (A-R) forcing; the net target must be A-Z too
        f_attr = float(agg["forcing"][i_s, i_v, i_l])
    return dict(dnet=dasr - dolr, dasr=dasr, dolr=dolr,
                forcing_attr=f_attr,
                forcing_agg=float(agg["forcing"][i_s, i_v, i_l]),
                mass_Tg=mass, inj_lat=inj_lat)


def gmean(lat: np.ndarray, y: np.ndarray) -> float:
    w = np.cos(np.deg2rad(lat))
    return float(np.nansum(y * w) / np.sum(w))


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="max cases (debug)")
    ap.add_argument("--season", default=None, help="restrict to one season")
    ap.add_argument("--spectral-scene", action="store_true",
                    help="spectral (1-A_lam) scene + above-layer O3")
    ap.add_argument("--no-o3", action="store_true",
                    help="with --spectral-scene: skip the O3 attenuation")
    ap.add_argument("--lw-above", action="store_true",
                    help="above-layer LW masking (needs the "
                         "analyze_lw_above_layer.py caches)")
    ap.add_argument("--lw-bands", action="store_true",
                    help="emulate the model's 16-band RRTMG averaging of "
                         "the aerosol LW absorption")
    ap.add_argument("--sw-bands", action="store_true",
                    help="emulate the model's 14-band RRTMG-SW resolution of "
                         "the scene and the aerosol optics (round 23)")
    ap.add_argument("--kernel", default=None, choices=("adding", "eq3"),
                    help="round 25: 'adding' (default, specscene.KERNEL) or the Eq. 3 bracket")
    ap.add_argument("--no-top", action="store_true", help="round 33b: without the four above-layer column terms in the kernel (the round-33 kernel)")
    ap.add_argument("--planck-solar", action="store_true", help="round 33b: the Planck 6000 K solar weight instead of the measured spectrum")
    ap.add_argument("--no-gas", action="store_true",
                    help="round 32: without the water-vapour and mixed-gas absorption below the layer (scripts/gas_absorption.py; central)")
    ap.add_argument("--scene-form", default="sect3", choices=SCENE_FORMS,
                    help="with --spectral-scene: scene construction (see "
                         "SCENE_FORMS); 'sect3' (default) is the Sect. 3 / "
                         "App. A2 construction on the model's albedo pair, "
                         "'lift' the round-11 form used until round 20")
    args = ap.parse_args()
    suffix = ("_spectral_noo3" if args.spectral_scene and args.no_o3
              else "_spectral" if args.spectral_scene else "")
    if args.spectral_scene and args.scene_form != "sect3":
        suffix += {"lift": "_cloudlift", "layer_mumean": "_layermumean"}[args.scene_form]
    global SW_BAND_AVERAGE, KERNEL, GAS_ABSORPTION
    if args.kernel:
        KERNEL = args.kernel
    if KERNEL == "eq3" and args.spectral_scene:
        suffix += "_eq3"
    if args.sw_bands:
        SW_BAND_AVERAGE = True
        suffix += "_swbands"
        print("RRTMG-SW band emulation of the scene and the aerosol optics on (14 bands)")
    if args.no_gas:
        GAS_ABSORPTION = False
        suffix += "_nogas"
        print("gas absorption below the layer OFF (the pre-round-32 chain)")
    if args.no_top:                                                             # round 33b: decomposition of the sweep closure
        specscene.ABOVE_LAYER_COLUMN = False
        suffix += "_notop"
        print("above-layer column terms OFF (the kernel of rounds 25-33)")
    if args.planck_solar:
        ext2alb.SOLAR_SPECTRUM = "planck"
        suffix += "_planck"
        print("Planck 6000 K solar weight (the weight of rounds 1-33)")
    if args.lw_above:
        suffix += "_lwabove"
    if args.lw_bands:
        suffix += "_lwbands"
    import os as _os
    if _os.environ.get("EXPECTED_REF", "exact") == "chain":
        suffix += "_expchain"
    if MODEL_CLOUD:
        suffix += "_modelstate" if MODEL_STATE else ("_modelcloud" + ("_noscale" if MODEL_CLOUD_NOSCALE else ""))
        print("sweep scene on the model's own cloud field (cover, pressure, sub-column depth distribution)")
    suffix += SET_TAG
    if SET_TAG:
        print(f"sweep set {SWEEP_SET or 'July 2026'}, model target {SWEEP_TARGET}: {PREP_DIR}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)

    rmap = np.load(PREP_DIR / "radius_mapping.npz")
    bin_names = sorted(rmap.files)
    radii_m = np.array([float(rmap[n]) for n in bin_names])
    print(f"bins: {[f'{r * 1e9:.0f}nm' for r in radii_m]}")

    print("per-bin optics (SW ensembles + LW cross sections) ...")
    opt = bin_optics(radii_m)

    if args.lw_bands:
        # replace each bin's LW absorption spectrum by its RRTMG-band
        # Planck-weighted (250 K) average — what the model's 16-band
        # tau_aer feed effectively does
        edges = np.array([10, 350, 500, 630, 700, 820, 980, 1080, 1180,
                          1390, 1480, 1800, 2080, 2250, 2390, 2600, 3250],
                         float)
        lam_lw = opt["lam_lw"]
        nu_l = 1e-2 / lam_lw
        w250 = ext2alb.planck_B(lam_lw, 250.0)
        for bo in opt["bins"]:
            sb = bo["sig_abs"].copy()
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = (nu_l >= lo) & (nu_l < hi)
                if m.sum() >= 2:
                    sb[m] = (np.trapezoid(bo["sig_abs"][m] * w250[m],
                                          lam_lw[m])
                             / np.trapezoid(w250[m], lam_lw[m]))
            bo["sig_abs"] = sb
        print("LW band-averaging emulation on (16 RRTMG bands)")

    cases = sorted(PREP_DIR.glob("[mp]*deg_*hpa_*.nc"))
    if args.season:
        cases = [c for c in cases if c.stem.endswith(args.season)]
    if args.limit:
        cases = cases[:args.limit]
    print(f"{len(cases)} cases")

    lw_nodes = None
    if args.lw_above:
        lw_nodes = lw_above_tables(opt["lam_lw"])
        if lw_nodes is None:
            sys.exit("missing lw_above_z*.npz caches — run "
                     "scripts/analyze_lw_above_layer.py first")
        print(f"above-layer LW masking on ({len(lw_nodes)} altitude nodes)")

    agg = load_aggregated()
    scenes = {}
    rows = []
    exp_sw_rows = []
    exp_bmu_rows = []
    zonal_store = {}
    # round 29/30: the model forcing expected from its documented errors (kernel scene only)
    try:
        excess = model_excess_factors() if (args.spectral_scene and args.scene_form == "sect3" and KERNEL == "adding") else None
    except Exception as e:                                               # records missing: no expected-model line
        print(f"  (expected model not evaluated: {e})"); excess = None
    for i, prep in enumerate(cases):
        stem = prep.stem                       # e.g. m11deg_51hpa_DJF
        season = stem.rsplit("_", 1)[1]
        if season not in scenes:
            print(f"  scene {season} ...")
            scenes[season] = season_scene(season, opt,
                                          spectral=args.spectral_scene,
                                          with_o3=not args.no_o3,
                                          lw_nodes=lw_nodes,
                                          scene_form=args.scene_form)
        scene = scenes[season]
        if excess is not None:
            scene["expected_model"] = excess

        sarf_nc = SARF_DIR / prep.name
        if not sarf_nc.exists():
            continue
        pred = predict_case(prep, scene, opt, radii_m, bin_names)
        tgt = model_target(sarf_nc, agg)

        lat = scene["lat"]
        g_pred_sw = gmean(lat, pred["srf_sw"])
        g_exp_sw = gmean(lat, pred["srf_sw_expected"]) if pred.get("srf_sw_expected") is not None else np.nan
        exp_sw_rows.append(g_exp_sw)
        exp_bmu_rows.append(gmean(lat, pred["srf_sw_expected_bmu"]) if pred.get("srf_sw_expected_bmu") is not None else np.nan)
        g_pred_lw = gmean(lat, pred["srf_lw"])
        g_pred = g_pred_sw + g_pred_lw
        g_model = gmean(lat, tgt["dnet"])
        g_model_sw = gmean(lat, tgt["dasr"])           # SW: dASR
        g_model_lw = -gmean(lat, tgt["dolr"])          # LW: -dOLR (warming>0)
        rows.append((stem, season, g_pred_sw, g_pred_lw, g_pred,
                     g_model, tgt["forcing_attr"], pred["burden_Tg"],
                     tgt["mass_Tg"], float(np.max(pred["tau449"])),
                     g_model_sw, g_model_lw, tgt["inj_lat"]))
        zonal_store[stem] = (pred, tgt)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(cases)}")

    # ------------- summary -------------
    v = {k: np.array([r[j] for r in rows]) for k, j in [
        ("pred_sw", 2), ("pred_lw", 3), ("pred_net", 4), ("dnet_g", 5),
        ("f_attr", 6), ("b_ours", 7), ("b_attr", 8), ("tau_max", 9),
        ("model_sw", 10), ("model_lw", 11), ("inj_lat", 12)]}
    ratio = v["pred_net"] / v["f_attr"]
    r_sw = v["pred_sw"] / v["model_sw"]
    r_lw = v["pred_lw"] / v["model_lw"]
    v["exp_sw"] = np.array(exp_sw_rows, dtype=float)
    has_exp = excess is not None and np.all(np.isfinite(v["exp_sw"]))
    r_exp = v["pred_sw"] / v["exp_sw"] if has_exp else None

    def stat(x):
        return (f"median {np.median(x):.3f}, 10-90% "
                f"{np.percentile(x, 10):.3f}..{np.percentile(x, 90):.3f}")

    print("\n--- global SARF: prediction vs model, "
          f"{len(rows)} cases ---")
    print(f"  model forcing range: {v['f_attr'].min():.2f} .. "
          f"{v['f_attr'].max():.2f} W/m2")
    print(f"  net ratio: {stat(ratio)}")
    print(f"  SW  ratio (pred_sw / dASR):  {stat(r_sw)}")
    print(f"  LW  ratio (pred_lw / -dOLR): {stat(r_lw)}")
    if has_exp:
        print(f"  SW  ratio to the model expected from its documented errors: {stat(r_exp)}  "
              f"(B = {excess['B']:.2f}, clear closure {excess['clear_closure']:.2f})")
    print(f"  burden check (ours/attr): "
          f"median {np.median(v['b_ours'] / v['b_attr']):.3f}")
    print(f"  aggregated-anomaly consistency (dnet gmean vs forcing attr): "
          f"median |diff| "
          f"{np.median(np.abs(v['dnet_g'] - v['f_attr'])):.3f} W/m2")
    print(f"  predicted LW/SW: median "
          f"{np.median(v['pred_lw'] / v['pred_sw']):.1%};  model LW/SW: "
          f"median {np.median(v['model_lw'] / v['model_sw']):.1%}")

    print("\n  by |injection latitude| (net / SW / LW medians):")
    for lo, hi in [(0, 15), (15, 35), (35, 55), (55, 90)]:
        s = (np.abs(v["inj_lat"]) >= lo) & (np.abs(v["inj_lat"]) < hi)
        if s.sum():
            print(f"    |lat| {lo:2d}-{hi:2d} (n={s.sum():3d}): "
                  f"net {np.median(ratio[s]):.3f}   "
                  f"SW {np.median(r_sw[s]):.3f}   "
                  f"LW {np.median(r_lw[s]):.3f}")

    hdr = ("case,season,pred_sw,pred_lw,pred_net,model_dnet_g,"
           "model_forcing_attr,burden_ours_Tg,burden_attr_Tg,tau449_max,"
           "model_sw_g,model_lw_g,inj_lat")
    with open(OUT_DIR / f"per_case{suffix}.csv", "w") as f:
        f.write(hdr + "\n")
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")
    print(f"saved -> {OUT_DIR / f'per_case{suffix}.csv'}")

    # ------------- JSON record for the paper (round 21) -------------
    import json
    season_of = np.array([r[1] for r in rows])

    def pct(x):
        return dict(median=float(np.median(x)), p10=float(np.percentile(x, 10)),
                    p90=float(np.percentile(x, 90)), n=int(len(x)))

    rec = dict(
        expected_model=(dict(median=float(np.median(r_exp)), p10=float(np.percentile(r_exp, 10)), p90=float(np.percentile(r_exp, 90)),
                             expected_over_model_sw_median=float(np.median(v["exp_sw"] / v["model_sw"])),
                             B_bypass_cloudy=excess["B"], clear_closure=excess["clear_closure"],
                             B_mu0=(dict(mu0=excess["B_mu"][0].tolist(), bypass_over_twostream_allsky=excess["B_mu"][1].tolist())
                                    if excess.get("B_mu") is not None else None),
                             median_with_per_angle_B=(float(np.median(v["pred_sw"] / np.array(exp_bmu_rows)))
                                                      if excess.get("B_mu") is not None and np.all(np.isfinite(exp_bmu_rows)) else None),
                             tau_c_grid=excess["tau_c_grid"], mu0_grid=excess["mu0_grid"], R_table=excess["table"],
                             note="chain / the model forcing expected from its documented errors (two-stream cloud column "
                                  "vs exact column per solar-zenith bin and cloud depth, times the bypass's cloudy excess; "
                                  "clear state at the measured clear-sky closure)") if has_exp else None),
        note="chain vs 2-D+RRTMG seasonal sweep (silica_d500_coag_single, n_rrtmg=20); ratios are "
             "predicted/model global means per case; net vs the model's forcing attribute, SW vs dASR, "
             "LW vs -dOLR",
        flags=dict(spectral_scene=bool(args.spectral_scene), o3=not args.no_o3, lw_above=bool(args.lw_above),
                   lw_bands=bool(args.lw_bands),
                   scene_form=(args.scene_form if args.spectral_scene else "broadband"),
                   cloud_state_average=bool(CLOUD_STATE_AVERAGE and args.spectral_scene and args.scene_form == "sect3"),
                   sw_bands=bool(args.sw_bands), kernel=(KERNEL if args.spectral_scene and args.scene_form == "sect3" else "eq3")),
        n_cases=len(rows),
        model_forcing_range_W_m2=[float(v["f_attr"].min()), float(v["f_attr"].max())],
        ratio_net=pct(ratio), ratio_sw=pct(r_sw), ratio_lw=pct(r_lw),
        burden_ratio_median=float(np.median(v["b_ours"] / v["b_attr"])),
        lw_over_sw_median=dict(predicted=float(np.median(v["pred_lw"] / v["pred_sw"])),
                               model=float(np.median(v["model_lw"] / v["model_sw"]))),
        by_injection_band={}, by_season={}, by_season_hemisphere={}, scene={})
    for lo, hi in [(0, 15), (15, 35), (35, 55), (55, 90)]:
        sel = (np.abs(v["inj_lat"]) >= lo) & (np.abs(v["inj_lat"]) < hi)
        if sel.sum():
            rec["by_injection_band"][f"{lo}-{hi}"] = dict(
                n=int(sel.sum()), net=float(np.median(ratio[sel])),
                sw=float(np.median(r_sw[sel])), lw=float(np.median(r_lw[sel])))
    for sname in SEASON_MONTHS:
        sel = season_of == sname
        if sel.sum():
            rec["by_season"][sname] = dict(n=int(sel.sum()), net=float(np.median(ratio[sel])),
                                           sw=float(np.median(r_sw[sel])), lw=float(np.median(r_lw[sel])))
            for hname, hsel in (("N", v["inj_lat"] > 0), ("S", v["inj_lat"] < 0)):
                ss = sel & hsel
                if ss.sum():
                    rec["by_season_hemisphere"][f"{sname}_{hname}"] = dict(
                        n=int(ss.sum()), net=float(np.median(ratio[ss])),
                        sw=float(np.median(r_sw[ss])), lw=float(np.median(r_lw[ss])))
    for sname, sc in scenes.items():
        if "f_cld" in sc:
            lat_s = sc["lat"]
            ok = sc["lit"] & (np.abs(lat_s) <= 60)
            rec["scene"][sname] = dict(
                cloud_fraction_zonal_range_le60=[float(sc["f_cld"][ok].min()), float(sc["f_cld"][ok].max())],
                cloud_fraction_global_mean=float(gmean(lat_s, sc["f_cld"])),
                cloud_pressure_hPa_zonal_range_le60=[float(sc["p_cld"][ok].min()), float(sc["p_cld"][ok].max())],
                cloud_reflectance_zonal_range_le60=[float(sc["r_cloud"][ok].min()), float(sc["r_cloud"][ok].max())],
                cloud_reflectance_median_le60=float(np.median(sc["r_cloud"][ok])),
                cloud_form=sc.get("cloud_form"),
                cloud_tau_zonal_range_le60=([float(sc["tau_cloud"][ok].min()), float(sc["tau_cloud"][ok].max())]
                                            if sc.get("tau_cloud") is not None else None),
                cloud_tau_median_le60=(float(np.median(sc["tau_cloud"][ok])) if sc.get("tau_cloud") is not None else None),
                cloud_spread=sc.get("cloud_spread"),
                cloud_sigma_zonal_range_le60=([float(sc["sigma_cloud"][ok].min()), float(sc["sigma_cloud"][ok].max())]
                                              if sc.get("sigma_cloud") is not None else None),
                cloud_sigma_median_le60=(float(np.median(sc["sigma_cloud"][ok])) if sc.get("sigma_cloud") is not None else None),
                n_cloud_fallback_single_tau=sc.get("n_fallback"),
                model_cloud=bool(sc.get("model_cloud")),
                cloud_tau_scale_median_le60=(float(np.median(sc["tau_scale"][ok])) if sc.get("tau_scale") is not None else None),
                cloud_tau_scale_range_le60=([float(sc["tau_scale"][ok].min()), float(sc["tau_scale"][ok].max())] if sc.get("tau_scale") is not None else None),
                surface_albedo_zonal_range_le60=[float(sc["A_surface"][ok].min()), float(sc["A_surface"][ok].max())],
                allsky_fit_minus_target_max_abs=float(np.max(np.abs(sc["A_all_fit"] - sc["A_all_target"])[ok])),
                surface_albedo_solved_minus_used_median=(float(np.median((sc["A_s_solved"] - sc["A_surface"])[ok])) if sc.get("A_s_solved") is not None else None),
                clrsky_albedo_scene_global=float(gmean(lat_s, sc["A_clr_fit"] * sc["mean_mu"]) / gmean(lat_s, sc["mean_mu"])),
                clrsky_albedo_model_global=float(gmean(lat_s, sc["A_clr_target"] * sc["mean_mu"]) / gmean(lat_s, sc["mean_mu"])),
                allsky_albedo_scene_global=float(gmean(lat_s, sc["A_all_fit"] * sc["mean_mu"]) / gmean(lat_s, sc["mean_mu"])),
                allsky_albedo_model_global=float(gmean(lat_s, sc["A_all_target"] * sc["mean_mu"]) / gmean(lat_s, sc["mean_mu"])),
                clrsky_fit_minus_target_max_abs=float(np.max(np.abs(sc["A_clr_fit"] - sc["A_clr_target"])[ok])),
                n_cloud_reflectance_at_cap=int(np.sum(sc["r_cloud"][ok] >= specscene.LER_MAX - 1e-3)))
    rec_path = _PARENT / "outputs" / "paper2" / f"validate_srf_model{suffix}.json"
    rec_path.parent.mkdir(parents=True, exist_ok=True)
    with open(rec_path, "w") as fh:
        rec["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
        rec["sweep_set"] = dict(set=SWEEP_SET or "july2026", target=SWEEP_TARGET, prep_dir=str(PREP_DIR.relative_to(_PARENT)),
                                aggregate=str(AGG_NC.relative_to(_PARENT)), n_bins=len(bin_names),
                                bin_diameters_nm=[float(2e9 * r) for r in radii_m])
        json.dump(rec, fh, indent=1)
    print(f"saved -> {rec_path}")
    print("  by season (net / SW / LW medians): " + ", ".join(
        f"{k} {d['net']:.3f}/{d['sw']:.3f}/{d['lw']:.3f}" for k, d in rec["by_season"].items()))

    # ------------- figure (paper style, round 35) -------------
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from paper2_style import DOUBLE_IN, apply as _style, letter
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_IN, 0.84 * DOUBLE_IN))
    LEG = dict(handlelength=1.3, labelspacing=0.05, borderaxespad=0.2, handletextpad=0.4)
    C_NET, C_SW, C_LW = "tab:red", "tab:blue", "tab:orange"
    ax = axes[0, 0]
    col = {"DJF": "tab:blue", "MAM": "tab:green",
           "JJA": "tab:red", "SON": "tab:orange"}
    if has_exp:
        ax.scatter(v["f_attr"], v["exp_sw"] + v["pred_lw"], s=5, alpha=0.5, color="0.55", marker="x", lw=0.6,
                   label="expected", rasterized=True)
    for s in SEASON_MONTHS:
        sel = [j for j, r in enumerate(rows) if r[1] == s]
        if sel:
            ax.scatter(v["f_attr"][sel], v["pred_net"][sel], s=5,
                       alpha=0.7, color=col[s], label=s, lw=0, rasterized=True)
    lo_a = float(min(v["f_attr"].min(), v["pred_net"].min(), (v["exp_sw"] + v["pred_lw"]).min() if has_exp else 0.0)) * 1.04   # round 42: the chain can exceed the model
    ax.plot([lo_a, 0], [lo_a, 0], "k--", lw=0.8)
    ax.set_xlim(lo_a, 0.1); ax.set_ylim(lo_a, 0.1)
    ax.set_xlabel("model forcing [W m$^{-2}$]")
    ax.set_ylabel("chain forcing [W m$^{-2}$]")
    hh, ll = ax.get_legend_handles_labels()
    order = [ll.index(k) for k in list(SEASON_MONTHS) if k in ll] + ([ll.index("expected")] if "expected" in ll else [])
    ax.legend([hh[i] for i in order], [ll[i] for i in order], loc="lower right", markerscale=2.0, **LEG)
    letter(ax, "(a)")

    ax = axes[0, 1]
    # round 43 (the author): the axis starts where the cases start.  The lower edge is the 0.1-step below the smallest ratio (not
    # above 0.7), the upper edge 1.7 or the largest ratio; ratios beyond the upper edge are counted in the last bin
    _lo_b = min(0.7, float(np.floor(min(np.min(ratio), np.min(r_sw), np.min(r_lw)) * 10) / 10))
    _hi_b = float(min(1.7, np.ceil(max(np.max(ratio), np.max(r_sw), np.max(r_lw)) * 10) / 10))
    bins = np.linspace(_lo_b, _hi_b, int(round((_hi_b - _lo_b) / 0.025)) + 1)
    for x, c, lab in [(ratio, C_NET, "net"), (r_sw, C_SW, "SW"), (r_lw, C_LW, "LW")]:
        ax.hist(np.clip(x, bins[0], bins[-1]), bins=bins, histtype="step", lw=1.2, color=c, label=lab)
    ax.axvline(1.0, color="k", ls="--", lw=0.8)
    # round 26: where the reference puts the chain relative to the model --
    # the chain/model ratio of the MODTRAN-referenced clear-sky equinox
    # column (outputs/paper2/lederer_fig3.json), the chain tracking MODTRAN
    rec_f3 = _PARENT / "outputs" / "paper2" / "lederer_fig3.json"
    if rec_f3.exists():
        import json as _json
        _f3 = _json.load(open(rec_f3))
        # round 33: the chain on the MODTRAN columns themselves (kernel / the digitized model curve) when available
        r_ref = (_f3["columns"]["bands"]["global_le80"]["kernel_over_run"]["bypass_daily"] if SWEEP_SET   # round 42: the rerun sweep is the current code
                 else _f3["columns"]["bands"]["global_le80"]["kernel_over_model"] if "columns" in _f3
                 else _f3["global_le80"]["chain_over_model"])
        ax.axvline(r_ref, color=C_SW, ls=":", lw=1.2, label="columns")
    # round 29 (the author: why is the reference so much higher than the SW median?):
    # the sweep's own clear-sky closure (per-case clear-sky ratios of the seasonal
    # diagnosis), so the all-sky median is read against the clear sky it contains
    rec_sd = OUT_DIR / f"seasonal_diagnosis{SD_SUFFIX}.json"
    if rec_sd.exists():
        import json as _json
        r_clr = _json.load(open(rec_sd))["all_cases"]["r_clr"]["median"]
        ax.axvline(r_clr, color=C_SW, ls="-.", lw=1.0, label="clear sky")
    if has_exp:
        ax.axvline(float(np.median(r_exp)), color="0.4", ls=(0, (3, 1, 1, 1, 1, 1)), lw=1.2, label="expected")
    ax.set_xlim(bins[0], bins[-1])
    ax.set_xlabel("chain / model"); ax.set_ylabel("cases")
    ax.legend(loc="upper right", **LEG)
    letter(ax, "(b)")

    ax = axes[1, 0]
    # zonal profiles for the case closest to the median net ratio
    j_med = int(np.argmin(np.abs(ratio - np.median(ratio))))
    stem = rows[j_med][0]
    pred, tgt = zonal_store[stem]
    lat = scenes[rows[j_med][1]]["lat"]
    ax.plot(lat, tgt["dnet"], color=C_NET, lw=1.3)
    ax.plot(lat, pred["net"], color=C_NET, lw=1.3, ls="--")
    ax.plot(lat, tgt["dasr"], color=C_SW, lw=1.0)
    ax.plot(lat, pred["srf_sw"], color=C_SW, lw=1.0, ls="--")
    ax.plot(lat, -tgt["dolr"], color=C_LW, lw=1.0)
    ax.plot(lat, pred["srf_lw"], color=C_LW, lw=1.0, ls="--")
    ax.set_xlabel("latitude [deg]"); ax.set_xlim(-90, 90)
    ax.set_ylabel("zonal forcing [W m$^{-2}$]")
    h_c = [plt.Line2D([], [], color="0.3", lw=1.2, label="model"), plt.Line2D([], [], color="0.3", lw=1.2, ls="--", label="chain")]
    _south = float(lat[int(np.argmin(tgt["dasr"]))]) < 0          # round 42: keep the legend and the letter off the forcing minimum
    ax.legend(h_c, [h.get_label() for h in h_c], loc="lower right" if _south else "lower left", **LEG)
    letter(ax, "(c)", y=0.50) if not _south else ax.text(0.95, 0.50, "(c)", transform=ax.transAxes, ha="right", va="center", fontweight="bold")
    print(f"  panel (c) case: {stem}")

    ax = axes[1, 1]
    y_all = []
    for x, c, lab in [(ratio, C_NET, "net"), (r_sw, C_SW, "SW"), (r_lw, C_LW, "LW")]:
        med = [np.median(x[(np.abs(v["inj_lat"]) >= lo)
                           & (np.abs(v["inj_lat"]) < hi)])
               for lo, hi in [(0, 15), (15, 35), (35, 55), (55, 90)]]
        ax.scatter(np.abs(v["inj_lat"]) + {C_NET: 0, C_SW: -1, C_LW: 1}[c],
                   x, s=3, alpha=0.2, color=c, lw=0, rasterized=True)
        ax.plot([7.5, 25, 45, 65], med, "o-", color=c, label=lab, lw=1.2, ms=3.5)
        y_all.append(np.asarray(x))
    y_all = np.concatenate(y_all)
    ax.axhline(1.0, color="k", ls="--", lw=0.8)
    ax.set_xlabel("|injection latitude| [deg]")
    ax.set_ylabel("chain / model")
    # every case inside the panel (the author, round 35): the cases span 0.07 to 4.5, so the axis is logarithmic
    # round 43 (the author): limits narrowed to the cases (all inside); linear when they span less than a factor of 2.5, else logarithmic
    _ymin, _ymax = float(y_all.min()), float(y_all.max())
    if _ymax / _ymin < 2.5:
        _pad = 0.05 * (_ymax - _ymin); ax.set_ylim(_ymin - _pad, _ymax + _pad)
    else:
        ax.set_yscale("log"); ax.set_ylim(_ymin * 0.93, _ymax * 1.08)
        _tk = [t for t in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 4, 6) if _ymin * 0.93 <= t <= _ymax * 1.08]
        ax.set_yticks(_tk); ax.set_yticklabels([f"{t:g}" for t in _tk]); ax.minorticks_off()
    R_out = dict(n_cases=int(len(ratio)), n_below_0p4=int(np.sum(y_all < 0.4)), n_above_1p5=int(np.sum(y_all > 1.5)),
                 lw_above_1p5=int(np.sum(np.asarray(r_lw) > 1.5)), min=float(y_all.min()), max=float(y_all.max()))
    print("  panel (d) outliers:", R_out)
    print(f"  panel (d) ratio range of the cases: {y_all.min():.3f} to {y_all.max():.3f}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, columnspacing=0.8, **LEG)   # round 43 (the author): legend under the panel
    letter(ax, "(d)")

    fig.tight_layout()
    out = FIG_DIR / f"validate_srf_model{suffix}.png"
    fig.savefig(out)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
