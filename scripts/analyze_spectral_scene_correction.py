"""analyze_spectral_scene_correction.py — the operational spectral-scene
correction to the extinction-to-SRF shortwave chain.

Motivation (Notes Sec. 12.7 + scripts/reproduce_lederer_fig3.py): the
broadband (1-A) scene closure ignores the spectral correlation between
the SAI material's blue-peaked scattering and the Rayleigh-bright blue
scene albedo (plus above-layer O3 Chappuis attenuation). Against
MODTRAN this is a one-signed ~20% overestimate under clear sky. This
script builds the correction the OPERATIONAL chain applies, from CERES
inputs only:

  C_spec(phi) = SRF_SW[spectral A_lambda(mu), O3] / SRF_SW[broadband A]

with the linear-in-tau geometry chain of analyze_srf_geometry.py
(monthly mu-weight histograms, ensemble beta(mu0) tables) and

  - Rayleigh below the layer (20 km): tau_R(lambda), beam reflectance
    1 - exp(-beta_R(mu) tau_R / mu) inside the mu-histogram average;
  - surface albedo A_s(phi, month) bisected so the broadband CLEAR-sky
    daily albedo reproduces the CERES clear-sky climatology
    (toa_sw_clr_c_mon / solar_mon) — no new broadband information;
  - clouds: (i) spectrally flat lift dA = A_all - A_clr (default
    operational form), (ii) two-component A = f A_cld + (1-f)
    A_clr_lambda with grey A_cld = 0.55 and f matched to the same
    broadband pair — the (i)/(ii) spread is the cloud-form systematic;
  - above-layer O3 (Serdyuchenko Chappuis), 0.55 x 300 DU, attenuation
    exp(-tau_O3 (1/mu + 2)); an O3-free variant separates Rayleigh/O3.

Sensitivities: O3 column 250/400 DU; layer altitude 18/22 km (Rayleigh
below-layer fraction).

Outputs: figures/spectral_scene_correction.png,
outputs/spectral_scene_correction.csv, and corrected global headline
numbers (SW SRF per unit tau_meas(449) and per Tg).

Usage:  python scripts/analyze_spectral_scene_correction.py
"""

from __future__ import annotations

import os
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

_spec = importlib.util.spec_from_file_location(
    "srfgeo", _THIS.parent / "analyze_srf_geometry.py")
srfgeo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(srfgeo)
ext2alb = srfgeo.ext2alb
_spec_rx = importlib.util.spec_from_file_location(
    "rayleigh_exact", _THIS.parent / "rayleigh_exact.py")
rx = importlib.util.module_from_spec(_spec_rx)
_spec_rx.loader.exec_module(rx)

from sage3.atmosphere import xsec_ozone_serdyuchenko  # noqa: E402

S0 = srfgeo.S0_W_M2
ANCHOR_NM = ext2alb.ANCHOR_NM
MONTHS = [f"M{m:02d}" for m in range(1, 13)]

# CERES EBAF file: external_data/CERES/ (not shipped; see data/PROVENANCE.md).
_CERES_NAME = "CERES_EBAF-TOA_Ed4.2.1_Subset_200003-202507b.nc"
_CERES_CANDIDATES = [_PARENT / "external_data" / "CERES" / _CERES_NAME]
CERES_PATH = str(next((c for c in _CERES_CANDIDATES if c.exists()), _CERES_CANDIDATES[0]))
START_MONTH = 3
SOLAR_MIN_W_M2 = 12.0

Z_LAYER_KM = 20.0
H_RAYLEIGH_KM = 8.0
O3_DU = 300.0
O3_ABOVE_FRAC = 0.55
DU_M2 = 2.687e20
A_CLD_GREY = 0.55            # grey cloud albedo of the two-component form
# Paper 2 round 22 (2026-10-21, the author): the observed-scene form evaluates the
# forcing, which is quadratic in the albedo, as the cloud-fraction-weighted
# average over the two scene states, (1-f) SRF(A_clr_lambda) + f SRF(A_cld_lambda),
# instead of at the cloud-fraction-mean albedo (round 11-21; +2.0-2.1 % globally
# for the four materials, booked as a one-sided budget term until round 21).
CLOUD_STATE_AVERAGE = True
# Paper 2 round 25 (2026-10-21, the author): the bracket of Eq. (3) is replaced by
# the first-order adding kernel of the layer on the angularly resolved scene
# (scripts/adding_kernel.py): beam upscatter, backscatter of the actual
# upwelling radiance, reflection of the forward-scattered beam at its new
# angles, and re-reflection of the down-scattered light.  'eq3' keeps the
# round 11-24 evaluation (Lambertian-albedo bracket) for the record.
KERNEL = "adding"
# Paper 2 round 27 (the author: attempt this fix): the reflector of the cloudy state.
# "scattering": a Henyey-Greenstein cloud (g = 0.85) of solved optical depth,
# built by doubling, under the above-cloud Rayleigh column and over the
# Lambertian below-cloud reflector A3 (adding_kernel.delta_R_cloud, tables on a
# tau_c x tau_ab x A3 grid), the optical depth solved so the two-state albedo
# reproduces the all-sky albedo; "lambertian": the rounds 11-26 gray Lambertian
# cloud of solved reflectance.  Needs KERNEL = "adding"; the Eq.-3 bracket
# ('eq3') keeps the Lambertian cloud.
CLOUD_FORM = "scattering"
TAU_C_FALLBACK = 10.0        # cloud optical depth where nothing constrains it (polar night, f = 0)
# Paper 2 round 28 (the author: close the thin/thick cloud partition): the cloud
# optical depth within the observed fraction is a lognormal distribution whose
# mean is the MODIS daytime cloud optical depth of the cell (cldtau_total_day_mon
# of the CERES file) and whose log-spread is solved so the all-sky albedo is
# reproduced (the albedo is concave in tau, so a broken field of thick and thin
# cloud is darker than the uniform cloud of the same mean depth); the state's
# albedo and kernel are the quadrature over the distribution (Gauss-Hermite in
# ln tau).  "single": one optical depth solved to the albedo (round 27).
CLOUD_SPREAD = "lognormal"
# round 32: water-vapour and mixed-gas absorption below the layer
# (scripts/gas_absorption.py: MODTRAN band transmittances; the reflectors are
# darkened by the two-way transmittance, the surface under the full column,
# the cloud under the column above its MODIS pressure; the water columns from
# the model group's ERA5-based seasonal reference states).  Central since
# round 32 (the author: adopt it); srf_month(gas=False) or the flag turn it off.
GAS_ABSORPTION = True
# Paper 2 round 33 (the author: adopt the four above-layer terms in the kernel):
# the column above the layer and the ozone below it enter the adding kernel
# (adding_kernel.Kernel(top=...)): the light the layer sends up escapes through
# the Rayleigh column above the layer and the ozone above it, direction by
# direction, the direct beam is attenuated to the layer by the same column
# (Kernel.t_down, replacing the (1/mu0 + 2) ozone factor of rounds 11-32), and
# the light that goes down to the scene crosses the ozone below the layer
# twice; the scene solves see the two-way ozone transmission of the whole
# column, as they see the gases.  With the solar weight switched to the
# measured spectrum (analyze_extinction_to_albedo.SOLAR_SPECTRUM) these are the
# four terms the column decomposition of Sect. 6.1 found (round 33).  False:
# the kernel of rounds 25-32.
ABOVE_LAYER_COLUMN = os.environ.get("SPECSCENE_ABOVE_LAYER", "1") != "0"      # round 33b: env switch for the decomposition runs
SOLVE_O3 = os.environ.get("SPECSCENE_SOLVE_O3", "1") != "0"                     # the ozone transmission in the scene solves
OUT_TAG = os.environ.get("SPECSCENE_OUT_TAG", "")                               # suffix of the record (variant runs)
_spec_gas = importlib.util.spec_from_file_location("gasabs", _THIS.parent / "gas_absorption.py")
gasabs = importlib.util.module_from_spec(_spec_gas)
_spec_gas.loader.exec_module(gasabs)
_GAS_CACHE: dict = {}


def gas_table(lam: np.ndarray, s_l: np.ndarray):
    key = (len(lam), float(lam[0]), float(lam[-1]))
    if key not in _GAS_CACHE:
        _GAS_CACHE[key] = gasabs.GasTable(lam, s_l)
    return _GAS_CACHE[key]


def h2o_climatology():
    if "h2o" not in _GAS_CACHE:
        _GAS_CACHE["h2o"] = gasabs.H2OClimatology()
    return _GAS_CACHE["h2o"]
N_TAU_NODES = 8
SIGMA_MAX = 3.0


def lognormal_nodes(n: int = N_TAU_NODES):
    """Gauss-Hermite nodes z and normalised weights for a standard normal in ln tau."""
    z, w = np.polynomial.hermite_e.hermegauss(n)
    return z, w / w.sum()


def lognormal_tau_nodes(t_mean: np.ndarray, sigma: np.ndarray, z: np.ndarray) -> np.ndarray:
    """tau at the quadrature nodes of a lognormal with mean t_mean (...,) and log-sd sigma (...,): (..., n)."""
    m = np.log(t_mean) - 0.5 * sigma ** 2
    return np.clip(np.exp(m[..., None] + sigma[..., None] * z), ak.TAU_C_GRID[0], ak.TAU_C_GRID[-1])
_spec_ak = importlib.util.spec_from_file_location("adding_kernel", _THIS.parent / "adding_kernel.py")
ak = importlib.util.module_from_spec(_spec_ak)
_spec_ak.loader.exec_module(ak)

FIG_DIR = _PARENT / "figures"
OUT_DIR = _PARENT / "outputs"

# ---------------------------------------------------------------------------
# Observed scene inputs (Paper 2 round 11, 2026-10-14): the MODIS-derived
# cloud fraction and cloud effective pressure that the CERES EBAF file
# carries, and the TEMIS spectral surface LER (GOME-2 328-772 nm, TROPOMI
# 2314-nm anchor; built by scripts/paper2_surface_ler_climatology.py).
# The central scene form 'spectral_obs' replaces two assumptions of the
# 'spectral_raycloud' form: the gray surface (now the observed spectral
# LER, scaled so the CERES clear-sky broadband albedo is still reproduced)
# and the cloud at the surface under the full Rayleigh column (now a gray
# Lambertian cloud layer at the observed effective pressure, with the
# Rayleigh column split above/below it; its reflectance is solved so the
# all-sky broadband albedo is reproduced with the observed cloud fraction).
# ---------------------------------------------------------------------------
SCENE_CENTRAL = "spectral_obs"
# Round 11: the below-layer Rayleigh reflectances come from the exact
# conservative-Rayleigh doubling tables (scripts/rayleigh_exact.py) instead
# of the thin-layer forms 1 - exp(-beta_R tau/mu0) and 1 - exp(-tau), which
# overstate the Rayleigh albedo at low Sun and in the ultraviolet.
RAYLEIGH_EXACT = True
_LER_NAME = "surface_LER_1deg_climatology.nc"
_LER_CANDIDATES = [_PARENT / "external_data" / "SurfaceLER" / _LER_NAME]
LER_PATH = str(next((c for c in _LER_CANDIDATES if c.exists()), _LER_CANDIDATES[0]))
LER_VARIANT = "mode"          # 'mode' (central) or 'min' (lower bound)
SWIR_EXTENSION = "anchor"     # 'anchor': TROPOMI 2314 nm, log-lambda interpolation; 'flat': hold the 772-nm value
P_SURF_HPA = 1013.25
LER_MAX = 0.98
LAM_GEO = np.geomspace(0.25e-6, 4.0e-6, srfgeo.N_LAM_GEO)   # the ensemble wavelength grid


def _ler_on_grid(ler_nm: np.ndarray, L: np.ndarray, swir: np.ndarray | None,
                 swir_nm: np.ndarray | None, lam_m: np.ndarray = LAM_GEO,
                 extension: str | None = None) -> np.ndarray:
    """Interpolate LER spectra L(..., n_ler) onto lam_m (..., n_lam).
    Below the first LER wavelength: constant.  Between: linear in lambda.
    Beyond the last (772 nm): 'anchor' -> log-lambda interpolation to the
    TROPOMI 2314-nm value, rescaled by the GOME-2/TROPOMI ratio at 772 nm,
    constant beyond; 'flat' -> constant."""
    extension = SWIR_EXTENSION if extension is None else extension
    lam_nm = lam_m * 1e9
    shp = L.shape[:-1]
    Lf = L.reshape(-1, L.shape[-1])
    out = np.empty((Lf.shape[0], len(lam_nm)), dtype=np.float64)
    for i in range(Lf.shape[0]):
        out[i] = np.interp(lam_nm, ler_nm, Lf[i])          # constant outside
    if extension == "anchor" and swir is not None:
        sw = swir.reshape(-1, swir.shape[-1])               # (..., [772, 2314])
        L772 = Lf[:, -1]
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.where((sw[:, 0] > 1e-3) & np.isfinite(sw[:, 1]), sw[:, 1] / sw[:, 0], np.nan)
        L2314 = np.where(np.isfinite(ratio), L772 * np.clip(ratio, 0.0, 5.0), L772)
        sel = lam_nm > ler_nm[-1]
        t = np.clip(np.log(lam_nm[sel] / ler_nm[-1]) / np.log(swir_nm[-1] / ler_nm[-1]), 0.0, 1.0)
        out[:, sel] = L772[:, None] + (L2314 - L772)[:, None] * t[None, :]
    return out.reshape(*shp, len(lam_nm))


def load_scene_aux(per_cell: bool = False, variant: str | None = None,
                   extension: str | None = None, lat_sel: np.ndarray | None = None) -> dict:
    """Observed scene inputs on the CERES grid, monthly climatologies.

    Returns f_cld (12, lat[, lon]) cloud area fraction, p_cld (12, lat[, lon])
    cloud effective pressure [hPa] (cloud-fraction weighted), ler
    (12, lat[, lon], n_lam) spectral surface LER on LAM_GEO (NaN where the
    database has no retrieval, e.g. polar night), ler_missing (12, lat[, lon])
    bool, snow (12, lat[, lon]) snow/ice fraction, and lat/lon."""
    variant = LER_VARIANT if variant is None else variant
    d = nc.Dataset(CERES_PATH)
    lat = d.variables["lat"][:].filled(np.nan)
    lon = d.variables["lon"][:].filled(np.nan)
    f = d.variables["cldarea_total_daynight_mon"][:].filled(np.nan) / 100.0
    p = d.variables["cldpress_total_daynight_mon"][:].filled(np.nan)
    t = d.variables["cldtau_total_day_mon"][:].filled(np.nan)                # round 27: MODIS daytime cloud optical depth
    d.close()
    f = np.where((f >= 0.0) & (f <= 1.0), f, np.nan)
    p = np.where((p > 0.0) & (p < 1100.0), p, np.nan)
    t = np.where((t > 0.0) & (t < 500.0), t, np.nan)
    cal_month = (np.arange(f.shape[0]) + (START_MONTH - 1)) % 12
    f_clim = np.full((12,) + f.shape[1:], np.nan)
    p_clim = np.full_like(f_clim, np.nan); t_clim = np.full_like(f_clim, np.nan)
    for m in range(12):
        sel = cal_month == m
        with np.errstate(invalid="ignore"):
            f_clim[m] = np.nanmean(f[sel], axis=0)
            wsum = np.nansum(f[sel], axis=0)
            p_clim[m] = np.where(wsum > 0, np.nansum(f[sel] * p[sel], axis=0) / np.where(wsum > 0, wsum, 1.0), np.nan)
            wt = np.nansum(np.where(np.isfinite(t[sel]), f[sel], 0.0), axis=0)
            t_clim[m] = np.where(wt > 0, np.nansum(np.where(np.isfinite(t[sel]), f[sel] * t[sel], 0.0), axis=0) / np.where(wt > 0, wt, 1.0), np.nan)
    f_clim = np.nan_to_num(f_clim, nan=0.0)
    p_clim = np.where(np.isfinite(p_clim), p_clim, 700.0)
    t_clim = np.where(np.isfinite(t_clim), t_clim, 10.0)

    dl = nc.Dataset(LER_PATH)
    ler_nm = dl.variables["wavelength"][:].astype(float)
    L = dl.variables[f"ler_{variant}"][:].filled(np.nan)             # (12, n_ler, lat, lon)
    snow = dl.variables["snow_ice_fraction"][:].filled(np.nan)
    water = dl.variables["water_fraction"][:].filled(np.nan) if "water_fraction" in dl.variables else np.full_like(snow, np.nan)
    swir = swir_nm = None
    if f"ler_swir_{variant}" in dl.variables:
        swir = dl.variables[f"ler_swir_{variant}"][:].filled(np.nan)   # (12, 2, lat, lon)
        swir_nm = dl.variables["wavelength_swir"][:].astype(float)
    dl.close()
    L = np.clip(L, 0.0, LER_MAX)

    if not per_cell:
        with np.errstate(invalid="ignore"):
            f_z = np.nanmean(f_clim, axis=-1)
            w = f_clim
            p_z = np.where(w.sum(-1) > 0, (w * p_clim).sum(-1) / np.maximum(w.sum(-1), 1e-9), 700.0)
            t_z = np.where(w.sum(-1) > 0, (w * t_clim).sum(-1) / np.maximum(w.sum(-1), 1e-9), 10.0)
            L_z = np.nanmean(L, axis=-1)                                    # (12, n_ler, lat)
            sw_z = None if swir is None else np.nanmean(swir, axis=-1)       # (12, 2, lat)
            snow_z = np.nanmean(snow, axis=-1)
            water_z = np.nanmean(water, axis=-1)
        L_z = np.moveaxis(L_z, 1, -1)                                       # (12, lat, n_ler)
        sw_z = None if sw_z is None else np.moveaxis(sw_z, 1, -1)
        missing = ~np.all(np.isfinite(L_z), axis=-1)
        ler = _ler_on_grid(ler_nm, np.nan_to_num(L_z, nan=0.0), sw_z, swir_nm, extension=extension)
        ler[missing] = np.nan
        return dict(lat=lat, lon=lon, f_cld=f_z, p_cld=p_z, t_cld=t_z, ler=ler, ler_missing=missing,
                    snow=snow_z, water=water_z, ler_nm=ler_nm, ler_native=L_z, swir_native=sw_z, swir_nm=swir_nm)

    L = np.moveaxis(L, 1, -1)                                               # (12, lat, lon, n_ler)
    swir_c = None if swir is None else np.moveaxis(swir, 1, -1)
    missing = ~np.all(np.isfinite(L), axis=-1)
    ler = _ler_on_grid(ler_nm, np.nan_to_num(L, nan=0.0), swir_c, swir_nm, extension=extension).astype(np.float32)
    ler[missing] = np.nan
    return dict(lat=lat, lon=lon, f_cld=f_clim, p_cld=p_clim, t_cld=t_clim, ler=ler, ler_missing=missing,
                snow=snow, water=water, ler_nm=ler_nm, ler_native=L, swir_native=swir_c, swir_nm=swir_nm)


def aux_month(aux: dict, m: int) -> dict:
    out = {k: aux[k][m] for k in ("f_cld", "p_cld", "ler") + (("t_cld",) if "t_cld" in aux else ())}
    out["lat"] = aux["lat"]; out["month"] = m + 1                   # round 32: for the water-vapour climatology
    return out


# ---------------------------------------------------------------------------
# CERES zonal monthly climatologies: all-sky AND clear-sky albedo
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Above-layer Rayleigh: the share of the TOA albedo that lies above the layer
# ---------------------------------------------------------------------------
# The CERES TOA albedo contains the reflectance of the Rayleigh column above
# the injected layer (the fraction exp(-z/H) of the Rayleigh optical depth).
# The chain needs the albedo of everything BELOW the layer, so every loader
# of the CERES pair converts it with the adding relation
#     A_TOA = r + A_b (1 - r)(1 - rbar) / (1 - A_b rbar),
# r the insolation-weighted direct-beam reflectance of the above-layer
# column and rbar its diffuse reflectance.  The ultraviolet part of that
# reflection competes with ozone absorption in the same altitude range: the
# attenuation uses the ozone column above the scattering altitude, with the
# Lacis & Hansen (1974) profile shape u(z) = a (1+e^{-b/c}) / (1+e^{(z-b)/c})
# (b = 20 km, c = 5 km), scaled to the above-layer column the chain assumes.
# Paper 2 round 10 (2026-10-11): applied at the author's request; before that the
# TOA pair was used as A_b (a 1.4-2.2 % understatement of |K_SW|).
APPLY_ABOVE_LAYER_RAYLEIGH = True
O3_PROFILE_B_KM = 20.0
O3_PROFILE_C_KM = 5.0
N_Z_ABOVE = 80


def o3_fraction_above(z_km: np.ndarray) -> np.ndarray:
    """Ozone column above z as a fraction of the column above Z_LAYER_KM
    (Lacis & Hansen 1974 shape)."""
    return ((1.0 + np.exp((Z_LAYER_KM - O3_PROFILE_B_KM) / O3_PROFILE_C_KM))
            / (1.0 + np.exp((np.asarray(z_km) - O3_PROFILE_B_KM) / O3_PROFILE_C_KM)))


def above_layer_rayleigh(mu_c: np.ndarray, W: np.ndarray, o3_du: float = O3_DU,
                         o3_scatter_frac: float | None = None,
                         z_layer_km: float = Z_LAYER_KM) -> tuple[np.ndarray, float]:
    """Solar-weighted reflectance of the Rayleigh column above the layer.

    Returns (r_above(lat), rbar_above): r_above is the insolation-weighted
    direct-beam reflectance for the mu-histogram W (the albedo increment
    the column adds at TOA over a black scene), rbar_above the diffuse
    reflectance.  o3_scatter_frac: None -> ozone above the scattering
    altitude from the profile shape (central); 0.0 -> no attenuation
    (upper bound); 1.0 -> the full above-layer column (lower bound)."""
    lam = np.geomspace(0.25e-6, 4.0e-6, srfgeo.N_LAM_GEO)
    s_l = ext2alb.solar_spectrum(lam)
    tau_tot = rayleigh_tau(lam)
    beta_R = np.interp(mu_c, srfgeo.MU0_GRID, _BETA_R)
    mu_s = np.clip(mu_c, 0.02, None)
    sig_o3 = np.nan_to_num(xsec_ozone_serdyuchenko(lam), nan=0.0)
    tau_o3 = sig_o3 * o3_du * DU_M2 * O3_ABOVE_FRAC          # column above the layer
    z = np.linspace(z_layer_km, z_layer_km + 8.0 * H_RAYLEIGH_KM, N_Z_ABOVE)
    w_z = np.exp(-z / H_RAYLEIGH_KM) / H_RAYLEIGH_KM           # d(tau/tau_tot)/dz
    frac = (o3_fraction_above(z) if o3_scatter_frac is None
            else np.full_like(z, float(o3_scatter_frac)))
    t_o3 = np.exp(-tau_o3[None, None, :] * frac[None, :, None]
                  * (1.0 / mu_s[:, None, None] + 2.0))        # (bins, z, lam)
    col = np.trapezoid(w_z[None, :, None] * t_o3, z, axis=1)    # (bins, lam): attenuated above-layer fraction
    r_mu_lam = 1.0 - np.exp(-beta_R[:, None] * tau_tot[None, :] * col / mu_s[:, None])
    r_mu = np.trapezoid(s_l[None, :] * r_mu_lam, lam, axis=1)  # (bins,)
    ins = W @ mu_c
    lit = ins > 1e-6
    r_above = np.where(lit, (W @ (mu_c * r_mu)) / np.where(lit, ins, 1.0), 0.0)
    f_above = float(np.exp(-z_layer_km / H_RAYLEIGH_KM))
    rbar = float(np.trapezoid(s_l * (1.0 - np.exp(-tau_tot * f_above)), lam))
    return r_above, rbar


def below_layer_albedo(A_toa, r_above, rbar_above):
    """Invert the adding relation for a conservative thin layer,
        A_TOA = r + A_b (1 - r)(1 - rbar) / (1 - A_b rbar)
    (direct reflectance r on the way down, diffuse rbar on the way up and
    for the multiple reflections; A_TOA = 1 for A_b = 1), for A_b.
    NaN-safe, broadcasting."""
    X = np.asarray(A_toa) - r_above
    return X / ((1.0 - r_above) * (1.0 - rbar_above) + X * rbar_above)


def load_ceres_albedos(below_layer: bool | None = None) -> dict:
    """Monthly zonal CERES albedo pair.  With below_layer (default: the
    module flag APPLY_ABOVE_LAYER_RAYLEIGH) the pair is converted to the
    below-layer albedo; the TOA pair is returned alongside as *_toa."""
    d = nc.Dataset(CERES_PATH)
    lat = d.variables["lat"][:].filled(np.nan)
    sw_all = d.variables["toa_sw_all_mon"][:].filled(np.nan)
    sw_clr = d.variables["toa_sw_clr_c_mon"][:].filled(np.nan)
    sol = d.variables["solar_mon"][:].filled(np.nan)
    d.close()
    ok = lambda x: np.where((x >= 0.0) & (x < 2000.0), x, np.nan)
    sw_all, sw_clr, sol = ok(sw_all), ok(sw_clr), ok(sol)

    cal_month = (np.arange(sw_all.shape[0]) + (START_MONTH - 1)) % 12
    A_all = np.full((12, len(lat)), np.nan)
    A_clr = np.full((12, len(lat)), np.nan)
    for m in range(12):
        sel = cal_month == m
        with np.errstate(invalid="ignore"):
            den = np.nansum(np.nansum(sol[sel], axis=0), axis=-1)
            n_cells = np.sum(np.isfinite(sol[sel]), axis=(0, -1))
            lit = den > SOLAR_MIN_W_M2 * np.maximum(n_cells, 1)
            for A, sw in ((A_all, sw_all), (A_clr, sw_clr)):
                num = np.nansum(np.nansum(sw[sel], axis=0), axis=-1)
                A[m] = np.where(lit, num / np.where(lit, den, 1.0), np.nan)
    out = dict(lat=lat, A_all=A_all.copy(), A_clr=A_clr.copy(),
               A_all_toa=A_all, A_clr_toa=A_clr, below_layer=False)
    if below_layer is None:
        below_layer = APPLY_ABOVE_LAYER_RAYLEIGH
    if below_layer:
        geom = month_geometry(lat)
        r_above = np.zeros_like(A_all)
        rbar = 0.0
        for m, tag in enumerate(MONTHS):
            mu_c, W = geom[tag]
            r_above[m], rbar = above_layer_rayleigh(mu_c, W)
            out["A_all"][m] = below_layer_albedo(A_all[m], r_above[m], rbar)
            out["A_clr"][m] = below_layer_albedo(A_clr[m], r_above[m], rbar)
        out.update(r_above=r_above, rbar_above=rbar, below_layer=True)
    return out


# ---------------------------------------------------------------------------
# Rayleigh + O3 spectral ingredients
# ---------------------------------------------------------------------------

def rayleigh_tau(lam_m: np.ndarray) -> np.ndarray:
    lam_um = lam_m * 1e6
    return (0.008569 * lam_um ** -4
            * (1.0 + 0.0113 * lam_um ** -2 + 0.00013 * lam_um ** -4))


def rayleigh_beta_mu0() -> np.ndarray:
    """beta_R(mu0) for the Rayleigh phase function P = 3/4 (1 + cos^2),
    same double quadrature as srfgeo.beta_of_mu0."""
    mu_q = np.linspace(0.0, 1.0, 161)
    phi_q = np.linspace(0.0, np.pi, 161)
    smu = np.sqrt(1.0 - mu_q ** 2)
    beta = np.empty(len(srfgeo.MU0_GRID))
    for a, m0 in enumerate(srfgeo.MU0_GRID):
        sm0 = np.sqrt(1.0 - m0 ** 2)
        cos_t = -mu_q[:, None] * m0 + smu[:, None] * sm0 * np.cos(phi_q)
        P = 0.75 * (1.0 + cos_t ** 2)
        inner = np.trapezoid(P, phi_q, axis=1) / np.pi
        beta[a] = 0.5 * np.trapezoid(inner, mu_q)
    return beta


# ---------------------------------------------------------------------------
# Spectral-scene SRF per unit tau_meas
# ---------------------------------------------------------------------------

def above_layer_top(lam: np.ndarray, o3_du: float = O3_DU, z_layer_km: float = Z_LAYER_KM) -> dict | None:
    """the above-layer column terms of the kernel (round 33): the Rayleigh optical depth
    above the layer, the ozone above it (O3_ABOVE_FRAC of the column) and the ozone
    below it (the rest); None when the module flag is off."""
    if not ABOVE_LAYER_COLUMN:
        return None
    sig_o3 = np.nan_to_num(xsec_ozone_serdyuchenko(lam), nan=0.0)
    tau_above = rayleigh_tau(lam) * np.exp(-z_layer_km / H_RAYLEIGH_KM)
    return ak.above_layer_top(lam, tau_above, sig_o3 * o3_du * DU_M2 * O3_ABOVE_FRAC,
                              sig_o3 * o3_du * DU_M2 * (1.0 - O3_ABOVE_FRAC))


def ozone_scene_transmission(lam: np.ndarray, mu_s: np.ndarray, o3_du: float = O3_DU) -> np.ndarray:
    """two-way transmission of the whole ozone column for light incident at mu_s and reflected
    diffusely, (..., n_lam): what the scene solves see of the ozone (round 33)."""
    sig_o3 = np.nan_to_num(xsec_ozone_serdyuchenko(lam), nan=0.0)
    return np.exp(-sig_o3 * o3_du * DU_M2 * (1.0 / np.asarray(mu_s, float)[..., None] + gasabs.D_DIFFUSE))


def material_tables(material: str, rmed_nm: float, sigma: float) -> dict:
    ens = srfgeo.ensemble_phase(material, rmed_nm, sigma)
    cmat = ext2alb.cache_material(material)          # round 41: the cache names carry the optics convention
    tag = f"specscene_beta_mu_{cmat}_r{rmed_nm:.0f}_s{sigma:.2f}"
    cache = ext2alb.CACHE_DIR / f"{tag}.npz"
    if cache.exists():
        beta_mu = np.load(cache)["beta_mu"]
    else:
        beta_mu = srfgeo.beta_of_mu0(ens)
        np.savez_compressed(cache, beta_mu=beta_mu)
    lam = ens["lam_m"]
    s_l = ext2alb.solar_spectrum(lam)                                         # round 33: the measured solar spectrum
    k_ratio = ens["k_ext"] / np.interp(ANCHOR_NM * 1e-9, lam, ens["k_ext"])
    kernel = ak.Kernel(ens, f"{cmat}_r{rmed_nm:.0f}_s{sigma:.2f}", top=above_layer_top(lam))   # round 25: adding-kernel tables; round 33: with the above-layer column
    return dict(ens=ens, beta_mu=beta_mu, lam=lam, ktag=f"{cmat}_r{rmed_nm:.0f}_s{sigma:.2f}",
                spec_w=s_l * ens["omega"] * k_ratio, s_k=s_l * k_ratio, kernel=kernel, kernels={})


def kernel_for(tab: dict, o3_du: float | None = O3_DU, z_layer_km: float = Z_LAYER_KM):
    """the adding kernel with the above-layer column of the given ozone column and layer
    height (round 33b: the ozone-off and the sensitivity variants change the kernel's column
    too, not only the scene solves); None ozone = the slab without ozone.  Cached per table."""
    K0 = tab["kernel"]
    if K0.top is None:
        return K0
    key = (None if o3_du is None else round(float(o3_du), 1), round(float(z_layer_km), 2))
    if key == (round(float(O3_DU), 1), round(float(Z_LAYER_KM), 2)):
        return K0
    if key not in tab["kernels"]:
        tab["kernels"][key] = ak.Kernel(tab["ens"], tab["ktag"], top=above_layer_top(tab["lam"], 0.0 if o3_du is None else o3_du, z_layer_km))
    return tab["kernels"][key]


def month_geometry(lat: np.ndarray) -> dict:
    """mu-weight histograms and per-bin quantities for all 12 months."""
    out = {}
    for tag in MONTHS:
        mu_c, W = srfgeo.mu_weights(lat, tag)
        out[tag] = (mu_c, W)
    return out


def srf_month(tab: dict, mu_c: np.ndarray, W: np.ndarray,
              A_bb: np.ndarray, scene: str,
              A_clr_bb: np.ndarray | None = None,
              z_layer_km: float = Z_LAYER_KM,
              o3_du: float | None = O3_DU,
              a_cld: float = A_CLD_GREY,
              aux: dict | None = None,
              cloud_mode: str = "solve_rc",
              diag: dict | None = None,
              state_average: bool | None = None,
              kernel: str | None = None,
              cloud_form: str | None = None,
              cloud_spread: str | None = None,
              gas: bool | str | None = None,
              tau_layer: float | None = None) -> np.ndarray:
    """SRF per unit tau_meas for one month.

    scene: 'broadband'                A_lambda = A_bb (the current chain)
           'spectral_clear'           Rayleigh A_lambda matched to A_bb
           'spectral_flatcloud'       clear spectral + flat lift to A_bb
                                      (requires A_clr_bb)
           'spectral_twocomp'         f*A_cld + (1-f)*A_clr_lambda
           'spectral_raycloud'        f*A_clr_lambda(a_cld) + (1-f)*A_clr_lambda(a_s)
                                      (cloud at the surface; central until round 10)
           'spectral_obs'             observed inputs (round 11): spectral
                                      surface LER (aux['ler'], scaled to
                                      reproduce A_clr_bb), cloud layer at the
                                      observed pressure aux['p_cld'] with the
                                      Rayleigh column split above/below it;
                                      cloud_mode 'solve_rc': cloud fraction
                                      aux['f_cld'] observed, cloud reflectance
                                      solved to reproduce A_bb (central);
                                      'fixed_ac': reflectance a_cld, fraction
                                      solved (bracket).  aux['ler'] None ->
                                      gray surface (isolates the cloud change).
    o3_du: None disables the above-layer O3 attenuation.
    diag: optional dict, filled with the solved surface scale / cloud
          reflectance of the 'spectral_obs' form.
    gas:  'spectral_obs' only -- water-vapour and mixed-gas absorption below
          the layer (round 32; default the module flag GAS_ABSORPTION):
          True darkens the reflectors in the albedo solves and in the kernel,
          'kernel_only' in the kernel alone (the scene solved without gas);
          needs aux['lat'] and aux['month'] (aux_month provides them).
    tau_layer: 'spectral_obs' with the adding kernel only (round 49) -- the layer's optical depth at
          the anchor; when given, the in-layer saturation factor f_sat(u) = (1 - e^-u)/u,
          u = tau omega beta(mu0)/mu0 per solar-zenith bin and wavelength, multiplies the kernel
          (the finite-depth form that the layer-imprint iteration of paper2_layer_imprint.py uses).
          None (default): the linear kernel, the product as before.
    state_average: 'spectral_obs' only -- evaluate the forcing as the
          cloud-fraction-weighted average over the clear and cloudy states
          (default: the module flag CLOUD_STATE_AVERAGE) instead of at the
          cloud-fraction-mean albedo.
    """
    if state_average is None:
        state_average = CLOUD_STATE_AVERAGE
    if kernel is None:
        kernel = KERNEL
    if cloud_form is None:
        cloud_form = CLOUD_FORM
    if cloud_form == "scattering" and kernel != "adding":
        cloud_form = "lambertian"                       # the Eq.-3 bracket has no angular cloud
    if cloud_spread is None:
        cloud_spread = CLOUD_SPREAD
    if aux is None or aux.get("t_cld") is None:
        cloud_spread = "single"
    if gas is None:
        gas = GAS_ABSORPTION
    lam, spec_w = tab["lam"], tab["spec_w"]
    bbar = tab["ens"]["beta_bar"]
    B = np.array([np.interp(mu_c, srfgeo.MU0_GRID, tab["beta_mu"][:, j])
                  for j in range(len(lam))])            # (lam, bins)

    A_bb = np.nan_to_num(A_bb, nan=0.0)
    mean_mu = W @ mu_c

    if scene == "broadband":
        integ = (spec_w[None, :]
                 * ((W @ B.T) - 2.0 * A_bb[:, None] * bbar[None, :]
                    * mean_mu[:, None]))
        return -S0 * (1.0 - A_bb) * np.trapezoid(integ, lam, axis=1)

    # --- spectral scenes ---
    A_match = A_bb if scene == "spectral_clear" else np.nan_to_num(
        A_clr_bb, nan=0.0)
    f_below = 1.0 - np.exp(-z_layer_km / H_RAYLEIGH_KM)
    tau_rb = rayleigh_tau(lam) * f_below                # (lam,)
    beta_R = np.interp(mu_c, srfgeo.MU0_GRID, _BETA_R)  # (bins,)
    mu_s = np.clip(mu_c, 0.02, None)
    if RAYLEIGH_EXACT:
        r_ray = rx.plane_albedo(mu_s[:, None], tau_rb[None, :])      # (bins, lam)
        rbar_ray = rx.spherical_albedo(tau_rb)                        # (lam,)
    else:
        r_ray = 1.0 - np.exp(-beta_R[:, None] * tau_rb[None, :]
                             / mu_s[:, None])           # (bins, lam)
        rbar_ray = 1.0 - np.exp(-tau_rb)                # (lam,)

    def clear_albedo(A_s):                              # (lat,) -> (lat,b,l)
        As = A_s[:, None, None]
        return (r_ray[None] + As * (1.0 - r_ray[None])
                * (1.0 - rbar_ray[None, None, :])
                / (1.0 - As * rbar_ray[None, None, :]))

    # bisect A_s so the daily insolation-weighted broadband albedo of the
    # clear spectral scene equals the CERES clear-sky albedo
    s_only = ext2alb.solar_spectrum(lam)
    # round 33: with the above-layer column in the kernel, the scene solves see the two-way
    # transmission of the whole ozone column (the observed albedo contains it), as they see the gases
    # round 33b: the solves are a property of the scene, so every form on the observed scene (the adding kernel and the
    # Eq.-3 bracket alike) sees the ozone; the legacy forms keep their ozone-free solves
    top_on = ABOVE_LAYER_COLUMN and SOLVE_O3 and scene == "spectral_obs" and o3_du is not None
    t_sc = ozone_scene_transmission(lam, mu_s, o3_du)[None] if top_on else 1.0    # (1, bins, lam)
    Wmu = W * mu_c[None, :]                             # (lat, bins)
    target = A_match * mean_mu
    lit = mean_mu > 1e-4

    def broadband(A_l):                                 # (lat,bins,lam) -> (lat,) insolation-weighted
        return np.trapezoid(s_only[None, :] * np.einsum("nb,nbl->nl", Wmu, A_l), lam, axis=1)

    if scene == "spectral_obs":
        # ---- observed scene: spectral surface + cloud layer at its pressure ----
        n = len(A_bb)
        L = None if (aux is None or aux.get("ler") is None) else np.asarray(aux["ler"], dtype=float)
        if L is None:
            L = np.ones((n, len(lam)))
        else:
            miss = ~np.all(np.isfinite(L), axis=-1)
            L = np.where(miss[:, None], 1.0, np.nan_to_num(L, nan=0.0))   # gray fallback where no LER
        L = np.clip(L, 0.0, LER_MAX)
        Lmax = np.maximum(L.max(axis=-1), 1e-3)

        # round 32: gas absorption below the layer (D_s for the surface, D_c for the cloud)
        D_s = D_c = None; W_col = W_above = None
        if gas:
            if aux is None or aux.get("lat") is None or aux.get("month") is None:
                raise ValueError("gas absorption needs aux['lat'] and aux['month'] (see aux_month)")
            p_c0 = np.nan_to_num(np.asarray(aux["p_cld"], dtype=float), nan=P_SURF_HPA) if aux.get("p_cld") is not None else np.full(n, P_SURF_HPA)
            W_col, W_above = h2o_climatology().columns(np.asarray(aux["lat"], dtype=float), int(aux["month"]), p_c0)
            Gt = gas_table(lam, s_only)
            D_s = Gt.darkening(mu_s[None, :], W_col[:, None], 1.0)                                    # (lat, bins, lam)
            D_c = Gt.darkening(mu_s[None, :], W_above[:, None], (p_c0 / P_SURF_HPA)[:, None])
        solve_gas = gas is True                         # 'kernel_only': the scene is solved without the gas

        def clear_spec(c):                              # c (lat,) -> (lat,bins,lam)
            As = np.clip(c[:, None, None] * L[:, None, :], 0.0, LER_MAX)
            A_ = (r_ray[None] + As * (1.0 - r_ray[None]) * (1.0 - rbar_ray[None, None, :])
                  / (1.0 - As * rbar_ray[None, None, :]))
            return t_sc * (A_ if not solve_gas else r_ray[None] + D_s * (A_ - r_ray[None]))

        lo, hi = np.zeros(n), LER_MAX / Lmax
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            low = broadband(clear_spec(mid)) < target
            lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
        c_s = np.where(lit, 0.5 * (lo + hi), 0.0)
        A_clr_lam = clear_spec(c_s)
        As_lam = np.clip(c_s[:, None] * L, 0.0, LER_MAX)       # (lat, lam)

        # cloud layer at pressure p_cld: Rayleigh above it (direct + diffuse
        # thin-layer forms) over a gray Lambertian cloud of reflectance r_c,
        # itself over the Rayleigh column below the cloud + the surface
        # (diffuse-incidence albedo A3), adding relations throughout
        f_below = 1.0 - np.exp(-z_layer_km / H_RAYLEIGH_KM)
        p_c = np.asarray(aux["p_cld"], dtype=float) if aux is not None else np.full(n, P_SURF_HPA)
        frac_ab = np.clip((p_c / P_SURF_HPA - np.exp(-z_layer_km / H_RAYLEIGH_KM)) / f_below, 0.0, 1.0)
        tau_ab = tau_rb[None, :] * frac_ab[:, None]            # (lat, lam) Rayleigh above the cloud
        tau_be = tau_rb[None, :] - tau_ab
        if RAYLEIGH_EXACT:
            r1 = rx.plane_albedo(mu_s[None, :, None], tau_ab[:, None, :])      # (lat,bins,lam)
            rbar1 = rx.spherical_albedo(tau_ab)[:, None, :]
            rbar3 = rx.spherical_albedo(tau_be)                                # (lat, lam)
        else:
            r1 = 1.0 - np.exp(-beta_R[None, :, None] * tau_ab[:, None, :] / mu_s[None, :, None])
            rbar1 = (1.0 - np.exp(-tau_ab))[:, None, :]
            rbar3 = 1.0 - np.exp(-tau_be)
        A3 = rbar3 + As_lam * (1.0 - rbar3) ** 2 / (1.0 - As_lam * rbar3)

        def cloudy_spec(rc):                            # rc (lat,) -> (lat,bins,lam)
            rc2 = rc[:, None]
            A23 = rc2 + (1.0 - rc2) ** 2 * A3 / (1.0 - rc2 * A3)
            A23 = A23[:, None, :]
            A_ = r1 + (1.0 - r1) * (1.0 - rbar1) * A23 / (1.0 - A23 * rbar1)
            return t_sc * (A_ if not solve_gas else r1 + D_c * (A_ - r1))

        A_all_target = A_bb * mean_mu
        # round 27: the scattering cloud of solved optical depth (tables of the
        # adding kernel); the cloud's spherical albedo is kept as r_c for the record
        scattering = cloud_form == "scattering"
        K = tab.get("kernel")
        tau_c = None
        sigma_c = None; n_fallback = 0
        z_q, w_q = lognormal_nodes()

        def cloudy_spec_sc(tc):                         # tc (lat,) -> (lat,bins,lam)
            A_ = K.cloud_albedo(mu_c, tc, tau_rb[None, :], frac_ab, As_lam)
            return t_sc * (A_ if not solve_gas else r1 + D_c * (A_ - r1))

        if cloud_mode == "solve_rc":
            f = np.clip(np.asarray(aux["f_cld"], dtype=float), 0.0, 1.0) if aux is not None else np.full(n, 0.67)
            f = np.nan_to_num(f, nan=0.0)
            if scattering:
                lo, hi = np.full(n, np.log(ak.TAU_C_GRID[0])), np.full(n, np.log(ak.TAU_C_GRID[-1]))
                for _ in range(26):
                    mid = 0.5 * (lo + hi)
                    tot = (1.0 - f)[:, None, None] * A_clr_lam + f[:, None, None] * cloudy_spec_sc(np.exp(mid))
                    low = broadband(tot) < A_all_target
                    lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
                tau_c = np.where(lit & (f > 1e-3), np.exp(0.5 * (lo + hi)), TAU_C_FALLBACK)
                if cloud_spread == "lognormal":
                    # round 28: the mean is the MODIS daytime optical depth, the log-spread is solved;
                    # where even the uniform cloud at that depth is too dark the single solved depth stays (fallback)
                    t_obs = np.clip(np.nan_to_num(np.asarray(aux["t_cld"], dtype=float), nan=TAU_C_FALLBACK),
                                    ak.TAU_C_GRID[0], ak.TAU_C_GRID[-1])
                    active = lit & (f > 1e-3)
                    fallback = active & (tau_c > t_obs)
                    n_fallback = int(fallback.sum())
                    t_mean = np.where(fallback, tau_c, t_obs)

                    def cloudy_spec_dist(sig):          # (lat,) -> (lat,bins,lam): quadrature over the lognormal
                        nodes = lognormal_tau_nodes(t_mean, sig, z_q)
                        return sum(w_q[i] * cloudy_spec_sc(nodes[:, i]) for i in range(len(w_q)))

                    lo, hi = np.zeros(n), np.full(n, SIGMA_MAX)
                    for _ in range(18):
                        mid = 0.5 * (lo + hi)
                        tot = (1.0 - f)[:, None, None] * A_clr_lam + f[:, None, None] * cloudy_spec_dist(mid)
                        bright = broadband(tot) > A_all_target        # too bright: more spread
                        lo, hi = np.where(bright, mid, lo), np.where(bright, hi, mid)
                    sigma_c = np.where(active & ~fallback, 0.5 * (lo + hi), 0.0)
                    tau_nodes = lognormal_tau_nodes(t_mean, sigma_c, z_q)
                    tau_c = t_mean
                    r_c = sum(w_q[i] * ak.cloud_spherical_albedo(tau_nodes[:, i]) for i in range(len(w_q)))
                    A_cld_lam = cloudy_spec_dist(sigma_c)
                else:
                    r_c = ak.cloud_spherical_albedo(tau_c)
                    A_cld_lam = cloudy_spec_sc(tau_c)
            else:
                lo, hi = np.zeros(n), np.full(n, LER_MAX)
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    tot = (1.0 - f)[:, None, None] * A_clr_lam + f[:, None, None] * cloudy_spec(mid)
                    low = broadband(tot) < A_all_target
                    lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
                r_c = np.where(lit & (f > 1e-3), 0.5 * (lo + hi), a_cld)
                A_cld_lam = cloudy_spec(r_c)
            A_lam = (1.0 - f)[:, None, None] * A_clr_lam + f[:, None, None] * A_cld_lam
        elif cloud_mode in ("fixed_ac", "obs_tau"):
            # the bracket: the cloud's optical depth held (at the value whose spherical albedo
            # is a_cld, or at the MODIS daytime cloud optical depth of the cell, 'obs_tau',
            # round 27) and the cloud fraction solved to the all-sky albedo instead
            if cloud_mode == "obs_tau":
                if not scattering:
                    raise ValueError("cloud_mode 'obs_tau' needs the scattering cloud")
                tau_c = np.clip(np.nan_to_num(np.asarray(aux["t_cld"], dtype=float), nan=TAU_C_FALLBACK),
                                ak.TAU_C_GRID[0], ak.TAU_C_GRID[-1])
                A_cld_lam = cloudy_spec_sc(tau_c)
            elif scattering:
                tau_c = np.full(n, float(ak.tau_c_of_spherical_albedo(a_cld)))
                A_cld_lam = cloudy_spec_sc(tau_c)
            else:
                A_cld_lam = cloudy_spec(np.full(n, a_cld))
            A_cld_bb = broadband(A_cld_lam) / np.where(lit, mean_mu, 1.0)
            f = np.clip((A_bb - A_match) / np.maximum(A_cld_bb - A_match, 0.05), 0.0, 1.0)
            r_c = ak.cloud_spherical_albedo(tau_c) if scattering else np.full(n, a_cld)
            A_lam = f[:, None, None] * A_cld_lam + (1.0 - f)[:, None, None] * A_clr_lam
        else:
            raise ValueError(cloud_mode)
        if diag is not None:
            diag.update(c_scale=c_s, r_cloud=r_c, f_cloud=f, frac_rayleigh_above_cloud=frac_ab,
                        A_clr_pred_unscaled=broadband(clear_spec(np.ones(n))) / np.where(lit, mean_mu, 1.0),
                        A_rayleigh_only=broadband(clear_spec(np.zeros(n))) / np.where(lit, mean_mu, 1.0),
                        A_clr_lam=A_clr_lam, A_cld_lam=A_cld_lam, r_ray=r_ray, mean_mu=mean_mu,
                        tau_cloud=tau_c, cloud_form=cloud_form, sigma_cloud=sigma_c, n_fallback=n_fallback,
                        cloud_spread=(cloud_spread if (scattering and cloud_mode == "solve_rc") else "single"),
                        A_clr_fit=broadband(A_clr_lam) / np.where(lit, mean_mu, 1.0),
                        A_all_fit=broadband(A_lam) / np.where(lit, mean_mu, 1.0),
                        A_lam=A_lam, lam=lam, gas=gas, W_h2o=W_col, W_h2o_above_cloud=W_above)
    else:
        lo = np.zeros(len(A_bb))
        hi = np.full(len(A_bb), 0.97)
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            low = broadband(clear_albedo(mid)) < target
            lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
        A_s = np.where(lit, 0.5 * (lo + hi), 0.0)
        A_lam = clear_albedo(A_s)                           # (lat, bins, lam)

    if scene == "spectral_obs":
        pass
    elif scene == "spectral_flatcloud":
        dA = np.clip(A_bb - A_match, 0.0, None)
        A_lam = np.clip(A_lam + dA[:, None, None], 0.0, 0.98)
    elif scene == "spectral_twocomp":
        f = np.clip((A_bb - A_match)
                    / np.maximum(a_cld - A_match, 0.05), 0.0, 1.0)
        A_lam = (f[:, None, None] * a_cld
                 + (1.0 - f[:, None, None]) * A_lam)
    elif scene == "spectral_raycloud":
        # cloudy component = full below-layer Rayleigh over a grey cloud
        # top (clouds sit low; most of the Rayleigh column is above them)
        A_cld_lam = clear_albedo(np.full(len(A_bb), a_cld))
        A_cld_bb = np.trapezoid(
            s_only[None, :] * np.einsum("nb,nbl->nl", Wmu, A_cld_lam),
            lam, axis=1) / np.where(lit, mean_mu, 1.0)
        f = np.clip((A_bb - A_match)
                    / np.maximum(A_cld_bb - A_match, 0.05), 0.0, 1.0)
        A_lam = (f[:, None, None] * A_cld_lam
                 + (1.0 - f[:, None, None]) * A_lam)

    if o3_du is not None:
        sig_o3 = np.nan_to_num(xsec_ozone_serdyuchenko(lam), nan=0.0)
        tau_o3 = sig_o3 * o3_du * DU_M2 * O3_ABOVE_FRAC
        t_o3 = np.exp(-tau_o3[None, None, :]
                      * (1.0 / mu_s[None, :, None] + 2.0))
    else:
        t_o3 = 1.0

    # SRF = -S0 sum_b W_b int s w k t_o3 (1-A_l)[beta_l(mu_b)
    #                                          - 2 A_l bbar_l mu_b] dl
    def integral(A_l):
        bracket = (B.T[None, :, :] - 2.0 * A_l * bbar[None, None, :]
                   * mu_c[None, :, None])
        integ_bl = t_o3 * (1.0 - A_l) * bracket         # (lat, bins, lam)
        integ_l = np.einsum("nb,nbl->nl", W, integ_bl)
        return -S0 * np.trapezoid(spec_w[None, :] * integ_l, lam, axis=1)

    if scene == "spectral_obs" and kernel == "adding":
        # round 25: the adding kernel per state.  Clear state: the below-layer
        # Rayleigh column over the spectral surface As_lam; cloudy state: the
        # above-cloud column over the Lambertian cloud-plus-below reflector A23
        # (App. A2).  dR per unit layer optical depth at (lat, mu bin, lam);
        # SRF = -S0 sum_m W mu_m int s k t_o3 dR dlambda.
        K = kernel_for(tab, o3_du, z_layer_km)                                               # round 33b
        A23 = r_c[:, None] + (1.0 - r_c[:, None]) ** 2 * A3 / (1.0 - r_c[:, None] * A3)     # (lat, lam)
        dR_clr = K.delta_R(mu_c, np.broadcast_to(tau_rb, As_lam.shape), As_lam)              # (lat, bins, lam)
        if scattering and sigma_c is not None:
            dR_cld = sum(w_q[i] * K.delta_R_cloud(mu_c, tau_nodes[:, i], tau_rb[None, :], frac_ab, As_lam)
                         for i in range(len(w_q)))
        elif scattering:
            dR_cld = K.delta_R_cloud(mu_c, tau_c, tau_rb[None, :], frac_ab, As_lam)
        else:
            dR_cld = K.delta_R(mu_c, tau_ab, A23)
        if gas:
            # round 32: dR_gas = dR_black + D (dR - dR_black), the stack with a black reflector under its Rayleigh
            dR0 = K.delta_R(mu_c, np.broadcast_to(tau_rb, As_lam.shape), np.zeros_like(As_lam))
            dR_clr = dR0 + D_s * (dR_clr - dR0)
            dR0 = K.delta_R(mu_c, tau_ab, np.zeros_like(tau_ab))
            dR_cld = dR0 + D_c * (dR_cld - dR0)

        # round 33: with the above-layer column inside the kernel the beam is attenuated to the layer by
        # K.t_down (the escape and the ozone below the layer are in the tables); the (1/mu0 + 2) factor otherwise
        t_k = K.t_down(mu_c)[None] if K.top is not None else t_o3
        if tau_layer is not None:                                        # round 49: the in-layer saturation, per bin and wavelength
            w_ok = np.divide(spec_w, s_only, out=np.zeros_like(spec_w), where=s_only > 0)       # omega k(lambda)/k(anchor)
            u_sat = np.clip(float(tau_layer) * w_ok[None, :] * B.T / mu_s[:, None], 1e-12, None)   # (bins, lam)
            f_sat_bl = (-np.expm1(-u_sat) / u_sat)[None]
            dR_clr = dR_clr * f_sat_bl; dR_cld = dR_cld * f_sat_bl

        def integral_k(dR):
            integ_l = np.einsum("nb,b,nbl->nl", W, mu_c, t_k * dR) if np.ndim(t_k) else np.einsum("nb,b,nbl->nl", W, mu_c, dR)
            return -S0 * np.trapezoid(tab["s_k"][None, :] * integ_l, lam, axis=1)

        srf_clr, srf_cld = integral_k(dR_clr), integral_k(dR_cld)
        srf = (1.0 - f) * srf_clr + f * srf_cld
        if diag is not None:
            diag.update(srf_state_average=srf, srf_clear_state=srf_clr, srf_cloudy_state=srf_cld,
                        srf_eq3_mean_albedo=integral(A_lam), A23=A23, kernel="adding", cloud_form=cloud_form)
        return srf
    if scene == "spectral_obs" and state_average:
        # cloud-state average: the forcing of each state, weighted by the
        # cloud fraction (the mean-albedo value is in diag['srf_mean_albedo'])
        srf_clr = integral(A_clr_lam)
        srf_cld = integral(A_cld_lam)
        srf = (1.0 - f) * srf_clr + f * srf_cld
        if diag is not None:
            diag.update(srf_mean_albedo=integral(A_lam), srf_state_average=srf,
                        srf_clear_state=srf_clr, srf_cloudy_state=srf_cld)
        return srf
    return integral(A_lam)


def annual_srf(tab, geom, A12, scene, A_clr12=None, aux=None, **kw) -> np.ndarray:
    """Annual mean of the monthly SRF per unit tau; aux (from load_scene_aux)
    is sliced month by month for the 'spectral_obs' form."""
    months = []
    for m, tag in enumerate(MONTHS):
        mu_c, W = geom[tag]
        A_clr = None if A_clr12 is None else A_clr12[m]
        aux_m = None if aux is None else aux_month(aux, m)
        months.append(srf_month(tab, mu_c, W, A12[m], scene, A_clr, aux=aux_m, **kw))
    return np.mean(months, axis=0)


def gmean(lat: np.ndarray, y: np.ndarray) -> float:
    w = np.cos(np.deg2rad(lat))
    return float(np.sum(y * w) / np.sum(w))


# ---------------------------------------------------------------------------

_BETA_R = rayleigh_beta_mu0()


def main() -> None:
    global RAYLEIGH_EXACT
    FIG_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)

    print("CERES zonal monthly albedos (all-sky + clear-sky) ...")
    c = load_ceres_albedos()
    lat = c["lat"]
    A_all, A_clr = c["A_all"], c["A_clr"]

    aux = load_scene_aux()                       # MODIS cloud layer + TEMIS spectral surface (zonal)
    aux_gray = dict(aux, ler=np.full_like(aux["ler"], np.nan))        # gray surface, observed clouds
    aux_surf = dict(aux, p_cld=np.full_like(aux["p_cld"], P_SURF_HPA))  # observed surface, cloud at the surface
    print("Ensembles + beta(mu0) tables ...")
    r0, s0 = srfgeo.NOMINAL_RMED_NM, srfgeo.NOMINAL_SIGMA
    tabs = {m: material_tables(m, r0, s0) for m in ext2alb.SAI_MATERIALS}
    tabs["silica_N8"] = material_tables("silica", r0 * 8.0 ** (1 / 3), 1.45)
    geom = month_geometry(lat)

    results, csv_cols = {}, {"lat": lat}
    summary: dict = {"central_form": SCENE_CENTRAL, "rayleigh_exact": bool(RAYLEIGH_EXACT),
                     "cloud_state_average": bool(CLOUD_STATE_AVERAGE), "kernel": KERNEL,
                     "ler_variant": LER_VARIANT, "swir_extension": SWIR_EXTENSION,
                     "note": "C = global SRF(spectral scene)/SRF(broadband albedo); central: observed scene (round 11: "
                             "exact Rayleigh, MODIS cloud layer at its pressure with observed fraction, TEMIS spectral surface LER); "
                             "legacy forms: ray-cloud (central until round 10), flat lift, grey two-component"}
    for name, tab in tabs.items():
        print(f"--- {name} ---")
        srf_bb = annual_srf(tab, geom, A_all, "broadband")
        srf_flat = annual_srf(tab, geom, A_all, "spectral_flatcloud",
                              A_clr12=A_clr)
        srf_2c = annual_srf(tab, geom, A_all, "spectral_twocomp",
                            A_clr12=A_clr)
        srf_rc = annual_srf(tab, geom, A_all, "spectral_raycloud",
                            A_clr12=A_clr)
        srf_flat_no3 = annual_srf(tab, geom, A_all, "spectral_flatcloud",
                                  A_clr12=A_clr, o3_du=None)
        srf_rc_no3 = annual_srf(tab, geom, A_all, "spectral_raycloud",
                                A_clr12=A_clr, o3_du=None)
        srf_bb_clr = annual_srf(tab, geom, A_clr, "broadband")
        srf_sp_clr = annual_srf(tab, geom, A_clr, "spectral_clear")
        srf_obs = annual_srf(tab, geom, A_all, "spectral_obs", A_clr12=A_clr, aux=aux)
        srf_obs_gray = annual_srf(tab, geom, A_all, "spectral_obs", A_clr12=A_clr, aux=aux_gray)
        srf_obs_fix = annual_srf(tab, geom, A_all, "spectral_obs", A_clr12=A_clr, aux=aux, cloud_mode="fixed_ac")
        srf_obs_tau = annual_srf(tab, geom, A_all, "spectral_obs", A_clr12=A_clr, aux=aux, cloud_mode="obs_tau")   # round 27
        srf_obs_single = annual_srf(tab, geom, A_all, "spectral_obs", A_clr12=A_clr, aux=aux, cloud_spread="single")   # round 28
        srf_obs_no3 = annual_srf(tab, geom, A_all, "spectral_obs", A_clr12=A_clr, aux=aux, o3_du=None)

        C_flat = srf_flat / srf_bb
        C_rc = srf_rc / srf_bb
        C_2c = srf_2c / srf_bb
        C_clr = srf_sp_clr / srf_bb_clr
        C_obs = srf_obs / srf_bb
        results[name] = dict(srf_bb=srf_bb, srf_flat=srf_flat,
                             srf_rc=srf_rc, srf_2c=srf_2c, srf_obs=srf_obs,
                             C_flat=C_flat, C_rc=C_rc, C_2c=C_2c,
                             C_clr=C_clr, C_obs=C_obs,
                             C_obs_gray=srf_obs_gray / srf_bb, C_obs_fix=srf_obs_fix / srf_bb, C_obs_tau=srf_obs_tau / srf_bb,
                             C_obs_single=srf_obs_single / srf_bb)
        csv_cols[f"C_allsky_obs_{name}"] = C_obs
        csv_cols[f"C_allsky_raycloud_{name}"] = C_rc
        csv_cols[f"C_allsky_flat_{name}"] = C_flat
        csv_cols[f"C_allsky_twocomp_{name}"] = C_2c
        csv_cols[f"C_clearsky_{name}"] = C_clr

        g = lambda y: gmean(lat, y)
        print(f"  global SRF/tau: broadband {g(srf_bb):7.2f} -> spectral "
              f"ray-cloud {g(srf_rc):7.2f}  (C = "
              f"{g(srf_rc) / g(srf_bb):.3f})")
        print(f"  C global: ray-cloud {g(srf_rc) / g(srf_bb):.3f}, "
              f"flat {g(srf_flat) / g(srf_bb):.3f}, "
              f"grey two-comp {g(srf_2c) / g(srf_bb):.3f}, "
              f"flat-no-O3 {g(srf_flat_no3) / g(srf_bb):.3f}, "
              f"ray-cloud-no-O3 {g(srf_rc_no3) / g(srf_bb):.3f}, "
              f"clear-sky {g(srf_sp_clr) / g(srf_bb_clr):.3f}")
        print(f"  C global (round 11): observed scene {g(srf_obs) / g(srf_bb):.3f} "
              f"[gray surface {g(srf_obs_gray) / g(srf_bb):.3f}, fixed a_c {g(srf_obs_fix) / g(srf_bb):.3f}, MODIS tau_c {g(srf_obs_tau) / g(srf_bb):.3f}, single tau_c {g(srf_obs_single) / g(srf_bb):.3f}, "
              f"no-O3 {g(srf_obs_no3) / g(srf_bb):.3f}]  vs ray-cloud {g(srf_rc) / g(srf_bb):.3f}")
        summary[name] = dict(C_obs=g(srf_obs) / g(srf_bb), C_obs_gray_surface=g(srf_obs_gray) / g(srf_bb),
                             C_obs_fixed_ac=g(srf_obs_fix) / g(srf_bb), C_obs_no_o3=g(srf_obs_no3) / g(srf_bb),
                             o3_effect_obs=g(srf_obs) / g(srf_obs_no3) - 1.0,
                             srf_obs_global=g(srf_obs), srf_bb_global=g(srf_bb), srf_raycloud_global=g(srf_rc),
                             C_obs_zonal_range_le60=[float(C_obs[np.abs(lat) <= 60].min()),
                                                     float(C_obs[np.abs(lat) <= 60].max())],
                             obs_vs_raycloud_global=g(srf_obs) / g(srf_rc) - 1.0,
                             surface_spectral_effect_global=g(srf_obs) / g(srf_obs_gray) - 1.0,
                             cloud_form_fixed_ac_vs_solved=g(srf_obs_fix) / g(srf_obs) - 1.0,
                             C_obs_modis_tau=g(srf_obs_tau) / g(srf_bb),
                             C_obs_single_tau=g(srf_obs_single) / g(srf_bb),
                             cloud_form_single_tau_vs_spread=g(srf_obs_single) / g(srf_obs) - 1.0,
                             cloud_spread=CLOUD_SPREAD,
                             cloud_form_modis_tau_vs_solved=g(srf_obs_tau) / g(srf_obs) - 1.0,
                             C_obs_modis_tau_zonal_range_le60=[float((srf_obs_tau / srf_bb)[np.abs(lat) <= 60].min()),
                                                               float((srf_obs_tau / srf_bb)[np.abs(lat) <= 60].max())],
                             C_raycloud=g(srf_rc) / g(srf_bb), C_flat=g(srf_flat) / g(srf_bb),
                             C_twocomp=g(srf_2c) / g(srf_bb), C_raycloud_no_o3=g(srf_rc_no3) / g(srf_bb),
                             C_flat_no_o3=g(srf_flat_no3) / g(srf_bb), C_clear=g(srf_sp_clr) / g(srf_bb_clr),
                             o3_effect_raycloud=g(srf_rc) / g(srf_rc_no3) - 1.0,
                             C_raycloud_zonal_range_le60=[float(C_rc[np.abs(lat) <= 60].min()),
                                                          float(C_rc[np.abs(lat) <= 60].max())])

        if name == "silica":
            summary[name]["sensitivity"] = {}
            # round 11: sensitivities of the observed scene form
            base = srf_obs
            sens11 = {}
            for du in (250.0, 400.0):
                s_ = annual_srf(tab, geom, A_all, "spectral_obs", A_clr12=A_clr, aux=aux, o3_du=du)
                sens11[f"O3 {du:.0f} DU"] = dict(C=g(s_) / g(srf_bb), rel=g(s_) / g(base) - 1.0)
            for z in (18.0, 22.0):
                s_ = annual_srf(tab, geom, A_all, "spectral_obs", A_clr12=A_clr, aux=aux, z_layer_km=z)
                sens11[f"layer {z:.0f} km"] = dict(C=g(s_) / g(srf_bb), rel=g(s_) / g(base) - 1.0)
            for dp in (-100.0, 100.0):
                aux_p = dict(aux, p_cld=np.clip(aux["p_cld"] + dp, 100.0, P_SURF_HPA))
                s_ = annual_srf(tab, geom, A_all, "spectral_obs", A_clr12=A_clr, aux=aux_p)
                sens11[f"cloud pressure {dp:+.0f} hPa"] = dict(C=g(s_) / g(srf_bb), rel=g(s_) / g(base) - 1.0)
            s_ = annual_srf(tab, geom, A_all, "spectral_obs", A_clr12=A_clr, aux=aux_surf)
            sens11["cloud at the surface (observed surface)"] = dict(C=g(s_) / g(srf_bb), rel=g(s_) / g(base) - 1.0)
            for df in (-0.1, 0.1):
                aux_f = dict(aux, f_cld=np.clip(aux["f_cld"] + df, 0.0, 1.0))
                s_ = annual_srf(tab, geom, A_all, "spectral_obs", A_clr12=A_clr, aux=aux_f)
                sens11[f"cloud fraction {df:+.1f}"] = dict(C=g(s_) / g(srf_bb), rel=g(s_) / g(base) - 1.0)
            aux_min = load_scene_aux(variant="min")
            s_ = annual_srf(tab, geom, A_all, "spectral_obs", A_clr12=A_clr, aux=aux_min)
            sens11["min-LER surface"] = dict(C=g(s_) / g(srf_bb), rel=g(s_) / g(base) - 1.0)
            aux_flat = load_scene_aux(extension="flat")
            s_ = annual_srf(tab, geom, A_all, "spectral_obs", A_clr12=A_clr, aux=aux_flat)
            sens11["flat SWIR extension"] = dict(C=g(s_) / g(srf_bb), rel=g(s_) / g(base) - 1.0)
            s_ = annual_srf(tab, geom, A_all, "spectral_obs", A_clr12=A_clr, aux=aux, state_average=False, kernel="eq3")
            sens11["Eq. 3 at the cloud-fraction-mean albedo (rounds 11-21)"] = dict(
                C=g(s_) / g(srf_bb), rel=g(s_) / g(base) - 1.0)
            s_ = annual_srf(tab, geom, A_all, "spectral_obs", A_clr12=A_clr, aux=aux, kernel="eq3")
            sens11["Eq. 3 with the cloud-state average (rounds 22-24)"] = dict(
                C=g(s_) / g(srf_bb), rel=g(s_) / g(base) - 1.0)
            RAYLEIGH_EXACT = False
            s_ = annual_srf(tab, geom, A_all, "spectral_obs", A_clr12=A_clr, aux=aux)
            s_rc_thin = annual_srf(tab, geom, A_all, "spectral_raycloud", A_clr12=A_clr)
            RAYLEIGH_EXACT = True
            sens11["thin-layer Rayleigh (observed scene)"] = dict(C=g(s_) / g(srf_bb), rel=g(s_) / g(base) - 1.0)
            sens11["thin-layer Rayleigh, ray-cloud form (round-10 central)"] = dict(
                C=g(s_rc_thin) / g(srf_bb), rel=g(s_rc_thin) / g(base) - 1.0, srf_global=g(s_rc_thin))
            sens11["exact Rayleigh, ray-cloud form"] = dict(C=g(srf_rc) / g(srf_bb), rel=g(srf_rc) / g(base) - 1.0,
                                                           rel_vs_thin=g(srf_rc) / g(s_rc_thin) - 1.0)
            for k_, v_ in sens11.items():
                print(f"  sens (observed scene): {k_:48s} C = {v_['C']:.3f} ({v_['rel']:+.2%})")
            summary[name]["sensitivity_round11"] = sens11
            for form in ("spectral_raycloud", "spectral_flatcloud"):
                base = srf_rc if form == "spectral_raycloud" else srf_flat
                for du in (250.0, 400.0):
                    s = annual_srf(tab, geom, A_all, form, A_clr12=A_clr, o3_du=du)
                    print(f"  sens ({form}): O3 {du:.0f} DU -> C = "
                          f"{g(s) / g(srf_bb):.3f} ({g(s) / g(base) - 1:+.2%})")
                    summary[name]["sensitivity"][f"{form} O3 {du:.0f} DU"] = dict(
                        C=g(s) / g(srf_bb), rel=g(s) / g(base) - 1.0)
                for z in (18.0, 22.0):
                    s = annual_srf(tab, geom, A_all, form, A_clr12=A_clr, z_layer_km=z)
                    print(f"  sens ({form}): layer {z:.0f} km -> C = "
                          f"{g(s) / g(srf_bb):.3f} ({g(s) / g(base) - 1:+.2%})")
                    summary[name]["sensitivity"][f"{form} layer {z:.0f} km"] = dict(
                        C=g(s) / g(srf_bb), rel=g(s) / g(base) - 1.0)
            # gray cloud-top albedo of the central form (nominal 0.55)
            for ac in (0.40, 0.45, 0.65, 0.70):
                s = annual_srf(tab, geom, A_all, "spectral_raycloud", A_clr12=A_clr, a_cld=ac)
                print(f"  sens (spectral_raycloud): cloud albedo {ac:.2f} -> C = "
                      f"{g(s) / g(srf_bb):.3f} ({g(s) / g(srf_rc) - 1:+.2%})")
                summary[name]["sensitivity"][f"spectral_raycloud cloud albedo {ac:.2f}"] = dict(
                    C=g(s) / g(srf_bb), rel=g(s) / g(srf_rc) - 1.0)

    import json as _json
    _pj = _PARENT / "outputs" / "paper2" / f"spectral_scene{OUT_TAG}.json"
    _pj.parent.mkdir(parents=True, exist_ok=True)
    with _pj.open("w") as fh:
        summary["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
        _json.dump(summary, fh, indent=1, default=float)
    print(f"  wrote {_pj}")

    # corrected headline numbers
    print("\n--- corrected global headline numbers (all-sky operational, "
          "ray-over-cloud form; [flat .. grey-two-comp] cloud-form "
          "bracket) ---")
    for name in ext2alb.SAI_MATERIALS:
        rho = ext2alb.MATERIALS[name]["rho_kg_m3"]
        r = results[name]
        g_bb, g_sp = gmean(lat, r["srf_bb"]), gmean(lat, r["srf_obs"])
        tab_m = ext2alb.build_tables(name)
        sp = ext2alb.psd_spectra(tab_m, r0, s0)
        km = ext2alb.mass_ext_efficiency(sp, ANCHOR_NM, rho)
        tau_tg = km * 1e12 / 5.101e14
        C_lo = gmean(lat, r["srf_flat"]) / g_bb
        C_hi = gmean(lat, r["srf_2c"]) / g_bb
        print(f"  {name}: SRF/tau {g_bb:7.2f} -> {g_sp:7.2f} W/m2 "
              f"(C = {g_sp / g_bb:.3f}; bracket [{C_lo:.3f}, {C_hi:.3f}])")
        print(f"  {name}: SRF/Tg  {g_bb * tau_tg:7.3f} -> "
              f"{g_sp * tau_tg:7.3f} W/m2/Tg "
              f"(k_m = {km:.2f} m2/g, tau/Tg = {tau_tg:.5f})")

    # ---- figure ----
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.5, 5))
    colors = ext2alb.MATERIAL_COLORS
    for name, r in results.items():
        ax.plot(lat, r["C_obs"], "-", color=colors[name],
                label=f"{name} all-sky (observed scene)")
        ax.plot(lat, r["C_rc"], "--", color=colors[name], lw=1.0,
                label=f"{name} all-sky (Rayleigh-over-cloud, gray surface)")
        ax.fill_between(lat, r["C_flat"], r["C_2c"], color=colors[name],
                        alpha=0.15, lw=0,
                        label=f"{name} cloud-form bracket")
        ax.plot(lat, r["C_clr"], ":", color=colors[name], lw=1.2,
                label=f"{name} clear-sky")
    ax.set_xlabel("Latitude [deg]")
    ax.set_ylabel("$C_\\mathrm{spec}(\\varphi)$")
    ax.set_title("(a) spectral-scene correction to SW SRF")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, ncol=1)

    # (b) ingredients at 15 deg N, March, mu = 0.5
    tab = tabs["silica"]
    lam_um = tab["lam"] * 1e6
    i_lat = int(np.argmin(np.abs(lat - 15.0)))
    f_below = 1.0 - np.exp(-Z_LAYER_KM / H_RAYLEIGH_KM)
    tau_rb = rayleigh_tau(tab["lam"]) * f_below
    bR = np.interp(0.5, srfgeo.MU0_GRID, _BETA_R)
    r_ray = 1.0 - np.exp(-bR * tau_rb / 0.5)
    A_s_ill = 0.10
    A_clr_l = r_ray + A_s_ill * (1 - r_ray) * (1 - (1 - np.exp(-tau_rb))) \
        / (1 - A_s_ill * (1 - np.exp(-tau_rb)))
    dA = np.nanmean(A_all - A_clr, axis=0)[i_lat]
    ax2.plot(lam_um, A_clr_l, "-", color="tab:blue",
             label="clear-sky $A_\\lambda$ ($\\mu$=0.5, $A_s$=0.10)")
    ax2.plot(lam_um, np.clip(A_clr_l + dA, 0, 1), "-", color="tab:grey",
             label=f"+ flat cloud lift ({dA:.2f} at 15N)")
    w = tab["spec_w"] / tab["spec_w"].max()
    ax2.plot(lam_um, w, "-", color="tab:red",
             label="silica weight $s_\\lambda\\omega k_\\lambda$ (norm.)")
    sig_o3 = np.nan_to_num(xsec_ozone_serdyuchenko(tab["lam"]), nan=0.0)
    t_o3 = np.exp(-sig_o3 * O3_DU * DU_M2 * O3_ABOVE_FRAC * (1 / 0.5 + 2))
    ax2.plot(lam_um, t_o3, "--", color="tab:green",
             label="O$_3$ above-layer transmission")
    ax2.set_xscale("log")
    ax2.set_xlim(0.25, 4.0)
    ax2.set_xlabel("wavelength [$\\mu$m]")
    ax2.set_title("(b) why: blue-bright scene meets blue-peaked scattering")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out_png = FIG_DIR / "spectral_scene_correction.png"
    fig.savefig(out_png, dpi=160)
    print(f"\nfigure -> {out_png}")

    hdr = ",".join(csv_cols.keys())
    np.savetxt(OUT_DIR / "spectral_scene_correction.csv",
               np.column_stack(list(csv_cols.values())),
               delimiter=",", header=hdr, comments="")
    print(f"csv    -> {OUT_DIR / 'spectral_scene_correction.csv'}")


if __name__ == "__main__":
    main()
