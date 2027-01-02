"""
analyze_srf_lw.py — B3: the local longwave factor of the extinction-to-SRF
chain.

The SW chain (Secs. A + B1/B2) converts the measured extinction into the
upscattered solar flux.  The remaining piece is the longwave warming of the
absorbing layer.  Analogously to the SW geometry factor, we build it as a
LOCAL, injection-scenario-independent factor per unit measured optical
depth, rather than adopting the global scenario-level LW/SW ratios of
Lederer Fig. 9.

Thin absorbing layer at ~20 km (LW scattering negligible for sub-micron
particles, Lederer App. B4), diffuse absorptance/emissivity 2*tau_abs per
hemisphere (the same thin-layer factor 2 as Lederer Eq. B5).  With
U_lambda = pi B_lambda(T_b(lambda, phi)) the upwelling spectral flux at the
layer and T_lay(phi) the layer temperature:

  instantaneous:  IRF_LW = int 2 tau_abs(l) [U_l - pi B_l(T_lay)] dl
  layer heating:  H      = int 2 tau_abs(l) [U_l - 2 pi B_l(T_lay)] dl
  FDH-adjusted:   SARF_LW = IRF - H/2 = int tau_abs(l) U_l dl,

where the fixed-dynamical-heating (FDH) step lets the layer warm until its
extra emission balances H, half of which escapes upward (transparent-
above limit).  The FDH-adjusted local LW factor is therefore INDEPENDENT
of the assumed layer temperature -- it depends only on the aerosol
absorption spectrum and the scene's upwelling spectrum.

Scene model: Lederer's piecewise-Planck brightness-temperature spectrum
(baseline/far-IR T_fir, window [800,1250] cm^-1 T_win, CO2 [600,800] cm^-1
at 220 K), with T_win(phi) FITTED so the spectrally integrated flux matches
the CERES EBAF annual zonal-mean OLR, and T_fir = T_win - 35 K preserving
Lederer's global 290/255 K offset.  The 9.6-um ozone notch is optional and
OFF by default: at 20 km the ozone column sits mostly ABOVE the layer, so
the upwelling in that band is window-like (the notch belongs to the TOA
spectrum); its effect is quantified below.

tau_abs(lambda) per unit tau_meas(449 nm) is the PSD-integrated Mie
absorption spectrum on 4-50 um (the silica optical-constant limit; <~2% of
the 255-K Planck flux lies beyond) divided by k_ext(449 nm) from the same
PSD tables used in Block A.

Usage:  python scripts/analyze_srf_lw.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))

from sage3.mie import mie_efficiencies
from sage3.psd import LognormalPSD

_spec = importlib.util.spec_from_file_location(
    "srfmaps", _THIS.parent / "analyze_srf_maps.py")
srfmaps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(srfmaps)
srfgeo = srfmaps.srfgeo
ext2alb = srfmaps.ext2alb

ANCHOR_NM = ext2alb.ANCHOR_NM
NOMINAL_RMED_NM = ext2alb.NOMINAL_RMED_NM
NOMINAL_SIGMA = ext2alb.NOMINAL_SIGMA

LAM_LW_UM = (4.0, 50.0)
N_LAM_LW = 300
N_RAD = 60
T_CO2 = 220.0
DT_FIR = 35.0                 # T_fir = T_win - 35 K (Lederer 290/255 offset)
INCLUDE_O3_NOTCH = False      # see module docstring
D_LW = 1.66                   # RRTMG diffusivity (thin-layer secant; was 2)
# Round 15 (the author): LW_SCENE=airs (default) takes the observed AIRS/CERES
# spectral OLR climatology (paper2_airs_lw_scene.py) as the top-of-atmosphere
# scene; the piecewise-Planck convention below stays as the comparison
# (LW_SCENE=piecewise).  This script's factor is the transparent-above one;
# the layer-level (masked) factor is analyze_lw_above_layer.py.
import os
LW_SCENE = os.environ.get("LW_SCENE", "airs")
# CERES EBAF file: external_data/CERES/ (not shipped; see data/PROVENANCE.md).
_CERES_NAME = "CERES_EBAF-TOA_Ed4.2.1_Subset_200003-202507b.nc"
_CERES_CANDIDATES = [_PARENT / "external_data" / "CERES" / _CERES_NAME]
CERES_PATH = str(next((c for c in _CERES_CANDIDATES if c.exists()), _CERES_CANDIDATES[0]))

# Annual zonal-mean temperature at ~20 km (ERA5-like values; transparent
# placeholder in the spirit of the North albedo -- enters only the
# INSTANTANEOUS forcing, not the FDH-adjusted one).
T_LAYER_LAT = np.array([-90, -60, -45, -30, 0, 30, 45, 60, 90], float)
T_LAYER_K = np.array([215, 216, 214, 211, 207, 211, 214, 216, 215], float)

FIG_DIR = _PARENT / "figures"
OUT_JSON = _PARENT / "outputs" / "paper2" / "srf_lw.json"
SAI = ext2alb.SAI_MATERIALS
COL = ext2alb.MATERIAL_COLORS


# Round 60: the layer temperature is the annual zonal mean of a reanalysis climatology at the layer pressure
# (paper2_layer_temperature.py -> outputs/paper2/layer_temperature.json).  T_LAYER=table restores the table above.
T_LAYER = os.environ.get("T_LAYER", "climatology")
_T_CLIM_JSON = _PARENT / "outputs" / "paper2" / "layer_temperature.json"
_T_CLIM = None


def t_layer(lat_deg: np.ndarray) -> np.ndarray:
    global _T_CLIM
    if T_LAYER == "table":
        return np.interp(lat_deg, T_LAYER_LAT, T_LAYER_K)
    if _T_CLIM is None:
        import json as _json
        _d = _json.load(open(_T_CLIM_JSON))
        _T_CLIM = (np.array(_d["lat"], float), np.array(_d["T_annual_K"], float))
    return np.interp(lat_deg, _T_CLIM[0], _T_CLIM[1])


def piecewise_B_fast(lam_m: np.ndarray, t_win: float,
                     include_notch: bool = INCLUDE_O3_NOTCH) -> np.ndarray:
    """Vectorised pi B_lambda with piecewise brightness temperatures."""
    nu_cm = 1e-2 / lam_m
    out = np.pi * ext2alb.planck_B(lam_m, t_win - DT_FIR)
    m_win = (nu_cm >= 800.0) & (nu_cm <= 1250.0)
    out[m_win] = np.pi * ext2alb.planck_B(lam_m[m_win], t_win)
    m_co2 = (nu_cm >= 600.0) & (nu_cm < 800.0)
    out[m_co2] = np.pi * ext2alb.planck_B(lam_m[m_co2], T_CO2)
    if include_notch:
        m_o3 = (nu_cm >= 1010.0) & (nu_cm <= 1070.0)
        out[m_o3] = np.pi * ext2alb.planck_B(lam_m[m_o3], t_win - DT_FIR)
    return out


def fit_t_win(olr_w_m2: float, lam_m: np.ndarray) -> float:
    """T_win such that the integrated piecewise flux matches the OLR.
    Integration on a wide grid (1-200 um) so the fit absorbs the tails."""
    lo, hi = 200.0, 340.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        f = np.trapezoid(piecewise_B_fast(lam_m, mid), lam_m)
        if f < olr_w_m2:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def lw_abs_ratio(material: str, psd_list: list[tuple[float, float, float]],
                 lam_m: np.ndarray) -> np.ndarray:
    """k_abs(lambda) per unit k_ext(449 nm): sum over (rmed_nm, sigma,
    number_weight) sub-populations (weight per unit N0 of each)."""
    ri = ext2alb.MATERIALS[material]["loader"]()
    m_arr = ri(lam_m)
    tab = ext2alb.build_tables(material)
    k_abs = np.zeros(len(lam_m))
    k449 = 0.0
    for rmed_nm, sigma, w in psd_list:
        lnr0, lns = np.log(rmed_nm * 1e-9), np.log(sigma)
        r = np.exp(np.linspace(lnr0 - 4 * lns, lnr0 + 4 * lns, N_RAD))
        psd = LognormalPSD(rmed_nm * 1e-9, sigma, n0_m3=1.0)
        geom = np.pi * r**2 * psd.dn_dr(r)
        for j, (lam, m) in enumerate(zip(lam_m, m_arr)):
            x = 2.0 * np.pi * r / lam
            _, _, qa = mie_efficiencies(x, complex(m))
            k_abs[j] += w * np.trapezoid(qa * geom, r)
        sp = ext2alb.psd_spectra(tab, rmed_nm, sigma)
        k449 += w * ext2alb.k_ext_at(sp, ANCHOR_NM)
    return k_abs / k449


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    lam_m = np.geomspace(LAM_LW_UM[0] * 1e-6, LAM_LW_UM[1] * 1e-6, N_LAM_LW)
    lam_fit = np.geomspace(1e-6, 200e-6, 600)

    # ---- CERES annual zonal OLR -> T_win(phi) ----
    print("CERES OLR -> window brightness temperature ...")
    import netCDF4 as nc
    d = nc.Dataset(CERES_PATH)
    lat = d.variables["lat"][:].filled(np.nan)
    olr = d.variables["toa_lw_all_mon"][:].filled(np.nan)
    olr_c = d.variables["toa_lw_clr_c_mon"][:].filled(np.nan)
    d.close()
    olr = np.where((olr >= 0.0) & (olr < 2000.0), olr, np.nan)
    olr_c = np.where((olr_c >= 0.0) & (olr_c < 2000.0), olr_c, np.nan)
    olr_zonal = np.nanmean(olr, axis=(0, 2))                  # (lat,)
    olr_clr_zonal = np.nanmean(olr_c, axis=(0, 2))
    # two-component clear/cloud scene: piecewise fit to the CLEAR-sky
    # OLR; the cloud deficit is removed from the window preferentially
    # (validated against the 2-D+RRTMG model, Sec. 12.7 of the Notes)
    t_win = np.array([fit_t_win(o, lam_fit) for o in olr_clr_zonal])
    glob_w = np.cos(np.deg2rad(lat))
    olr_glob = float(np.nansum(olr_zonal * glob_w) / np.sum(glob_w))
    t_win_glob = fit_t_win(olr_glob, lam_fit)
    print(f"  global OLR {olr_glob:.1f} W/m2 -> T_win = {t_win_glob:.1f} K "
          f"(Lederer recipe: 290 K)")
    for lt in [-60, -30, 0, 30, 60]:
        i = np.argmin(np.abs(lat - lt))
        print(f"  lat {lt:+3.0f}: OLR {olr_zonal[i]:6.1f} -> "
              f"T_win {t_win[i]:.1f} K")

    # ---- aerosol LW absorption per unit tau_meas(449) ----
    print("\nLW absorption spectra ...")
    fresh = [(NOMINAL_RMED_NM, NOMINAL_SIGMA, 1.0)]
    eq8 = [(NOMINAL_RMED_NM * N ** (1 / 3), NOMINAL_SIGMA, f / N)
           for N, f in ext2alb.COAG_EQUILIBRIUM_FN["8 Tg/yr"].items()]
    states = {}
    for mat in SAI:
        states[(mat, "fresh")] = lw_abs_ratio(mat, fresh, lam_m)
        states[(mat, "eq 8 Tg/yr")] = lw_abs_ratio(mat, eq8, lam_m)
    R: dict = {"materials": SAI, "D_LW": D_LW, "lat": None, "scene": LW_SCENE}

    # ---- LW forcing per unit tau_meas ----
    #   IRF(phi)  = int 2 r_abs [U - pi B(T_lay)] dl
    #   SARF(phi) = int   r_abs  U dl      (FDH, T_lay-independent)
    T_lay = t_layer(lat)
    U = np.array([piecewise_B_fast(lam_m, tw) for tw in t_win])  # (lat, lam)
    nu_cm = 1e-2 / lam_m
    m_win = (nu_cm >= 800.0) & (nu_cm <= 1250.0)
    w_clr = np.trapezoid(np.where(m_win, U, 0.0), lam_m, axis=1)
    c_win = np.clip(1.0 - (olr_clr_zonal - olr_zonal)
                    / np.where(w_clr > 0, w_clr, 1.0), 0.0, 1.0)
    U = np.where(m_win[None, :], U * c_win[:, None], U)
    U_pw = U
    t_win_scene = t_win
    if LW_SCENE == "airs":
        _spec_a = importlib.util.spec_from_file_location("airs", _THIS.parent / "paper2_airs_lw_scene.py")
        airs = importlib.util.module_from_spec(_spec_a)
        _spec_a.loader.exec_module(airs)
        U = airs.scene_U_toa(lam_m, lat, "all")
        # effective window brightness temperature of the observed spectrum (figure only)
        def _t_win_eff(row):
            f_obs = np.trapezoid(np.where(m_win, row, 0.0), lam_m)
            lo, hi = 200.0, 330.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                f = np.trapezoid(np.where(m_win, np.pi * ext2alb.planck_B(lam_m, mid), 0.0), lam_m)
                lo, hi = (mid, hi) if f < f_obs else (lo, mid)
            return 0.5 * (lo + hi)
        t_win_scene = np.array([_t_win_eff(row) for row in U])
        print(f"  scene: AIRS observed all-sky spectral OLR (effective window T: global "
              f"{float(np.nansum(t_win_scene * glob_w) / np.sum(glob_w)):.1f} K)")
    B_lay = np.array([np.pi * ext2alb.planck_B(lam_m, t) for t in T_lay])

    results = {}
    R["lat"] = lat.tolist()
    R["t_win"] = t_win.tolist()
    R["t_win_global"] = t_win_glob
    R["t_win_scene_effective"] = t_win_scene.tolist()
    # round 17: global (area-weighted) effective window temperature of the
    # scene actually used (observed spectrum when LW_SCENE == "airs"), for
    # the four-factor estimate of the paper
    R["t_win_scene_effective_global"] = float(np.nansum(t_win_scene * glob_w) / np.sum(glob_w))
    for key in ("fresh", "eq8"):
        R[key] = {}
    print("\n--- LW forcing per unit tau_meas(449) [W m^-2] ---")
    print(f"{'material/state':22s} {'IRF eq':>8s} {'IRF 60N':>8s} "
          f"{'SARF eq':>8s} {'SARF 60N':>9s} {'SARF glob':>10s}")
    for key, r_abs in states.items():
        irf = np.trapezoid(D_LW * r_abs[None, :] * (U - B_lay), lam_m, axis=1)
        sarf = (D_LW / 2.0) * np.trapezoid(r_abs[None, :] * U, lam_m, axis=1)
        results[key] = dict(irf=irf, sarf=sarf)
        i_eq = np.argmin(np.abs(lat - 0))
        i_60 = np.argmin(np.abs(lat - 60))
        g = float(np.nansum(sarf * glob_w) / np.sum(glob_w))
        results[key]["sarf_glob"] = g
        R["fresh" if key[1] == "fresh" else "eq8"][key[0]] = dict(
            sarf_glob=g, sarf_eq=float(sarf[i_eq]), sarf_60N=float(sarf[i_60]),
            irf_eq=float(irf[i_eq]), irf_60N=float(irf[i_60]),
            sarf_zonal=sarf.tolist(), irf_zonal=irf.tolist(),
            window_share=float(np.trapezoid(np.where(m_win, r_abs * U[i_eq], 0.0), lam_m)
                               / np.trapezoid(r_abs * U[i_eq], lam_m)))
        print(f"{key[0] + ' ' + key[1]:22s} {irf[i_eq]:8.2f} "
              f"{irf[i_60]:8.2f} {sarf[i_eq]:8.2f} {sarf[i_60]:9.2f} "
              f"{g:10.2f}")

    # T_layer sensitivity (IRF only; SARF is T_lay-independent by
    # construction)
    r_abs = states[("silica", "fresh")]
    i_eq = np.argmin(np.abs(lat - 0))
    for dT in [5.0]:
        B_hi = np.pi * ext2alb.planck_B(lam_m, T_lay[i_eq] + dT)
        irf_hi = np.trapezoid(D_LW * r_abs * (U[i_eq] - B_hi), lam_m)
        irf_0 = results[("silica", "fresh")]["irf"][i_eq]
        print(f"\n  T_layer sensitivity (silica, equator): dIRF/dT = "
              f"{(irf_hi - irf_0) / dT:+.3f} W/m2/K "
              f"({(irf_hi / irf_0 - 1) / dT * 100:+.1f}%/K); "
              "SARF (FDH) exactly independent of T_layer.")
        R["irf_tlayer_sensitivity_per_K_silica_eq"] = (irf_hi / irf_0 - 1) / dT

    # ozone-notch effect on the silica SARF
    U_notch = np.array([piecewise_B_fast(lam_m, tw, include_notch=True)
                        for tw in t_win])
    U_notch = np.where(m_win[None, :], U_notch * c_win[:, None], U_notch)
    # the notch is a property of the piecewise convention: quoted relative to it
    def _g_pw(r_m):
        return float(np.nansum((D_LW / 2.0) * np.trapezoid(r_m[None, :] * U_pw, lam_m, axis=1) * glob_w) / np.sum(glob_w))
    sarf_n = (D_LW / 2.0) * np.trapezoid(r_abs[None, :] * U_notch, lam_m, axis=1)
    g_n = float(np.nansum(sarf_n * glob_w) / np.sum(glob_w))
    print(f"  9.6-um ozone notch (if applied to the piecewise convention): silica global SARF_LW "
          f"{g_n:.2f} vs {_g_pw(r_abs):.2f} ({(g_n / _g_pw(r_abs) - 1) * 100:+.1f}%)")
    R["o3_notch_effect_silica"] = g_n / _g_pw(r_abs) - 1
    # round 40: a single all-sky fit of the window temperature (no removal of the cloud deficit from the window band),
    # relative to the two-component convention: how much it overfeeds the window, where silica absorbs (Appendix C)
    U_all = np.array([piecewise_B_fast(lam_m, fit_t_win(o, lam_fit)) for o in olr_zonal])
    R["allsky_single_fit_effect"] = {}
    for mat in SAI:
        r_m = states[(mat, "fresh")]
        s_m = (D_LW / 2.0) * np.trapezoid(r_m[None, :] * U_all, lam_m, axis=1)
        R["allsky_single_fit_effect"][mat] = float(np.nansum(s_m * glob_w) / np.sum(glob_w)) / _g_pw(r_m) - 1
    print("  single all-sky window fit instead of the two-component convention, global SARF_LW change:",
          {k: f"{v * 100:+.1f}%" for k, v in R["allsky_single_fit_effect"].items()})
    R["o3_notch_effect"] = {}
    R["piecewise_sarf_glob"] = {}
    for mat in SAI:
        r_m = states[(mat, "fresh")]
        s_m = (D_LW / 2.0) * np.trapezoid(r_m[None, :] * U_notch, lam_m, axis=1)
        R["o3_notch_effect"][mat] = float(np.nansum(s_m * glob_w) / np.sum(glob_w)) / _g_pw(r_m) - 1
        R["piecewise_sarf_glob"][mat] = _g_pw(r_m)

    # ---- combine with the SW chain (spectral scene, same machinery as the
    # geometry script; the broadband chain is kept for reference) ----
    print("\nSW chain (CERES albedo pair, spectral scene) for the net ...")
    ss = srfgeo._load_specscene()
    c_alb = ss.load_ceres_albedos()
    lat_a, A_all, A_clr = c_alb["lat"], c_alb["A_all"], c_alb["A_clr"]
    geom = ss.month_geometry(lat_a)
    aux = ss.load_scene_aux()
    srf_sw, srf_sw_bb, g_sw, g_sw_bb = {}, {}, {}, {}
    for mat in SAI:
        tab_s = ss.material_tables(mat, NOMINAL_RMED_NM, NOMINAL_SIGMA)
        sp_ = ss.annual_srf(tab_s, geom, A_all, srfgeo.SCENE_CENTRAL, A_clr12=A_clr, aux=aux)
        bb_ = ss.annual_srf(tab_s, geom, A_all, "broadband")
        srf_sw[mat] = np.interp(lat, lat_a, sp_)
        srf_sw_bb[mat] = np.interp(lat, lat_a, bb_)
        g_sw[mat] = float(np.nansum(srf_sw[mat] * glob_w) / np.sum(glob_w))
        g_sw_bb[mat] = float(np.nansum(srf_sw_bb[mat] * glob_w) / np.sum(glob_w))

    print("\n--- Net (SW spectral + LW, FDH) per unit tau_meas(449), annual ---")
    print(f"{'lat':>6s} " + " ".join(f"{'SW ' + m[:3]:>8s} {'LW':>6s} {'net':>7s} {'LW/SW':>6s}" for m in SAI))
    lw = {m: results[(m, "fresh")]["sarf"] for m in SAI}
    for lt in [-60, -30, 0, 30, 60]:
        i = np.argmin(np.abs(lat - lt))
        print(f"{lt:6.0f} " + " ".join(
            f"{srf_sw[m][i]:8.2f} {lw[m][i]:6.2f} {srf_sw[m][i] + lw[m][i]:7.2f} "
            f"{-lw[m][i] / srf_sw[m][i]:6.1%}" for m in SAI))
    g_lw = {m: results[(m, "fresh")]["sarf_glob"] for m in SAI}
    print(f"global " + " ".join(
        f"{g_sw[m]:8.2f} {g_lw[m]:6.2f} {g_sw[m] + g_lw[m]:7.2f} {-g_lw[m] / g_sw[m]:6.1%}" for m in SAI))
    R["sw_spectral"] = {m: dict(glob=g_sw[m], zonal=srf_sw[m].tolist()) for m in SAI}
    R["sw_broadband_glob"] = g_sw_bb
    R["net"] = {}
    trop = np.abs(lat) <= 30
    lit = np.abs(lat) <= 60
    for m in SAI:
        tab = ext2alb.build_tables(m)
        sp = ext2alb.psd_spectra(tab, NOMINAL_RMED_NM, NOMINAL_SIGMA)
        km = ext2alb.mass_ext_efficiency(sp, ANCHOR_NM, ext2alb.MATERIALS[m]["rho_kg_m3"])
        tau_tg = km * 1e12 / 5.101e14
        ratio = -lw[m] / srf_sw[m]
        w_t = glob_w[trop]
        ratio_trop = -(np.nansum(lw[m][trop] * w_t) / np.nansum(srf_sw[m][trop] * w_t))
        R["net"][m] = dict(
            tau449_per_tg=tau_tg, sw_glob=g_sw[m], lw_glob=g_lw[m],
            net_glob=g_sw[m] + g_lw[m], net_per_tg=(g_sw[m] + g_lw[m]) * tau_tg,
            sw_per_tg=g_sw[m] * tau_tg, lw_over_sw_glob=-g_lw[m] / g_sw[m],
            lw_over_sw_range_le60=[float(ratio[lit].min()), float(ratio[lit].max())],
            lw_over_sw_max_lat=float(lat[lit][np.argmax(ratio[lit])]),
            lw_over_sw_tropics=ratio_trop,
            lw_eq8_glob=results[(m, "eq 8 Tg/yr")]["sarf_glob"],
            lw_eq8_over_fresh=results[(m, "eq 8 Tg/yr")]["sarf_glob"] / g_lw[m],
            lw_over_sw_eq8_glob=-results[(m, "eq 8 Tg/yr")]["sarf_glob"] / g_sw[m])
        print(f"\n  {m}: net global per Tg = {(g_sw[m] + g_lw[m]) * tau_tg:.3f} "
              f"W/m2/Tg (SW-only {g_sw[m] * tau_tg:.3f}); LW/SW global {-g_lw[m] / g_sw[m]:.1%}, "
              f"|lat|<=60 range {ratio[lit].min():.1%}..{ratio[lit].max():.1%} "
              f"(max at {lat[lit][np.argmax(ratio[lit])]:+.0f}), tropics {ratio_trop:.1%}; "
              f"eq8 LW x{results[(m, 'eq 8 Tg/yr')]['sarf_glob'] / g_lw[m]:.2f}")
    R["calcite_over_silica_lw"] = g_lw["calcite"] / g_lw["silica"]
    import json as _json
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w") as fh:
        R["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
        _json.dump(R, fh, indent=1, default=float)
    print(f"  wrote {OUT_JSON}")
    lw_sil = lw["silica"]

    # ---------------- figure (paper style since round 15; round-16 legends) ----------------
    # One legend for the material colours (bottom of the figure); each panel
    # carries only its own line-style / shading legend (the author, round 16).
    from paper2_style import DOUBLE_IN, apply as _style, letter, legend_height_in, legend_under
    _style()
    leg_h = legend_height_in(4, 1)            # per-panel style legends under the bottom row (4 rows for panel c)
    mat_h = legend_height_in(1, 4)            # the material-colour legend, one row
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_IN, 0.80 * DOUBLE_IN + leg_h + mat_h))
    lam_um = lam_m * 1e6
    i0 = np.argmin(np.abs(lat - 0))
    i60 = np.argmin(np.abs(lat - 60))
    conv = "piecewise convention"

    ax = axes[0, 0]                                   # (a) absorption spectra vs the scene
    ax2 = ax.twinx()
    ax2.fill_between(lam_um, U[i0] * 1e-6, color="0.75", alpha=0.6, lw=0, label="observed, eq.")
    ax2.fill_between(lam_um, U[i60] * 1e-6, color="0.5", alpha=0.6, lw=0, label="observed, 60$^\\circ$N")
    if LW_SCENE == "airs":
        ax2.plot(lam_um, U_pw[i0] * 1e-6, "k--", lw=0.7, label="convention, eq.")
        ax2.plot(lam_um, U_pw[i60] * 1e-6, "k:", lw=0.7, label="convention, 60$^\\circ$N")
    for (mat, st), r_abs_ in states.items():
        if st == "fresh":
            ax.plot(lam_um, r_abs_, lw=1.0, color=COL[mat])
    ax.set_xlim(4, 50); ax.set_ylim(0, 2.5)
    ax.set_xlabel("wavelength [$\\mu$m]")
    ax.set_ylabel(f"$k_\\mathrm{{abs}}(\\lambda)/k_\\mathrm{{ext}}({ext2alb.ANCHOR_LABEL})$")
    ax2.set_ylabel("$U_\\lambda$ [W m$^{-2}$ $\\mu$m$^{-1}$]")
    ax2.set_ylim(0, 27)
    ax2.legend(loc="upper right", handlelength=1.4, labelspacing=0.05, borderaxespad=0.2)
    ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    letter(ax, "(a)")

    ax = axes[0, 1]                                   # (b) brightness / layer temperatures
    ax.plot(lat, t_win, "k-", lw=1.0, label="$T_\\mathrm{win}$, convention")
    if LW_SCENE == "airs":
        ax.plot(lat, t_win_scene, "-", color="C3", lw=1.2, label="window $T$, observed")
    ax.plot(lat, t_layer(lat), color="C2", lw=1.2, label="$T_\\mathrm{lay}$ (20 km)")
    ax.set_xlabel("latitude [deg]"); ax.set_ylabel("temperature [K]")
    ax.set_xlim(-90, 90); ax.set_ylim(200, 305)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.17), handlelength=1.4, labelspacing=0.05, borderaxespad=0.2)
    letter(ax, "(b)")

    ax = axes[1, 0]                                   # (c) the local LW factor
    masked = None
    _mj = _PARENT / "outputs" / "paper2" / "lw_above_layer.json"
    if _mj.exists():
        import json as _js
        with _mj.open() as _fh:
            _m = _js.load(_fh)
        if _m.get("scene", "piecewise") == LW_SCENE and np.allclose(_m["lat"], lat):
            masked = _m
    lw_plot = {}
    # round 62: the adopted factor is the full-column adjustment on the observed scene (paper2_lw_adopted.py); the faint
    # curves are the local adjustment of the model comparison (they were the factor with the spectrum at the top)
    adopted = None
    if masked:
        try:
            sys.path.insert(0, str(_THIS.parent))
            import paper2_lw_adopted as _lwa
            adopted = _lwa.adopted()
            if adopted["form"] != "full":
                adopted = None
        except Exception as _e:
            print("adopted longwave factor not available:", _e)
    for (mat, st), res in results.items():
        if st != "fresh" and mat != "silica":
            continue
        key = "fresh" if st == "fresh" else "eq8"
        y_loc = np.array(masked[key][mat]["sarf_masked_zonal"]) if masked else res["sarf"]
        y = adopted[key][mat]["zonal"] if adopted else y_loc
        lw_plot[(mat, st)] = y
        if masked:
            ax.plot(lat, y_loc if adopted else res["sarf"], color=COL[mat], ls="-" if st == "fresh" else "--", lw=0.8, alpha=0.35)
        ax.plot(lat, y, color=COL[mat], ls="-" if st == "fresh" else "--", lw=1.1)
    # referee report 6, T3: with the full-column factor adopted, the instantaneous curve is the instantaneous term of that
    # factor (absorption secant 1.90, gas above the layer included), not the local-form one at D = 1.66
    irf_plot = results[("silica", "fresh")]["irf"]
    if adopted:
        _fj = _PARENT / "outputs" / "paper2" / "lw_full_column.json"
        with _fj.open() as _fh:
            _fc = _js.load(_fh)
        if np.allclose(_fc["lat"], lat):
            irf_plot = np.array(_fc["states"]["silica"]["by_lat"]["I"])
            print(f"panel (c) instantaneous silica: full-column term, equator {np.interp(0.0, lat, irf_plot):.2f}")
    ax.plot(lat, irf_plot, color=COL["silica"], ls=":", lw=1.0)
    h_c = [plt.Line2D([], [], color="0.3", ls="-", lw=1.1, label="full-column adjustment" if adopted else "carried to the layer"),
           plt.Line2D([], [], color="0.3", ls="-", lw=0.8, alpha=0.35, label="local adjustment" if adopted else "spectrum at the top of the atmosphere"),
           plt.Line2D([], [], color="0.3", ls="--", lw=1.1, label="coagulated (silica)"),
           plt.Line2D([], [], color="0.3", ls=":", lw=1.0, label="instantaneous (silica)")]
    l_c = [h.get_label() for h in h_c]
    ax.set_xlabel("latitude [deg]")
    ax.set_ylabel(f"$\\mathrm{{SRF_{{LW}}}}/\\tau_\\mathrm{{meas}}({ext2alb.ANCHOR_LABEL})$ [W m$^{{-2}}$]")
    ax.set_xlim(-90, 90); ax.set_ylim(0, 28)   # round 62: the full-column alumina factor peaks near 26
    letter(ax, "(c)")
    if masked:
        lw = {m: lw_plot[(m, "fresh")] for m in SAI}

    ax = axes[1, 1]                                   # (d) net against shortwave
    for m in SAI:
        ax.plot(lat, srf_sw[m], color=COL[m], lw=0.8, ls="--", alpha=0.7)
        ax.plot(lat, srf_sw[m] + lw[m], color=COL[m], lw=1.3)
    h_d = [plt.Line2D([], [], color="0.3", ls="-", lw=1.3, label="net (shortwave + longwave)"),
           plt.Line2D([], [], color="0.3", ls="--", lw=0.8, alpha=0.7, label="shortwave alone")]
    l_d = [h.get_label() for h in h_d]
    ax.set_xlabel("latitude [deg]")
    ax.set_ylabel(f"$\\mathrm{{SRF}}/\\tau_\\mathrm{{meas}}({ext2alb.ANCHOR_LABEL})$ [W m$^{{-2}}$]")
    ax.set_xlim(-90, 90); ax.set_ylim(-90, 0)   # the author, round 37
    for m in SAI:
        print(f"panel (d) {m}: shortwave min {np.nanmin(srf_sw[m]):.1f} max {np.nanmax(srf_sw[m]):.1f}, net min {np.nanmin(srf_sw[m] + lw[m]):.1f} max {np.nanmax(srf_sw[m] + lw[m]):.1f}; below -90 at lat {lat[(srf_sw[m] < -90)]}")
    letter(ax, "(d)", y=0.12)   # bottom left (the author, round 37)

    fig.suptitle("B3: local longwave factor per unit measured optical depth", fontsize=9)
    fig.tight_layout(rect=(0, (leg_h + mat_h) / fig.get_size_inches()[1], 1, 1))
    # per-panel style legends under the bottom row, raised above the material legend
    H = fig.get_size_inches()[1]
    for a, hh, ll in ((axes[1, 0], h_c, l_c), (axes[1, 1], h_d, l_d)):
        pos = a.get_position(); xc = 0.5 * (pos.x0 + pos.x1)
        fig.legend(hh, ll, loc="lower center", bbox_to_anchor=(xc, mat_h / H), ncol=1, frameon=False)
    h_m = [plt.Line2D([], [], color=COL[m], lw=1.5, label=m) for m in SAI]
    fig.legend(h_m, [h.get_label() for h in h_m], loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False)
    out = FIG_DIR / "srf_lw.png"
    fig.savefig(out)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
