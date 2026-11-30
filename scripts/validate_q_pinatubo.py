"""
validate_q_pinatubo.py — Q2: end-to-end validation of the heating-rate
chain against the only stratospheric aerosol perturbation with an observed
temperature response: Pinatubo.

The chain, exactly as it would run operationally:
  1. MEASURED extinction: GloSSAC v2.23 zonal-monthly k_ext at 525 and
     1020 nm, tropics (|lat| <= 20, cos-weighted), 1989-1995, background
     (1989-1990 mean) subtracted.
  2. PSD from the measurement itself: the monthly 525/1020 colour ratio of
     the layer inverted against the lognormal sulfate family (sigma fixed;
     the sigma bracket is reported — the ratio anchor makes the result
     nearly sigma-independent, the same self-correction as Block A).
  3. q_hat(rmed, T): sulfate LW absorption per unit k_ext(525) against the
     CERES tropical scene (clear/cloud window split, CO2-band downwelling,
     Q0 recipe of analyze_q_profile.py) + the solar-NIR term.
     Palmer & Williams optical constants end at 25 um; the excluded
     far-IR tail is bracketed below at -2 to -3% of q_hat (net cooling).
  4. Q(z,t) = q_hat * k525(z,t);  dT/dt = Q/(rho c_p).
  5. Compare the HEATING with published estimates (~0.2-0.3 K/day peak,
     Stenchikov et al. 1998), and the temperature two ways:
       (i)  radiative-only Newtonian integration (tau_r = 50, 30-100 d) —
            an UPPER BOUND that overshoots the observed +2.5-3 K 30-hPa
            warming (Labitzke & McCormick 1992) by design: in the tropics
            the aerosol heating drives enhanced upwelling and the
            adiabatic cooling exports most of the deposited heat (Kinne
            et al. 1992; Young et al. 1994) — the reason T is a diluted
            observable and Q is the clean one;
       (ii) the INVERSION: the effective damping time tau_eff that
            reconciles the measured Q with the observed peak warming —
            a Q3-style closure that MEASURES the dynamical heat export
            (1 - tau_eff/tau_r of the deposited energy).

No climate model enters: measured extinction, measured OLR scene,
climatological T — the same epistemic status as the SRF chain.
Caveat: GloSSAC 1991-92 tropical extinctions are partly reconstructed
(SAGE II saturation filled with CLAES/lidar).

Usage:  python scripts/validate_q_pinatubo.py
"""

from __future__ import annotations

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
    "qp", _THIS.parent / "analyze_q_profile.py")
qp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qp)
srflw = qp.srflw
ext2alb = qp.ext2alb

GLOSSAC = _PARENT / "GloSSAC" / "GloSSAC_V2.23_subset.nc"
LAT_TROP = 20.0
YM_BG = (198901, 199012)          # background window
YM_RUN = (199101, 199512)         # integration window
ANCHOR_NM = 525.0
SIGMA_S = 1.6                     # lognormal width (bracket printed)
SIGMA_BRACKET = (1.4, 1.8)
RMED_GRID_NM = np.linspace(120.0, 520.0, 11)
LAM_LW = np.geomspace(4e-6, 24.5e-6, 260)   # Palmer & Williams limit
T_EMIS_GRID = np.arange(185.0, 250.1, 5.0)
TAU_RELAX_D = qp.TAU_RELAX_D
TAU_RELAX_RANGE_D = qp.TAU_RELAX_RANGE_D
CP = qp.CP_J_KG_K
# The volcanic aerosol: Palmer & Williams 75 wt % H2SO4 corrected to 215 K at all wavelengths (ext2alb.MATERIALS
# "sulfate_volcanic"), an explicit choice (round 41).  The quiet background of Sect. 2 uses the Paper-1 member
# (Lund Myhre 65 wt % above 2.05 um), which is calibrated for the quiet layer and not for a fresh volcanic cloud.
PINATUBO_OPTICS = "sulfate_volcanic"
Z_MIN_KM, Z_MAX_KM = 16.0, 32.0
# LBL calibration of the Q0 recipe (validate_q_lbl.py: chain/exact = 1.09
# for the window-dominated silica spectrum, clear-sky US-std column;
# adopted for sulfate — window-dominated too — with that caveat)
import json as _json_clbl
C_LBL = float(_json_clbl.load(open(_PARENT / "outputs" / "paper2" / "validate_q_lbl.json"))["silica fresh"]["C_LBL"])   # round 40: read from the record (was the literal 1/1.09)
# Round 34: with the observed scene (qp.Q_SCENE == "airs") the heating is evaluated in the
# physical form D_phys (U + W) - 4 pi B, which the line-by-line column confirms to 1 % without
# a calibration (validate_q_lbl.json 'obs_phys1.9'); the column above the layer is taken at the
# 25-km node, the nearest to the 24.5-km peak of the Pinatubo layer.
Z_SCENE_KM = 25.0
if qp.Q_SCENE == "airs":
    C_LBL = 1.0
_SCENE_F: dict = {}
_REC: dict = {}   # round 39: every printed number is also written to outputs/paper2/validate_q_pinatubo*.json

# tropical T(z), rho(z) — US std tropics, extended above 26 km
ZT_KM = np.array([14, 16, 17, 18, 20, 22, 24, 26, 28, 30, 32], float)
TT_K = np.array([213, 201, 194, 199, 206, 211, 215, 219, 223, 227, 231],
                float)
RHO = np.array([0.228, 0.166, 0.142, 0.122, 0.089, 0.064, 0.047, 0.034,
                0.025, 0.018, 0.014], float)

# observed anchors: tropical 30-hPa anomaly (Labitzke & McCormick 1992)
OBS_PEAK_K = (2.5, 3.0)           # Sep-Oct 1991, QBO not removed (+-1 K)
OBS_PEAK_T = (1991.7, 1992.1)
OBS_HEATING = (0.2, 0.3)          # K/day, Stenchikov et al. 1998

FIG_DIR = _PARENT / "figures"


def sulfate_tables(sigma: float) -> dict:
    """Per rmed on RMED_GRID_NM: colour ratio k525/k1020, absorption-side
    integral A = D int r_abs (U + W) dl [needs scene, filled later],
    emission integral E(T) = 2 D int r_abs pi B(T) dl, solar integral."""
    tab_sw = ext2alb.build_tables(PINATUBO_OPTICS)
    out = dict(rmed=RMED_GRID_NM, ratio=[], r_abs=[], k_anchor=[],
               i_sw=[])
    S_sw = qp.S0_W_M2 * ext2alb.solar_fraction(tab_sw["lam_m"][0], tab_sw["lam_m"][-1]) * ext2alb.solar_spectrum(tab_sw["lam_m"])   # round 33
    for rmed in RMED_GRID_NM:
        sp = ext2alb.psd_spectra(tab_sw, rmed, sigma)
        out["ratio"].append(ext2alb.k_ext_at(sp, 525.0)
                            / ext2alb.k_ext_at(sp, 1020.0))
        r_lw = qp.lw_abs_ratio_anchored(
            PINATUBO_OPTICS, [(rmed, sigma, 1.0)], LAM_LW, ANCHOR_NM)
        out["r_abs"].append(r_lw)
        k_abs_sw = np.clip(sp["k_ext"] - sp["k_sca"], 0.0, None)
        out["i_sw"].append(float(np.trapezoid(
            k_abs_sw / ext2alb.k_ext_at(sp, ANCHOR_NM) * S_sw,
            tab_sw["lam_m"])))
    for k in ("ratio", "i_sw"):
        out[k] = np.array(out[k])
    out["r_abs"] = np.array(out["r_abs"])       # (rmed, lam)
    return out


def tropical_scene() -> tuple[np.ndarray, float]:
    """U_lambda on LAM_LW (tropics cos-weighted CERES scene, Q0 recipe)
    and the SW geometry factor at the equatorial belt."""
    d = nc.Dataset(qp.ceres_path())
    lat = d.variables["lat"][:].filled(np.nan)
    olr = d.variables["toa_lw_all_mon"][:].filled(np.nan)
    olr_c = d.variables["toa_lw_clr_c_mon"][:].filled(np.nan)
    d.close()
    olr = np.where((olr >= 0.0) & (olr < 2000.0), olr, np.nan)
    olr_c = np.where((olr_c >= 0.0) & (olr_c < 2000.0), olr_c, np.nan)
    w = np.where(np.abs(lat) <= LAT_TROP, np.cos(np.deg2rad(lat)), 0.0)
    olr_t = float(np.nansum(np.nanmean(olr, axis=(0, 2)) * w) / w.sum())
    olr_ct = float(np.nansum(np.nanmean(olr_c, axis=(0, 2)) * w) / w.sum())
    lam_fit = np.geomspace(1e-6, 200e-6, 600)
    t_win = srflw.fit_t_win(olr_ct, lam_fit)
    U = srflw.piecewise_B_fast(LAM_LW, t_win)
    nu_cm = 1e-2 / LAM_LW
    m_win = (nu_cm >= 800.0) & (nu_cm <= 1250.0)
    w_clr = np.trapezoid(np.where(m_win, U, 0.0), LAM_LW)
    c_win = np.clip(1.0 - (olr_ct - olr_t) / w_clr, 0.0, 1.0)
    U = np.where(m_win, U * c_win, U)
    print(f"  tropical scene: OLR {olr_t:.1f} (clr {olr_ct:.1f}) -> "
          f"T_win {t_win:.1f} K, c_win {c_win:.3f}")
    # SW geometry: tropics annual mean
    c = qp.srfmaps.load_ceres()
    A_ann = np.nanmean(c["A_zonal"], axis=0)
    w2 = np.where(np.abs(c["lat"]) <= LAT_TROP,
                  np.cos(np.deg2rad(c["lat"])), 0.0)
    A_t = float(np.nansum(A_ann * w2) / w2.sum())
    q_ins = qp.annual_mean_insolation(np.array([0.0]))[0]
    sw_geom = 0.5 + 2.0 * A_t * q_ins / qp.S0_W_M2
    if qp.Q_SCENE == "airs":
        lat_t = lat[np.abs(lat) <= LAT_TROP]
        lam_f, U_lat, W_f = qp.observed_scene(lat_t, zk=Z_SCENE_KM, t_lay=np.full(len(lat_t), qp.PIN_T_LAY))
        wt = np.cos(np.deg2rad(lat_t))
        U_f = (U_lat * wt[:, None]).sum(axis=0) / wt.sum()
        _SCENE_F.update(lam=lam_f, U=U_f, W=W_f)
        m_f = (1e-2 / lam_f >= 800.0) & (1e-2 / lam_f <= 1250.0)
        _REC.update(window_flux_observed_W_m2=float(np.trapezoid(np.where(m_f, U_f, 0.0), lam_f)),
                    window_flux_piecewise_W_m2=float(np.trapezoid(np.where(m_win, U, 0.0), LAM_LW)))
        print(f"  observed tropical scene at {Z_SCENE_KM:.0f} km: window flux "
              f"{np.trapezoid(np.where(m_f, U_f, 0.0), lam_f):.1f} W/m2 (piecewise {np.trapezoid(np.where(m_win, U, 0.0), LAM_LW):.1f})")
    return U, sw_geom


def q_hat_of(tab: dict, U: np.ndarray, sw_geom: float) -> dict:
    """A(rmed) [abs side] and E(rmed, T) [emission side] integrals."""
    if qp.Q_SCENE == "airs":
        lam_f, U_f, W_f = _SCENE_F["lam"], _SCENE_F["U"], _SCENE_F["W"]
        r_f = np.array([qp.on_grid(lam_f, LAM_LW, row) for row in tab["r_abs"]])
        A = np.trapezoid(qp.D_ABS * r_f * (U_f + W_f)[None, :], lam_f, axis=1) + tab["i_sw"] * sw_geom
        E = np.empty((len(tab["rmed"]), len(T_EMIS_GRID)))
        for j, t in enumerate(T_EMIS_GRID):
            B = np.pi * ext2alb.planck_B(lam_f, t)
            E[:, j] = np.trapezoid(2.0 * qp.D_EMI * r_f * B[None, :], lam_f, axis=1)
        return dict(A=A, E=E)
    W = qp.downwelling(LAM_LW)
    A = np.trapezoid(qp.D_LW * tab["r_abs"] * (U + W)[None, :],
                     LAM_LW, axis=1) + tab["i_sw"] * sw_geom
    E = np.empty((len(tab["rmed"]), len(T_EMIS_GRID)))
    for j, t in enumerate(T_EMIS_GRID):
        B = np.pi * ext2alb.planck_B(LAM_LW, t)
        E[:, j] = np.trapezoid(2.0 * qp.D_LW * tab["r_abs"] * B[None, :],
                               LAM_LW, axis=1)
    return dict(A=A, E=E)


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)

    # ---- GloSSAC tropics ----
    d = nc.Dataset(GLOSSAC)
    t_ym = d.variables["time"][:].astype(int)
    lat = d.variables["lat"][:].filled(np.nan)
    alt = d.variables["alt"][:].filled(np.nan)
    wl = d.variables["wavelengths_glossac"][:].astype(float)
    ext = d.variables["Glossac_Aerosol_Extinction_Coefficient"][:]
    d.close()
    i525, i1020 = int(np.argmin(np.abs(wl - 525))), int(
        np.argmin(np.abs(wl - 1020)))
    wlat = np.where(np.abs(lat) <= LAT_TROP, np.cos(np.deg2rad(lat)), 0.0)
    iz = (alt >= Z_MIN_KM) & (alt <= Z_MAX_KM)
    z_km = alt[iz]

    def trop(i_wl, ym_lo, ym_hi):
        m = (t_ym >= ym_lo) & (t_ym <= ym_hi)
        e = ext[m][:, :, iz, i_wl].filled(np.nan)      # (t, lat, z)
        k = np.nansum(e * wlat[None, :, None], axis=1) / wlat.sum()
        return t_ym[m], k * 1e-3                        # 1/km -> 1/m

    _, k525_bg = trop(i525, *YM_BG)
    _, k1020_bg = trop(i1020, *YM_BG)
    ym, k525 = trop(i525, *YM_RUN)
    _, k1020 = trop(i1020, *YM_RUN)
    k525a = np.clip(k525 - np.nanmean(k525_bg, axis=0)[None, :], 0.0, None)
    k1020a = np.clip(k1020 - np.nanmean(k1020_bg, axis=0)[None, :],
                     0.0, None)
    t_yr = (ym // 100) + ((ym % 100) - 0.5) / 12.0
    print(f"GloSSAC tropics loaded: {len(ym)} months, "
          f"peak k525 anomaly {np.nanmax(k525a):.2e} /m")

    # ---- scene + sulfate tables ----
    print("\nCERES tropical scene ...")
    U, sw_geom = tropical_scene()
    print("sulfate Mie tables (LW per rmed) ...")
    tabs = {s: sulfate_tables(s) for s in
            (SIGMA_S,) + SIGMA_BRACKET}
    qhats = {s: q_hat_of(tabs[s], U, sw_geom) for s in tabs}

    # ---- monthly colour ratio -> rmed(t) ----
    wz = np.where(np.isfinite(k525a), k525a, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio_t = (np.nansum(k525a * wz, axis=1)
                   / np.nansum(k1020a * wz, axis=1))
    rmed_t = {}
    for s, tab in tabs.items():
        r_sorted = tab["ratio"][::-1]        # ratio decreases with rmed
        rm_sorted = tab["rmed"][::-1]
        rmed_t[s] = np.interp(np.clip(ratio_t, r_sorted.min(),
                                      r_sorted.max()),
                              r_sorted, rm_sorted)
    print(f"colour ratio: pre-peak {ratio_t[3]:.2f} -> "
          f"late-1991 {ratio_t[np.argmin(np.abs(t_yr - 1991.9))]:.2f} "
          f"-> rmed {rmed_t[SIGMA_S][np.argmin(np.abs(t_yr - 1991.9))]:.0f}"
          " nm (sigma 1.6)")

    # ---- Q(z, t) and Newtonian integration ----
    T_z = np.interp(z_km, ZT_KM, TT_K)
    rho_z = np.interp(z_km, ZT_KM, RHO)

    def integrate(sigma, tau_r_d):
        tab, qh = tabs[sigma], qhats[sigma]
        dTdt = np.full((len(ym), len(z_km)), np.nan)
        for n in range(len(ym)):
            A_n = np.interp(rmed_t[sigma][n], tab["rmed"], qh["A"])
            E_n = np.array([np.interp(rmed_t[sigma][n], tab["rmed"],
                                      qh["E"][:, j])
                            for j in range(len(T_EMIS_GRID))])
            E_z = np.interp(T_z, T_EMIS_GRID, E_n)
            q_hat_z = C_LBL * (A_n - E_z)
            dTdt[n] = np.where(np.isfinite(k525a[n]),
                               q_hat_z * k525a[n] / (rho_z * CP) * 86400.0,
                               0.0)
        dT = np.zeros((len(ym) + 1, len(z_km)))
        dt_d = 365.25 / 12.0
        f = np.exp(-dt_d / tau_r_d)          # exact exponential step
        for n in range(len(ym)):
            dT[n + 1] = dT[n] * f + dTdt[n] * tau_r_d * (1.0 - f)
        return dTdt, dT[1:]

    # column OD sanity
    tau525 = np.nansum(k525a * 500.0, axis=1)       # 0.5-km grid
    print(f"tropical tau525 anomaly peak: {np.nanmax(tau525):.3f} "
          "(literature ~0.15-0.2 late 1991)")

    dTdt, dT = integrate(SIGMA_S, TAU_RELAX_D)
    dT_lo = integrate(SIGMA_S, TAU_RELAX_RANGE_D[0])[1]
    dT_hi = integrate(SIGMA_S, TAU_RELAX_RANGE_D[1])[1]

    i30 = (z_km >= 23.5) & (z_km <= 25.5)      # ~30 hPa
    series = np.nanmean(dT[:, i30], axis=1)
    series_lo = np.nanmean(dT_lo[:, i30], axis=1)
    series_hi = np.nanmean(dT_hi[:, i30], axis=1)
    n_pk = int(np.nanargmax(series))
    hr_pk = float(np.nanmax(dTdt))
    n_hr = np.unravel_index(int(np.nanargmax(dTdt)), dTdt.shape)
    hr_series = np.nanmean(dTdt[:, i30], axis=1)
    _i19 = int(np.argmin(np.abs(t_yr - 1991.9)))
    _REC.update(scene=qp.Q_SCENE, sigma=SIGMA_S, tau525_anomaly_peak=float(np.nanmax(tau525)),
                color_ratio_prepeak=float(ratio_t[3]), color_ratio_late1991=float(ratio_t[_i19]),
                rmed_nm_late1991=float(rmed_t[SIGMA_S][_i19]),
                reff_um_late1991=float(rmed_t[SIGMA_S][_i19] * np.exp(2.5 * np.log(SIGMA_S) ** 2) * 1e-3),
                peak_heating_K_day=hr_pk, peak_heating_z_km=float(z_km[n_hr[1]]), peak_heating_year=float(t_yr[n_hr[0]]),
                published_heating_K_day=list(OBS_HEATING), peak_over_published=[hr_pk / OBS_HEATING[1], hr_pk / OBS_HEATING[0]],
                radiative_only_peak_dT_30hPa_K=float(series[n_pk]), radiative_only_peak_year=float(t_yr[n_pk]),
                radiative_only_peak_dT_tau_r_range_K=[float(np.nanmax(series_lo)), float(np.nanmax(series_hi))],
                observed_peak_dT_K=list(OBS_PEAK_K), tau_r_d=float(TAU_RELAX_D), tau_r_range_d=list(TAU_RELAX_RANGE_D))
    print(f"\n--- Q chain (sigma = {SIGMA_S}, LBL-calibrated x"
          f"{C_LBL:.2f}) ---")
    print(f"  peak heating {hr_pk:.2f} K/day at {z_km[n_hr[1]]:.1f} km, "
          f"{t_yr[n_hr[0]]:.2f} (published {OBS_HEATING[0]}-"
          f"{OBS_HEATING[1]} K/day, Stenchikov et al. 1998)")

    # (i) radiative-only upper bound
    print(f"\n--- (i) radiative-only Newtonian bound (tau_r = "
          f"{TAU_RELAX_D:.0f} d) ---")
    print(f"  peak dT(30 hPa) = {series[n_pk]:.1f} K at {t_yr[n_pk]:.2f} "
          f"(tau_r range: {np.nanmax(series_lo):.1f}-"
          f"{np.nanmax(series_hi):.1f} K)")
    print(f"  observed: +{OBS_PEAK_K[0]}-{OBS_PEAK_K[1]} K at "
          f"{OBS_PEAK_T[0]}-{OBS_PEAK_T[1]} "
          "(Labitzke & McCormick 1992; QBO not removed, +-1 K)")
    print("  -> the overshoot is the known dynamical export: the heating "
          "drives enhanced tropical\n     upwelling whose adiabatic "
          "cooling removes most of the deposited heat (Kinne et al.\n"
          "     1992; Young et al. 1994) — T is a diluted observable; "
          "Q is the direct one.")

    # (ii) inversion: effective damping time from the observed peak
    obs_mid = 0.5 * (OBS_PEAK_K[0] + OBS_PEAK_K[1])
    tau_eff = obs_mid / float(np.nanmax(hr_series))
    _, dT_eff = integrate(SIGMA_S, tau_eff)
    series_eff = np.nanmean(dT_eff[:, i30], axis=1)
    print(f"\n--- (ii) closure inversion ---")
    print(f"  tau_eff = observed peak / measured peak heating = "
          f"{obs_mid:.2f} K / {np.nanmax(hr_series):.2f} K/day = "
          f"{tau_eff:.0f} d")
    print(f"  vs radiative tau_r = {TAU_RELAX_D:.0f} ({TAU_RELAX_RANGE_D[0]:.0f}-"
          f"{TAU_RELAX_RANGE_D[1]:.0f}) d -> dynamics exports "
          f"~{(1.0 - tau_eff / TAU_RELAX_D) * 100:.0f}% of the deposited "
          "heat")
    _REC.update(peak_heating_30hPa_mean_K_day=float(np.nanmax(hr_series)), tau_eff_d=float(tau_eff),
                exported_fraction=float(1.0 - tau_eff / TAU_RELAX_D), overshoot_radiative_over_observed=float(series[n_pk] / obs_mid),
                sigma_bracket_rel={})
    for s in SIGMA_BRACKET:
        pk = float(np.nanmax(np.nanmean(
            integrate(s, TAU_RELAX_D)[1][:, i30], axis=1)))
        _REC["sigma_bracket_rel"][str(s)] = float(pk / series[n_pk] - 1)
        print(f"  sigma = {s}: radiative-bound peak {pk:.1f} K "
              f"({(pk / series[n_pk] - 1) * 100:+.0f}%)")

    # ---- far-IR tail bracket (beyond the Palmer & Williams 25-um limit)
    # No optical constants exist in-repo past 24.5 um; bracket the omitted
    # 24.5-50 um contribution with (a) the 24.5-um complex index frozen,
    # (b) Im(m) decaying as a Lorentz far wing (24.5/lam)^2, Re frozen.
    from sage3.mie import mie_efficiencies
    from sage3.psd import LognormalPSD
    n_pk_m = int(np.nanargmax(np.nanmax(k525a, axis=1)))
    rmed_pk = float(rmed_t[SIGMA_S][n_pk_m])
    lam_t = np.geomspace(24.5e-6, 50e-6, 80)
    ri = ext2alb.MATERIALS[PINATUBO_OPTICS]["loader"]()
    m0 = complex(ri(np.array([24.4e-6]))[0])
    tab_s = ext2alb.build_tables(PINATUBO_OPTICS)
    sp_pk = ext2alb.psd_spectra(tab_s, rmed_pk, SIGMA_S)
    k525_n0 = ext2alb.k_ext_at(sp_pk, 525.0)
    lnr0, lns = np.log(rmed_pk * 1e-9), np.log(SIGMA_S)
    r = np.exp(np.linspace(lnr0 - 4 * lns, lnr0 + 4 * lns, 60))
    psd = LognormalPSD(rmed_pk * 1e-9, SIGMA_S, n0_m3=1.0)
    geom = np.pi * r**2 * psd.dn_dr(r)
    U_t = srflw.piecewise_B_fast(lam_t, srflw.fit_t_win(
        280.0, np.geomspace(1e-6, 200e-6, 600)))   # T_fir regime anyway
    B_t = np.pi * ext2alb.planck_B(lam_t, qp.PIN_T_LAY)
    print("\n--- far-IR tail bracket (24.5-50 um, peak-month PSD "
          f"rmed = {rmed_pk:.0f} nm) ---")
    for lbl_v, m_of_lam in [
            ("Im frozen at 24.5 um",
             lambda lam: m0),
            ("Im ~ (24.5/lam)^2 far wing",
             lambda lam: complex(m0.real,
                                 m0.imag * (24.5e-6 / lam) ** 2))]:
        k_abs_t = np.zeros(len(lam_t))
        for j, lam_j in enumerate(lam_t):
            x = 2.0 * np.pi * r / lam_j
            _, _, qa = mie_efficiencies(x, m_of_lam(lam_j))
            k_abs_t[j] = np.trapezoid(qa * geom, r)
        r_abs_t = k_abs_t / k525_n0
        if qp.Q_SCENE == "airs":
            U_tt = np.interp(lam_t, _SCENE_F["lam"], _SCENE_F["U"] + _SCENE_F["W"])
            dq = float(np.trapezoid(r_abs_t * (qp.D_ABS * U_tt - 2.0 * qp.D_EMI * B_t), lam_t))
        else:
            dq = C_LBL * float(np.trapezoid(
                r_abs_t * (qp.D_LW * U_t - 2.0 * qp.D_LW * B_t), lam_t))
        base = C_LBL * (np.interp(rmed_pk, tabs[SIGMA_S]["rmed"],
                                  qhats[SIGMA_S]["A"])
                        - np.interp(qp.PIN_T_LAY, T_EMIS_GRID, np.array(
                            [np.interp(rmed_pk, tabs[SIGMA_S]["rmed"],
                                       qhats[SIGMA_S]["E"][:, j])
                             for j in range(len(T_EMIS_GRID))])))
        _REC.setdefault("far_ir_tail_rel", {})[lbl_v] = float(dq / base)
        print(f"  {lbl_v:30s}: dq_hat = {dq:+.2f} W/m^2 per unit k525 "
              f"({dq / base * 100:+.0f}% of the 4-24.5 um q_hat)")

    import json as _json
    _out_json = _PARENT / "outputs" / "paper2" / ("validate_q_pinatubo.json" if qp.Q_SCENE == "airs" else f"validate_q_pinatubo_{qp.Q_SCENE}.json")
    with open(_out_json, "w") as fh:
        _REC["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
        _REC["optics"] = PINATUBO_OPTICS + ": Palmer-Williams 75 wt % at 215 K"
        _json.dump(_REC, fh, indent=1)
    print(f"wrote {_out_json}")
    if qp.Q_SCENE != "airs":
        return   # the variant scene writes its record only; the paper figure is the observed scene

    # ---------------- figure (paper style, round 35) ----------------
    from paper2_style import DOUBLE_IN, apply as _style, letter, legend_height_in
    _style()
    leg_h = legend_height_in(2, 1)
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_IN, 0.86 * DOUBLE_IN + leg_h))
    yticks = [1991, 1992, 1993, 1994, 1995, 1996]

    def _year_axis(ax, lo=1991.0, hi=1996.0):
        ax.set_xlim(lo, hi)
        ax.set_xticks([y for y in yticks if lo <= y <= hi])
        ax.set_xticklabels([f"{y:d}" if y % 2 == 1 else "" for y in yticks if lo <= y <= hi])
        ax.set_xlabel("year")

    ax = axes[0, 0]
    pc = ax.pcolormesh(t_yr, z_km, (k525a * 1e3).T, cmap="magma_r", shading="nearest", rasterized=True)
    cb = fig.colorbar(pc, ax=ax, location="top", pad=0.03)
    cb.set_label("$k_{525}$ anomaly [km$^{-1}$]")
    cb.set_ticks([0, 0.005, 0.010, 0.015]); cb.set_ticklabels(["0", "0.005", "0.01", "0.015"])
    _year_axis(ax)
    ax.set_ylabel("altitude [km]")
    letter(ax, "(a)", x=0.80)

    ax = axes[0, 1]
    m_ok = tau525 > 0.01                    # ratio defined only where
    ax.plot(t_yr, np.where(m_ok, ratio_t, np.nan), "k-", lw=1.2)
    ax.set_ylabel("$k_{525}/k_{1020}$")
    ax2 = ax.twinx()
    ax2.plot(t_yr, np.where(m_ok, rmed_t[SIGMA_S], np.nan), color="tab:blue", lw=1.2)
    ax2.set_ylabel("$r_\\mathrm{med}$ [nm]", color="tab:blue")
    ax2.tick_params(axis="y", colors="tab:blue")
    _year_axis(ax, 1991.0, 1995.0)
    letter(ax, "(b)")

    ax = axes[1, 0]
    pc = ax.pcolormesh(t_yr, z_km, dTdt.T, cmap="inferno_r", shading="nearest", rasterized=True)
    cb = fig.colorbar(pc, ax=ax, location="top", pad=0.03)
    cb.set_label("heating [K day$^{-1}$]")
    _year_axis(ax)
    ax.set_ylabel("altitude [km]")
    letter(ax, "(c)", x=0.80)

    ax = axes[1, 1]
    ax.fill_between(t_yr, series_lo, series_hi, color="tab:blue", alpha=0.2, lw=0)
    ax.plot(t_yr, series, color="tab:blue", lw=1.2, ls="--")
    ax.plot(t_yr, series_eff, color="tab:green", lw=1.5)
    ax.fill_between(OBS_PEAK_T, OBS_PEAK_K[0], OBS_PEAK_K[1], color="tab:red", alpha=0.45, lw=0)
    ax.set_yscale("log"); ax.set_ylim(0.06, 80)
    ax.set_yticks([0.1, 1, 10]); ax.set_yticklabels(["0.1", "1", "10"])
    _year_axis(ax)
    ax.set_ylabel("$\\Delta T$ at 30 hPa [K]")
    letter(ax, "(d)", x=0.80)

    H = fig.get_size_inches()[1]
    fig.tight_layout(rect=(0, leg_h / H, 1, 1))
    hh = [plt.Line2D([], [], color="tab:blue", ls="--", lw=1.2, label=f"radiative only, $\\tau_r={TAU_RELAX_D:.0f}$ d"),
          plt.Rectangle((0, 0), 1, 1, color="tab:blue", alpha=0.2, lw=0, label="$\\tau_r=30$–$100$ d"),
          plt.Line2D([], [], color="tab:green", lw=1.5, label=f"$\\tau_\\mathrm{{eff}}={tau_eff:.0f}$ d"),
          plt.Rectangle((0, 0), 1, 1, color="tab:red", alpha=0.45, lw=0, label="observed peak")]
    fig.legend(hh, [h.get_label() for h in hh], loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False)
    out = FIG_DIR / "validate_q_pinatubo.png"
    fig.savefig(out)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
