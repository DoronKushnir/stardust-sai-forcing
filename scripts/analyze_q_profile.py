"""
analyze_q_profile.py — Q0: the stratospheric volumetric heating rate per unit
measured extinction.

The B3 chain (analyze_srf_lw.py) computes the layer net radiative heating

  H = int D tau_abs [U_l - 2 pi B_l(T_lay)] dl

only as an intermediate of the FDH adjustment, then discards it.  Here H is
promoted to a primary observable: the aerosol perturbation to the
stratospheric heating rate, Q [W/m^3], built entirely from measured inputs
(occultation extinction, CERES OLR, layer temperature) with no climate-model
step — the same epistemic status as the SRF chain itself.

Per unit local measured extinction k_ext(449 nm) [1/m] the volumetric rate is

  q_hat(phi, T) = int r_abs(l) { D [U_l(phi) + W_l] - 2 D pi B_l(T) } dl
                + int r_abs^SW(l) S_l dl * [ f_day + 2 A(phi) <q>(phi)/S0 ] ,

with r_abs = k_abs/k_ext(449) the PSD-integrated Mie absorption ratio (same
spectra as B3), U the CERES-fitted upwelling scene (clear/cloud window
split, B3), W the downwelling — pi B(T_CO2) on the opaque 600-800 cm^-1
band, ~0 in the window and (dry stratosphere above, tau~0.01 at 25 um) in
the far IR — and the solar term the diurnal-mean direct-beam absorption
(f_day = 1/2 annually at every latitude; beam slant path x horizontal
projection cancel) plus the reflected upwelling (albedo A, annual-mean
insolation <q>).  Q = q_hat * k449;  dT/dt = Q/(rho c_p);  the Newtonian
equilibrium is dT_eq = (Q/rho c_p) tau_r with tau_r ~ 50 (30-100) d at
20 km (Fels 1982; Dickinson 1973).

Bracketed systematics: opaque-band treatment (window-only lower bound: in an
opaque band U = W = pi B(T_air) and the aerosol term vanishes), absorption
secant D 1.66 vs 1.9 (physical, Sec. 6c), emission secant 2 (exact thin
layer) vs 1.66 (B3/RRTMG convention), T_lay +/- 5 K, O3 notch, and a
hypothetical solar-band impurity Im(m) += 1e-3 (occultation cannot measure
SSA — the one genuinely new blind spot of the Q observable).

Sanity anchor: Pinatubo — sulfate (Palmer & Williams to 25 um), r_eff ~ 0.5
um, tropical tau_550 ~ 0.15 at ~24 km, compared with the observed ~0.2-0.3
K/day (Stenchikov et al. 1998; Labitzke & McCormick 1992).

Usage:  python scripts/analyze_q_profile.py
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import miepython
import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))

from sage3.mie import mie_efficiencies
from sage3.psd import LognormalPSD

_spec = importlib.util.spec_from_file_location(
    "srflw", _THIS.parent / "analyze_srf_lw.py")
srflw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(srflw)
srfmaps = srflw.srfmaps
ext2alb = srflw.ext2alb

ANCHOR_NM = ext2alb.ANCHOR_NM
NOMINAL_RMED_NM = ext2alb.NOMINAL_RMED_NM
NOMINAL_SIGMA = ext2alb.NOMINAL_SIGMA
D_LW = srflw.D_LW                 # absorption secant (B3 convention)
T_CO2 = srflw.T_CO2
N_RAD = srflw.N_RAD
LAM_LW_UM = srflw.LAM_LW_UM
N_LAM_LW = srflw.N_LAM_LW

S0_W_M2 = 1361.0
T_SUN_K = ext2alb.T_SUN_K
CP_J_KG_K = 1004.0
EARTH_AREA_M2 = 5.101e14
LAYER_FWHM_M = 5.0e3              # nominal SAI shell thickness (~18-23 km)
RHO_20KM = 0.0889                 # US standard [kg/m^3]
TAU_RELAX_D = 50.0                # Newtonian relaxation at 20 km
TAU_RELAX_RANGE_D = (30.0, 100.0)
F_LOCAL_EQ = 9.2                  # 2-D steady tropical injection, local
                                  # 20-km equatorial enhancement (Sec. 6b)
RO_PRECISION_K = 0.1              # GNSS-RO monthly zonal-mean class

# Tropical profile for the vertical panel (z, T, rho) — US std tropics
Z_KM = np.array([14, 16, 17, 18, 20, 22, 24, 26], float)
T_TROP_K = np.array([213, 201, 194, 199, 206, 211, 215, 219], float)
RHO_TROP = np.array([0.228, 0.166, 0.142, 0.122, 0.089, 0.064, 0.047,
                     0.034], float)

# Pinatubo anchor
PIN_RMED_NM, PIN_SIGMA = 290.0, 1.6      # r_eff ~ 0.5 um
PIN_TAU_550 = 0.15                       # tropical mean, late 1991
PIN_ALT_KM, PIN_FWHM_M = 24.0, 6.0e3   # layer spanned ~20-27 km
PIN_T_LAY = 218.0
PIN_LAM_MAX_UM = 24.5                    # Palmer & Williams table limit

# Round 34 (the author: "make sure that this section is consistent with all the changes made in the
# previous section"): the longwave factor of Sect. 4 has stood on the observed AIRS/CERES spectrum
# since round 15, the heating observable still stood on the piecewise CERES-fitted scene with its
# conventions (D = 1.66, 2 D pi B) and a line-by-line calibration per material.  Q_SCENE=airs
# (default) evaluates q_hat on the same observed spectrum, carried to the layer through the column
# above it exactly as analyze_lw_above_layer.py does, in the physical form
#     q_hat_LW = int r_abs [ D_phys (U + W) - 4 pi B(T_lay) ] dl ,   D_phys = 1.90 ,
# with W the emission of the column above the layer (HITRAN, the masking column of Sect. 4) and
# D_phys the flux-to-actinic ratio of the line-by-line field (validate_q_lbl.py).  On the
# line-by-line column this form is within 1 % of the exact heating for silica and alumina and
# returns the carbonates' sign (validate_q_lbl.json, 'obs_phys1.9'), so no calibration is carried.
# Q_SCENE=piecewise reproduces the earlier recipe.
Q_SCENE = os.environ.get("Q_SCENE", "airs")
D_PHYS = 1.90
D_ABS, D_EMI = (D_PHYS, 2.0) if Q_SCENE == "airs" else (D_LW, D_LW)

FIG_DIR = _PARENT / "figures"
OUT_JSON = _PARENT / "outputs" / "paper2" / ("q_profile.json" if Q_SCENE == "airs" else f"q_profile_{Q_SCENE}.json")

_LWAB = None


def lwab_module():
    global _LWAB
    if _LWAB is None:
        sp = importlib.util.spec_from_file_location("lwab", _THIS.parent / "analyze_lw_above_layer.py")
        _LWAB = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(_LWAB)
    return _LWAB


def above_slab(zk: float = 20.0):
    """(lam ascending on the line-by-line grid, flux transmission tbar, emission wdown) of the gas
    column above zk km: the slab of analyze_lw_above_layer.tbar_and_wdown."""
    lw = lwab_module()
    ab = lw.gas_spectra_above(zk)
    lam = (1.0e-2 / ab["nu"])[::-1]
    tau_g = {g: ab[f"tau_{g}"] for g in lw.GASES}
    tau_tot = sum(tau_g.values())
    tbar = np.exp(-lw.D_LW * tau_tot)[::-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        t_dw = sum(tau_g[g] * ab[f"trep_{g}"] for g in lw.GASES) / np.where(tau_tot > 0, tau_tot, 1.0)
    t_dw = np.where(tau_tot > 1e-12, t_dw, 230.0)[::-1]
    _H, _C, _K = 6.62607015e-34, 2.99792458e8, 1.380649e-23
    B_dw = np.pi * (2.0 * _H * _C**2 / lam**5) / np.expm1(_H * _C / (lam * _K * t_dw))
    return lam, tbar, (1.0 - tbar) * B_dw


def observed_scene(lat: np.ndarray, zk: float = 20.0, months=None, t_lay=None):
    """The observed longwave scene at the layer: (lam, U[lat, lam], W[lam]).  U is the AIRS
    all-sky top-of-atmosphere spectrum carried down through the column above zk,
    U = (U_toa - W) / tbar, the layer Planck function where that column is opaque."""
    lw = lwab_module()
    lam, tbar, wdown = above_slab(zk)
    U_toa = lw.airs.scene_U_toa(lam, np.asarray(lat, float), "all", months=months)
    if t_lay is None:
        t_lay = srflw.t_layer(np.asarray(lat, float))
    B_lay = np.array([np.pi * ext2alb.planck_B(lam, float(t)) for t in np.atleast_1d(t_lay)])
    ok = tbar >= lw.TBAR_MIN
    U = np.where(ok[None, :], (U_toa - wdown[None, :]) / np.where(ok, tbar, 1.0)[None, :], B_lay)
    return lam, U, wdown


def on_grid(lam_out: np.ndarray, lam_in: np.ndarray, r: np.ndarray) -> np.ndarray:
    return np.interp(lam_out, lam_in, r, left=0.0, right=0.0)
SAI = ext2alb.SAI_MATERIALS
COL = ext2alb.MATERIAL_COLORS


def ceres_path() -> str:
    """srflw.CERES_PATH."""
    return str(Path(srflw.CERES_PATH))


def lw_abs_ratio_anchored(material: str,
                          psd_list: list[tuple[float, float, float]],
                          lam_m: np.ndarray, anchor_nm: float) -> np.ndarray:
    """srflw.lw_abs_ratio with a selectable anchor channel."""
    ri = ext2alb.MATERIALS[material]["loader"]()
    m_arr = ri(lam_m)
    tab = ext2alb.build_tables(material)
    k_abs = np.zeros(len(lam_m))
    k0 = 0.0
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
        k0 += w * ext2alb.k_ext_at(sp, anchor_nm)
    return k_abs / k0


def sw_abs_ratio(material: str,
                 psd_list: list[tuple[float, float, float]],
                 anchor_nm: float,
                 dk_im: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """k_abs(lambda)/k_ext(anchor) on the cached SW grid (0.25-4 um).
    dk_im > 0 adds a hypothetical impurity to Im(m) (SSA blind spot)."""
    tab = ext2alb.build_tables(material)
    lam_m, r = tab["lam_m"], tab["r_m"]
    if dk_im == 0.0:
        k_abs = np.zeros(len(lam_m))
        k0 = 0.0
        for rmed_nm, sigma, w in psd_list:
            sp = ext2alb.psd_spectra(tab, rmed_nm, sigma)
            k_abs += w * np.clip(sp["k_ext"] - sp["k_sca"], 0.0, None)
            k0 += w * ext2alb.k_ext_at(sp, anchor_nm)
        return lam_m, k_abs / k0
    ri = ext2alb.MATERIALS[material]["loader"]()
    m_arr = ri(lam_m)
    k_abs = np.zeros(len(lam_m))
    k0 = 0.0
    for rmed_nm, sigma, w in psd_list:
        psd = LognormalPSD(rmed_nm * 1e-9, sigma, n0_m3=1.0)
        geom = np.pi * r**2 * psd.dn_dr(r)
        for j, (lam, m) in enumerate(zip(lam_m, m_arr)):
            x = 2.0 * np.pi * r / lam
            m_mpy = complex(m.real, -(abs(m.imag) + dk_im))
            qe, qs, _, _ = miepython.efficiencies_mx(m_mpy, x)
            k_abs[j] += w * np.trapezoid((qe - qs) * geom, r)
        sp = ext2alb.psd_spectra(tab, rmed_nm, sigma)
        k0 += w * ext2alb.k_ext_at(sp, anchor_nm)
    return lam_m, k_abs / k0


def downwelling(lam_m: np.ndarray) -> np.ndarray:
    """W_lambda at ~20 km: pi B(T_CO2) on the opaque 600-800 cm^-1 band;
    ~0 in the window and far IR (dry stratosphere above, tau ~ 0.01)."""
    nu_cm = 1e-2 / lam_m
    W = np.zeros(len(lam_m))
    m_co2 = (nu_cm >= 600.0) & (nu_cm < 800.0)
    W[m_co2] = np.pi * ext2alb.planck_B(lam_m[m_co2], T_CO2)
    return W


def q_lw_hat(r_abs: np.ndarray, U: np.ndarray, W: np.ndarray,
             t_lay: float, lam_m: np.ndarray,
             d_abs: float | None = None, d_emi: float | None = None,
             mask: np.ndarray | None = None) -> float:
    """int r_abs [D_a (U + W) - 2 D_e pi B(T_lay)] dl  [W/m^2 per unit
    k449].  Defaults: the scene's form (D_ABS, D_EMI): D_phys and the exact
    4 pi B with the observed scene, D = 1.66 on both with the piecewise one."""
    if d_abs is None:
        d_abs = D_ABS
    if d_emi is None:
        d_emi = D_EMI
    B = np.pi * ext2alb.planck_B(lam_m, t_lay)
    integrand = r_abs * (d_abs * (U + W) - 2.0 * d_emi * B)
    if mask is not None:
        integrand = np.where(mask, integrand, 0.0)
    return float(np.trapezoid(integrand, lam_m))


def annual_mean_insolation(lat_deg: np.ndarray) -> np.ndarray:
    """Annual-mean TOA insolation [W/m^2] (circular orbit)."""
    phi = np.deg2rad(lat_deg)[:, None]
    days = np.arange(365.0)[None, :] + 0.5
    delta = np.deg2rad(23.44) * np.sin(2.0 * np.pi * (days - 80.0) / 365.25)
    h0 = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0))
    q = (S0_W_M2 / np.pi) * (h0 * np.sin(phi) * np.sin(delta)
                             + np.cos(phi) * np.cos(delta) * np.sin(h0))
    return q.mean(axis=1)


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    lam_m = np.geomspace(LAM_LW_UM[0] * 1e-6, LAM_LW_UM[1] * 1e-6, N_LAM_LW)
    lam_fit = np.geomspace(1e-6, 200e-6, 600)
    nu_cm = 1e-2 / lam_m
    m_win = (nu_cm >= 800.0) & (nu_cm <= 1250.0)
    m_co2 = (nu_cm >= 600.0) & (nu_cm < 800.0)

    # ---- CERES scene (identical recipe to B3) ----
    print("CERES OLR -> scene ...")
    import netCDF4 as nc
    d = nc.Dataset(ceres_path())
    lat = d.variables["lat"][:].filled(np.nan)
    olr = d.variables["toa_lw_all_mon"][:].filled(np.nan)
    olr_c = d.variables["toa_lw_clr_c_mon"][:].filled(np.nan)
    d.close()
    olr = np.where((olr >= 0.0) & (olr < 2000.0), olr, np.nan)
    olr_c = np.where((olr_c >= 0.0) & (olr_c < 2000.0), olr_c, np.nan)
    olr_zonal = np.nanmean(olr, axis=(0, 2))
    olr_clr_zonal = np.nanmean(olr_c, axis=(0, 2))
    t_win = np.array([srflw.fit_t_win(o, lam_fit) for o in olr_clr_zonal])
    U = np.array([srflw.piecewise_B_fast(lam_m, tw) for tw in t_win])
    w_clr = np.trapezoid(np.where(m_win, U, 0.0), lam_m, axis=1)
    c_win = np.clip(1.0 - (olr_clr_zonal - olr_zonal)
                    / np.where(w_clr > 0, w_clr, 1.0), 0.0, 1.0)
    U = np.where(m_win[None, :], U * c_win[:, None], U)
    W = downwelling(lam_m)
    T_lay = srflw.t_layer(lat)
    glob_w = np.cos(np.deg2rad(lat))
    lam_c, U_pw, W_pw = lam_m, U, W               # the piecewise scene, kept for the comparison rows
    if Q_SCENE == "airs":
        print("observed scene (AIRS spectrum carried to the layer) ...")
        lam_m, U, W = observed_scene(lat, t_lay=T_lay)
        nu_cm = 1e-2 / lam_m
        m_win = (nu_cm >= 800.0) & (nu_cm <= 1250.0)
        m_co2 = (nu_cm >= 600.0) & (nu_cm < 800.0)

    # ---- absorption ratio spectra ----
    print("absorption spectra (LW + SW) ...")
    fresh = [(NOMINAL_RMED_NM, NOMINAL_SIGMA, 1.0)]
    eq8 = [(NOMINAL_RMED_NM * N ** (1 / 3), NOMINAL_SIGMA, f / N)
           for N, f in ext2alb.COAG_EQUILIBRIUM_FN["8 Tg/yr"].items()]
    states_c = {(m, "fresh"): lw_abs_ratio_anchored(m, fresh, lam_c, ANCHOR_NM)
                for m in SAI}
    states_c[("silica", "eq 8 Tg/yr")] = lw_abs_ratio_anchored(
        "silica", eq8, lam_c, ANCHOR_NM)
    states = {k: on_grid(lam_m, lam_c, v) for k, v in states_c.items()}
    R: dict = {"materials": SAI, "lat": lat.tolist(), "scene": Q_SCENE, "D_abs": D_ABS, "D_emi": D_EMI}
    lam_sw, r_sw = sw_abs_ratio("silica", fresh, ANCHOR_NM)

    # solar spectrum normalised to S0 over the whole spectrum (round 33: the measured
    # spectrum of the chain, ext2alb.solar_spectrum; the Planck curve before)
    S_sw = S0_W_M2 * ext2alb.solar_fraction(lam_sw[0], lam_sw[-1]) * ext2alb.solar_spectrum(lam_sw)
    I_sw_sil = float(np.trapezoid(r_sw * S_sw, lam_sw))

    # reflected-SW geometry: CERES albedo + annual insolation
    c = srfmaps.load_ceres()
    A_ann = np.interp(lat, c["lat"], np.nanmean(c["A_zonal"], axis=0))
    q_ins = annual_mean_insolation(lat)
    sw_geom = 0.5 + 2.0 * A_ann * q_ins / S0_W_M2      # (lat,)

    # ---- q_hat per unit k449 ----
    print("\n--- q_hat = Q / k_ext(449)  [W/m^2]  (LW; SW; total) ---")
    print(f"{'material/state':22s} {'-60':>7s} {'-30':>7s} {'eq':>7s} "
          f"{'+30':>7s} {'+60':>7s} {'glob':>7s}")
    q_tot = {}
    for key, r_abs in states.items():
        q_lw = np.array([q_lw_hat(r_abs, U[i], W, T_lay[i], lam_m)
                         for i in range(len(lat))])
        q_sw = I_sw_sil * sw_geom if key[0] == "silica" else \
            float(np.trapezoid(
                sw_abs_ratio(key[0], fresh, ANCHOR_NM)[1] * S_sw,
                lam_sw)) * sw_geom
        q_tot[key] = dict(lw=q_lw, sw=q_sw, tot=q_lw + q_sw)
        row = [np.interp(lt, lat, q_lw + q_sw)
               for lt in (-60, -30, 0, 30, 60)]
        g = float(np.nansum((q_lw + q_sw) * glob_w) / np.sum(glob_w))
        q_tot[key]["glob"] = g
        lit = np.abs(lat) <= 60
        R[f"{key[0]} {key[1]}"] = dict(
            q_hat_glob=g, q_hat_eq=float(np.interp(0.0, lat, q_lw + q_sw)),
            q_hat_60N=float(np.interp(60.0, lat, q_lw + q_sw)),
            q_hat_min_le60=float((q_lw + q_sw)[lit].min()),
            q_hat_max_le60=float((q_lw + q_sw)[lit].max()),
            q_sw_glob=float(np.nansum(q_sw * glob_w) / np.sum(glob_w)),
            q_lw_zonal=q_lw.tolist(), q_sw_zonal=np.broadcast_to(q_sw, q_lw.shape).tolist())
        print(f"{key[0] + ' ' + key[1]:22s} "
              + " ".join(f"{v:7.2f}" for v in row) + f" {g:7.2f}")
    i_eq = np.argmin(np.abs(lat - 0))
    R["silica eq8 over fresh (eq)"] = (q_tot[("silica", "eq 8 Tg/yr")]["tot"][i_eq]
                                       / q_tot[("silica", "fresh")]["tot"][i_eq])
    print(f"  silica fresh SW part: {I_sw_sil * sw_geom[i_eq]:.2e} W/m^2 "
          f"at eq (I_sw = {I_sw_sil:.2e}) — pure silica does not absorb "
          "sunlight")

    # ---- per-Tg conversion (every material with its own k_m) ----
    per_tg = {}
    R["per_tg"] = {}
    for m in SAI:
        tab_m = ext2alb.build_tables(m)
        sp_m = ext2alb.psd_spectra(tab_m, NOMINAL_RMED_NM, NOMINAL_SIGMA)
        km_m = ext2alb.mass_ext_efficiency(sp_m, ANCHOR_NM, ext2alb.MATERIALS[m]["rho_kg_m3"])
        tau_m = km_m * 1e12 / EARTH_AREA_M2
        k_m = tau_m / (1.0645 * LAYER_FWHM_M)
        qh_m = q_tot[(m, "fresh")]
        dT_m = qh_m["tot"] * k_m / (RHO_20KM * CP_J_KG_K) * 86400.0
        per_tg[m] = dict(tau_tg=tau_m, k449_tg=k_m, dTdt=dT_m, dT_eq=dT_m * TAU_RELAX_D)
        g_m = float(np.nansum(dT_m * glob_w) / np.sum(glob_w))
        lit = np.abs(lat) <= 60
        R["per_tg"][m] = dict(
            tau449_per_tg=tau_m, peak_k449_per_tg=k_m,
            column_heating_W_m2_per_tg=qh_m["glob"] * tau_m,
            dTdt_K_day_eq=float(dT_m[i_eq]), dTdt_K_day_glob=g_m,
            dTdt_K_day_min_le60=float(dT_m[lit].min()), dTdt_K_day_max_le60=float(dT_m[lit].max()),
            dT_eq_K_glob=g_m * TAU_RELAX_D, dT_eq_K_eq=float(dT_m[i_eq]) * TAU_RELAX_D,
            dT_eq_K_range=[g_m * TAU_RELAX_RANGE_D[0], g_m * TAU_RELAX_RANGE_D[1]],
            plume_dTdt_K_day_eq=float(dT_m[i_eq]) * F_LOCAL_EQ)
    # round 35 (the author): the coagulated 8 Tg/yr silica state per teragram (its own mass extinction efficiency)
    sp_e = ext2alb.coag_equilibrium_spectra(ext2alb.build_tables("silica"), ext2alb.COAG_EQUILIBRIUM_FN["8 Tg/yr"])
    km_e = ext2alb.mass_ext_efficiency(sp_e, ANCHOR_NM, ext2alb.MATERIALS["silica"]["rho_kg_m3"])
    tau_e = km_e * 1e12 / EARTH_AREA_M2
    k_e = tau_e / (1.0645 * LAYER_FWHM_M)
    qh_e = q_tot[("silica", "eq 8 Tg/yr")]
    dT_e = qh_e["tot"] * k_e / (RHO_20KM * CP_J_KG_K) * 86400.0
    g_e = float(np.nansum(dT_e * glob_w) / np.sum(glob_w))
    R["per_tg"]["silica eq 8 Tg/yr"] = dict(
        tau449_per_tg=tau_e, tau449_per_tg_over_fresh=tau_e / per_tg["silica"]["tau_tg"],
        column_heating_W_m2_per_tg=qh_e["glob"] * tau_e,
        column_heating_over_fresh=qh_e["glob"] * tau_e / (q_tot[("silica", "fresh")]["glob"] * per_tg["silica"]["tau_tg"]),
        dTdt_K_day_eq=float(dT_e[i_eq]), dTdt_K_day_glob=g_e,
        dTdt_eq_over_fresh=float(dT_e[i_eq] / per_tg["silica"]["dTdt"][i_eq]))
    print(f"  coagulated silica (8 Tg/yr) per Tg: tau449 {tau_e:.3e} ({tau_e / per_tg['silica']['tau_tg']:.3f} of fresh), "
          f"dT/dt eq {dT_e[i_eq] * 1e3:.1f} mK/day ({dT_e[i_eq] / per_tg['silica']['dTdt'][i_eq]:.3f} of fresh), "
          f"column {qh_e['glob'] * tau_e:.4f} W/m2")
    # the latitude where the heating changes sign, and the scene brightness that balances the layer's emission
    R["sign_change_lat_south"] = {m: float(np.interp(0.0, per_tg[m]["dTdt"][lat < -40], lat[lat < -40])) for m in ("silica", "alumina")}
    print("  heating changes sign at latitude (south):", R["sign_change_lat_south"])
    tau_tg = per_tg["silica"]["tau_tg"]
    k449_tg = per_tg["silica"]["k449_tg"]
    qh = q_tot[("silica", "fresh")]
    dTdt = per_tg["silica"]["dTdt"]
    dT_eq = per_tg["silica"]["dT_eq"]
    g_dTdt = float(np.nansum(dTdt * glob_w) / np.sum(glob_w))
    g_dTeq = g_dTdt * TAU_RELAX_D
    for m in SAI:
        print(f"  {m:9s}: column heating {R['per_tg'][m]['column_heating_W_m2_per_tg']:+.4f} W/m2/Tg; "
              f"dT/dt eq {R['per_tg'][m]['dTdt_K_day_eq'] * 1e3:+.1f} mK/d, |lat|<=60 "
              f"{R['per_tg'][m]['dTdt_K_day_min_le60'] * 1e3:+.1f}..{R['per_tg'][m]['dTdt_K_day_max_le60'] * 1e3:+.1f} mK/d; "
              f"dT_eq glob {R['per_tg'][m]['dT_eq_K_glob']:+.2f} K")
    print(f"\n--- per 1 Tg silica (uniform shell, FWHM "
          f"{LAYER_FWHM_M / 1e3:.0f} km; tau449/Tg = {tau_tg:.2e}, "
          f"peak k449 = {k449_tg:.2e} /m) ---")
    print(f"  column heating H = {qh['glob'] * tau_tg:.3f} W/m^2/Tg "
          f"(global; vs SRF net -0.176 W/m^2/Tg)")
    print(f"  dT/dt: eq {dTdt[i_eq]:.4f}, global {g_dTdt:.4f} K/day")
    print(f"  dT_eq (tau_r = {TAU_RELAX_D:.0f} d): eq {dT_eq[i_eq]:.2f}, "
          f"global {g_dTeq:.2f} K "
          f"(range {g_dTdt * TAU_RELAX_RANGE_D[0]:.2f}-"
          f"{g_dTdt * TAU_RELAX_RANGE_D[1]:.2f} K)")
    print(f"  GNSS-RO monthly zonal-mean precision ~ {RO_PRECISION_K} K "
          f"-> uniform 1 Tg gives {g_dTeq / RO_PRECISION_K:.0f} sigma-class "
          "signal")
    print("  NOTE: this Newtonian dT_eq is the GLOBAL-MEAN of a sustained "
          "shell; the latitudinal\n  structure is flattened ~7x by the "
          "dynamical heat export measured in validate_q_pinatubo.py")
    print(f"  fresh tropical plume (f = {F_LOCAL_EQ}, Sec. 6b): "
          f"dT/dt = {dTdt[i_eq] * F_LOCAL_EQ:.3f} K/day locally "
          "(transient; equilibrium not reached before dispersal)")

    # aerosol self-damping vs Newtonian
    r_abs = states[("silica", "fresh")]
    dB = np.pi * (ext2alb.planck_B(lam_m, T_lay[i_eq] + 1.0)
                  - ext2alb.planck_B(lam_m, T_lay[i_eq] - 1.0)) / 2.0
    damp = 2.0 * D_EMI * k449_tg * float(np.trapezoid(r_abs * dB, lam_m))
    tau_self = RHO_20KM * CP_J_KG_K / damp / 86400.0
    print(f"  aerosol self-damping time {tau_self:.0f} d >> tau_r "
          f"{TAU_RELAX_D:.0f} d -> negligible feedback on the relaxation")

    # ---- vertical profile (tropics) ----
    print("\n--- tropical profile per 1 Tg (Gaussian shell at 20 km) ---")
    print(f"{'z[km]':>6s} {'T[K]':>6s} {'k449[1/m]':>10s} "
          f"{'Q[W/m^3]':>10s} {'dT/dt[K/d]':>11s}")
    sig_z = LAYER_FWHM_M / 2.355
    for z, t, rho in zip(Z_KM, T_TROP_K, RHO_TROP):
        kz = k449_tg * np.exp(-0.5 * ((z - 20.0) * 1e3 / sig_z) ** 2)
        q_z = (q_lw_hat(r_abs, U[i_eq], W, t, lam_m)
               + I_sw_sil * sw_geom[i_eq]) * kz
        print(f"{z:6.0f} {t:6.0f} {kz:10.2e} {q_z:10.2e} "
              f"{q_z / (rho * CP_J_KG_K) * 86400.0:11.4f}")

    # ---- systematics bracket (silica fresh, equator) ----
    print("\n--- systematics bracket (silica fresh, equator, "
          "q_lw [W/m^2 per unit k449]) ---")
    base = q_lw_hat(r_abs, U[i_eq], W, T_lay[i_eq], lam_m)
    rows = [
        (f"baseline (scene {Q_SCENE}, D_a = {D_ABS}, emission {2 * D_EMI:.2f} pi B, full 4-50 um)", base),
        ("window band only (opaque-elsewhere bound)",
         q_lw_hat(r_abs, U[i_eq], W, T_lay[i_eq], lam_m, mask=m_win)),
        ("window + CO2 band only",
         q_lw_hat(r_abs, U[i_eq], W, T_lay[i_eq], lam_m,
                  mask=m_win | m_co2)),
        ("D_a = 1.9 (physical window secant)",
         q_lw_hat(r_abs, U[i_eq], W, T_lay[i_eq], lam_m, d_abs=1.9)),
        ("D_a = 1.83 (centre of the limb-darkening bracket)",
         q_lw_hat(r_abs, U[i_eq], W, T_lay[i_eq], lam_m, d_abs=1.83)),
        ("D_a = 1.8",
         q_lw_hat(r_abs, U[i_eq], W, T_lay[i_eq], lam_m, d_abs=1.8)),
        ("D_e = 2 (exact thin-layer emissivity)",
         q_lw_hat(r_abs, U[i_eq], W, T_lay[i_eq], lam_m, d_emi=2.0)),
        ("conventions of the forcing chain (D = 1.66, 2 D pi B) on this scene",
         q_lw_hat(r_abs, U[i_eq], W, T_lay[i_eq], lam_m, d_abs=D_LW, d_emi=D_LW)),
        ("piecewise CERES-fitted scene with D = 1.66, 2 D pi B (the recipe before round 34)",
         q_lw_hat(states_c[("silica", "fresh")], U_pw[i_eq], W_pw, T_lay[i_eq], lam_c, d_abs=D_LW, d_emi=D_LW)),
        ("T_lay + 5 K",
         q_lw_hat(r_abs, U[i_eq], W, T_lay[i_eq] + 5.0, lam_m)),
        ("T_lay - 5 K",
         q_lw_hat(r_abs, U[i_eq], W, T_lay[i_eq] - 5.0, lam_m)),
        ("no CO2-band downwelling (W = 0)",
         q_lw_hat(r_abs, U[i_eq], np.zeros_like(W), T_lay[i_eq], lam_m)),
    ]
    if Q_SCENE != "airs":
        U_notch = srflw.piecewise_B_fast(lam_m, t_win[i_eq], include_notch=True)
        U_notch = np.where(m_win, U_notch * c_win[i_eq], U_notch)
        rows.append(("9.6-um O3 notch on",
                     q_lw_hat(r_abs, U_notch, W, T_lay[i_eq], lam_m)))
    # round 34: the same comparison per material and state, globally and at the equator
    R["forms"] = {}
    for key in states:
        f_ = {}
        for nm, (r_, U_, W_, l_, da, de) in {
                "adopted": (states[key], U, W, lam_m, D_ABS, D_EMI),
                "scene_conv166": (states[key], U, W, lam_m, D_LW, D_LW),
                "piecewise_conv166": (states_c[key], U_pw, W_pw, lam_c, D_LW, D_LW)}.items():
            z_ = np.array([q_lw_hat(r_, U_[i], W_, T_lay[i], l_, d_abs=da, d_emi=de) for i in range(len(lat))])
            f_[nm] = dict(glob=float(np.nansum(z_ * glob_w) / np.sum(glob_w)), eq=float(z_[i_eq]))
        R["forms"][f"{key[0]} {key[1]}"] = f_
        print(f"  forms {key[0] + ' ' + key[1]:20s} " + "; ".join(f"{k} glob {v['glob']:+.2f} eq {v['eq']:+.2f}" for k, v in f_.items()))
    R["systematics_silica_eq"] = {name: dict(value=v, rel=v / base - 1) for name, v in rows}
    for name, v in rows:
        print(f"  {name:45s} {v:7.2f}  ({(v / base - 1) * 100:+5.1f}%)")

    # solar impurity blind spot
    _, r_sw_imp = sw_abs_ratio("silica", fresh, ANCHOR_NM, dk_im=1e-3)
    I_imp = float(np.trapezoid(r_sw_imp * S_sw, lam_sw))
    print(f"  impurity Im(m) += 1e-3 in the solar band: q_sw "
          f"{I_sw_sil * sw_geom[i_eq]:.2e} -> {I_imp * sw_geom[i_eq]:.2f} "
          f"W/m^2 ({I_imp * sw_geom[i_eq] / base * 100:.0f}% of LW) — "
          "the SSA blind spot; occultation cannot rule this out alone")
    R["solar_impurity_silica_eq"] = dict(q_sw_pure=I_sw_sil * sw_geom[i_eq], q_sw_impure=I_imp * sw_geom[i_eq],
                                         fraction_of_lw=I_imp * sw_geom[i_eq] / base,
                                         pure_fraction_of_lw=I_sw_sil * sw_geom[i_eq] / base)
    R["aerosol_self_damping_days_silica"] = tau_self
    # round 34: the lofting tendency w = Q / (rho c_p S) of the closing paragraph of Sect. 5, recorded
    # (it was carried from estimate_self_lofting.py with the calibrated piecewise q_hat before):
    # per particle per cm^3 at 45 S and 90 hPa (that script's level: T 215 K, S = 11 K/km), and for a
    # sustained 10-Tg shell at 20 km at the equator (the tropical profile above, S = dT/dz + g/c_p)
    sp_s = ext2alb.psd_spectra(ext2alb.build_tables("silica"), NOMINAL_RMED_NM, NOMINAL_SIGMA)
    sig_ext = float(ext2alb.k_ext_at(sp_s, ANCHOR_NM))            # m^2 per particle
    q45 = float(np.interp(-45.0, lat, qh["tot"]))
    rho45, S45 = 90.0e2 / (287.0 * 215.0), 0.011
    w_cm3 = q45 * sig_ext * 1e6 * 86400.0 / (rho45 * CP_J_KG_K * S45)
    i20 = int(np.argmin(np.abs(Z_KM - 20.0)))
    S_trop = (T_TROP_K[i20 + 1] - T_TROP_K[i20 - 1]) / ((Z_KM[i20 + 1] - Z_KM[i20 - 1]) * 1e3) + 9.80665 / CP_J_KG_K
    k10 = 10.0 * k449_tg
    w10 = float(qh["tot"][i_eq]) * k10 * 86400.0 / (RHO_TROP[i20] * CP_J_KG_K * S_trop)
    R["lofting_silica"] = dict(q_hat_45S=q45, sigma_ext_449_m2=sig_ext, w_m_day_per_particle_cm3_45S_90hPa=w_cm3,
                               shell_10Tg=dict(k449_peak=k10, n_cm3=k10 / sig_ext * 1e-6, S_K_per_km=S_trop * 1e3,
                                               w_m_day_equator_20km=w10))
    print(f"  lofting: {w_cm3:.2f} m/day per particle/cm3 (45 S, 90 hPa, q_hat {q45:.2f}); 10-Tg shell: "
          f"k449 {k10:.2e} /m, {k10 / sig_ext * 1e-6:.0f} /cm3, w {w10:.1f} m/day at the equator (S {S_trop * 1e3:.1f} K/km)")
    import json as _json
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w") as fh:
        R["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
        _json.dump(R, fh, indent=1, default=float)
    print(f"  wrote {OUT_JSON}")

    # ---- Pinatubo anchor ----
    print("\n--- Pinatubo sanity anchor (sulfate, r_eff ~ 0.5 um) ---")
    lam_p = np.geomspace(4e-6, PIN_LAM_MAX_UM * 1e-6, 260)
    pin_psd = [(PIN_RMED_NM, PIN_SIGMA, 1.0)]
    r_lw_p = lw_abs_ratio_anchored("sulfate_volcanic", pin_psd, lam_p, 550.0)
    if Q_SCENE == "airs":
        q_lw_p = q_lw_hat(on_grid(lam_m, lam_p, r_lw_p), U[i_eq], W, PIN_T_LAY, lam_m)
    else:
        U_p = srflw.piecewise_B_fast(lam_p, t_win[i_eq])
        nu_p = 1e-2 / lam_p
        mw_p = (nu_p >= 800.0) & (nu_p <= 1250.0)
        U_p = np.where(mw_p, U_p * c_win[i_eq], U_p)
        q_lw_p = q_lw_hat(r_lw_p, U_p, downwelling(lam_p), PIN_T_LAY, lam_p)
    lam_sw_p, r_sw_p = sw_abs_ratio("sulfate_volcanic", pin_psd, 550.0)
    S_sw_p = S0_W_M2 * ext2alb.solar_fraction(lam_sw_p[0], lam_sw_p[-1]) * ext2alb.solar_spectrum(lam_sw_p)
    q_sw_p = float(np.trapezoid(r_sw_p * S_sw_p, lam_sw_p)) * sw_geom[i_eq]
    k550 = PIN_TAU_550 / (1.0645 * PIN_FWHM_M)
    i24 = np.argmin(np.abs(Z_KM - PIN_ALT_KM))
    dTdt_p = (q_lw_p + q_sw_p) * k550 / (RHO_TROP[i24] * CP_J_KG_K) * 86400.0
    print(f"  q_lw = {q_lw_p:.2f}, q_sw = {q_sw_p:.2f} W/m^2 per unit "
          f"k550; tau550 = {PIN_TAU_550}, k550 = {k550:.2e} /m at "
          f"{PIN_ALT_KM:.0f} km")
    print(f"  predicted dT/dt = {dTdt_p:.2f} K/day vs published estimates "
          "~0.2-0.3 K/day (Stenchikov et al. 1998; Labitzke & McCormick "
          "1992)")
    print("  (LW tail > 25 um omitted — Palmer & Williams limit; both "
          "absorption and emission live there, sign not guaranteed)")

    # ---------------- figure (paper style, round 35) ----------------
    from paper2_style import DOUBLE_IN, apply as _style, letter, legend_height_in
    _style()
    leg_h = legend_height_in(2, 1)
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_IN, 0.80 * DOUBLE_IN + leg_h))
    lam_um = lam_m * 1e6

    ax = axes[0, 0]
    heat = D_ABS * r_abs * (U[i_eq] + W) * 1e-6
    cool = 2.0 * D_EMI * r_abs * np.pi * ext2alb.planck_B(
        lam_m, T_lay[i_eq]) * 1e-6
    if Q_SCENE == "airs":                      # the line-resolved slab emission, smoothed for display
        kern = np.ones(201) / 201.0
        heat = np.convolve(heat, kern, mode="same")
    ax.plot(lam_um, heat, color="tab:red", lw=1.1, label="absorption")
    ax.plot(lam_um, cool, color="tab:blue", lw=1.1, label="emission")
    ax.fill_between(lam_um, cool, heat, where=heat > cool, color="tab:red", alpha=0.2, lw=0, label="net heating")
    ax.set_xlabel("wavelength [$\\mu$m]")
    ax.set_ylabel("[W m$^{-2}$ $\\mu$m$^{-1}$]")
    ax.set_xlim(6, 25); ax.set_ylim(0, None)
    ax.legend(loc="upper right", handlelength=1.4, labelspacing=0.05, borderaxespad=0.2)
    letter(ax, "(a)")

    ax = axes[0, 1]
    for key, res in q_tot.items():
        ax.plot(lat, res["tot"], color=COL[key[0]], ls="-" if key[1] == "fresh" else "--", lw=1.2)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("latitude [deg]"); ax.set_xlim(-90, 90)
    ax.set_ylabel("$\\hat{q}$ [W m$^{-2}$]")
    letter(ax, "(b)")

    ax = axes[1, 0]
    for m in SAI:
        ax.plot(lat, per_tg[m]["dTdt"] * 1e3, color=COL[m], lw=1.2)
    ax.plot(lat, dT_e * 1e3, color=COL["silica"], ls="--", lw=1.2)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("latitude [deg]"); ax.set_xlim(-90, 90)
    ax.set_ylabel("heating [mK day$^{-1}$ Tg$^{-1}$]")
    letter(ax, "(c)")

    ax = axes[1, 1]
    ax.fill_between(lat, dTdt * TAU_RELAX_RANGE_D[0], dTdt * TAU_RELAX_RANGE_D[1], color=COL["silica"], alpha=0.2, lw=0)
    for m in SAI:
        ax.plot(lat, per_tg[m]["dT_eq"], color=COL[m], lw=1.2)
    ax.axhline(RO_PRECISION_K, color="0.4", ls=":", lw=1.0)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("latitude [deg]"); ax.set_xlim(-90, 90)
    ax.set_ylabel("$\\Delta T_\\mathrm{eq}$ [K Tg$^{-1}$]")
    letter(ax, "(d)")

    H = fig.get_size_inches()[1]
    fig.tight_layout(rect=(0, leg_h / H, 1, 1))
    h_m = [plt.Line2D([], [], color=COL[m], lw=1.5, label=m) for m in SAI]
    fig.legend(h_m, [h.get_label() for h in h_m], loc="lower center", bbox_to_anchor=(0.5, 0.5 * leg_h / H), ncol=4, frameon=False)
    h_s = [plt.Line2D([], [], color=COL["silica"], ls="--", lw=1.2, label="coagulated silica"),
           plt.Rectangle((0, 0), 1, 1, color=COL["silica"], alpha=0.2, lw=0, label="$\\tau_r=30$–$100$ d"),
           plt.Line2D([], [], color="0.4", ls=":", lw=1.0, label="0.1 K")]
    fig.legend(h_s, [h.get_label() for h in h_s], loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False)
    out = FIG_DIR / "q_profile.png"
    fig.savefig(out)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
