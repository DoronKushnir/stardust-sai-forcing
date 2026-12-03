"""
analyze_lw_above_layer.py — the transparent-above correction of the local
LW factor (Notes Sec. ext2srf_lw; the x1.17 LW excess of the Sec-12.7
cross-check).

The FDH longwave factor SARF = (D/2) int tau_abs U dlambda assumes the
column ABOVE the aerosol layer is transparent: the full layer-level flux
deficit reaches the TOA.  It is not: the above-layer O3 column (the 9.6-um
band sits ON silica's reststrahlen band), the CO2 15-um band, and
stratospheric H2O mask part of the imprint, and the same gases irradiate
the layer from above (W_down), reducing the net exchange.  RRTMG contains
all of this; the chain did not — the leading candidate for the LW factor
running x1.17 high against the model.

With spectral above-layer flux transmission t(l) = exp(-1.66 tau_above(l))
and downwelling W_down(l) = (1 - t) pi B(T_above), the FDH bookkeeping
becomes (layer heating H now includes the absorbed downwelling; the
compensating warm-layer emission escapes through t):

  H      = int D tau [U + W_down - 2 pi B(T_lay)] dl
  SARF   = int t D tau [U - pi B(T_lay)] dl
           - [int t D tau pi B'(T_lay) dl / int 2 D tau pi B'(T_lay) dl] H

(reduces to (D/2) int tau U dl for t = 1, W_down = 0; and to the compact
constant-t form (D/2) int t tau (U - W_down) dl when t is flat).  The
residual T_lay dependence of the exact spectral form is printed.

Above-layer gas optical depths: HITRAN LBL (Voigt at the gas-column-
weighted representative T,p above each level; 0.05 cm^-1 sampling as an
unbiased Monte-Carlo of the sub-grid line structure) for O3, CO2, H2O,
CH4, N2O with AFGL-US profiles on the US-standard atmosphere, plus the
MT-CKD H2O continuum.  Caveat: no H2O lines below 333 cm^-1 (>30 um),
where the aerosol absorption and the masking are both small.

Also computed: the RRTMG 16-band-averaging emulation (the model feeds
tau_aer per band, not line-resolved) and the layer-altitude sensitivity.

Outputs: CSVFiles/cache/lw_above_z*.npz (per-altitude gas spectra),
         figures/lw_above_layer.png

Usage:  python3 scripts/analyze_lw_above_layer.py
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))

from sage3.atmosphere import us_standard_atmosphere
from sage3 import trace_gases as tg

_spec = importlib.util.spec_from_file_location(
    "srflw", _THIS.parent / "analyze_srf_lw.py")
srflw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(srflw)
ext2alb = srflw.ext2alb

import os
_spec_a = importlib.util.spec_from_file_location("airs", _THIS.parent / "paper2_airs_lw_scene.py")
airs = importlib.util.module_from_spec(_spec_a)
_spec_a.loader.exec_module(airs)
# Round 15 (the author): the scene is the OBSERVED spectral OLR of AIRS/CERES
# (paper2_airs_lw_scene.py), carried from the top of the atmosphere to the
# layer with the same above-layer column that does the masking:
#   tbar * U_layer = U_TOA - W_above   (W_above = the column's emission, = wdown)
# so the masked integrand needs no division; where the column is opaque
# (tbar < TBAR_MIN) U_layer is set to pi B(T_lay), which the tbar factor
# removes anyway.  LW_SCENE=piecewise restores the CERES-fitted convention.
LW_SCENE = os.environ.get("LW_SCENE", "airs")
TBAR_MIN = 0.02

D_LW = 1.66
NU_MIN, NU_MAX, NU_STEP = 200.0, 2500.0, 0.05     # cm^-1 (4-50 um)
GASES = {"o3": ("o3_w0",), "co2": ("co2_w0", "co2_w1"),
         "h2o": ("h2o_w0",), "ch4": ("ch4_w0",), "n2o": ("n2o_w0", "n2o_w1")}
ALT_NODES_KM = [16.0, 18.0, 20.0, 22.0, 25.0, 28.0]
CACHE_DIR = _PARENT / "CSVFiles" / "cache"
HAPI_DIR = CACHE_DIR / "hapi_lw"
SRC_HAPI = _PARENT / "CSVFiles" / "trace_gases" / "hitran_cache"
FIG_DIR = _PARENT / "figures"
# round 51 (referee report 2, comment 1): the gas columns above the layer are integrated on the physical interval
# [z_layer, top] only.  Until round 51 they came from trace_gases.representative_tp, which masks the profile to z >= z_layer and
# integrates over the whole grid: half a grid cell (125 m) too much below the layer, 1-3 % of the column above 20 km.
# COLUMN_QUADRATURE=overlap reproduces that construction for the record, with its own caches (lw_above_overlap_z*.npz) and
# tagged outputs (lw_above_layer_overlap.json).  ABOVE_COLUMNS can be switched at run time.
ABOVE_COLUMNS = {"interval": "interval", "overlap": "masked"}[os.environ.get("COLUMN_QUADRATURE", "interval")]
OUT_JSON = _PARENT / "outputs" / "paper2" / ("lw_above_layer_overlap.json" if ABOVE_COLUMNS == "masked" else "lw_above_layer.json")


def _interval_tp(z, n_gas, p, T, z_min):
    zz = np.linspace(z_min, z[-1], 4097)
    ni = np.exp(np.interp(zz, z, np.log(np.maximum(n_gas, 1e-300))))
    col = float(np.trapezoid(ni, zz))
    if col <= 0:
        return float(np.mean(T)), float(np.mean(p)), 0.0
    return (float(np.trapezoid(ni * np.interp(zz, z, T), zz) / col),
            float(np.trapezoid(ni * np.exp(np.interp(zz, z, np.log(p))), zz) / col), col)


def cache_columns_match(d, densities: dict, column_fn, rtol: float = 1e-6, allow_legacy: bool = False) -> bool:
    """True if every stored column col_<gas> of the cache equals the column that column_fn (returning
    (T, p, col)) gives now.  Rejects caches of the other quadrature and the pre-round-51 caches, which store
    no columns.  allow_legacy (only for COLUMN_QUADRATURE=overlap, the record of the old construction)
    accepts a column-less cache, since those were written by that construction."""
    if allow_legacy and not any(f.startswith("col_") for f in d.files):
        return True
    for gas, n_gas in densities.items():
        key = f"col_{gas}"
        if key not in d.files:
            return False
        want = column_fn(n_gas)[2]
        have = float(d[key])
        if abs(have - want) > rtol * max(abs(want), 1e-300):
            return False
    return True


SAI = ext2alb.SAI_MATERIALS
COL = ext2alb.MATERIAL_COLORS

_hapi = None


def hapi_local():
    """HAPI bound to a dedicated minimal table directory (the shared cache
    holds hundreds of tables and takes minutes to parse)."""
    global _hapi
    if _hapi is not None:
        return _hapi
    HAPI_DIR.mkdir(parents=True, exist_ok=True)
    for tables in GASES.values():
        for t in tables:
            for ext in (".data", ".header"):
                src, dst = SRC_HAPI / (t + ext), HAPI_DIR / (t + ext)
                if not dst.exists():
                    shutil.copy(src, dst)
    import hapi
    hapi.db_begin(str(HAPI_DIR))
    _hapi = hapi
    return hapi


def gas_spectra_above(alt_min_km: float) -> dict:
    """{gas: tau_vertical(nu)} + representative temperatures, cached."""
    cache = CACHE_DIR / f"lw_above{'_overlap' if ABOVE_COLUMNS == 'masked' else ''}_z{alt_min_km:.0f}_s{NU_STEP}.npz"
    z = np.linspace(0.0, 60e3, 241)
    prof = us_standard_atmosphere(z)
    n_air = prof.number_density_m3
    dens = tg.number_density_profiles(z, n_air, gases=list(GASES))

    def column(n_gas):
        if ABOVE_COLUMNS == "interval":
            return _interval_tp(z, n_gas, prof.pressure_pa, prof.temperature_k, alt_min_km * 1e3)
        return tg.representative_tp(z, n_gas, prof.pressure_pa, prof.temperature_k, alt_min_m=alt_min_km * 1e3)

    # Round 54 (referee report 3): accept a cache only if its stored columns are those of the current quadrature.
    if cache.exists():
        d = np.load(cache)
        if cache_columns_match(d, {g: dens[g] for g in GASES}, column, allow_legacy=ABOVE_COLUMNS == "masked"):
            return {k: d[k] for k in d.files}
        print(f"  stale cache {cache.name}: stored columns differ from the {ABOVE_COLUMNS} quadrature; rebuilding")
    hapi = hapi_local()
    nu = np.arange(NU_MIN, NU_MAX + NU_STEP, NU_STEP)
    out = {"nu": nu, "column_quadrature": np.array(ABOVE_COLUMNS)}
    t_reps, tau_tot = {}, np.zeros_like(nu)
    for gas, tables in GASES.items():
        t_rep, p_rep, col = column(dens[gas])
        sig = np.zeros_like(nu)
        if col > 0:
            for table in tables:
                nu_t, coef = hapi.absorptionCoefficient_Voigt(
                    SourceTables=table,
                    Environment={"T": float(t_rep),
                                 "p": float(p_rep / 101325.0)},
                    WavenumberStep=NU_STEP,
                    HITRAN_units=True)
                lo, hi = nu_t.min(), nu_t.max()
                m = (nu >= lo) & (nu <= hi)
                sig[m] += np.interp(nu[m], nu_t, coef) * 1.0e-4  # cm2->m2
        if gas == "h2o" and col > 0:
            # MT-CKD continuum at representative conditions
            lam = 1.0e-2 / nu
            vmr = 5.0e-6
            sig += tg.mt_ckd_h2o_continuum(lam, t_rep, p_rep, vmr)
        out[f"tau_{gas}"] = sig * col
        out[f"trep_{gas}"] = np.array(t_rep); out[f"col_{gas}"] = np.array(col)
        print(f"    z>{alt_min_km:.0f} km {gas}: col {col:.2e} m^-2, "
              f"T_rep {t_rep:.0f} K, p_rep {p_rep / 100:.1f} hPa, "
              f"max tau {out[f'tau_{gas}'].max():.2f}")
    np.savez_compressed(cache, **out)
    return out


def scene_U(lam_m: np.ndarray):
    """CERES-fitted zonal upwelling spectra (same recipe as
    analyze_srf_lw): clear-sky piecewise fit + window cloud deficit."""
    import netCDF4 as nc
    d = nc.Dataset(srflw.CERES_PATH)
    lat = d.variables["lat"][:].filled(np.nan)
    olr = d.variables["toa_lw_all_mon"][:].filled(np.nan)
    olr_c = d.variables["toa_lw_clr_c_mon"][:].filled(np.nan)
    d.close()
    olr = np.where((olr >= 0.0) & (olr < 2000.0), olr, np.nan)
    olr_c = np.where((olr_c >= 0.0) & (olr_c < 2000.0), olr_c, np.nan)
    olr_zonal = np.nanmean(olr, axis=(0, 2))
    olr_clr_zonal = np.nanmean(olr_c, axis=(0, 2))
    lam_fit = np.geomspace(1e-6, 200e-6, 600)
    t_win = np.array([srflw.fit_t_win(o, lam_fit) for o in olr_clr_zonal])
    U = np.array([srflw.piecewise_B_fast(lam_m, tw) for tw in t_win])
    nu_cm = 1e-2 / lam_m
    m_win = (nu_cm >= 800.0) & (nu_cm <= 1250.0)
    w_clr = np.trapezoid(np.where(m_win, U, 0.0), lam_m, axis=1)
    c_win = np.clip(1.0 - (olr_clr_zonal - olr_zonal)
                    / np.where(w_clr > 0, w_clr, 1.0), 0.0, 1.0)
    U = np.where(m_win[None, :], U * c_win[:, None], U)
    return lat, U


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    print("above-layer gas spectra (HITRAN LBL, cached) ...")
    above = {zk: gas_spectra_above(zk) for zk in ALT_NODES_KM}

    nu = above[20.0]["nu"]
    lam = (1.0e-2 / nu)[::-1]                      # ascending wavelength
    rev = slice(None, None, -1)

    def tbar_and_wdown(zk):
        tau_g = {g: above[zk][f"tau_{g}"] for g in GASES}
        tau_tot = sum(tau_g.values())
        tbar = np.exp(-D_LW * tau_tot)[rev]        # on lam grid
        # emission temperature: absorber-weighted representative T
        with np.errstate(invalid="ignore", divide="ignore"):
            t_dw = (sum(tau_g[g] * above[zk][f"trep_{g}"] for g in GASES)
                    / np.where(tau_tot > 0, tau_tot, 1.0))
        t_dw = np.where(tau_tot > 1e-12, t_dw, 230.0)[rev]
        # elementwise Planck at per-wavelength emission temperature
        _H, _C, _K = 6.62607015e-34, 2.99792458e8, 1.380649e-23
        B_dw = np.pi * (2.0 * _H * _C**2 / lam**5) / np.expm1(
            _H * _C / (lam * _K * t_dw))
        wdown = (1.0 - tbar) * B_dw
        return tbar, wdown, tau_tot[rev]

    print("\nscene spectra (CERES-fitted convention + AIRS observed) ...")
    lat, U_pw = scene_U(lam)
    glob_w = np.cos(np.deg2rad(lat))
    T_lay = srflw.t_layer(lat)
    B_lay_arr = np.array([np.pi * ext2alb.planck_B(lam, t) for t in T_lay])
    U_toa_airs = airs.scene_U_toa(lam, lat, "all") if airs.NPZ.exists() else None
    if LW_SCENE == "airs" and U_toa_airs is None:
        raise SystemExit("LW_SCENE=airs but the AIRS climatology is missing (run paper2_airs_lw_scene.py)")

    def scene_fields(scene, tbar, wdown):
        """(U_layer, U_ref): the layer-level upwelling for the masked forms
        and the spectrum the transparent-above form integrates."""
        if scene == "piecewise":
            return U_pw, U_pw
        safe = np.where(tbar >= TBAR_MIN, tbar, 1.0)
        U_layer = np.where(tbar[None, :] >= TBAR_MIN, (U_toa_airs - wdown[None, :]) / safe[None, :], B_lay_arr)
        return U_layer, U_toa_airs

    U = U_pw                                   # replaced below by the primary scene at 20 km

    print("aerosol absorption spectra ...")
    lam_coarse = np.geomspace(4.0e-6, 50.0e-6, srflw.N_LAM_LW)
    fresh = [(srflw.NOMINAL_RMED_NM, srflw.NOMINAL_SIGMA, 1.0)]
    eq8 = [(srflw.NOMINAL_RMED_NM * N ** (1 / 3), srflw.NOMINAL_SIGMA, f / N)
           for N, f in ext2alb.COAG_EQUILIBRIUM_FN["8 Tg/yr"].items()]
    states = {}
    for mat in SAI:
        for lbl, psd in [("fresh", fresh), ("eq8", eq8)]:
            r = srflw.lw_abs_ratio(mat, psd, lam_coarse)
            states[(mat, lbl)] = np.interp(lam, lam_coarse, r,
                                           left=0.0, right=0.0)

    # RRTMG LW band edges [cm^-1]
    rrtmg_edges = np.array([10, 350, 500, 630, 700, 820, 980, 1080, 1180,
                            1390, 1480, 1800, 2080, 2250, 2390, 2600, 3250],
                           float)

    def sarf_profiles(r_abs, tbar, wdown, U=None, U_ref=None):
        """(uncorrected, corrected-exact, corrected-simple) per latitude;
        U is the layer-level upwelling, U_ref the transparent-above one."""
        if U is None:
            U, U_ref = scene_fields(LW_SCENE, tbar, wdown)
        if U_ref is None:
            U_ref = U
        B_lay = np.array([np.pi * ext2alb.planck_B(lam, t) for t in T_lay])
        dB = np.array([np.pi * (ext2alb.planck_B(lam, t + 1.0)
                                - ext2alb.planck_B(lam, t)) for t in T_lay])
        unc = (D_LW / 2.0) * np.trapezoid(r_abs[None, :] * U_ref, lam, axis=1)
        simple = (D_LW / 2.0) * np.trapezoid(
            tbar[None, :] * r_abs[None, :] * (U - wdown[None, :]),
            lam, axis=1)
        H = D_LW * np.trapezoid(
            r_abs[None, :] * (U + wdown[None, :] - 2.0 * B_lay), lam, axis=1)
        num_t = D_LW * np.trapezoid(tbar[None, :] * r_abs[None, :] * dB,
                                    lam, axis=1)
        den = 2.0 * D_LW * np.trapezoid(r_abs[None, :] * dB, lam, axis=1)
        exact = (D_LW * np.trapezoid(
            tbar[None, :] * r_abs[None, :] * (U - B_lay), lam, axis=1)
            - (num_t / den) * H)
        return unc, exact, simple

    def gmean(y):
        return float(np.nansum(y * glob_w) / np.sum(glob_w))

    print("\n=== LW factor with the above-layer correction "
          "(per unit tau_meas(449)) ===")
    tbar20, wdown20, tau20 = tbar_and_wdown(20.0)
    results = {}
    R: dict = {"materials": SAI, "lat": lat.tolist(), "fresh": {}, "eq8": {}, "scene": LW_SCENE,
               "scene_note": ("airs: AIRS/CERES observed all-sky spectral OLR climatology (paper2_airs_lw_scene.py), carried to the layer "
                              "with the above-layer column; piecewise: CERES-fitted piecewise-Planck convention"),
               "scenes": {}}
    # both scenes at 20 km, for the comparison block
    for scene in (["piecewise", "airs"] if U_toa_airs is not None else ["piecewise"]):
        Us, Ur = scene_fields(scene, tbar20, wdown20)
        R["scenes"][scene] = {}
        for key, r_abs in states.items():
            unc_s, ex_s, si_s = sarf_profiles(r_abs, tbar20, wdown20, Us, Ur)
            R["scenes"][scene][f"{key[0]} {key[1]}"] = dict(unmasked_glob=gmean(unc_s), masked_glob=gmean(ex_s),
                                                             masked_simple_glob=gmean(si_s), masked_zonal=ex_s.tolist())
    if U_toa_airs is not None:
        R["airs_over_piecewise_masked"] = {k: R["scenes"]["airs"][k]["masked_glob"] / R["scenes"]["piecewise"][k]["masked_glob"]
                                           for k in R["scenes"]["airs"]}
        print("\nAIRS / piecewise (masked, global): " + ", ".join(f"{k}: {v:.3f}" for k, v in R["airs_over_piecewise_masked"].items()))
    U, U_ref20 = scene_fields(LW_SCENE, tbar20, wdown20)
    print(f"\nprimary scene: {LW_SCENE}")
    print(f"{'state':16s} {'uncorr glob':>11s} {'exact glob':>11s} "
          f"{'simple glob':>11s} {'exact/unc':>9s}")
    for key, r_abs in states.items():
        unc, exact, simple = sarf_profiles(r_abs, tbar20, wdown20, U, U_ref20)
        results[key] = (unc, exact, simple)
        R[key[1]][key[0]] = dict(sarf_unmasked_glob=gmean(unc), sarf_masked_glob=gmean(exact),
                                 sarf_masked_simple_glob=gmean(simple),
                                 masked_over_unmasked=gmean(exact) / gmean(unc),
                                 sarf_masked_zonal=exact.tolist())
        print(f"{key[0] + ' ' + key[1]:16s} {gmean(unc):11.2f} "
              f"{gmean(exact):11.2f} {gmean(simple):11.2f} "
              f"{gmean(exact) / gmean(unc):9.3f}")

    # spectral decomposition of the correction (per material, global scene)
    U_g = np.average(U, axis=0, weights=glob_w)
    R["band_decomposition"] = {}
    for mat in SAI:
        r_abs = states[(mat, "fresh")]
        bands_ = [(200, 500, "far-IR/21um"), (500, 600, "21um flank"),
                  (600, 800, "CO2 15um"), (800, 980, "window blue"),
                  (980, 1100, "window+O3 9.6"), (1100, 1250, "window red"),
                  (1250, 2500, "7.9um-4um")]
        nu_l = 1.0e-2 / lam
        t_unc = np.trapezoid(r_abs * U_g, lam)
        t_cor = np.trapezoid(tbar20 * r_abs * (U_g - wdown20), lam)
        dec = {}
        for lo, hi, name in bands_:
            m_ = (nu_l >= lo) & (nu_l < hi)
            u_b = np.trapezoid(np.where(m_, r_abs * U_g, 0.0), lam)
            c_b = np.trapezoid(np.where(m_, tbar20 * r_abs * (U_g - wdown20), 0.0), lam)
            dec[name] = dict(share=float(u_b / t_unc), masked_fraction=float(1 - c_b / u_b) if u_b > 0 else 0.0)
        dec["TOTAL_masked_fraction_simple"] = float(1 - t_cor / t_unc)
        R["band_decomposition"][mat] = dec
    print("\n--- where the correction lives (silica fresh, global mean U) ---")
    r_abs = states[("silica", "fresh")]
    bands = [(200, 500, "far-IR/21um"), (500, 600, "21um flank"),
             (600, 800, "CO2 15um"), (800, 980, "window blue"),
             (980, 1100, "window+O3 9.6"), (1100, 1250, "window red"),
             (1250, 2500, "7.9um-4um")]
    nu_lam = 1.0e-2 / lam
    tot_unc = np.trapezoid(r_abs * U_g, lam)
    tot_cor = np.trapezoid(tbar20 * r_abs * (U_g - wdown20), lam)
    for lo, hi, name in bands:
        m = (nu_lam >= lo) & (nu_lam < hi)
        unc_b = np.trapezoid(np.where(m, r_abs * U_g, 0.0), lam)
        cor_b = np.trapezoid(np.where(m, tbar20 * r_abs * (U_g - wdown20),
                                      0.0), lam)
        print(f"  {name:15s} [{lo:4.0f},{hi:4.0f}]: share {unc_b / tot_unc:6.1%}"
              f" of uncorr; masked fraction {1 - cor_b / unc_b if unc_b > 0 else 0:6.1%}")
    print(f"  TOTAL masked fraction (simple form): {1 - tot_cor / tot_unc:.1%}")

    # layer-altitude sensitivity (all materials)
    print("\n--- layer-altitude sensitivity (fresh, exact/uncorr global) ---")
    R["altitude_dependence"] = {m: {} for m in SAI}
    for zk in ALT_NODES_KM:
        tb, wd, _ = tbar_and_wdown(zk)
        Uz, Urz = scene_fields(LW_SCENE, tb, wd)
        row = []
        for mat in SAI:
            unc, exact, simple = sarf_profiles(states[(mat, "fresh")], tb, wd, Uz, Urz)
            R["altitude_dependence"][mat][f"{zk:g}"] = gmean(exact) / gmean(unc)
            row.append(f"{mat} {gmean(exact) / gmean(unc):.3f}")
        print(f"  layer at {zk:4.1f} km: exact/unc = " + ", ".join(row))

    # T_lay sensitivity of the exact spectral form
    r_abs = states[("silica", "fresh")]

    def exact_glob_with_tlay(tl):
        B_lay = np.array([np.pi * ext2alb.planck_B(lam, t) for t in tl])
        dB = np.array([np.pi * (ext2alb.planck_B(lam, t + 1.0)
                                - ext2alb.planck_B(lam, t)) for t in tl])
        H = D_LW * np.trapezoid(
            r_abs[None, :] * (U + wdown20[None, :] - 2.0 * B_lay), lam, axis=1)
        num_t = D_LW * np.trapezoid(tbar20[None, :] * r_abs[None, :] * dB,
                                    lam, axis=1)
        den = 2.0 * D_LW * np.trapezoid(r_abs[None, :] * dB, lam, axis=1)
        ex = (D_LW * np.trapezoid(
            tbar20[None, :] * r_abs[None, :] * (U - B_lay), lam, axis=1)
            - (num_t / den) * H)
        return gmean(ex)
    e0 = exact_glob_with_tlay(T_lay)
    e5 = exact_glob_with_tlay(T_lay + 5.0)
    print(f"\n  T_lay sensitivity of the exact spectral FDH: "
          f"{(e5 / e0 - 1) / 5 * 100:+.2f}%/K (was exactly 0 with t = 1)")

    # RRTMG 16-band emulation (uncorrected chain, band-averaged tau_abs)
    print("\n--- RRTMG band-averaging emulation (silica fresh, t=1) ---")
    B250 = ext2alb.planck_B(lam, 250.0)
    r_band = np.zeros_like(r_abs)
    for lo, hi in zip(rrtmg_edges[:-1], rrtmg_edges[1:]):
        m = (nu_lam >= lo) & (nu_lam < hi)
        if m.sum() < 2:
            continue
        w = B250[m]
        r_band[m] = np.trapezoid(r_abs[m] * w, lam[m]) / np.trapezoid(
            w, lam[m])
    unc_hi = (D_LW / 2.0) * np.trapezoid(r_abs[None, :] * U_ref20, lam, axis=1)
    unc_bd = (D_LW / 2.0) * np.trapezoid(r_band[None, :] * U_ref20, lam, axis=1)
    print(f"  16-band / line-resolved (global): "
          f"{gmean(unc_bd) / gmean(unc_hi):.3f}")
    R["rrtmg_16band_over_line_resolved_silica"] = gmean(unc_bd) / gmean(unc_hi)
    R["tlay_sensitivity_exact_per_K_silica"] = (e5 / e0 - 1) / 5
    import json as _json
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w") as fh:
        R["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
        _json.dump(R, fh, indent=1, default=float)
    print(f"  wrote {OUT_JSON}")

    # ---------------- figure (paper style, round 35) ----------------
    from paper2_style import DOUBLE_IN, apply as _style, letter, legend_height_in
    _style()
    leg_h = legend_height_in(2, 1)
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_IN, 0.80 * DOUBLE_IN + leg_h))
    lam_um = lam * 1e6
    # the line-resolved transmission averaged over 5 cm^-1 for display (the lines are unresolved at print size)
    nu_d = 1e-2 / lam
    n_s = max(3, int(round(5.0 / float(np.median(np.abs(np.diff(nu_d)))))) | 1)
    tbar_s = np.convolve(tbar20, np.ones(n_s) / n_s, mode="same")
    U_s = np.convolve(U_g, np.ones(n_s) / n_s, mode="same")

    ax = axes[0, 0]
    ax.plot(lam_um, tbar_s, "k-", lw=0.8)
    ax.set_xlim(4, 30); ax.set_ylim(0, 1.08)
    ax.set_xlabel("wavelength [$\\mu$m]")
    ax.set_ylabel("transmission above 20 km")
    letter(ax, "(a)", y=0.12)

    ax = axes[0, 1]
    r_s = states[("silica", "fresh")]
    ax.fill_between(lam_um, U_s / U_s.max(), color="0.75", lw=0, label="outgoing flux")
    ax.plot(lam_um, tbar_s, "k-", lw=0.8, label="transmission")
    ax.plot(lam_um, r_s / r_s.max(), color=COL["silica"], lw=1.2, label="silica absorption")
    ax.set_xlim(7, 23); ax.set_ylim(0, 1.6)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("wavelength [$\\mu$m]")
    ax.set_ylabel("normalized")
    ax.legend(loc="upper right", handlelength=1.4, labelspacing=0.05, borderaxespad=0.2)
    letter(ax, "(b)")

    ax = axes[1, 0]
    for key, (unc, exact, simple) in results.items():
        if key[1] != "fresh" and key[0] != "silica":
            continue
        color = COL[key[0]]
        ls = "-" if key[1] == "fresh" else "--"
        ax.plot(lat, unc, color=color, ls=ls, lw=0.8, alpha=0.35)
        ax.plot(lat, exact, color=color, ls=ls, lw=1.2)
    ax.set_xlabel("latitude [deg]"); ax.set_xlim(-90, 90); ax.set_ylim(0, 27)
    ax.set_ylabel(f"$\\mathrm{{SRF_{{LW}}}}/\\tau_\\mathrm{{meas}}({ext2alb.ANCHOR_LABEL})$ [W m$^{{-2}}$]")
    letter(ax, "(c)")

    ax = axes[1, 1]
    for mat in SAI:
        ax.plot(ALT_NODES_KM, [R["altitude_dependence"][mat][f"{zk:g}"] for zk in ALT_NODES_KM],
                "o-", color=COL[mat], lw=1.2, ms=3.5)
    ax.set_xlabel("layer altitude [km]")
    ax.set_ylabel("masked / unmasked")
    letter(ax, "(d)")

    H = fig.get_size_inches()[1]
    fig.tight_layout(rect=(0, leg_h / H, 1, 1))
    h_m = [plt.Line2D([], [], color=COL[m], lw=1.5, label=m) for m in SAI]
    fig.legend(h_m, [h.get_label() for h in h_m], loc="lower center", bbox_to_anchor=(0.5, 0.5 * leg_h / H), ncol=4, frameon=False)
    h_s = [plt.Line2D([], [], color="0.3", lw=1.2, label="masked"),
           plt.Line2D([], [], color="0.3", lw=0.8, alpha=0.35, label="unmasked"),
           plt.Line2D([], [], color=COL["silica"], ls="--", lw=1.2, label="coagulated silica")]
    fig.legend(h_s, [h.get_label() for h in h_s], loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False)
    out = FIG_DIR / ("lw_above_layer_overlap.png" if ABOVE_COLUMNS == "masked" else "lw_above_layer.png")
    fig.savefig(out)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
