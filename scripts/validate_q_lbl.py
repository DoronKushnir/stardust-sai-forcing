"""
validate_q_lbl.py — line-by-line multi-stream validation of the Q
factorization (analyze_q_profile.py), the analogue of the 2-D+RRTMG SARF
cross-check (validate_srf_model.py) for the heating-rate observable — and
the 'MODTRAN-grade multi-stream LW reference' Sec. 6c notes as missing.

The exact local heating of a thin aerosol layer needs NO secant or
thin-layer approximation at all: per unit volume,

  Q_exact = k_abs(l) [ Phi_up(l) + Phi_dn(l) - 4 pi B_l(T_lay) ],

with Phi the ACTINIC (angle-integrated) fluxes of the ambient radiance
field and 4 pi B the exact isotropic emission.  This script computes
Phi_up/Phi_dn at 20 km from a layered HITRAN LBL calculation (same tables,
Voigt treatment, 0.05 cm^-1 Monte-Carlo sampling, and MT-CKD continuum as
analyze_lw_above_layer.py; AFGL-US profiles on the US-standard atmosphere;
per-layer representative (T,p), 4-node Gauss angular quadrature) and
compares the exact q_hat against the operational-chain variants:

  (i)   Q0 recipe:      D [U_pw + W_co2] - 2 D pi B      (D = 1.66)
  (ii)  + LBL W_down:   D [U_pw + W_dn ] - 2 D pi B
  (iii) exact emission: D [U_pw + W_dn ] - 4 pi B,  D = 1.66 and 1.9

with U_pw the piecewise-Planck scene fitted (over the common spectral
domain) to the LBL's own clear-sky OLR — exactly how the chain operates on
CERES.  The comparison is clear-sky, single US-standard column; the
CERES cloud-window split is validated separately (Sec. 12.7).

Also delivered: the spectral flux-to-actinic ratio D_LBL(l) = Phi_up/F_up
(the physical 'diffusivity' the chain approximates by 1.66/1.9), and the
LBL upwelling spectrum vs the piecewise scene.

Domain: 340-2300 cm^-1 (4.35-29.4 um) — the H2O line-list floor (no lines
<333 cm^-1); the chain's own integrals put <~2% of the silica q_hat
outside this domain (printed).

Usage:  python scripts/validate_q_lbl.py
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

from sage3.atmosphere import us_standard_atmosphere
from sage3 import trace_gases as tg

_spec = importlib.util.spec_from_file_location(
    "lwab", _THIS.parent / "analyze_lw_above_layer.py")
lwab = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lwab)
srflw = lwab.srflw
ext2alb = lwab.ext2alb

GASES = lwab.GASES
NU_STEP = lwab.NU_STEP
NU_MIN, NU_MAX = 340.0, 2300.0        # H2O line-list floor .. 4.35 um
N_MU = 4                              # Gauss nodes on (0, 1]
Z_INTERFACE_M = 20e3
T_LAY = 216.65                        # US std at 20 km
D_LW = lwab.D_LW
CACHE_DIR = lwab.CACHE_DIR
FIG_DIR = _PARENT / "figures"
# round 51 (referee report 2, comment 1): each layer's gas columns are integrated on the physical interval of the layer (the
# profile interpolated to the layer edges).  Until round 51 the profile was masked to the layer, both endpoints included, and
# integrated over the whole grid, which added half a grid cell (125 m on the 250-m grid) at every layer boundary: the layer
# columns summed to 1.11-1.14 of the profile.  COLUMN_QUADRATURE=overlap reproduces that construction for the record, with
# its own caches and tagged outputs (validate_q_lbl_overlap.json).
import os as _os_col
LBL_COLUMNS = {"interval": "interval", "overlap": "masked"}[_os_col.environ.get("COLUMN_QUADRATURE", "interval")]
COL_TAG = "_overlap" if LBL_COLUMNS == "masked" else ""
OUT_JSON = _PARENT / "outputs" / "paper2" / f"validate_q_lbl{COL_TAG}.json"
SAI = ext2alb.SAI_MATERIALS

# layer edges [km]: fine in the wet troposphere, coarser above
EDGES_KM = [0, 1.5, 3, 4.5, 6, 7.5, 9, 10.5, 12, 14, 16, 18, 20,
            22.5, 25, 27.5, 30, 32.5, 35, 40, 45]


def layer_spectra(z_lo_km: float, z_hi_km: float) -> dict:
    """Per-layer gas optical depths tau_gas(nu) at the layer's column-
    weighted representative (T, p), plus the density-weighted air
    temperature for the emission source.  Cached."""
    cache = (CACHE_DIR /
             f"lbl_layer{COL_TAG}_z{z_lo_km:g}-{z_hi_km:g}_s{NU_STEP}.npz")
    z = np.linspace(0.0, 60e3, 241)
    prof = us_standard_atmosphere(z)
    n_air = prof.number_density_m3
    dens = tg.number_density_profiles(z, n_air, gases=list(GASES))
    nu = np.arange(NU_MIN, NU_MAX + NU_STEP, NU_STEP)
    in_layer = (z >= z_lo_km * 1e3) & (z <= z_hi_km * 1e3)

    def col_weighted(n_gas):
        if LBL_COLUMNS == "interval":                      # the physical interval only
            zz = np.linspace(z_lo_km * 1e3, z_hi_km * 1e3, 257)
            ni = np.exp(np.interp(zz, z, np.log(np.maximum(n_gas, 1e-300))))
            col = float(np.trapezoid(ni, zz))
            if col <= 0:
                return 230.0, 1e4, 0.0
            t = float(np.trapezoid(ni * np.interp(zz, z, prof.temperature_k), zz) / col)
            p = float(np.trapezoid(ni * np.exp(np.interp(zz, z, np.log(prof.pressure_pa))), zz) / col)
            return t, p, col
        w = np.where(in_layer, n_gas, 0.0)
        col = np.trapezoid(w, z)
        if col <= 0:
            return 230.0, 1e4, 0.0
        t = float(np.trapezoid(w * prof.temperature_k, z) / col)
        p = float(np.trapezoid(w * prof.pressure_pa, z) / col)
        return t, p, float(col)

    # Round 54 (referee report 3): a cache is accepted only if its stored gas columns are those of the current quadrature.
    # A cache written before the round-51 interval fix (or by the other quadrature) has columns 8-14 % larger and is
    # rebuilt instead of read; the check needs only the columns, which are cheap to recompute.
    if cache.exists():
        d = np.load(cache)
        if lwab.cache_columns_match(d, {"air": n_air, **{g: dens[g] for g in GASES}}, col_weighted,
                                     allow_legacy=LBL_COLUMNS == "masked"):
            return {k: d[k] for k in d.files}
        print(f"  stale cache {cache.name}: stored columns differ from the {LBL_COLUMNS} quadrature; rebuilding")
    hapi = lwab.hapi_local()
    out = {"nu": nu, "column_quadrature": np.array(LBL_COLUMNS)}
    t_air, p_air, col_air = col_weighted(n_air)
    out["t_emis"] = np.array(t_air)
    _, _, col_h2o = col_weighted(dens["h2o"])
    vmr_h2o = col_h2o / col_air if col_air > 0 else 0.0
    for gas, tables in GASES.items():
        t_rep, p_rep, col = col_weighted(dens[gas])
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
                sig[m] += np.interp(nu[m], nu_t, coef) * 1.0e-4
        if gas == "h2o" and col > 0:
            lam = 1.0e-2 / nu
            sig += tg.mt_ckd_h2o_continuum(lam, t_rep, p_rep, vmr_h2o)
        out[f"tau_{gas}"] = sig * col
        out[f"col_{gas}"] = np.array(col)
    out["col_air"] = np.array(col_air)
    tau_tot = sum(out[f"tau_{g}"] for g in GASES)
    print(f"  layer {z_lo_km:5.1f}-{z_hi_km:5.1f} km: T_emis "
          f"{t_air:6.1f} K, vmr_h2o {vmr_h2o:.2e}, "
          f"max tau {tau_tot.max():8.2f}")
    np.savez_compressed(cache, **out)
    return out


def solve_field(layers: list[dict], lam: np.ndarray, t_s: float):
    """Multi-angle clear-sky radiances at Z_INTERFACE and TOA.
    Returns dict with F_up, Phi_up, F_dn, Phi_dn at the interface [per
    unit wavelength] and the TOA OLR [W/m^2] over the domain."""
    x, w = np.polynomial.legendre.leggauss(N_MU)
    mu = 0.5 * (x + 1.0)                     # (0,1)
    wq = 0.5 * w
    tau = np.array([sum(la[f"tau_{g}"] for g in GASES) for la in layers])
    B_lay = np.array([ext2alb.planck_B(lam, float(la["t_emis"]))
                      for la in layers])              # intensity B_l
    B_s = ext2alb.planck_B(lam, t_s)
    i_int = EDGES_KM.index(Z_INTERFACE_M / 1e3)       # interface index

    def upward(at: int):
        """I_up(mu, lam) just above layer index at-1 (interface `at`)."""
        I = np.zeros((N_MU, len(lam)))
        for k, m in enumerate(mu):
            t_cum = np.ones(len(lam))
            for i in range(at - 1, -1, -1):           # top -> surface
                t_i = np.exp(-tau[i][::-1] / m)       # tau on nu grid ->
                I[k] += B_lay[i] * (1.0 - t_i) * t_cum
                t_cum = t_cum * t_i
            I[k] += B_s * t_cum
        return I

    def downward(at: int):
        I = np.zeros((N_MU, len(lam)))
        for k, m in enumerate(mu):
            t_cum = np.ones(len(lam))
            for i in range(at, len(layers)):          # interface -> TOA
                t_i = np.exp(-tau[i][::-1] / m)
                I[k] += B_lay[i] * (1.0 - t_i) * t_cum
                t_cum = t_cum * t_i
        return I

    I_up = upward(i_int)
    I_dn = downward(i_int)
    I_toa = upward(len(layers))
    F_up = 2.0 * np.pi * np.einsum("k,k,kl->l", wq, mu, I_up)
    Phi_up = 2.0 * np.pi * np.einsum("k,kl->l", wq, I_up)
    F_dn = 2.0 * np.pi * np.einsum("k,k,kl->l", wq, mu, I_dn)
    Phi_dn = 2.0 * np.pi * np.einsum("k,kl->l", wq, I_dn)
    olr = float(np.trapezoid(
        2.0 * np.pi * np.einsum("k,k,kl->l", wq, mu, I_toa), lam))
    F_toa = 2.0 * np.pi * np.einsum("k,k,kl->l", wq, mu, I_toa)
    return dict(F_up=F_up, Phi_up=Phi_up, F_dn=F_dn, Phi_dn=Phi_dn,
                olr=olr, F_toa=F_toa)


def fit_t_win_domain(olr_w_m2: float, lam: np.ndarray) -> float:
    """T_win of the piecewise scene whose flux over THIS domain matches
    the LBL OLR (domain-restricted analogue of srflw.fit_t_win)."""
    lo, hi = 200.0, 340.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        f = np.trapezoid(srflw.piecewise_B_fast(lam, mid), lam)
        if f < olr_w_m2:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    print("layered LBL gas spectra (HITRAN + MT-CKD, cached) ...")
    layers = [layer_spectra(EDGES_KM[i], EDGES_KM[i + 1])
              for i in range(len(EDGES_KM) - 1)]

    nu = layers[0]["nu"]
    lam = (1.0e-2 / nu)[::-1]                     # ascending wavelength
    z = np.linspace(0.0, 60e3, 241)
    prof = us_standard_atmosphere(z)
    t_s = float(prof.temperature_k[0])

    print("\nmulti-angle radiance field at 20 km ...")
    fld = solve_field(layers, lam, t_s)
    print(f"  LBL clear-sky OLR (4.35-29.4 um) = {fld['olr']:.1f} W/m^2")

    # piecewise scene fitted to the LBL's own OLR over the same domain
    t_win = fit_t_win_domain(fld["olr"], lam)
    U_pw = srflw.piecewise_B_fast(lam, t_win)
    print(f"  piecewise fit: T_win = {t_win:.1f} K "
          f"(T_s = {t_s:.1f} K, clear sky)")

    # chain downwelling variants
    nu_asc = 1e-2 / lam
    m_co2 = (nu_asc >= 600.0) & (nu_asc < 800.0)
    W_co2 = np.where(m_co2, np.pi * ext2alb.planck_B(lam, srflw.T_CO2), 0.0)
    # slab W_down from the above-20km layers (lw_above recipe on the
    # layered columns)
    above = layers[EDGES_KM.index(20.0):]
    tau_ab_i = [sum(la[f"tau_{g}"] for g in GASES)[::-1] for la in above]
    tau_above = sum(tau_ab_i)                     # on lam grid
    t_dw_num = sum(t_i * float(la["t_emis"])
                   for t_i, la in zip(tau_ab_i, above))
    t_dw = np.where(tau_above > 1e-12,
                    t_dw_num / np.where(tau_above > 0, tau_above, 1.0),
                    230.0)
    _H, _C, _K = 6.62607015e-34, 2.99792458e8, 1.380649e-23
    B_dw = np.pi * (2.0 * _H * _C**2 / lam**5) / np.expm1(
        _H * _C / (lam * _K * t_dw))
    W_slab = (1.0 - np.exp(-D_LW * tau_above)) * B_dw

    # aerosol absorption ratios
    print("\naerosol absorption spectra ...")
    lam_coarse = np.geomspace(4.0e-6, 50.0e-6, srflw.N_LAM_LW)
    fresh = [(srflw.NOMINAL_RMED_NM, srflw.NOMINAL_SIGMA, 1.0)]
    eq8 = [(srflw.NOMINAL_RMED_NM * N ** (1 / 3), srflw.NOMINAL_SIGMA,
            f / N) for N, f in ext2alb.COAG_EQUILIBRIUM_FN["8 Tg/yr"].items()]
    states = {}
    for mat, lbl_, psd in ([(m, "fresh", fresh) for m in SAI]
                           + [("silica", "eq8", eq8)]):
        r_c = srflw.lw_abs_ratio(mat, psd, lam_coarse)
        states[(mat, lbl_)] = (
            np.interp(lam, lam_coarse, r_c, left=0.0, right=0.0), r_c)

    B_l = np.pi * ext2alb.planck_B(lam, T_LAY)

    # round 34 (the author: the heating section consistent with the observed longwave scene of Sect. 4):
    # the observed-scene recipe on this column, built as the chain builds it from the AIRS spectrum:
    # the column's own top-of-atmosphere spectrum carried to the layer through the slab above it,
    # U = (F_toa - W_slab) / tbar (the layer Planck function where the column above is opaque),
    # then (a) the conventions of the forcing chain, D [U + W] - 2 D pi B with D = 1.66, and
    # (b) the physical form, D_phys [U + W] - 4 pi B with the window secant D_phys of this column
    tbar_slab = np.exp(-D_LW * tau_above)
    U_obs = np.where(tbar_slab >= lwab.TBAR_MIN,
                     (fld["F_toa"] - W_slab) / np.where(tbar_slab >= lwab.TBAR_MIN, tbar_slab, 1.0), B_l)

    print("\n--- q_hat per unit k449 [W/m^2], clear-sky US-standard "
          "column, 4.35-29.4 um ---")
    print(f"{'material/state':16s} {'exact LBL':>10s} {'Q0':>8s} "
          f"{'+W_dn':>8s} {'D1.66+4piB':>11s} {'D1.9+4piB':>10s}")
    results = {}
    for key, (r_abs, r_c) in states.items():
        q_ex = float(np.trapezoid(
            r_abs * (fld["Phi_up"] + fld["Phi_dn"] - 4.0 * B_l), lam))
        q_q0 = float(np.trapezoid(
            r_abs * (D_LW * (U_pw + W_co2) - 2.0 * D_LW * B_l), lam))
        q_wd = float(np.trapezoid(
            r_abs * (D_LW * (U_pw + W_slab) - 2.0 * D_LW * B_l), lam))
        q_e166 = float(np.trapezoid(
            r_abs * (D_LW * (U_pw + W_slab) - 4.0 * B_l), lam))
        q_e19 = float(np.trapezoid(
            r_abs * (1.9 * (U_pw + W_slab) - 4.0 * B_l), lam))
        obs = {}
        for nm, U_, W_ in (("obs", U_obs, W_slab), ("field", fld["F_up"], fld["F_dn"])):
            obs[f"{nm}_conv166"] = float(np.trapezoid(r_abs * (D_LW * (U_ + W_) - 2.0 * D_LW * B_l), lam))
            for d_ in (1.83, 1.9):
                obs[f"{nm}_phys{d_}"] = float(np.trapezoid(r_abs * (d_ * (U_ + W_) - 4.0 * B_l), lam))
        results[key] = dict(exact=q_ex, q0=q_q0, wd=q_wd,
                            e166=q_e166, e19=q_e19, **obs)
        print("    observed-scene forms: " + ", ".join(f"{k} {v:.2f}" for k, v in obs.items()))
        print(f"{key[0] + ' ' + key[1]:16s} {q_ex:10.2f} {q_q0:8.2f} "
              f"{q_wd:8.2f} {q_e166:11.2f} {q_e19:10.2f}")
    for key in results:
        ex = results[key]["exact"]
        print(f"ratios chain/exact ({key[0]} {key[1]}): "
              + ", ".join(f"{k}: {results[key][k] / ex:.3f}" if abs(ex) > 0.3 else f"{k}: n/a (|exact| < 0.3)"
                          for k in ("q0", "wd", "e166", "e19")))
    R: dict = {"materials": SAI, "T_lay": T_LAY, "t_win": t_win, "olr_lbl": fld["olr"]}
    R["observed_scene_form_over_exact"] = {
        f"{k[0]} {k[1]}": dict(phys19=v["obs_phys1.9"] / v["exact"], conv166=v["obs_conv166"] / v["exact"],
                               phys183=v["obs_phys1.83"] / v["exact"]) for k, v in results.items()}
    for key, v in results.items():
        R[f"{key[0]} {key[1]}"] = dict(**v, q0_over_exact=(v["q0"] / v["exact"]) if abs(v["exact"]) > 0.3 else None,
                                       C_LBL=(v["exact"] / v["q0"]) if abs(v["exact"]) > 0.3 else None)

    # out-of-domain fraction of the chain's own full-band q_hat
    r_full = states[("silica", "fresh")][1]
    U_full = srflw.piecewise_B_fast(lam_coarse, t_win)
    B_full = np.pi * ext2alb.planck_B(lam_coarse, T_LAY)
    intg = r_full * (D_LW * U_full - 2.0 * D_LW * B_full)
    in_dom = (lam_coarse >= lam.min()) & (lam_coarse <= lam.max())
    frac_out = 1.0 - (np.trapezoid(np.where(in_dom, intg, 0.0), lam_coarse)
                      / np.trapezoid(intg, lam_coarse))
    print(f"chain q_hat outside the LBL domain: {frac_out * 100:.1f}% "
          "(silica fresh, full 4-50 um vs domain)")

    # spectral diffusivity
    with np.errstate(invalid="ignore", divide="ignore"):
        D_spec = np.where(fld["F_up"] > 1e-3 * fld["F_up"].max(),
                          fld["Phi_up"] / fld["F_up"], np.nan)
    m_win = (nu_asc >= 800.0) & (nu_asc <= 1250.0)
    D_win = float(np.nansum((D_spec * fld["F_up"])[m_win])
                  / np.nansum(fld["F_up"][m_win]))
    r_sil = states[("silica", "fresh")][0]
    D_eff = float(np.nansum(D_spec * r_sil * fld["F_up"])
                  / np.nansum(r_sil * fld["F_up"]))
    print(f"\nD_LBL: window flux-weighted {D_win:.2f}, "
          f"silica-absorption-weighted {D_eff:.2f} "
          f"(chain uses 1.66; physical estimate was 1.8-1.9)")
    # ---- the same scene test for the FDH LONGWAVE FACTOR: the piecewise
    # scene (fitted to the LBL OLR) against the LBL fluxes themselves, at
    # the chain's D = 1.66, with and without the above-layer masking ----
    tbar = np.exp(-D_LW * tau_above)
    print("\n--- FDH longwave factor per unit tau449: piecewise scene vs LBL "
          "fluxes (clear-sky US-standard column, D = 1.66) ---")
    print(f"{'material':16s} {'pw':>8s} {'LBL':>8s} {'LBL/pw':>7s} "
          f"{'pw masked':>10s} {'LBL masked':>11s} {'ratio':>6s}")
    R["lw_factor_scene_check"] = {}
    for key, (r_abs, r_c) in states.items():
        pw = (D_LW / 2.0) * float(np.trapezoid(r_abs * (U_pw - W_co2), lam))
        lb = (D_LW / 2.0) * float(np.trapezoid(r_abs * (fld["F_up"] - fld["F_dn"]), lam))
        pw_m = (D_LW / 2.0) * float(np.trapezoid(tbar * r_abs * (U_pw - W_slab), lam))
        lb_m = (D_LW / 2.0) * float(np.trapezoid(tbar * r_abs * (fld["F_up"] - fld["F_dn"]), lam))
        R["lw_factor_scene_check"][f"{key[0]} {key[1]}"] = dict(
            piecewise=pw, lbl=lb, lbl_over_piecewise=lb / pw,
            piecewise_masked=pw_m, lbl_masked=lb_m, masked_ratio=lb_m / pw_m)
        print(f"{key[0] + ' ' + key[1]:16s} {pw:8.2f} {lb:8.2f} {lb / pw:7.3f} "
              f"{pw_m:10.2f} {lb_m:11.2f} {lb_m / pw_m:6.3f}")
    # band decomposition of the heating integrand (exact vs recipe)
    bands_ = [(340, 500, "20-29um"), (500, 600, "17-20um"), (600, 740, "CO2 13.5-17um"),
              (740, 800, "12.5-13.5um"), (800, 980, "10.2-12.5um"), (980, 1100, "9.1-10.2um"),
              (1100, 1250, "8-9.1um"), (1250, 2300, "4.35-8um")]
    R["q_band_decomposition"] = {}
    for key, (r_abs, r_c) in states.items():
        ex = r_abs * (fld["Phi_up"] + fld["Phi_dn"] - 4.0 * B_l)
        q0 = r_abs * (D_LW * (U_pw + W_co2) - 2.0 * D_LW * B_l)
        dec = {}
        for lo, hi, name in bands_:
            m_ = (nu_asc >= lo) & (nu_asc < hi)
            dec[name] = dict(exact=float(np.trapezoid(np.where(m_, ex, 0.0), lam)),
                             recipe=float(np.trapezoid(np.where(m_, q0, 0.0), lam)),
                             abs_share=float(np.trapezoid(np.where(m_, r_abs * fld["F_up"], 0.0), lam)
                                             / np.trapezoid(r_abs * fld["F_up"], lam)))
        R["q_band_decomposition"][f"{key[0]} {key[1]}"] = dec
    R["D_LBL_window"] = D_win
    R["D_LBL_silica_weighted"] = D_eff
    R["chain_fraction_outside_domain_silica"] = frac_out
    import json as _json
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w") as fh:
        R["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
        _json.dump(R, fh, indent=1, default=float)
    print(f"  wrote {OUT_JSON}")

    # ---------------- figure ----------------
    def smooth(y, n=101):
        k = np.ones(n) / n
        return np.convolve(y, k, mode="same")

    # paper style (round 35): three panels, the fourth slot carries the legend; the bar panel of q_hat
    # across forms was dropped (the author), its numbers are in the text of the appendix
    from paper2_style import DOUBLE_IN, apply as _style, letter
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_IN, 0.80 * DOUBLE_IN))
    lam_um = lam * 1e6
    C_EX, C_PW, C_OBS = "tab:blue", "tab:red", "tab:green"

    ax = axes[0, 0]
    ax.plot(lam_um, smooth(fld["F_up"]) * 1e-6, color=C_EX, lw=1.0)
    ax.plot(lam_um, U_pw * 1e-6, color=C_PW, lw=1.0, ls="--")
    ax.plot(lam_um, smooth(fld["F_dn"]) * 1e-6, color=C_EX, lw=1.0, ls=":")
    ax.set_xlabel("wavelength [$\\mu$m]")
    ax.set_ylabel("flux [W m$^{-2}$ $\\mu$m$^{-1}$]")
    ax.set_xlim(4.35, 29.4); ax.set_ylim(0, 30)
    letter(ax, "(a)")

    ax = axes[0, 1]
    ax.plot(lam_um, smooth(D_spec), color=C_EX, lw=1.0)
    ax.axhline(2.0, color="0.5", lw=0.8, ls="-.")
    ax.axhline(1.9, color=C_OBS, lw=0.8, ls="--")
    ax.axhline(1.66, color=C_PW, lw=0.8, ls="--")
    ax.set_xlabel("wavelength [$\\mu$m]")
    ax.set_ylabel("$\\Phi_\\uparrow / F_\\uparrow$")
    ax.set_xlim(4.6, 29.0); ax.set_ylim(1.5, 2.2)
    letter(ax, "(b)")

    ax = axes[1, 0]
    intg_ex = r_sil * (fld["Phi_up"] + fld["Phi_dn"] - 4.0 * B_l)
    intg_q0 = r_sil * (D_LW * (U_pw + W_co2) - 2.0 * D_LW * B_l)
    intg_obs = r_sil * (1.9 * (U_obs + W_slab) - 4.0 * B_l)
    ax.plot(lam_um, smooth(intg_ex) * 1e-6, color=C_EX, lw=1.2)
    ax.plot(lam_um, smooth(intg_obs) * 1e-6, color=C_OBS, lw=1.0, ls="--")
    ax.plot(lam_um, intg_q0 * 1e-6, color=C_PW, lw=0.8, ls="--")
    ax.set_xlabel("wavelength [$\\mu$m]")
    ax.set_ylabel("integrand [W m$^{-2}$ $\\mu$m$^{-1}$]")
    ax.set_xlim(7, 14)
    letter(ax, "(c)")

    ax = axes[1, 1]
    ax.axis("off")
    hh = [plt.Line2D([], [], color=C_EX, lw=1.2, label="line by line"),
          plt.Line2D([], [], color=C_EX, lw=1.0, ls=":", label="downwelling (a)"),
          plt.Line2D([], [], color=C_OBS, lw=1.0, ls="--", label="observed scene; 1.90 in (b)"),
          plt.Line2D([], [], color=C_PW, lw=1.0, ls="--", label="piecewise; 1.66 in (b)"),
          plt.Line2D([], [], color="0.5", lw=0.8, ls="-.", label="isotropic, 2")]
    ax.legend(hh, [h.get_label() for h in hh], loc="center left", frameon=False)
    fig.tight_layout()
    out = FIG_DIR / f"validate_q_lbl{COL_TAG}.png"
    fig.savefig(out)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
