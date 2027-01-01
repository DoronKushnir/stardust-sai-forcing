"""
paper2_block_a_calibrated.py — Block A of the extinction-to-forcing chain
(conversion factor Phi, coagulation self-correction, master curve, sulfate
contamination) re-evaluated for Paper 2 on the CALIBRATED two-component
sulfate background of Paper 1 (Appendix app:acefloor_anchor):

    fine   60 nm, sigma 1.6, 82.11 % of the 525-nm extinction
    coarse 1.5 um, sigma 1.8, 17.89 %                     (quiet, 20-25N)
    post-Hunga-Tonga bracket: 100 nm s1.5 (95.61 %) + 1.5 um s1.8 (4.39 %)
    SAOD_525 = 0.0045 (GloSSAC 20-25N, 2016.5-2018.5)

replacing the single-mode 80-nm "Wrana-like" fine mode of the Notes
(scripts/analyze_extinction_to_albedo.py, whose machinery is imported
unchanged), and for ALL FOUR solid candidates of Paper 1 (silica, calcite,
dolomite, alumina; same injected PSD).  The sulfate partition precision is
taken from Paper 1's per-material baseline thresholds (3 sigma per sounding,
seven background parameters free; outputs/materials_calibrated/results.json)
instead of the old single-element floors.

Outputs
  outputs/paper2/block_a_calibrated.json     every number quoted in Paper 2 Sect. 2
  outputs/paper2/block_a_master_curve.csv    pooled master-curve points
  figures/ext2alb_{spectra,coagulation,master}.png

Usage:  python scripts/paper2_block_a_calibrated.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_PARENT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PARENT))
sys.path.insert(0, str(_PARENT / "scripts"))

import miepython  # noqa: E402

import analyze_extinction_to_albedo as ea  # noqa: E402
from sage3.psd import LognormalPSD  # noqa: E402

# ---- Paper-1 calibrated background (Appendix app:acefloor_anchor) ---------
# Paper 1 since its round 127 (a coauthor's comment on the coarse sulfate mode): one sulfate mode that carries the
# GloSSAC 525-nm extinction, and a gray extinction of GRAY_SHARE_525 of it at every wavelength.  Paper 1 attributes
# most of the gray term to cloud in the field of view of the occultation, so it is not a property of the layer and
# carries no forcing here (the author, 2026-12-31).  BACKGROUND=twocomp restores the two-mode backgrounds used before.
BACKGROUND = os.environ.get("BACKGROUND", "mode_gray")
if BACKGROUND == "twocomp":
    CAL_QUIET = [(60.0, 1.6, 0.8211), (1500.0, 1.8, 0.1789)]
    CAL_POSTHT = [(100.0, 1.5, 0.9561), (1500.0, 1.8, 0.0439)]
    GRAY_SHARE_525 = {"calibrated quiet": 0.0, "post-Hunga Tonga": 0.0}
else:
    CAL_QUIET = [(60.0, 1.8, 1.0)]
    CAL_POSTHT = [(80.0, 1.8, 1.0)]
    GRAY_SHARE_525 = {"calibrated quiet": 0.05, "post-Hunga Tonga": 0.04}
SPLIT_ANCHOR_NM = 525.0           # the shares are shares of the 525-nm extinction
SAOD_525_QUIET = 0.004464843570303856     # outputs/calibrated_background_thresholds.json
SAOD_525_RANGE = (0.003, 0.010)   # pristine minimum .. elevated modern state (Paper 1)
RHO_SULF = ea.MATERIALS["sulfate"]["rho_kg_m3"]

# ---- Paper-1 baseline detection thresholds (band, 20 km, 7 params free) ----
# per material, 3 sigma per sounding, quiet background; silica 0.101 Tg.
_P1_RESULTS = _PARENT / "outputs" / "materials_calibrated" / "results.json"
MMIN_3SIGMA_TG = {"silica": 0.101, "calcite": 0.78, "dolomite": 0.75, "alumina": 0.150}
if _P1_RESULTS.exists():
    with _P1_RESULTS.open() as _fh:
        _p1 = json.load(_fh)["materials"]
    MMIN_3SIGMA_TG = {m: float(_p1[m]["band/quiet"]) for m in ea.SAI_MATERIALS}
# round 37 (the author: "use the most updated Part 1 numbers"): the thresholds of Paper 1's adopted measurement model
# (its Table "Four-material comparison": 0.12 / 0.41 / 0.78 / 0.18 Tg, 3 sigma per 0.5-km shell at 20 km, band with the
# heritage triplet), record outputs/paper1/restored_results_adopted_round81.json 'materials'[m]['base'].
# P1_THRESHOLDS=r36 restores the earlier baseline values (0.101 / 0.78 / 0.75 / 0.150).
# since Paper 1's round 127 the adopted thresholds are those of the public pipeline (stardust-sai-monitor,
# outputs/restored_results_adopted.json: 0.105 / 0.27 / 0.55 / 0.14 Tg); the round-81 record is the fallback
_P1_ADOPTED = next((p for p in (_PARENT.parent / "stardust-sai-monitor" / "outputs" / "restored_results_adopted.json",
                                _PARENT / "outputs" / "paper1" / "restored_results_adopted_round81.json") if p.exists()),
                   _PARENT / "outputs" / "paper1" / "restored_results_adopted_round81.json")
MMIN_SOURCE = "outputs/materials_calibrated/results.json band/quiet (pre-round-37)"
if _P1_ADOPTED.exists() and os.environ.get("P1_THRESHOLDS", "adopted") != "r36":
    with _P1_ADOPTED.open() as _fh:
        _p1a = json.load(_fh)["materials"]
    MMIN_3SIGMA_TG = {m: float(_p1a[m]["base"]) for m in ea.SAI_MATERIALS}
    MMIN_SOURCE = f"{_P1_ADOPTED.parent.parent.name}/outputs/{_P1_ADOPTED.name} materials.base (Paper 1 adopted model)"
# Deployment-scale burden: the burden that offsets a doubling-CO2 forcing of
# 3.7 W m^-2 with the net conversion of the geometry script (per material;
# the historical 17 Tg of the Notes as a fallback).
F_2XCO2_W_M2 = 3.7
_GEO_JSON = _PARENT / "outputs" / "paper2" / "srf_geometry.json"
DEPLOYMENT_TG = {m: 17.0 for m in ea.SAI_MATERIALS}
if _GEO_JSON.exists():
    with _GEO_JSON.open() as _fh:
        _geo = json.load(_fh)["per_tg"]
    DEPLOYMENT_TG = {m: F_2XCO2_W_M2 / abs(_geo[m]["net_per_tg_spectral"]) for m in ea.SAI_MATERIALS}
EARTH_AREA_M2 = 5.101e14

# coarse-mode table: the ext2alb radius grid stops at 4 um, which truncates
# a 1.5-um / sigma 1.8 mode (r_eff = 3.6 um); build a dedicated table.
COARSE_RAD_RANGE_M = (0.05e-6, 25.0e-6)
COARSE_N_RAD = 90

OUT_DIR = _PARENT / "outputs" / "paper2"
FIG_DIR = _PARENT / "figures"
COL = ea.MATERIAL_COLORS


def build_tables_range(material: str, r_range: tuple[float, float], n_rad: int,
                       tag: str) -> dict:
    """ext2alb.build_tables with a different radius grid (same lambda/mu grids)."""
    cache = ea.CACHE_DIR / f"ext2alb_{ea.cache_material(material)}_{tag}_r{n_rad}_l{ea.N_LAM}_mu{ea.N_MU}.npz"
    if cache.exists():
        d = np.load(cache)
        return {k: d[k] for k in d.files}
    ri = ea.MATERIALS[material]["loader"]()
    lam_m = np.geomspace(ea.LAM_SW_UM[0] * 1e-6, ea.LAM_SW_UM[1] * 1e-6, ea.N_LAM)
    r_m = np.geomspace(*r_range, n_rad)
    mu = np.linspace(-1.0, 1.0, ea.N_MU)
    m_arr = ri(lam_m)
    beta = np.empty((n_rad, ea.N_LAM))
    q_ext = np.empty_like(beta)
    q_sca = np.empty_like(beta)
    t0 = time.time()
    for j, (lam, m) in enumerate(zip(lam_m, m_arr)):
        x = 2.0 * np.pi * r_m / lam
        m_mpy = complex(m.real, -abs(m.imag))
        qe, qs, _, _ = miepython.efficiencies_mx(m_mpy, x)
        q_ext[:, j] = qe
        q_sca[:, j] = qs
        for i, xi in enumerate(x):
            beta[i, j] = ea.beta_bar_single(complex(m), float(xi), mu)
        if (j + 1) % 15 == 0:
            print(f"  {material}/{tag}: lambda {j + 1}/{ea.N_LAM} ({time.time() - t0:.0f} s)")
    out = dict(lam_m=lam_m, r_m=r_m, beta=beta, q_ext=q_ext, q_sca=q_sca)
    np.savez_compressed(cache, **out)
    return out


def two_component_spectrum(tab_fine: dict, tab_coarse: dict, comps) -> dict:
    """Extinction-weighted two-mode sulfate spectrum: component i carries
    fraction f_i of the extinction at SPLIT_ANCHOR_NM.  Per-unit-N0 spectra
    are rescaled so that the shares hold; v_per_n is the number-weighted
    mean particle volume of the mixture (for the mass-extinction efficiency)."""
    parts = []
    for (rmed, sg, frac), tab in zip(comps, (tab_fine, tab_coarse)):
        sp = ea.psd_spectra(tab, rmed, sg)
        w = frac / ea.k_ext_at(sp, SPLIT_ANCHOR_NM)      # number weight per unit total k(525)
        parts.append((w, sp))
    wsum = sum(w for w, _ in parts)
    out = dict(lam_m=parts[0][1]["lam_m"])
    for key in ("k_ext", "k_sca", "k_up"):          # per unit TOTAL number density
        out[key] = sum(w * sp[key] for w, sp in parts) / wsum
    out["v_per_n"] = sum(w * sp["v_per_n"] for w, sp in parts) / wsum
    out["number_fractions"] = [w / wsum for w, _ in parts]
    return out


def phi_of(sp: dict, lam0: float = ea.ANCHOR_NM) -> float:
    return ea.solar_upscatter_per_tau(sp, lam0)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    R: dict = {}
    SAI = ea.SAI_MATERIALS

    print("tables ...")
    tabs = {m: ea.build_tables(m) for m in ea.MATERIALS if m != "sulfate_volcanic"}
    tab_coarse = build_tables_range("sulfate", COARSE_RAD_RANGE_M, COARSE_N_RAD, "coarse")
    tab_coarse_ht = build_tables_range("sulfate_ht", COARSE_RAD_RANGE_M, COARSE_N_RAD, "coarse")   # round 42: Paper 1's post-HT member

    nominal = {m: ea.psd_spectra(tabs[m], ea.NOMINAL_RMED_NM, ea.NOMINAL_SIGMA) for m in SAI}
    n8 = {m: ea.psd_spectra(tabs[m], ea.NOMINAL_RMED_NM * 8 ** (1 / 3), 1.45) for m in SAI}
    sulf = {
        "calibrated quiet": two_component_spectrum(tabs["sulfate"], tab_coarse, CAL_QUIET),
        "post-Hunga Tonga": two_component_spectrum(tabs["sulfate_ht"], tab_coarse_ht, CAL_POSTHT),
        "fine mode alone (60 nm, 1.6)": ea.psd_spectra(tabs["sulfate"], 60.0, 1.6),
        "coarse mode alone (1.5 um, 1.8)": ea.psd_spectra(tab_coarse, 1500.0, 1.8),
        "Notes single mode (80 nm, 1.6)": ea.psd_spectra(tabs["sulfate"], 80.0, 1.6),
    }
    # consistency: the fine-mode spectrum on the coarse grid must match the
    # fine grid (both grids cover the fine mode)
    chk = ea.psd_spectra(tab_coarse, 60.0, 1.6)
    R["grid_check_fine_mode_phi_ratio"] = phi_of(chk) / phi_of(sulf["fine mode alone (60 nm, 1.6)"])
    print(f"grid check (fine mode on coarse grid / fine grid): Phi ratio {R['grid_check_fine_mode_phi_ratio']:.4f}")
    R["materials"] = SAI
    R["mmin_3sigma_tg_paper1"] = MMIN_3SIGMA_TG
    R["mmin_3sigma_source"] = MMIN_SOURCE
    R["deployment_burden_tg"] = DEPLOYMENT_TG
    _cc = ea.MATERIALS["alumina"]["loader"]().cauchy_coefficients          # per ray in the mean-polarizability convention (round 41)
    R["alumina_cauchy_coefficients"] = {k: list(v) for k, v in _cc.items()} if isinstance(_cc, dict) else list(_cc)
    R["config"] = ea.record_meta()
    R["key_names"] = ("keys containing '449' and '1020' are historical names: they hold the values at the anchor channel anchor_nm "
                      "and for the colour-ratio pair ratio_pair_nm; phi_anchor and colour_ratio are the anchor-neutral aliases")
    print("deployment burden (3.7 W/m2) per material:", {m: round(v, 1) for m, v in DEPLOYMENT_TG.items()})

    # ---- A1: conversion factors --------------------------------------------
    print("\n--- A1. Phi(lambda0), k_m, colour ratio ---")
    R["A1"] = {}
    for name, sp in list(nominal.items()) + list(sulf.items()):
        rho = (ea.MATERIALS[name]["rho_kg_m3"] if name in ea.MATERIALS
               else ea.MATERIALS["sulfate_ht"]["rho_kg_m3"] if name.startswith("post-Hunga Tonga") else RHO_SULF)
        row = {f"phi_{int(l)}": phi_of(sp, l) for l in ea.CHANNELS_NM}
        row["k_m_449_m2_g"] = ea.mass_ext_efficiency(sp, ea.ANCHOR_NM, rho)
        row["tau449_per_tg"] = row["k_m_449_m2_g"] * 1.0e12 / EARTH_AREA_M2
        row["colour_449_1020"] = ea.colour_ratio(sp)
        row["k449_over_k525"] = ea.k_ext_at(sp, ea.ANCHOR_NM) / ea.k_ext_at(sp, 525.0)
        row["phi_449"] = row[f"phi_{int(ea.ANCHOR_NM)}"]            # historical key name: Phi at the anchor channel
        row["phi_anchor"] = row["phi_449"]; row["colour_ratio"] = row["colour_449_1020"]
        # solar-weighted single-scattering albedo (the chain's solar weight, 0.25-4 um)
        _S = ea.solar_spectrum(sp["lam_m"])
        row["omega_solar"] = float(np.trapezoid(_S * sp["k_sca"], sp["lam_m"])
                                   / np.trapezoid(_S * sp["k_ext"], sp["lam_m"]))
        row["omega_449"] = float(np.interp(ea.ANCHOR_NM * 1e-9, sp["lam_m"], sp["k_sca"] / sp["k_ext"]))
        if "number_fractions" in sp and len(sp["number_fractions"]) > 1:
            row["number_fraction_coarse"] = sp["number_fractions"][1]
        R["A1"][name] = row
        print(f"  {name:32s} Phi{ea.ANCHOR_NM:.0f} {row['phi_449']:.3f}  "
              f"k_m {row['k_m_449_m2_g']:.2f}  ratio {row['colour_449_1020']:.2f}  "
              f"omega_solar {row['omega_solar']:.5f} (1-omega {1 - row['omega_solar']:.2e})")
    # anchor-channel robustness over the generic PSD envelope: total spread
    # of Phi(lambda0) per anchor channel (all four solids)
    R["A1"]["anchor_spread_over_psd_envelope"] = {}
    for mat in SAI:
        spread = {}
        for lam0 in ea.CHANNELS_NM:
            vals = [phi_of(ea.psd_spectra(tabs[mat], rm, sg), lam0)
                    for rm in ea.SWEEP_RMED_NM for sg in ea.SWEEP_SIGMA]
            spread[f"{int(lam0)}"] = float(max(vals) / min(vals))
        R["A1"]["anchor_spread_over_psd_envelope"][mat] = spread
        print(f"  anchor spread {mat:9s}: " + "  ".join(f"{k}: x{v:.1f}" for k, v in spread.items()))
    # solar-weighting robustness of Phi(449)
    R["A1"]["solar_weighting_robustness"] = {}
    for mat in SAI:
        base = phi_of(nominal[mat])
        dev = {}
        # round 33b: the chain's weight is the measured spectrum (ea.solar_spectrum, Fontenla); the deviations are
        # the 6000-K Planck weight of rounds 1-33, the 5772-K one, and ultraviolet cutoffs on the measured spectrum
        for t_sun, cut in [(6000.0, None), (5772.0, None), (None, 0.30), (None, 0.35)]:
            v = ea.solar_upscatter_per_tau(nominal[mat], ea.ANCHOR_NM, t_sun=t_sun, uv_cutoff_um=cut)
            dev[f"{'T%.0f' % t_sun if t_sun else ea.SOLAR_SPECTRUM}_cut{cut or 0.25:.2f}"] = v / base - 1.0
        R["A1"]["solar_weighting_robustness"][mat] = dict(max_abs=float(max(abs(x) for x in dev.values())), **dev)
        print(f"  solar weighting {mat:9s}: max |dPhi/Phi| {R['A1']['solar_weighting_robustness'][mat]['max_abs'] * 100:.1f}%")
    # round 39: the same for the sulfate backgrounds (the sentence of Appendix A on the fine sulfate background)
    for name in ("calibrated quiet", "post-Hunga Tonga", "fine mode alone (60 nm, 1.6)"):
        base = phi_of(sulf[name])
        dev = {}
        for t_sun, cut in [(6000.0, None), (5772.0, None), (None, 0.30), (None, 0.35)]:
            v = ea.solar_upscatter_per_tau(sulf[name], ea.ANCHOR_NM, t_sun=t_sun, uv_cutoff_um=cut)
            dev[f"{'T%.0f' % t_sun if t_sun else ea.SOLAR_SPECTRUM}_cut{cut or 0.25:.2f}"] = v / base - 1.0
        R["A1"]["solar_weighting_robustness"][name] = dict(max_abs=float(max(abs(x) for x in dev.values())), **dev)
        print(f"  solar weighting {name}: " + ", ".join(f"{k} {v * 100:+.1f}%" for k, v in dev.items()))
    # round 33b: the ultraviolet share of the two weights (why the Rayleigh column of the scene carries a third less
    # with the measured spectrum than with the 6000-K Planck weight; Appendix on the scene verification)
    lam_uv = np.geomspace(250e-9, 4e-6, 2000)
    R["A1"]["solar_spectrum_uv_fraction"] = {}
    for kind in ("fontenla", "planck"):
        s_l = ea.solar_spectrum(lam_uv, kind=kind)
        s_l = s_l / np.trapezoid(s_l, lam_uv)
        R["A1"]["solar_spectrum_uv_fraction"][kind] = {
            f"below_{int(l * 1e9)}nm": float(np.trapezoid(np.where(lam_uv < l, s_l, 0.0), lam_uv)) for l in (320e-9, 350e-9, 400e-9, 500e-9)}
        print(f"  solar weight {kind:9s}: " + "  ".join(f"{k} {v * 100:.1f}%" for k, v in R["A1"]["solar_spectrum_uv_fraction"][kind].items()))

    # ---- A2: coagulation drift (all four solids) ---------------------------
    print("\n--- A2. coagulation drift and colour-conditioned residual ---")
    R["A2"] = {}
    coag_pts = {}
    for mat in SAI:
        phi_ref = phi_of(nominal[mat])
        rat, phi = [], []
        grid = {}
        for sg in ea.COAG_SIGMA:
            for N in ea.COAG_N:
                sp = ea.psd_spectra(tabs[mat], ea.NOMINAL_RMED_NM * N ** (1 / 3), sg)
                rat.append(ea.colour_ratio(sp)); phi.append(phi_of(sp))
                grid[(float(sg), float(N))] = phi[-1] / phi_ref
        rat, phi = np.array(rat), np.array(phi)
        med, p90, nb = ea.collapse_stats(rat, phi)
        coag_pts[mat] = (rat, phi, grid)
        R["A2"][mat] = dict(raw_drift=float(phi.max() / phi.min()),
                            conditioned_median=med, conditioned_p90=p90, n_bins=nb,
                            phi_n8_over_fresh=phi_of(n8[mat]) / phi_ref)
        print(f"  {mat}: raw drift x{phi.max() / phi.min():.2f}; conditioned {med * 100:.1f}% / {p90 * 100:.1f}%")
    eq_pts = {}
    for mat in SAI:
        phi_ref = phi_of(nominal[mat])
        for scen, fn in ea.COAG_EQUILIBRIUM_FN.items():
            spx = ea.coag_equilibrium_spectra(tabs[mat], fn)
            eq_pts[(mat, scen)] = (ea.colour_ratio(spx), phi_of(spx))
            R["A2"][f"{mat} equilibrium {scen}"] = dict(
                phi_449=phi_of(spx), ratio_to_fresh=phi_of(spx) / phi_ref,
                colour=ea.colour_ratio(spx))

    # ---- A3: master curve; where do the two-component backgrounds sit? ------
    print("\n--- A3. master curve ---")
    fam = {m: ea.sweep_family(tabs[m], ea.SWEEP_RMED_NM, ea.SWEEP_SIGMA) for m in SAI if m != "alumina"}
    fam["sulfate"] = ea.sweep_family(tabs["sulfate"], ea.SULF_SWEEP_RMED_NM, ea.SULF_SWEEP_SIGMA)
    fam["alumina"] = ea.sweep_family(tabs["alumina"], ea.SWEEP_RMED_NM, ea.SWEEP_SIGMA)
    R["A3"] = {}
    for mat, (rat, phi) in fam.items():
        med, p90, _ = ea.collapse_stats(rat, phi)
        R["A3"][f"{mat} alone"] = dict(median=med, p90=p90)
        print(f"  {mat:9s} alone: {med * 100:.1f}% / {p90 * 100:.1f}%")
    pooled_r = np.concatenate([fam[m][0].ravel() for m in fam])
    pooled_p = np.concatenate([fam[m][1].ravel() for m in fam])
    pooled_m = np.concatenate([[i] * fam[m][0].size for i, m in enumerate(fam)])
    med, p90, _ = ea.collapse_stats(pooled_r, pooled_p)
    R["A3"]["pooled"] = dict(median=med, p90=p90, compositions=list(fam))
    print(f"  pooled ({len(fam)} compositions): {med * 100:.1f}% / {p90 * 100:.1f}%")
    sol_r = np.concatenate([fam[m][0].ravel() for m in SAI])
    sol_p = np.concatenate([fam[m][1].ravel() for m in SAI])
    med_s, p90_s, _ = ea.collapse_stats(sol_r, sol_p)
    R["A3"]["pooled solids only"] = dict(median=med_s, p90=p90_s)
    print(f"  pooled (4 solids): {med_s * 100:.1f}% / {p90_s * 100:.1f}%")
    # the low-index subset (n ~ 1.45-1.6: silica, calcite, dolomite, sulfate)
    # against the high-index alumina (n ~ 1.75)
    LOW = [m for m in fam if m != "alumina"]
    low_r = np.concatenate([fam[m][0].ravel() for m in LOW])
    low_p = np.concatenate([fam[m][1].ravel() for m in LOW])
    med_l, p90_l, _ = ea.collapse_stats(low_r, low_p)
    R["A3"]["pooled low-index"] = dict(median=med_l, p90=p90_l, compositions=LOW)
    print(f"  pooled low-index ({', '.join(LOW)}): {med_l * 100:.1f}% / {p90_l * 100:.1f}%")
    mc_low = ea.master_curve(low_r, low_p)
    al_r, al_p = fam["alumina"]
    off = mc_low(al_r.ravel()) / al_p.ravel() - 1.0
    R["A3"]["alumina_vs_low_index_curve"] = dict(
        median_offset=float(np.median(off)), p10=float(np.percentile(off, 10)),
        p90=float(np.percentile(off, 90)),
        nominal_offset=float(mc_low(ea.colour_ratio(nominal["alumina"])) / phi_of(nominal["alumina"]) - 1))
    print(f"  alumina family vs low-index curve: median offset {np.median(off) * 100:+.1f}% "
          f"(10-90%: {np.percentile(off, 10) * 100:+.1f} .. {np.percentile(off, 90) * 100:+.1f}%); "
          f"nominal PSD {R['A3']['alumina_vs_low_index_curve']['nominal_offset'] * 100:+.1f}%")
    # The deliverable master curve is the LOW-INDEX fit (silica, calcite,
    # dolomite, sulfate: n ~ 1.45-1.6); alumina (n ~ 1.75) is carried as the
    # identified exception.  The all-composition fit is kept for reference.
    mc_all = ea.master_curve(pooled_r, pooled_p)
    resid_all = mc_all(pooled_r) / pooled_p - 1.0
    R["A3"]["master_fit_all_compositions"] = dict(
        degree=4, rms_resid=float(np.sqrt(np.mean(resid_all ** 2))),
        max_abs_resid=float(np.max(np.abs(resid_all))))
    mc = mc_low
    R["A3"]["master_curve_definition"] = "quartic in log10 over " + ", ".join(LOW)
    resid = mc(pooled_r) / pooled_p - 1.0
    R["A3"]["master_fit"] = dict(degree=4, compositions=LOW,
                                 rms_resid_low_index=float(np.sqrt(np.mean(resid[pooled_m < len(LOW)] ** 2))),
                                 max_abs_resid_low_index=float(np.max(np.abs(resid[pooled_m < len(LOW)]))),
                                 coeff_increasing=mc.coeff_increasing,
                                 ratio_range=mc.ratio_range,
                                 form=f"log10(Phi{ea.ANCHOR_NM:.0f}) = sum_k c_k [log10(alpha{ea.RATIO_PAIR[0]:.0f}/alpha{ea.RATIO_PAIR[1]:.0f})]^k, k=0..4; "
                                      "evaluation clamped to ratio_range")
    R["A3"]["master_fit_all_compositions"].update(coeff_increasing=mc_all.coeff_increasing,
                                                  ratio_range=mc_all.ratio_range)
    print("  master-curve fit (low-index), c0..c4:", ", ".join(f"{c:+.5f}" for c in mc.coeff_increasing),
          f"; ratio range {mc.ratio_range[0]:.3f}..{mc.ratio_range[1]:.3f}")
    print("  fit incl. alumina,          c0..c4:", ", ".join(f"{c:+.5f}" for c in mc_all.coeff_increasing),
          f"; ratio range {mc_all.ratio_range[0]:.3f}..{mc_all.ratio_range[1]:.3f}")
    # PSD envelope of the master-curve families (for the figure caption)
    R["A3"]["psd_envelope"] = dict(
        solids=dict(rmed_nm=[float(ea.SWEEP_RMED_NM.min()), float(ea.SWEEP_RMED_NM.max())],
                    n_rmed=int(ea.SWEEP_RMED_NM.size), sigma=ea.SWEEP_SIGMA.tolist()),
        sulfate=dict(rmed_nm=[float(ea.SULF_SWEEP_RMED_NM.min()), float(ea.SULF_SWEEP_RMED_NM.max())],
                     n_rmed=int(ea.SULF_SWEEP_RMED_NM.size), sigma=ea.SULF_SWEEP_SIGMA.tolist()))
    R["A3"]["nominal_vs_master"] = {
        m: dict(colour=ea.colour_ratio(nominal[m]), phi_exact=phi_of(nominal[m]),
                phi_master=float(mc(ea.colour_ratio(nominal[m]))),
                error=float(mc(ea.colour_ratio(nominal[m]))) / phi_of(nominal[m]) - 1)
        for m in SAI}
    R["A3"]["master_resid_by_composition"] = {
        m: dict(rms=float(np.sqrt(np.mean(resid[pooled_m == i] ** 2))),
                max_abs=float(np.max(np.abs(resid[pooled_m == i]))))
        for i, m in enumerate(fam)}
    np.savetxt(OUT_DIR / f"block_a_master_curve{ea.PAIR_TAG}.csv",
               np.c_[pooled_r, pooled_p, pooled_m], delimiter=",",
               header=f"colour_{ea.RATIO_PAIR[0]:.0f}_{ea.RATIO_PAIR[1]:.0f},phi_{ea.ANCHOR_NM:.0f},composition_index(" + ";".join(fam) + ")")
    # bimodal backgrounds against the single-mode master curve
    R["A3"]["background_vs_master"] = {}
    for name in ("calibrated quiet", "post-Hunga Tonga"):
        sp = sulf[name]
        rat, p = ea.colour_ratio(sp), phi_of(sp)
        R["A3"]["background_vs_master"][name] = dict(colour=rat, phi_exact=p, phi_master=float(mc(rat)),
                                                  error=float(mc(rat)) / p - 1.0)
        print(f"  {name}: ratio {rat:.2f}, Phi exact {p:.3f}, master {float(mc(rat)):.3f} "
              f"({(float(mc(rat)) / p - 1) * 100:+.1f}%)")
    for (mat, scen), (rat, p) in eq_pts.items():
        R["A3"][f"equilibrium {mat} {scen} vs master"] = dict(colour=rat, phi_exact=p, phi_master=float(mc(rat)),
                                                              error=float(mc(rat)) / p - 1)

    # ---- A4: the sulfate background ----------------------------------------
    print("\n--- A4. sulfate background: scale, partition precision, blind bound ---")
    cal = sulf["calibrated quiet"]
    saod_449 = SAOD_525_QUIET * ea.k_ext_at(cal, ea.ANCHOR_NM) / ea.k_ext_at(cal, 525.0)
    saod_449_range = tuple(s * ea.k_ext_at(cal, ea.ANCHOR_NM) / ea.k_ext_at(cal, 525.0) for s in SAOD_525_RANGE)
    tau_per_tg = {m: R["A1"][m]["tau449_per_tg"] for m in SAI}
    A4 = dict(km_449=dict((m, R["A1"][m]["k_m_449_m2_g"]) for m in SAI),
              tau449_per_tg=tau_per_tg,
              saod449_calibrated=saod_449, saod449_range=saod_449_range,
              background=BACKGROUND, gray_share_of_525=GRAY_SHARE_525,
              # the gray term of Paper 1 at the anchor channel: not part of saod449_calibrated and with no forcing
              saod449_gray=GRAY_SHARE_525["calibrated quiet"] * SAOD_525_QUIET,
              gray_over_sulfate_mode_at_anchor=GRAY_SHARE_525["calibrated quiet"] * SAOD_525_QUIET / saod_449,
              tg_equivalent_of_background={m: saod_449 / tau_per_tg[m] for m in SAI},
              tg_equivalent_range={m: [s / tau_per_tg[m] for s in saod_449_range] for m in SAI},
              background_fraction_at_deployment={
                  m: saod_449 / (saod_449 + DEPLOYMENT_TG[m] * tau_per_tg[m]) for m in SAI},
              sigma_M_per_sounding_tg={m: MMIN_3SIGMA_TG[m] / 3.0 for m in SAI},
              dtau449_per_sounding={m: MMIN_3SIGMA_TG[m] / 3.0 * tau_per_tg[m] for m in SAI})
    for m in SAI:
        print(f"  {m:9s}: tau449/Tg {tau_per_tg[m]:.2e}; background = {saod_449 / tau_per_tg[m]:.2f} Tg-eq; "
              f"{A4['background_fraction_at_deployment'][m] * 100:.1f}% at {DEPLOYMENT_TG[m]:.1f} Tg; "
              f"sigma_M {MMIN_3SIGMA_TG[m] / 3:.3f} Tg -> dtau449 {A4['dtau449_per_sounding'][m]:.2e}")
    A4["partition"] = {}
    phi_b = phi_of(cal)
    for mat in SAI:
        for state, sp_s in (("fresh", nominal[mat]), ("N=8", n8[mat])):
            if state == "N=8" and mat != "silica":
                continue
            for M in (1.0, DEPLOYMENT_TG[mat]):
                tau_s = M * tau_per_tg[mat]
                f_sulf = saod_449 / (saod_449 + tau_s)
                df = A4["dtau449_per_sounding"][mat] / (saod_449 + tau_s)
                phi_s = phi_of(sp_s)
                phi_mix = f_sulf * phi_b + (1 - f_sulf) * phi_s
                dphi = df * abs(phi_b - phi_s) / phi_mix
                A4["partition"][f"{mat} {state} {'1' if M == 1.0 else 'deployment'} Tg"] = dict(burden_tg=M,
                    f_sulf=f_sulf, df_sulf=df, phi_sulf=phi_b, phi_sai=phi_s,
                    contrast=abs(phi_b - phi_s), dphi_mix_rel=dphi)
                print(f"  {mat:9s} {state:5s} {M:4.0f} Tg: f_sulf {f_sulf:.3f}, df {df * 100:.2f}%, "
                      f"|Phi_sulf-Phi_SAI| {abs(phi_b - phi_s):.3f} -> dPhi/Phi {dphi * 100:.2f}%")
    # blind application of the master curve to the mixed extinction
    A4["blind_mixture"] = {}
    mix_curves = {}
    for lbl, sp_s in ([(f"{m} fresh", nominal[m]) for m in SAI] + [("silica N=8", n8["silica"])]):
        fs = np.linspace(0.0, 1.0, 21)
        errs = []
        for f in fs:
            spm = ea.mix_spectra(cal, sp_s, f)
            errs.append(float(mc(ea.colour_ratio(spm))) / phi_of(spm) - 1.0)
        mix_curves[lbl] = (fs, np.array(errs))
        A4["blind_mixture"][lbl] = dict(max_abs_error=float(np.max(np.abs(errs))),
                                        error_at_f=[dict(f=float(a), err=float(b)) for a, b in zip(fs[::4], np.array(errs)[::4])])
        print(f"  blind master curve, {lbl} + calibrated sulfate: max |err| {np.max(np.abs(errs)) * 100:.1f}%")
    R["A4"] = A4

    # ---- A5 (round 41): how well does the measured ratio condition Phi?  The metrics behind the choice of the
    # colour-ratio pair among the channels the Paper-1 instrument carries.
    print("\n--- A5. performance of the colour-ratio pair ---")
    # per-channel fractional extinction errors of the heritage product at 20 km (Paper 1, Table 'combined', from the
    # Wrana et al. Level-2 uncertainties): 448, 756, 1544 nm; the 1021-nm value is not quoted there and is taken
    # equal to the 756-nm one (an assumption, used for the reference pair only)
    CH_ERR = {448.0: 0.04, 449.0: 0.04, 756.0: 0.03, 755.0: 0.03, 1021.0: 0.03, 1020.0: 0.03, 1544.0: 0.09, 1550.0: 0.09}
    sig_ratio = float(np.hypot(CH_ERR.get(ea.RATIO_PAIR[0], np.nan), CH_ERR.get(ea.RATIO_PAIR[1], np.nan)))
    A5 = dict(ratio_pair_nm=list(ea.RATIO_PAIR), anchor_nm=ea.ANCHOR_NM, ratio_error_1sigma=sig_ratio,
              channel_errors={f"{k:.0f}": CH_ERR.get(k) for k in ea.RATIO_PAIR}, per_material={})
    lr_grid = np.linspace(np.log10(mc.ratio_range[0]), np.log10(mc.ratio_range[1]), 400)
    lphi_grid = np.log10(mc(10.0 ** lr_grid))
    slope_grid = np.gradient(lphi_grid, lr_grid)                                # d ln Phi / d ln ratio of the master curve
    sgn = np.sign(slope_grid); turn = np.where(np.diff(sgn) != 0)[0]
    A5["master_curve_turning_ratios"] = [float(10.0 ** lr_grid[i]) for i in turn]
    occupied = []
    for mat in SAI:
        rat_c, phi_c, _ = coag_pts[mat]
        rat_c = rat_c.reshape(len(ea.COAG_SIGMA), len(ea.COAG_N)); phi_c = phi_c.reshape(len(ea.COAG_SIGMA), len(ea.COAG_N))
        r0, p0 = rat_c[0], phi_c[0]                                             # the sigma = 1.31 sequence, N = 1..12
        loc = np.gradient(np.log(p0), np.log(r0))                               # local d ln Phi / d ln ratio along the sequence
        mono = bool(np.all(np.diff(r0) < 0) or np.all(np.diff(r0) > 0))
        span = float(abs(np.log(r0[-1] / r0[0])))
        # conditioned residual of the sequence family against its own smooth trend at the measured ratio (all widths)
        mc_mat = ea.master_curve(rat_c.ravel(), phi_c.ravel(), degree=3)
        res_own = mc_mat(rat_c.ravel()) / phi_c.ravel() - 1.0
        res_master = mc(rat_c.ravel()) / phi_c.ravel() - 1.0
        A5["per_material"][mat] = dict(
            ratio_fresh=float(r0[0]), ratio_N12=float(r0[-1]), ratio_monotonic_in_N=mono, ln_ratio_span_N1_12=span,
            span_in_ratio_sigmas=span / sig_ratio,
            dlnphi_dlnratio_fresh=float(loc[0]), dlnphi_dlnratio_median=float(np.median(loc)), dlnphi_dlnratio_max_abs=float(np.max(np.abs(loc))),
            phi_error_from_ratio_error_fresh=float(abs(loc[0]) * sig_ratio), phi_error_from_ratio_error_median=float(np.median(np.abs(loc)) * sig_ratio),
            phi_error_from_ratio_error_max=float(np.max(np.abs(loc)) * sig_ratio),
            coag_resid_vs_own_trend_rms=float(np.sqrt(np.mean(res_own ** 2))), coag_resid_vs_own_trend_max=float(np.max(np.abs(res_own))),
            coag_resid_vs_master_rms=float(np.sqrt(np.mean(res_master ** 2))), coag_resid_vs_master_max=float(np.max(np.abs(res_master))),
            conditioned_median=R["A2"][mat]["conditioned_median"], conditioned_p90=R["A2"][mat]["conditioned_p90"],
            raw_drift=R["A2"][mat]["raw_drift"])
        occupied += [float(rat_c.min()), float(rat_c.max())]
        print(f"  {mat:9s}: ratio {r0[0]:.2f} -> {r0[-1]:.2f} ({'monotonic' if mono else 'NOT monotonic'} in N, {span / sig_ratio:.1f} sigma); "
              f"dlnPhi/dlnratio fresh {loc[0]:+.2f}, median {np.median(loc):+.2f}, max |.| {np.max(np.abs(loc)):.2f} -> "
              f"Phi error {abs(loc[0]) * sig_ratio * 100:.1f} / {np.median(np.abs(loc)) * sig_ratio * 100:.1f} / {np.max(np.abs(loc)) * sig_ratio * 100:.1f} %; "
              f"resid vs master rms {np.sqrt(np.mean(res_master ** 2)) * 100:.1f} %")
    for name in ("calibrated quiet", "post-Hunga Tonga"):
        occupied.append(float(ea.colour_ratio(sulf[name])))
    lo_o, hi_o = min(occupied), max(occupied)
    in_occ = (10.0 ** lr_grid >= lo_o) & (10.0 ** lr_grid <= hi_o)
    A5["occupied_ratio_range"] = [lo_o, hi_o]
    A5["master_curve_monotonic_over_occupied_range"] = bool(np.all(sgn[in_occ] == sgn[in_occ][0]))
    A5["master_slope_over_occupied_range"] = dict(min=float(slope_grid[in_occ].min()), max=float(slope_grid[in_occ].max()),
                                                  median_abs=float(np.median(np.abs(slope_grid[in_occ]))))
    A5["phi_error_from_ratio_error_master_median"] = float(np.median(np.abs(slope_grid[in_occ])) * sig_ratio)
    A5["phi_error_from_ratio_error_master_max"] = float(np.max(np.abs(slope_grid[in_occ])) * sig_ratio)
    # the envelope of each family: is Phi single-valued in the ratio?  (fraction of the envelope points whose ratio lies
    # beyond the turning point of the low-index curve)
    A5["fraction_of_envelope_beyond_turning"] = {
        m: (float(np.mean(fam[m][0].ravel() > min(A5["master_curve_turning_ratios"]))) if A5["master_curve_turning_ratios"] else 0.0) for m in fam}
    A5["summary"] = dict(
        coag_conditioned_median={m: R["A2"][m]["conditioned_median"] for m in SAI},
        within_composition_median={m: R["A3"][f"{m} alone"]["median"] for m in fam},
        within_composition_p90={m: R["A3"][f"{m} alone"]["p90"] for m in fam},
        pooled_low_index=R["A3"]["pooled low-index"], pooled_all=R["A3"]["pooled"],
        alumina_above_low_index_curve=dict(median=1 / (1 + R["A3"]["alumina_vs_low_index_curve"]["median_offset"]) - 1,
                                           injected_psd=1 / (1 + R["A3"]["alumina_vs_low_index_curve"]["nominal_offset"]) - 1),
        fit_rms_low_index=R["A3"]["master_fit"]["rms_resid_low_index"], fit_max_low_index=R["A3"]["master_fit"]["max_abs_resid_low_index"],
        fit_rms_all=R["A3"]["master_fit_all_compositions"]["rms_resid"],
        backgrounds_above_curve={k: 1 / (1 + v["error"]) - 1 for k, v in R["A3"]["background_vs_master"].items()},
        blind_mixture_max={k: v["max_abs_error"] for k, v in A4["blind_mixture"].items()},
        partition_dphi_1Tg={k: v["dphi_mix_rel"] for k, v in A4["partition"].items() if k.endswith(" 1 Tg")})
    R["A5_ratio_performance"] = A5
    print(f"  ratio error (1 sigma) {sig_ratio * 100:.1f} %; master curve turning ratios {A5['master_curve_turning_ratios']}; occupied "
          f"{lo_o:.2f}..{hi_o:.2f}, monotonic there: {A5['master_curve_monotonic_over_occupied_range']}; "
          f"Phi error from the ratio error: median {A5['phi_error_from_ratio_error_master_median'] * 100:.1f} %, max {A5['phi_error_from_ratio_error_master_max'] * 100:.1f} %")

    with (OUT_DIR / f"block_a_calibrated{ea.PAIR_TAG}.json").open("w") as fh:
        json.dump(R, fh, indent=1, default=float)
    print(f"\nwrote {OUT_DIR / f'block_a_calibrated{ea.PAIR_TAG}.json'}")
    if ea.PAIR_TAG:
        print("comparison configuration: figures and the figure cache are not rewritten")
        return

    # ---- figures (paper grade: one panel per file, no titles; body font
    # and size of the manuscript, true print width) --------------------
    from paper2_style import apply as _style, SINGLE_IN
    _style()

    # (1) spectra and (2) coagulation drift: one two-panel full-width figure (round 37; the two were
    # separate single-column figures until round 36)
    from paper2_style import DOUBLE_IN, letter
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_IN, 0.46 * DOUBLE_IN))
    for name, sp in [(m, nominal[m]) for m in SAI] + [("sulfate", cal)]:
        lam_um = sp["lam_m"] * 1e6
        norm = ea.k_ext_at(sp, ea.ANCHOR_NM)
        lbl = f"{name} $k_\\mathrm{{ext}}(\\lambda)$" if name == "silica" else name
        ax.plot(lam_um, sp["k_ext"] / norm, color=COL[name], lw=1.5, label=lbl)
        ax.plot(lam_um, 2.0 * sp["k_up"] / norm, color=COL[name], lw=1.2, ls="--")
    S = ea.solar_spectrum(nominal["silica"]["lam_m"])
    ax.fill_between(nominal["silica"]["lam_m"] * 1e6, S / S.max() * 1.4, color="gray", alpha=0.18, lw=0)
    ax.plot([], [], color="k", lw=1.2, ls="--", label="$2\\bar\\beta_\\lambda\\,k_\\mathrm{sca}(\\lambda)$")
    for lam0 in ea.CHANNELS_NM:
        ax.axvline(lam0 * 1e-3, color="k", ls=":", lw=0.6, alpha=0.4)
    ax.set_xscale("log"); ax.set_xlabel("wavelength [$\\mu$m]")
    ax.set_xticks([0.3, 0.5, 1.0, 2.0, 4.0]); ax.set_xticklabels(["0.3", "0.5", "1", "2", "4"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_ylabel(f"normalized to $k_\\mathrm{{ext}}({ea.ANCHOR_LABEL}\\,$nm$)$")
    ax.set_ylim(0, 3.1)
    ax.legend(loc="upper right")
    letter(ax, "(a)")
    for mat in SAI:
        _, _, grid = coag_pts[mat]
        rows = np.array([[grid[(float(sg), float(N))] for N in ea.COAG_N] for sg in ea.COAG_SIGMA])
        ax2.fill_between(ea.COAG_N, rows.min(axis=0), rows.max(axis=0), color=COL[mat], alpha=0.12, lw=0)
        ax2.plot(ea.COAG_N, rows[0], color=COL[mat], marker="o", ms=3)
        ax2.text(ea.COAG_N[-1] + 0.4, rows[0][-1], mat, color=COL[mat], va="center", ha="left")
    ax2.set_xlabel("monomers per aggregate $N$")
    ax2.set_ylabel(f"$\\Phi(N)/\\Phi(N{{=}}1)$ at {ea.ANCHOR_LABEL} nm")
    ax2.set_xticks([1, 2, 4, 6, 8, 10, 12])
    ax2.set_xlim(0.5, 16.6)
    letter(ax2, "(b)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "ext2alb_details.png"); plt.close(fig)

    # (3) master curve (12-cm two-column float; legend outside, to the right)
    # Symbol set shared with the full-conversion master curve
    # (scripts/paper2_srf_master_full.py): envelope dots, coagulation
    # sequences N = 1-12 as lines (one per width), injected PSD as a star,
    # agglomerate mixtures as crosses, two-component backgrounds as open
    # square / diamond, the bimodal family as a thin line.
    # Round 15: the plotted data are cached so that the combined two-panel
    # master-curve figure (scripts/paper2_master_curves_figure.py) can draw
    # this panel without recomputing Block A.
    rr = np.geomspace(pooled_r.min(), pooled_r.max(), 200)
    dump: dict = {"rr": rr, "mc": mc(rr), "mc_all": mc_all(rr), "materials": np.array(list(SAI) + ["sulfate"])}
    for mat in list(SAI) + ["sulfate"]:
        rat, phi = fam[mat]
        dump[f"env_rat_{mat}"] = np.asarray(rat).ravel(); dump[f"env_phi_{mat}"] = np.asarray(phi).ravel()
    for mat in SAI:
        dump[f"nom_{mat}"] = np.array([ea.colour_ratio(nominal[mat]), phi_of(nominal[mat])])
        rat_c, phi_c, _ = coag_pts[mat]
        dump[f"coag_rat_{mat}"] = np.asarray(rat_c).reshape(len(ea.COAG_SIGMA), len(ea.COAG_N))
        dump[f"coag_phi_{mat}"] = np.asarray(phi_c).reshape(len(ea.COAG_SIGMA), len(ea.COAG_N))
    dump["eq_pts"] = np.array([[rat, p] for (mat, scen), (rat, p) in eq_pts.items()])
    for name, key in (("calibrated quiet", "quiet"), ("post-Hunga Tonga", "hunga")):
        dump[f"sulf_{key}"] = np.array([ea.colour_ratio(sulf[name]), phi_of(sulf[name])])
    np.savez_compressed(OUT_DIR / "block_a_master_figure.npz", **dump)
    W_IN = 12.0 / 2.54
    fig, ax = plt.subplots(figsize=(W_IN, 0.66 * W_IN))
    handles = []
    for mat in list(SAI) + ["sulfate"]:
        rat, phi = fam[mat]
        ax.plot(rat.ravel(), phi.ravel(), ".", color=COL[mat], alpha=0.45, ms=3.5)
        handles.append(plt.Line2D([], [], ls="none", marker="o", ms=5, color=COL[mat], label=mat))
    rr = np.geomspace(pooled_r.min(), pooled_r.max(), 200)
    handles.append(ax.plot(rr, mc(rr), "k-", lw=1.8, label="master curve (low index)")[0])
    handles.append(ax.plot(rr, mc_all(rr), "k:", lw=1.1, label="fit incl. alumina")[0])
    for mat in SAI:                                   # injected PSD
        ax.plot(ea.colour_ratio(nominal[mat]), phi_of(nominal[mat]), "*", ms=11, mfc="none",
                mec="k", mew=1.0, zorder=5)                       # black hollow stars (round 10)
    handles.append(ax.plot([], [], "*", ms=10, mfc="none", mec="k", mew=1.0, label="injected PSD")[0])
    for mat in SAI:                                   # coagulation sequences (A2 grid: sigma outer, N inner)
        rat_c, phi_c, _ = coag_pts[mat]
        rat_c = rat_c.reshape(len(ea.COAG_SIGMA), len(ea.COAG_N))
        phi_c = phi_c.reshape(len(ea.COAG_SIGMA), len(ea.COAG_N))
        for row_r, row_p in zip(rat_c, phi_c):
            ax.plot(row_r, row_p, "-", lw=0.9, color=COL[mat], alpha=0.9)
    handles.append(ax.plot([], [], "-", color="0.3", lw=0.9, label="coagulation, $N=1$–$12$")[0])
    for (mat, scen), (rat, p) in eq_pts.items():
        ax.plot(rat, p, "x", color="k", ms=6, mew=1.3, zorder=4)   # black crosses (round 10)
    handles.append(plt.Line2D([], [], ls="none", marker="x", ms=6, mew=1.3, color="k", label="agglomerate mixtures"))
    for name, mk, lbl in (("calibrated quiet", "s", "quiet background"),
                          ("post-Hunga Tonga", "D", "post-Hunga Tonga")):
        sp = sulf[name]
        handles.append(ax.plot(ea.colour_ratio(sp), phi_of(sp), mk, color="darkgreen", ms=7, mfc="none",
                               mew=1.4, label=lbl)[0])
    ax.set_xscale("log"); ax.set_xlabel(f"measured color ratio ${ea.RATIO_LABEL}$")
    ax.set_xticks([0.5, 1, 2, 5, 10, 20]); ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_ylabel(f"$\\Phi({ea.ANCHOR_LABEL})$")
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.03, 0.5), borderaxespad=0.0, fontsize=9)
    fig.subplots_adjust(left=0.13, right=0.58, bottom=0.17, top=0.97)   # legend lives in the right 42 %
    fig.savefig(FIG_DIR / "ext2alb_master.png"); plt.close(fig)
    print(f"wrote {FIG_DIR}/ext2alb_details.png, ext2alb_master.png")


if __name__ == "__main__":
    main()
