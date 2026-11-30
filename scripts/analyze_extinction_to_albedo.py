"""
analyze_extinction_to_albedo.py — From occultation extinction to SAI albedo.

Occultation measures the aerosol extinction coefficient alpha_ext(z, lambda_0)
at the instrument channels.  The SAI-relevant quantity is the solar flux the
layer scatters back to space.  In the optically-thin limit (Wiscombe & Grams
1976; Lederer et al. 2026, Appendix B) the layer albedo increment for
diffuse-averaged illumination is

    R_lambda = 2 * beta_bar(lambda) * omega(lambda) * tau(lambda),

with beta_bar the backscattered fraction of the phase function (Lederer
Eq. B11 / WG76 Eq. 15b), omega the single-scattering albedo, and tau the
vertical extinction optical depth.  Solar-weighting over the SW band and
dividing by the measured optical depth at channel lambda_0 defines the
dimensionless conversion factor

    Phi(lambda_0; PSD, material)
        = int S_l 2 beta_bar_l omega_l k_ext(l) dl
          / ( int S_l dl * k_ext(lambda_0) ),

the solar-band upscatter albedo per unit MEASURED extinction optical depth.

The analysis is split into two strictly separated blocks:

MODEL-INDEPENDENT (pure Mie optics + the occultation measurement itself;
no climate/transport/radiation model enters):
  A1. Phi(lambda_0) for the known injected PSDs (silica, calcite, dolomite,
      alumina) and for
      background stratospheric sulfate.
  A2. Coagulation drift: the injected PSD is known, the in-stratosphere
      coagulation state is not.  Volume-conserving N-mer growth (effective
      spheres, r_med -> r_med N^(1/3); Lederer's DDA supports the
      volume-equivalent-sphere treatment) drifts Phi; the measured
      two-channel colour ratio tracks that drift, so the measurement
      replaces the microphysics model.
  A3. Master curve: Phi vs measured colour ratio for the four solids +
      sulfate pooled — residual spread quantifies how composition- and
      PSD-blind the conversion is.
  A4. Sulfate background contamination: measured extinction is
      SAI + sulfate.  Mixing curves test whether the master curve applied
      to the TOTAL extinction still returns the TOTAL upscatter albedo.

MODEL-DEPENDENT (needs an atmosphere/radiation model; kept OUT of the
conversion factor on purpose):
  B1. Solar geometry: beta(mu_0)/mu_0 direct-beam factors and diurnal /
      seasonal insolation weighting (pure Mie + astronomy — computable by
      us, no climate model needed; Lederer Eqs. B8-B9).
  B2. Effective albedo of the surface+troposphere below the layer and the
      multiple-reflection correction (Lederer Eq. B6) — needs an albedo
      climatology (e.g. CERES), not necessarily a climate model.
  B3. Stratospheric adjustment (SARF vs IRF) and the LW offset —
      needs an RRTMG/MODTRAN-type calculation (Lederer: LW/SW ~ 20% for
      silica, ~7% for calcite at the RF-peak level).
  B4. End-to-end validation against a full 2-D/RRTMG run (Lederer's
      f = SARF/B per scenario) — a cross-check, not an input.

Solar weight: Planck at 6000 K on 0.25-4 um (Lederer B5 convention; WG76
state Thekaekara vs 6000 K "barely altered" the result).

beta_bar ensemble averaging: beta_bar is linear in the phase function, so the
PSD-ensemble backscatter fraction is the sigma_sca-weighted mean of the
per-radius beta_bar (WG76 Fig. 1c,d convention):

    beta_bar_ens(l) = int beta_bar(r,l) Qsca(r,l) pi r^2 n(r) dr / k_sca(l).

Tables beta_bar(r, lambda), Q(r, lambda) are cached on a fixed (r, lambda)
grid (npz cache) so the PSD sweeps are cheap quadratures.

Usage:  python scripts/analyze_extinction_to_albedo.py
"""

from __future__ import annotations

import os
import os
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

from sage3.materials import (AluminaRefractiveIndex, CalciteRefractiveIndex,
                             DolomiteRefractiveIndex, SilicaRefractiveIndex,
                             uniaxial_refractive_index)
from sage3.psd import LognormalPSD
from sage3.refractive_index import (sulfuric_acid_at_temperature,
                                    sulfuric_acid_background_member)
from sage3.sulfate_background import sulfate_solution_density_kg_m3

_H = 6.62607015e-34
_C = 2.99792458e8
_K = 1.380649e-23

T_SUN_K = 6000.0
LAM_SW_UM = (0.25, 4.0)          # Lederer B5 SW integration range
N_LAM = 90                       # log-spaced SW grid
N_RAD = 240                      # log-spaced radius grid for the cache (70 left a ~5 % quadrature ripple on the alumina spectra)
RAD_RANGE_M = (0.02e-6, 4.0e-6)  # covers all PSDs swept below
N_MU = 200                       # phase-function quadrature nodes

# Channels, anchor, colour-ratio pair and optics conventions: scripts/paper2_config.py (round 41), THE single source
# for every Paper-2 script (as in Paper 1: anchor 448 nm, a pair of the Paper-1 triplet, mean-polarizability index
# for the uniaxial crystals, the calibrated-background sulfate member).
sys.path.insert(0, str(_THIS.parent))
import paper2_config as _cfg  # noqa: E402
from paper2_config import (CHANNELS_NM, ANCHOR_NM, RATIO_PAIR, PAIR_TAG, ANCHOR_LABEL, RATIO_LABEL,  # noqa: E402,F401
                           STORED_COLUMN_ANCHOR_NM, UNIAXIAL_CONVENTION, SULFATE_OPTICS, record_meta)

# Nominal injected PSDs (Segev-2026 D300o fit; Notes section 2.1)
NOMINAL_RMED_NM = 268.0
NOMINAL_SIGMA = 1.31

# Background stratospheric sulfate (non-volcanic; Wrana-like fine mode)
SULF_RMED_NM = 80.0
SULF_SIGMA = 1.6
SAOD_BG_449 = 3.0e-3             # background SAOD scale (GLOSSAC, quiescent)

# Coagulation scenario: volume-conserving N-mer growth of the injected PSD,
# treated as volume-equivalent spheres (r_med -> r_med * N^(1/3); lognormal
# shape preserved under uniform aggregation), with a sigma-broadening bracket.
COAG_N = np.geomspace(1.0, 12.0, 12)
COAG_SIGMA = np.array([1.31, 1.45, 1.60], float)

# Lederer (2026) Fig. 2 equilibrium agglomerate MASS fractions f_N, as
# implemented in scripts/sensitivity_agglomerate.py (Notes Sec. 6):
COAG_EQUILIBRIUM_FN = {
    "1 Tg/yr": {1: 0.89, 2: 0.10, 4: 0.015, 8: 0.005},
    "8 Tg/yr": {1: 0.585, 2: 0.26, 4: 0.12, 8: 0.03, 16: 0.005},
}

# Generic PSD envelope (context: what NO PSD knowledge would cost)
SWEEP_RMED_NM = np.geomspace(80.0, 800.0, 25)
SWEEP_SIGMA = np.array([1.05, 1.15, 1.31, 1.45, 1.60], float)
SULF_SWEEP_RMED_NM = np.geomspace(60.0, 300.0, 12)
SULF_SWEEP_SIGMA = np.array([1.4, 1.6, 1.8], float)

MATERIALS = {
    "silica": dict(loader=lambda: SilicaRefractiveIndex(
        str(_PARENT / "CSVFiles" / "SiO2_KitamuraPopova.yml")),
        rho_kg_m3=2200.0),
    "calcite": dict(loader=lambda: uniaxial_refractive_index(CalciteRefractiveIndex, UNIAXIAL_CONVENTION),
                    rho_kg_m3=2710.0),
    "dolomite": dict(loader=lambda: uniaxial_refractive_index(DolomiteRefractiveIndex, UNIAXIAL_CONVENTION),
                     rho_kg_m3=2860.0),
    "alumina": dict(loader=lambda: uniaxial_refractive_index(AluminaRefractiveIndex, UNIAXIAL_CONVENTION),
                    rho_kg_m3=3980.0),
    "sulfate": dict(loader=(lambda: sulfuric_acid_background_member("LM65T223")) if SULFATE_OPTICS == "lm65"
                    else (lambda: sulfuric_acid_at_temperature(215.0)),
                    # round 42 (consistency with Paper 1): the solution density of the member, from the same function
                    # that Paper 1's adopted code calls (65 wt %, 223 K: 1621 kg m-3; was 1753, the 75 wt % value)
                    rho_kg_m3=sulfate_solution_density_kg_m3(65.0, 223.0) if SULFATE_OPTICS == "lm65" else 1753.0),
    # round 42: the post-Hunga Tonga composite of Paper 1 is fitted with its 72 wt % / 213 K member (Lund Myhre above
    # 2.05 um, the same Palmer-Williams 215 K table below), with that member's solution density
    "sulfate_ht": dict(loader=(lambda: sulfuric_acid_background_member("LM72T213")) if SULFATE_OPTICS == "lm65"
                       else (lambda: sulfuric_acid_at_temperature(215.0)),
                       rho_kg_m3=sulfate_solution_density_kg_m3(72.0, 213.0) if SULFATE_OPTICS == "lm65" else 1753.0),
    # the volcanic (Pinatubo) sulfate: Palmer & Williams 75 wt % corrected to 215 K at all wavelengths
    "sulfate_volcanic": dict(loader=lambda: sulfuric_acid_at_temperature(215.0), rho_kg_m3=1753.0),
}


def cache_material(material: str) -> str:
    """The material name as it enters cache file names: carries the optics
    convention, so that tables of another convention are never reused."""
    if material in ("calcite", "dolomite", "alumina") and UNIAXIAL_CONVENTION != "raymean":
        return f"{material}-cm"
    if material == "sulfate" and SULFATE_OPTICS == "lm65":
        return "sulfate-lm65"
    if material == "sulfate_ht":
        return "sulfate-lm72" if SULFATE_OPTICS == "lm65" else "sulfate"
    if material == "sulfate_volcanic":
        return "sulfate"                 # Palmer-Williams 75 wt % at 215 K: the tables cached as 'sulfate' until round 40
    return material


# The four solid candidates of Paper 1 (same injected PSD for all; densities
# as in Paper 1 Appendix app:forward).
SAI_MATERIALS = ["silica", "calcite", "dolomite", "alumina"]
# One colour per population, shared by every Paper-2 figure script.
MATERIAL_COLORS = {"silica": "tab:blue", "calcite": "tab:orange",
                   "dolomite": "tab:purple", "alumina": "tab:red",
                   "sulfate": "tab:green", "silica_N8": "tab:cyan"}

CACHE_DIR = _PARENT / "CSVFiles" / "cache"
FIG_DIR = _PARENT / "figures"


def planck_B(wl_m: np.ndarray, T_K: float) -> np.ndarray:
    return (2.0 * _H * _C**2 / wl_m**5) / np.expm1(_H * _C / (wl_m * _K * T_K))


# Paper 2 round 33 (the author: adopt the above-layer column terms): the solar
# weight of the chain is the measured TOA irradiance MODTRAN 6 uses by default
# (Fontenla 'medium2' activity, 1361 W m-2; the 5 cm-1 file, copied from the
# MODTRAN DATA directory), band-averaged on the chain's wavelength grid.
# "planck": the 6000-K Planck function of rounds 1-32.
SOLAR_SPECTRUM = os.environ.get("SAGE_SOLAR_SPECTRUM", "fontenla")      # round 33b: env switch ("planck" for the decomposition runs)
SOLAR_FILE = Path(__file__).resolve().parent.parent / "external_data" / "solar" / "modtran6_sun05med2_irradiance.dat"
_SOLAR_CACHE: dict = {}


def _solar_fine():
    """the Fontenla irradiance per unit wavelength on a fine grid (any constant): (lam_m, E_lam)."""
    if "fine" not in _SOLAR_CACHE:
        d = np.loadtxt(SOLAR_FILE, skiprows=2)
        nu, E = d[:, 0], d[:, 1]                                      # cm-1, W cm-2 / cm-1
        ok = nu > 0
        lam = (1e-2 / nu[ok])[::-1]; E_lam = (E[ok] * nu[ok] ** 2)[::-1]
        _SOLAR_CACHE["fine"] = (lam, E_lam)
    return _SOLAR_CACHE["fine"]


def solar_spectrum(lam_m: np.ndarray, kind: str | None = None) -> np.ndarray:
    """Solar weight s_lambda on the grid lam_m, normalised to unit integral
    (trapezoid on the grid).  kind: 'fontenla' (default, the module flag) or
    'planck'.  The measured spectrum carries line structure, so each node
    takes the mean irradiance of its cell between the geometric midpoints of
    the grid, which keeps the band energy under the trapezoid rule."""
    lam = np.asarray(lam_m, float)
    kind = SOLAR_SPECTRUM if kind is None else kind
    if kind == "planck" or len(lam) < 2:
        s = planck_B(lam, T_SUN_K)
    elif kind == "fontenla":
        lam_f, E_lam = _solar_fine()
        edges = np.sqrt(lam[:-1] * lam[1:])
        edges = np.concatenate([[lam[0] ** 2 / edges[0]], edges, [lam[-1] ** 2 / edges[-1]]])
        lf = np.geomspace(edges[0], edges[-1], 200001)
        Ef = np.interp(lf, lam_f, E_lam, left=0.0, right=0.0)
        k = np.clip(np.searchsorted(edges, lf, side="right") - 1, 0, len(lam) - 1)
        s = np.bincount(k, weights=Ef, minlength=len(lam)) / np.maximum(np.bincount(k, minlength=len(lam)), 1)
    else:
        raise ValueError(kind)
    return s / np.trapezoid(s, lam)


def solar_fraction(lam_lo_m: float, lam_hi_m: float, kind: str | None = None) -> float:
    """fraction of the solar constant between two wavelengths (for the heating chain's
    absolute SW irradiance)."""
    kind = SOLAR_SPECTRUM if kind is None else kind
    if kind == "planck":
        lw = np.geomspace(0.05e-6, 100e-6, 20000); E = planck_B(lw, T_SUN_K)
    else:
        lw, E = _solar_fine()
    sel = (lw >= lam_lo_m) & (lw <= lam_hi_m)
    return float(np.trapezoid(E[sel], lw[sel]) / np.trapezoid(E, lw))


def beta_bar_single(m_complex: complex, x: float, mu: np.ndarray) -> float:
    """beta_bar = (1/2pi) int P(mu) arccos(mu) dmu  (Lederer Eq. B11)."""
    m_mpy = complex(m_complex.real, -abs(m_complex.imag))
    pm = miepython.phase_matrix(m_mpy, float(x), mu, norm="4pi")
    P = pm[0, 0, :]
    return float(np.trapezoid(P * np.arccos(mu), mu) / (2.0 * np.pi))


def build_tables(material: str) -> dict:
    """Cache beta_bar, Q_ext, Q_sca on the (radius, wavelength) grid."""
    cache = CACHE_DIR / f"ext2alb_{cache_material(material)}_r{N_RAD}_l{N_LAM}_mu{N_MU}.npz"
    if cache.exists():
        d = np.load(cache)
        return {k: d[k] for k in d.files}

    ri = MATERIALS[material]["loader"]()
    lam_m = np.geomspace(LAM_SW_UM[0] * 1e-6, LAM_SW_UM[1] * 1e-6, N_LAM)
    r_m = np.geomspace(*RAD_RANGE_M, N_RAD)
    mu = np.linspace(-1.0, 1.0, N_MU)
    m_arr = ri(lam_m)

    beta = np.empty((N_RAD, N_LAM))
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
            beta[i, j] = beta_bar_single(complex(m), float(xi), mu)
        if (j + 1) % 30 == 0:
            print(f"  {material}: lambda {j + 1}/{N_LAM}  "
                  f"({time.time() - t0:.0f} s)")
    out = dict(lam_m=lam_m, r_m=r_m, beta=beta, q_ext=q_ext, q_sca=q_sca)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    print(f"  cached -> {cache.name}")
    return out


def psd_spectra(tab: dict, rmed_nm: float, sigma: float) -> dict:
    """PSD-integrated k_ext, k_sca, upscatter k_up = beta_bar_ens * k_sca,
    per unit number density (units m^2 -- absolute scale cancels in Phi)."""
    r = tab["r_m"]
    psd = LognormalPSD(rmed_nm * 1e-9, sigma, n0_m3=1.0)
    w = np.pi * r**2 * psd.dn_dr(r)          # (N_RAD,)
    k_ext = np.trapezoid(tab["q_ext"] * w[:, None], r, axis=0)
    k_sca = np.trapezoid(tab["q_sca"] * w[:, None], r, axis=0)
    k_up = np.trapezoid(tab["beta"] * tab["q_sca"] * w[:, None], r, axis=0)
    v_per_n = np.trapezoid((4.0 / 3.0) * np.pi * r**3 * psd.dn_dr(r), r)
    return dict(lam_m=tab["lam_m"], k_ext=k_ext, k_sca=k_sca, k_up=k_up,
                v_per_n=v_per_n)


def solar_upscatter_per_tau(sp: dict, lam0_nm: float,
                            t_sun: float | None = None,
                            uv_cutoff_um: float | None = None) -> float:
    """Phi(lambda_0) = 2 <k_up>_solar / k_ext(lambda_0).  The solar weight is
    the chain's (solar_spectrum); a Planck function at t_sun when given
    (the sensitivity test of Sect. 3)."""
    lam = sp["lam_m"]
    S = solar_spectrum(lam) if t_sun is None else planck_B(lam, t_sun)
    if uv_cutoff_um is not None:
        S = np.where(lam < uv_cutoff_um * 1e-6, 0.0, S)
    num = np.trapezoid(S * 2.0 * sp["k_up"], lam)
    den = np.trapezoid(S, lam)
    k0 = np.interp(lam0_nm * 1e-9, lam, sp["k_ext"])
    return float(num / den / k0)


def coag_equilibrium_spectra(tab: dict, fn: dict[int, float],
                             sigma: float = NOMINAL_SIGMA) -> dict:
    """Mass-fraction-weighted mixture of N-mer sub-populations
    (volume-equivalent spheres, r_med = 268 nm * N^(1/3), shared sigma).
    Number weight per sub-population is f_N / N (mass per particle ~ N)."""
    parts = {N: psd_spectra(tab, NOMINAL_RMED_NM * N ** (1 / 3), sigma)
             for N in fn}
    out = None
    for N, f in fn.items():
        w = f / N
        sp = parts[N]
        if out is None:
            out = {k: (w * sp[k] if k != "lam_m" else sp[k])
                   for k in sp}
        else:
            for k in ("k_ext", "k_sca", "k_up", "v_per_n"):
                out[k] = out[k] + w * sp[k]
    return out


def k_ext_at(sp: dict, lam0_nm: float) -> float:
    return float(np.interp(lam0_nm * 1e-9, sp["lam_m"], sp["k_ext"]))


def colour_ratio(sp: dict) -> float:
    return k_ext_at(sp, RATIO_PAIR[0]) / k_ext_at(sp, RATIO_PAIR[1])


def mass_ext_efficiency(sp: dict, lam0_nm: float, rho: float) -> float:
    """Mass extinction efficiency at lambda_0 [m^2/g]."""
    return k_ext_at(sp, lam0_nm) / (sp["v_per_n"] * rho * 1e3)


def mix_spectra(sp_a: dict, sp_b: dict, frac_a_at_anchor: float) -> dict:
    """Extinction-weighted mixture: component a contributes frac_a of the
    TOTAL extinction at the anchor channel.  Scales are per unit N0, so we
    re-normalise each component to unit k_ext(anchor) before mixing."""
    ka = k_ext_at(sp_a, ANCHOR_NM)
    kb = k_ext_at(sp_b, ANCHOR_NM)
    wa, wb = frac_a_at_anchor / ka, (1.0 - frac_a_at_anchor) / kb
    return dict(lam_m=sp_a["lam_m"],
                k_ext=wa * sp_a["k_ext"] + wb * sp_b["k_ext"],
                k_sca=wa * sp_a["k_sca"] + wb * sp_b["k_sca"],
                k_up=wa * sp_a["k_up"] + wb * sp_b["k_up"],
                v_per_n=np.nan)


def collapse_stats(ratio: np.ndarray, phi: np.ndarray,
                   n_bins: int | None = None) -> tuple[float, float, int]:
    """Residual spread of Phi after conditioning on the measured ratio.

    Bins log10(ratio); within each bin with >= 4 points computes the relative
    half-spread (max-min)/(2*median) of Phi.  Returns (median, 90th pct,
    n_used_bins) over bins."""
    lr = np.log10(np.asarray(ratio).ravel())
    ph = np.asarray(phi).ravel()
    if n_bins is None:
        n_bins = int(np.clip(lr.size // 6, 6, 30))
    edges = np.linspace(lr.min(), lr.max(), n_bins + 1)
    spreads = []
    for k in range(n_bins):
        m = (lr >= edges[k]) & (lr < edges[k + 1] if k < n_bins - 1
                                else lr <= edges[k + 1])
        if m.sum() >= 4:
            v = ph[m]
            spreads.append((v.max() - v.min()) / (2.0 * np.median(v)))
    if not spreads:
        return np.nan, np.nan, 0
    s = np.array(spreads)
    return float(np.median(s)), float(np.percentile(s, 90)), len(s)


def master_curve(ratio: np.ndarray, phi: np.ndarray, degree: int = 4):
    """Smooth master curve: least-squares polynomial fit of
    log10(Phi) vs log10(ratio) pooled over all compositions.

    A single low-order polynomial (default quartic) is the deliverable
    'best-fit for all compositions'; the binned half-spread statistics
    (collapse_stats) remain the degeneracy metric and are independent of
    this fit.  Evaluation is clamped to the fitted ratio range."""
    lr = np.log10(np.asarray(ratio).ravel())
    lp = np.log10(np.asarray(phi).ravel())
    coeff = np.polyfit(lr, lp, degree)
    lo, hi = lr.min(), lr.max()
    resid = 10.0 ** np.polyval(coeff, lr) / 10.0 ** lp - 1.0
    print(f"  master-curve fit: degree {degree}, rms residual "
          f"{np.sqrt(np.mean(resid ** 2)) * 100:.1f}%, "
          f"max |resid| {np.max(np.abs(resid)) * 100:.1f}%")

    def f(rat):
        x = np.clip(np.log10(rat), lo, hi)
        return 10.0 ** np.polyval(coeff, x)
    # expose the fit so callers can report it (coefficients in INCREASING
    # order c_0..c_degree of log10(ratio); evaluation clamped to the range)
    f.coeff_increasing = coeff[::-1].tolist()
    f.log10_ratio_range = (float(lo), float(hi))
    f.ratio_range = (float(10.0 ** lo), float(10.0 ** hi))
    return f


def sweep_family(tab: dict, rmeds_nm: np.ndarray,
                 sigmas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(colour ratio, Phi(anchor)) over an (r_med, sigma) grid."""
    rat = np.empty((len(rmeds_nm), len(sigmas)))
    phi = np.empty_like(rat)
    for i, rm in enumerate(rmeds_nm):
        for j, sg in enumerate(sigmas):
            sp = psd_spectra(tab, rm, sg)
            rat[i, j] = colour_ratio(sp)
            phi[i, j] = solar_upscatter_per_tau(sp, ANCHOR_NM)
    return rat, phi


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    tabs = {}
    for mat in MATERIALS:
        print(f"Building/loading (r, lambda) tables for {mat} ...")
        tabs[mat] = build_tables(mat)

    nominal = {m: psd_spectra(tabs[m], NOMINAL_RMED_NM, NOMINAL_SIGMA)
               for m in SAI_MATERIALS}
    nominal["sulfate"] = psd_spectra(tabs["sulfate"], SULF_RMED_NM, SULF_SIGMA)

    print("\n" + "=" * 72)
    print("BLOCK A -- MODEL-INDEPENDENT RESULTS")
    print("(pure Mie optics + occultation observables; no climate model)")
    print("=" * 72)

    # ---------------- A1: known-PSD conversion factors ----------------
    print("\n--- A1. Conversion factor Phi for the known PSDs ---")
    print("(sulfate row: background PSD "
          f"r_med={SULF_RMED_NM:.0f} nm, sigma={SULF_SIGMA})")
    print(f"{'material':9s} {'lam0[nm]':>9s} {'Phi':>8s} "
          f"{'k_m(lam0)[m2/g]':>16s} {'colour %.0f/%.0f' % RATIO_PAIR:>16s}")
    for mat in MATERIALS:
        sp = nominal[mat]
        for lam0 in CHANNELS_NM:
            phi = solar_upscatter_per_tau(sp, lam0)
            km = mass_ext_efficiency(sp, lam0, MATERIALS[mat]["rho_kg_m3"])
            tail = f"{colour_ratio(sp):16.3f}" if lam0 == CHANNELS_NM[0] else ""
            print(f"{mat:9s} {lam0:9.0f} {phi:8.4f} {km:16.3f} {tail}")

    # ---------------- A2: coagulation drift ----------------
    print("\n--- A2. Coagulation drift of Phi (injected PSD known) ---")
    print("Volume-conserving N-mer growth: r_med -> r_med N^(1/3), "
          "sigma in {1.31, 1.45, 1.60}")
    print(f"anchor {ANCHOR_NM:.0f} nm; values Phi(N,sigma)/Phi(N=1,1.31)")
    coag_pts = {m: dict(rat=[], phi=[]) for m in SAI_MATERIALS}
    show_n = [0, 3, 5, 7, 9, 11]     # indices of COAG_N to print
    for mat in SAI_MATERIALS:
        phi_ref = solar_upscatter_per_tau(nominal[mat], ANCHOR_NM)
        rows = []
        for sg in COAG_SIGMA:
            row = []
            for N in COAG_N:
                sp = psd_spectra(tabs[mat], NOMINAL_RMED_NM * N ** (1 / 3), sg)
                p = solar_upscatter_per_tau(sp, ANCHOR_NM)
                coag_pts[mat]["rat"].append(colour_ratio(sp))
                coag_pts[mat]["phi"].append(p)
                row.append(p / phi_ref)
            rows.append(row)
        print(f"  {mat}:  N = " +
              "  ".join(f"{COAG_N[i]:4.1f}" for i in show_n))
        for sg, row in zip(COAG_SIGMA, rows):
            print(f"    sigma={sg:.2f}  " +
                  "  ".join(f"{row[i]:4.2f}" for i in show_n))
    # raw drift vs colour-conditioned residual over the whole family
    for mat in SAI_MATERIALS:
        phi = np.array(coag_pts[mat]["phi"])
        med, p90, nb = collapse_stats(np.array(coag_pts[mat]["rat"]), phi)
        print(f"  {mat}: raw coagulation drift x{phi.max() / phi.min():.2f}; "
              f"colour-conditioned residual {med * 100:.1f}% median / "
              f"{p90 * 100:.1f}% 90th pct ({nb} bins)")

    # equilibrium agglomerate mixtures (Lederer Fig. 2 f_N, as in the
    # Sec.-6 agglomerate machinery) -- the expected operating points
    print("\n  Equilibrium agglomerate mixtures (mass fractions f_N of "
          "Lederer Fig. 2, sigma=1.31):")
    eq_pts = {}
    for mat in SAI_MATERIALS:
        phi_ref = solar_upscatter_per_tau(nominal[mat], ANCHOR_NM)
        for scen, fn in COAG_EQUILIBRIUM_FN.items():
            spx = coag_equilibrium_spectra(tabs[mat], fn)
            p = solar_upscatter_per_tau(spx, ANCHOR_NM)
            eq_pts[(mat, scen)] = (colour_ratio(spx), p)
            print(f"    {mat:8s} {scen}: Phi({ANCHOR_NM:.0f}) = {p:.3f} "
                  f"({p / phi_ref:.2f}x fresh), colour ratio "
                  f"{colour_ratio(spx):.2f}")

    # ---------------- weighting robustness ----------------
    print("\n--- Solar-weighting robustness of Phi(anchor) ---")
    print("(the multi-temperature piecewise Planck of Lederer is his LW "
          "weight for <Q_abs>_LW;\n the SW weight is solar Planck -- here "
          "we bracket its choices)")
    for mat in SAI_MATERIALS:
        base = solar_upscatter_per_tau(nominal[mat], ANCHOR_NM)
        rows = []
        for t_sun, cut in [(5772.0, None), (6000.0, 0.30), (6000.0, 0.35)]:
            v = solar_upscatter_per_tau(nominal[mat], ANCHOR_NM,
                                        t_sun=t_sun, uv_cutoff_um=cut)
            rows.append(f"T={t_sun:.0f} cut={cut or 0.25:.2f}um: "
                        f"{(v / base - 1) * 100:+.1f}%")
        print(f"  {mat}: " + " | ".join(rows))

    # ---------------- A3: master curve incl. sulfate ----------------
    print("\n--- A3. Master curve Phi(colour ratio), all compositions ---")
    fam = {m: sweep_family(tabs[m], SWEEP_RMED_NM, SWEEP_SIGMA)
           for m in SAI_MATERIALS}
    fam["sulfate"] = sweep_family(tabs["sulfate"], SULF_SWEEP_RMED_NM,
                                  SULF_SWEEP_SIGMA)
    for mat, (rat, phi) in fam.items():
        med, p90, _ = collapse_stats(rat, phi)
        print(f"  {mat:9s} alone : {med * 100:5.1f}% median / "
              f"{p90 * 100:5.1f}% 90th pct")
    pooled_r = np.concatenate([fam[m][0].ravel() for m in fam])
    pooled_p = np.concatenate([fam[m][1].ravel() for m in fam])
    med, p90, _ = collapse_stats(pooled_r, pooled_p)
    print(f"  pooled ({len(fam)} compositions): {med * 100:5.1f}% median / "
          f"{p90 * 100:5.1f}% 90th pct")
    mc = master_curve(pooled_r, pooled_p)
    # equilibrium operating points against the master curve
    print("  equilibrium-mixture points vs master curve:")
    for (mat, scen), (rat, p) in eq_pts.items():
        print(f"    {mat:8s} {scen}: master({rat:.2f}) = {float(mc(rat)):.3f}"
              f" vs exact {p:.3f}  ({(float(mc(rat)) / p - 1) * 100:+.1f}%)")

    # ---------------- A4: sulfate contamination ----------------
    print("\n--- A4. Sulfate background contamination ---")
    km_sil = mass_ext_efficiency(nominal["silica"], ANCHOR_NM, 2200.0)
    EARTH_AREA_M2 = 5.101e14
    tau_per_tg = km_sil * 1.0e12 / EARTH_AREA_M2
    print(f"  SAI tau({ANCHOR_NM:.0f}) per Tg silica burden: {tau_per_tg:.2e}")
    print(f"  background sulfate SAOD({ANCHOR_NM:.0f}) ~ {SAOD_BG_449:.1e} "
          f"= {SAOD_BG_449 / tau_per_tg:.2f} Tg-equivalent")
    print("  -> background matters during pilot phase; ~2% of extinction at "
          "17 Mt deployment scale.")
    print("""
  Note: Phi is EXACTLY linear in the extinction partition --
      Phi_mix = f_sulf * Phi_sulf + (1 - f_sulf) * Phi_SAI,
  with f_sulf the sulfate fraction of extinction at the anchor channel.
  If the partition is known (pre-deployment baseline subtraction and/or
  composition discrimination), the contamination is exactly correctable,
  model-independently.  The table below is the BLIND case: the pooled
  master curve applied to the total mixed extinction with no partition
  knowledge -- its error is bounded by the master-curve composition
  spread (A3), even at 100% contamination.""")
    print("\n  Mixture test: master curve applied to TOTAL extinction of a "
          "silica+sulfate mix:")
    print(f"  {'silica state':14s} {'sulf frac':>9s} {'ratio':>7s} "
          f"{'Phi exact':>10s} {'Phi master':>11s} {'error':>7s}")
    sil_states = {
        "N=1 (fresh)": nominal["silica"],
        "N=8 (coag.)": psd_spectra(tabs["silica"],
                                   NOMINAL_RMED_NM * 8 ** (1 / 3), 1.45),
    }
    for lbl, sp_sil in sil_states.items():
        for fsulf in [0.0, 0.1, 0.3, 0.5, 0.8, 1.0]:
            spm = mix_spectra(nominal["sulfate"], sp_sil, fsulf)
            phi_exact = solar_upscatter_per_tau(spm, ANCHOR_NM)
            rat = colour_ratio(spm)
            phi_mc = float(mc(rat))
            err = phi_mc / phi_exact - 1.0
            print(f"  {lbl:14s} {fsulf:9.1f} {rat:7.2f} {phi_exact:10.4f} "
                  f"{phi_mc:11.4f} {err * 100:6.1f}%")

    # ---------------- Block B ----------------
    print("\n" + "=" * 72)
    print("BLOCK B -- MODEL-DEPENDENT FACTORS (kept out of Phi by design)")
    print("=" * 72)
    print("""
  SRF(lat, t) = -G(lat, t) * S_eff * Phi * tau_meas   with the pieces:
  B1. solar geometry beta(mu_0)/mu_0 + diurnal/seasonal weighting:
      pure Mie + astronomy (Lederer Eqs. B8-B9) -- computable by us.
  B2. below-layer effective albedo alpha_lambda + multiple reflections
      (Lederer Eq. B6): needs an albedo/cloud climatology (e.g. CERES).
  B3. stratospheric adjustment + LW offset: RRTMG/MODTRAN-type calc;
      Lederer RF-peak level: LW/SW ~ 20% (silica), ~ 7% (calcite).
  B4. end-to-end validation vs a full 2-D+RRTMG scenario (optional
      cross-check against Lederer's f = SARF/B).
  Crude global scale (A=0.29 placeholder): SRF ~ -(S0/4)(1-A)^2 Phi tau
""")

    # ---------------- figures ----------------
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # (a) spectra for nominal PSDs
    ax = axes[0, 0]
    for mat in SAI_MATERIALS + ["sulfate"]:
        color = MATERIAL_COLORS[mat]
        sp = nominal[mat]
        lam_um = sp["lam_m"] * 1e6
        norm = k_ext_at(sp, ANCHOR_NM)
        ax.plot(lam_um, sp["k_ext"] / norm, color=color, lw=1.8,
                label=f"{mat}  $k_\\mathrm{{ext}}$")
        ax.plot(lam_um, 2.0 * sp["k_up"] / norm, color=color, lw=1.8,
                ls="--", label=f"{mat}  $2\\bar\\beta\\,k_\\mathrm{{sca}}$")
    S = solar_spectrum(nominal["silica"]["lam_m"])
    ax.fill_between(nominal["silica"]["lam_m"] * 1e6, S / S.max() * 1.4,
                    color="gray", alpha=0.2, label="solar spectrum (norm.)")
    for lam0 in CHANNELS_NM:
        ax.axvline(lam0 * 1e-3, color="k", ls=":", lw=0.6, alpha=0.4)
    ax.set_xscale("log")
    ax.set_xlabel("wavelength [µm]")
    ax.set_ylabel(f"normalised to $k_\\mathrm{{ext}}({ANCHOR_NM:.0f}\\,$nm$)$")
    ax.set_title("(a) known PSDs: extinction vs upscatter spectra\n"
                 "(sulfate = background fine mode; dotted: channels)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)

    # (b) coagulation drift
    ax = axes[0, 1]
    for mat in SAI_MATERIALS:
        color = MATERIAL_COLORS[mat]
        phi_ref = solar_upscatter_per_tau(nominal[mat], ANCHOR_NM)
        for sg, ls in zip(COAG_SIGMA, ["-", "--", ":"]):
            vals = [solar_upscatter_per_tau(
                psd_spectra(tabs[mat], NOMINAL_RMED_NM * N ** (1 / 3), sg),
                ANCHOR_NM) / phi_ref for N in COAG_N]
            ax.plot(COAG_N, vals, color=color, ls=ls, marker="o", ms=3,
                    label=f"{mat} $\\sigma_g$={sg:.2f}")
    ax.set_xlabel("coagulation state $N$ (monomers per aggregate)")
    ax.set_ylabel(f"$\\Phi(N)/\\Phi(N{{=}}1)$ at {ANCHOR_NM:.0f} nm")
    ax.set_title("(b) coagulation drift of the conversion factor\n"
                 "(volume-equivalent spheres)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    # (c) master curve with all three compositions
    ax = axes[1, 0]
    _CMAPS = {"silica": "Blues", "calcite": "Oranges", "dolomite": "Purples",
              "alumina": "Reds", "sulfate": "Greens"}
    for mat, (rat, phi) in fam.items():
        cmap = _CMAPS[mat]
        n_s = rat.shape[1]
        for j in range(n_s):
            ax.plot(rat[:, j], phi[:, j], marker="o", ms=3, lw=0.6,
                    color=plt.get_cmap(cmap)(0.35 + 0.5 * j / max(n_s - 1, 1)),
                    label=mat if j == 0 else None)
    rr = np.geomspace(pooled_r.min(), pooled_r.max(), 200)
    ax.plot(rr, mc(rr), "k-", lw=2, alpha=0.7, label="master curve")
    ax.set_xlabel(f"measured colour ratio  $\\alpha_{{{RATIO_PAIR[0]:.0f}}}"
                  f"/\\alpha_{{{RATIO_PAIR[1]:.0f}}}$")
    ax.set_ylabel(f"$\\Phi({ANCHOR_NM:.0f}\\,$nm$)$")
    ax.set_title("(c) master curve: composition- and PSD-blind\n"
                 "conversion from the two-channel measurement")
    ax.set_xscale("log")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # (d) mixture test
    ax = axes[1, 1]
    fr = np.linspace(0.0, 1.0, 21)
    for lbl, sp_sil, color in [("fresh silica (N=1)", sil_states["N=1 (fresh)"],
                                "tab:blue"),
                               ("coagulated silica (N=8)",
                                sil_states["N=8 (coag.)"], "tab:purple")]:
        errs = []
        for f_ in fr:
            spm = mix_spectra(nominal["sulfate"], sp_sil, f_)
            errs.append(float(mc(colour_ratio(spm)))
                        / solar_upscatter_per_tau(spm, ANCHOR_NM) - 1.0)
        ax.plot(fr, np.array(errs) * 100, color=color, marker="o", ms=3,
                label=lbl)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel(f"sulfate fraction of total extinction at "
                  f"{ANCHOR_NM:.0f} nm")
    ax.set_ylabel("master-curve error on TOTAL upscatter [%]")
    ax.set_title("(d) sulfate contamination: master curve applied\n"
                 "to the mixed (SAI + background) extinction")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.suptitle(
        "Model-independent occultation $\\rightarrow$ upscatter-albedo "
        "conversion:  $\\Phi(\\lambda_0) = \\int S_\\lambda\\,2\\bar\\beta"
        "_\\lambda\\omega_\\lambda k_\\mathrm{ext}(\\lambda)\\,d\\lambda\\;/"
        "\\;[\\int S_\\lambda d\\lambda\\; k_\\mathrm{ext}(\\lambda_0)]$",
        fontsize=11)
    fig.tight_layout()
    out = FIG_DIR / "extinction_to_albedo.png"
    fig.savefig(out, dpi=180)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
