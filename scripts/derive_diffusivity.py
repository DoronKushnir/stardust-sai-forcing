"""
derive_diffusivity.py — where D = 1.66 comes from (Notes Sec. ext2srf_lw).

The FDH-adjusted LW factor is SARF = (D/2) int tau_abs U dlambda, and the
algebra (see note) shows the EMISSION-side diffusivity cancels exactly in
the FDH step: only the ABSORPTION-side diffusivity of the upwelling flux
survives,

    D_abs = int_0^1 I(mu) dmu / int_0^1 I(mu) mu dmu ,

i.e. the flux-weighted <1/mu> of the upwelling radiance at the layer.
This script quantifies the three views of that number:

 1. Isotropic incidence: D = 2 exactly (the thin-layer limit of the exact
    diffuse transmission 2 E3(tau); the classical Elsasser constant 1.66
    is the secant that best fits e^{-D tau} ~ 2 E3(tau) at the FINITE
    optical depths, tau ~ 0.5, that dominate atmospheric flux exchange —
    we tabulate D(tau) = -ln(2 E3(tau))/tau).

 2. The real upwelling radiance at 20 km is NOT isotropic: in the window
    it is surface Planck emission limb-darkened by the slant water-vapour
    path, plus tropospheric emission filling in at the limb,

        I(mu) = B_s e^{-t/mu} + B_a (1 - e^{-t/mu}),

    which gives D_abs(t, B_a/B_s) analytically in exponential integrals.
    We sweep t over the realistic window-band flux optical depth of the
    below-layer column (MT-CKD continuum + a line allowance) and B_a/B_s
    over effective tropospheric emission temperatures.

 3. RRTMG-LW computes its radiances at the single secant 1.66 (the
    Elsasser choice), so against the RRTMG cross-check D = 1.66 is exact
    BY CONSTRUCTION — the empirical 2 -> 1.66 improvement of the Sec-12.7
    comparison is the model's own quadrature, and (2) shows the physical
    atmosphere sits at nearly the same value.

Usage:  python3 scripts/derive_diffusivity.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.special import expn

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))

from sage3 import trace_gases as tg

_H = 6.62607015e-34
_C = 2.99792458e8
_K = 1.380649e-23


def planck_B(wl_m, T_K):
    wl_m = np.asarray(wl_m, float)
    return (2.0 * _H * _C**2 / wl_m**5) / np.expm1(_H * _C / (wl_m * _K * T_K))


# ---------------------------------------------------------------------------
# 1. Elsasser: D(tau) = -ln(2 E3(tau)) / tau
# ---------------------------------------------------------------------------
print("=== 1. Elsasser view: e^{-D tau} vs the exact isotropic 2 E3(tau) ===")
print("thin-layer limit D(0) = 2; D falls with tau; 1.66 is the flux-"
      "exchange-relevant value")
taus = np.array([1e-4, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0])
Dtau = -np.log(2.0 * expn(3, taus)) / taus
for t, d in zip(taus, Dtau):
    print(f"  tau = {t:6.4f}   D(tau) = {d:.3f}")
# tau at which D(tau) = 1.66
tt = np.geomspace(1e-4, 3.0, 4000)
dd = -np.log(2.0 * expn(3, tt)) / tt
t166 = np.interp(-1.66, -dd, tt)
print(f"  D(tau) = 1.66 at tau = {t166:.3f}")
REC = dict(elsasser_D_of_tau={f"{t:g}": float(d) for t, d in zip(taus, Dtau)}, tau_at_D_1p66=float(t166),
           two_term={}, pwv={}, height_resolved={})   # round 39: the printout as outputs/paper2/diffusivity.json

# ---------------------------------------------------------------------------
# 2. Absorption-side D of a limb-darkened upwelling radiance
#    I(mu) = B_s e^{-t/mu} + B_a (1 - e^{-t/mu})
#    int_0^1 e^{-t/mu} dmu     = E2(t)
#    int_0^1 e^{-t/mu} mu dmu  = E3(t)
#    D_abs = [b + (1-b) E2] / [b/2 + (1-b) E3],   b = B_a/B_s
# ---------------------------------------------------------------------------
print("\n=== 2. D_abs of the limb-darkened window radiance ===")
print("I(mu) = B_s e^(-t/mu) + B_a (1 - e^(-t/mu));  "
      "D_abs = int I dmu / int I mu dmu")
T_S = 293.0
lam_win = np.geomspace(8.0e-6, 12.5e-6, 200)     # window band
# spectral-Planck ratio b = B(T_a)/B(T_s), window-averaged
for T_a in [250.0, 260.0, 270.0]:
    b = float(np.trapezoid(planck_B(lam_win, T_a), lam_win)
              / np.trapezoid(planck_B(lam_win, T_S), lam_win))
    row = []
    for t in [0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0]:
        E2, E3 = expn(2, t) if t > 0 else 1.0, expn(3, t) if t > 0 else 0.5
        D = (b + (1 - b) * E2) / (b / 2.0 + (1 - b) * E3)
        row.append(f"t={t:.1f}:{D:.2f}")
        REC["two_term"].setdefault(f"T_a={T_a:.0f}", {})[f"t={t:.1f}"] = float(D)
    print(f"  T_a = {T_a:.0f} K (b = {b:.3f}):  " + "  ".join(row))

# ---------------------------------------------------------------------------
# realistic window-band flux optical depth of the below-layer column:
# MT-CKD H2O continuum for a range of precipitable water columns
# ---------------------------------------------------------------------------
print("\n--- realistic window optical depth t of the below-layer column ---")
print("(MT-CKD self+foreign continuum, effective mid-column conditions;"
      " lines add ~0.05-0.1)")
N_A = 6.02214076e23
for pwv_mm, label in [(10.0, "midlat winter"), (25.0, "midlat summer"),
                      (45.0, "tropics")]:
    # effective conditions of the humid lower troposphere
    T_eff, p_eff = 275.0, 8.0e4
    vmr = 0.01 * (pwv_mm / 25.0)
    col_h2o = pwv_mm * 1.0e-3 * 1000.0 / 18.0e-3 * N_A   # molec / m^2
    sig = tg.mt_ckd_h2o_continuum(lam_win, T_eff, p_eff, vmr)
    tau = sig * col_h2o
    # window-averaged, weighted by the surface Planck (what the beam carries)
    w = planck_B(lam_win, T_S)
    t_eff = float(np.trapezoid(w * tau, lam_win) / np.trapezoid(w, lam_win))
    b = float(np.trapezoid(planck_B(lam_win, 262.0), lam_win)
              / np.trapezoid(planck_B(lam_win, T_S), lam_win))
    tt_ = t_eff + 0.07                                   # line allowance
    E2, E3 = expn(2, tt_), expn(3, tt_)
    D = (b + (1 - b) * E2) / (b / 2.0 + (1 - b) * E3)
    REC["pwv"][f"{pwv_mm:.0f} mm ({label})"] = dict(t_continuum=t_eff, t_with_lines=float(tt_), D_abs=float(D))
    print(f"  PWV = {pwv_mm:4.0f} mm ({label:13s}): continuum t = {t_eff:.2f},"
          f" +lines ~ {tt_:.2f}  ->  D_abs = {D:.2f}")

# limits
print("\n  limits: t -> 0 (transparent below): D -> 2 (isotropic surface)")
print("          t -> inf (opaque below):     D -> 2 (isotropic atmosphere)")
print("          B_a = 0, t ~ 0.5-1:          D -> E2/E3 ~ "
      f"{expn(2, 0.7) / expn(3, 0.7):.2f} (pure limb-darkened beam)")

# ---------------------------------------------------------------------------
# 2b. height-resolved source function (H2O-like absorber, linear lapse):
#     I(mu) = B_s e^{-t/mu} + int_0^t B(T(tau')) e^{-tau'/mu} dtau'/mu
#     with tau'(z) measured downward from the layer and the absorber
#     concentrated near the surface (scale height h_w << H_T).
# ---------------------------------------------------------------------------
print("\n--- 2b. height-resolved source function (exponential absorber, "
      "linear T(z)) ---")
Z_TOP = 16.0e3
H_W = 2.0e3                       # water-vapour scale height
z = np.linspace(0.0, Z_TOP, 400)
T_z = 293.0 - (293.0 - 210.0) * z / 12.0e3
T_z = np.clip(T_z, 210.0, None)
mu_g = np.linspace(1e-3, 1.0, 400)
lam_ref = 10.0e-6


def d_abs_height(t_tot: float, lam_m: float) -> float:
    """D_abs for absorber density ~ exp(-z/h_w), T(z) linear."""
    # tau measured from the TOP (layer) downward: tau(z) = t_tot * exp(-z/h_w)
    # is the ABSORBER ABOVE... we need tau from the layer down to z:
    # column between z and top ~ exp(-z/h_w) * total? No: absorber below z
    # dominates. tau(z->top) = t_tot * exp(-z/h_w).
    tau_up = t_tot * np.exp(-z / H_W)          # od between height z and layer
    B_z = np.array([float(np.asarray(planck_B(np.array([lam_m]), T)).ravel()[0]) for T in T_z])
    B_s = float(np.asarray(planck_B(np.array([lam_m]), T_S)).ravel()[0])
    I = np.empty_like(mu_g)
    for i, mu in enumerate(mu_g):
        atten = np.exp(-tau_up / mu)
        # emission: dI = B dtau/mu * attenuation; dtau = -d tau_up
        dtau = -np.gradient(tau_up)
        I[i] = B_s * np.exp(-t_tot / mu) + np.sum(B_z * atten * dtau) / mu
    num = np.trapezoid(I, mu_g)
    den = np.trapezoid(I * mu_g, mu_g)
    return float(num / den)


for t_tot in [0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 4.0]:
    REC["height_resolved"][f"t={t_tot:.1f}"] = d_abs_height(t_tot, lam_ref)
    print(f"  t_tot = {t_tot:4.1f}:  D_abs = {REC['height_resolved'][f't={t_tot:.1f}']:.2f}")
import json as _json
with open(_PARENT / "outputs" / "paper2" / "diffusivity.json", "w") as _fh:
    _json.dump(REC, _fh, indent=1)

# ---------------------------------------------------------------------------
# 3. what the chain actually pairs D with (context print)
# ---------------------------------------------------------------------------
print("\n=== 3. RRTMG ===")
print("RRTMG-LW integrates its radiances at the single secant 1.66 "
      "(Elsasser),\nso in the Sec-12.7 cross-check D = 1.66 is exact by "
      "construction of the\nreference model. The physical absorption-side "
      "secant of the real window\nradiance, from (2)/(2b), is LARGER "
      "(~1.8-1.9): emission fill-in keeps the\nfield near-isotropic. 1.66 "
      "is therefore the model-consistent value, not a\nphysical constant; "
      "the difference is a genuine systematic of the\noperational chain to "
      "book (or to resolve with a multi-stream LW check).")
