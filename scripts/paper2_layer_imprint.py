"""paper2_layer_imprint.py -- the layer-free albedo pair from a concurrent, with-layer pair (Paper 2 round 49).

During a deployment the broadband radiometer measures the albedo of the scene with the layer on it.  The chain
needs the layer-free pair.  The imprint of the layer on the albedo is its own shortwave forcing over the insolation,

    Delta A = |SRF_SW| / S_bar,        S_bar = S0 <mu0>_24h   (the mean insolation of the month at the latitude),

so the layer-free pair is the one that reproduces the measured pair when the chain's own forcing is added back:

    A_free = A_tot - |SRF_SW(A_free, tau)| / S_bar            (all sky: the cloud-state average; clear sky: the clear state).

The equation is solved by fixed-point iteration (the forcing changes by a few percent of itself per 0.01 of albedo,
so three iterations converge to 1e-6).  The forcing is the operational kernel on the scene solved to A_free, with
the finite-depth factors of Sect. 3 (in-layer saturation, multiple reflection) when asked.

This replaces the gray inverse of the adding relation, A_b = (A_tot - r)/(1 - 2 r + A_tot r), r = Phi tau, which is
exact only for a gray, diffuse operator (referee report 1, comment 3; scripts/paper2_unmix_closure.py and
paper2_unmix_closure_scenes.py test both on the exact spectral column).

The climatological product (no layer in the record) does not call this module.

API
  fixed_point(A_tot, forcing_of, insolation)      the generic iteration, any scene parameterization
  gray_unmix(A_tot, phi, tau)                     the gray inverse, kept for the comparison
  layer_forcing(tab, mu_c, W, A_all, A_clr, tau, aux)        SRF_SW [W m-2] of the layer on the operational scene
  unmix_albedo_pair(tab, mu_c, W, A_all_toa, A_clr_toa, tau, aux, r_above, rbar_above)
                                                  the layer-free pair (top of atmosphere and below the layer)
"""
from __future__ import annotations

import numpy as np


def fixed_point(A_tot, forcing_of, insolation, n_iter: int = 12, tol: float = 1e-8):
    """A_free solving A_free = A_tot + forcing_of(A_free) / insolation (forcing negative for a cooling layer).

    A_tot: float or array (or a tuple of arrays, e.g. the all-sky and clear-sky albedo); forcing_of(A) returns the
    forcing [W m-2] in the same structure; insolation [W m-2] broadcastable.  Returns (A_free, n_iterations)."""
    is_tuple = isinstance(A_tot, tuple)
    tot = tuple(np.asarray(a, float) for a in A_tot) if is_tuple else (np.asarray(A_tot, float),)
    A = tot
    for it in range(1, n_iter + 1):
        F = forcing_of(A if is_tuple else A[0])
        F = tuple(np.asarray(f, float) for f in F) if is_tuple else (np.asarray(F, float),)
        new = tuple(t + f / insolation for t, f in zip(tot, F))
        err = max(float(np.nanmax(np.abs(n - a))) if np.size(n) else 0.0 for n, a in zip(new, A))
        A = new
        if err < tol:
            break
    return (A if is_tuple else A[0]), it


def gray_unmix(A_tot, phi: float, tau: float):
    """the inverse of the gray adding relation (Eq. albedo_unmix of the manuscript before round 49)."""
    r = phi * tau
    A_tot = np.asarray(A_tot, float)
    return (A_tot - r) / (1.0 - 2.0 * r + A_tot * r)


def particle_factor(tab: dict) -> float:
    """Phi at the anchor from the material tables (2 <omega k beta_bar>_solar / k(anchor))."""
    return float(2.0 * np.trapezoid(tab["spec_w"] * tab["ens"]["beta_bar"], tab["lam"]))


def layer_forcing(tab: dict, mu_c, W, A_all, A_clr, tau: float, aux: dict, saturation: bool = True, reflection: bool = True,
                  specscene=None, **kw) -> dict:
    """Shortwave forcing [W m-2] of a layer of anchor optical depth tau on the operational scene solved to the
    below-layer albedo pair (A_all, A_clr), per latitude: all sky (cloud-state average) and the clear state.

    saturation: the in-layer saturation factor per solar-zenith bin and wavelength; reflection: the multiple-reflection
    factor 1 / (1 - A Phi tau).  Both off: the linear kernel times tau."""
    if specscene is None:
        import analyze_spectral_scene_correction as specscene
    diag: dict = {}
    srf = specscene.srf_month(tab, mu_c, W, A_all, "spectral_obs", A_clr_bb=A_clr, aux=aux, diag=diag,
                              tau_layer=(tau if saturation else None), **kw)
    phi = particle_factor(tab)
    fa = 1.0 / (1.0 - np.nan_to_num(A_all) * phi * tau) if reflection else 1.0
    fc = 1.0 / (1.0 - np.nan_to_num(A_clr) * phi * tau) if reflection else 1.0
    return dict(all=srf * tau * fa, clear=diag["srf_clear_state"] * tau * fc, per_tau=srf, diag=diag)


def unmix_albedo_pair(tab: dict, mu_c, W, A_all_toa, A_clr_toa, tau: float, aux: dict, r_above, rbar_above: float,
                      saturation: bool = True, reflection: bool = True, n_iter: int = 12, tol: float = 1e-8,
                      specscene=None, **kw) -> dict:
    """The layer-free albedo pair from the with-layer top-of-atmosphere pair of one month.

    tab: material tables (specscene.material_tables) of the color-conditioned particle state; mu_c, W: the
    solar-zenith bins and weights of the month (specscene.month_geometry); A_*_toa (lat,): the measured pair; tau:
    the measured anchor optical depth; aux: the observed scene inputs of the month (specscene.aux_month); r_above,
    rbar_above: the reflectances of the Rayleigh column above the layer (specscene.load_ceres_albedos / above_layer_rayleigh).
    Returns the layer-free pair at the top of the atmosphere and below the layer, the imprints and the iteration count."""
    if specscene is None:
        import analyze_spectral_scene_correction as specscene
    mu_c = np.asarray(mu_c, float); W = np.asarray(W, float)
    mean_mu = W @ mu_c
    lit = mean_mu > 1e-4
    insol = np.where(lit, specscene.S0 * mean_mu, np.inf)
    A_all_toa = np.asarray(A_all_toa, float); A_clr_toa = np.asarray(A_clr_toa, float)
    below = lambda A: specscene.below_layer_albedo(A, r_above, rbar_above)

    def forcing_of(pair):
        F = layer_forcing(tab, mu_c, W, below(pair[0]), below(pair[1]), tau, aux, saturation, reflection, specscene=specscene, **kw)
        return F["all"], F["clear"]

    (A_all, A_clr), n = fixed_point((A_all_toa, A_clr_toa), forcing_of, insol, n_iter=n_iter, tol=tol)
    return dict(A_all_toa=A_all, A_clr_toa=A_clr, A_all=below(A_all), A_clr=below(A_clr),
                imprint_all=A_all_toa - A_all, imprint_clr=A_clr_toa - A_clr, n_iter=n)
