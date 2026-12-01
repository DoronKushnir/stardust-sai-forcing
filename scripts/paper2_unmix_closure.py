"""paper2_unmix_closure.py -- Paper 2 round 48 (referee report 1, comment 3): the forward/inverse closure of the
finite-optical-depth operations of Sect. 3 on a spectral, angular column.

The paper removes the layer's imprint from a concurrent broadband albedo with the gray adding inverse
(Eq. albedo_unmix, r_bar = Phi tau_meas), and carries two finite-tau factors, the multiple-reflection factor
1 / (1 - A_b r_bar) (Eq. srf_closure) and the in-layer saturation f_sat.  The gray identities are exact for a gray,
diffuse operator.  This script tests them on the exact doubling--adding column with the complete above-layer
column (Rayleigh below and above the layer, ozone above and below it, water-vapour and mixed-gas absorption below
it, a Lambertian surface, a conservative Henyey--Greenstein cloud), for the four materials at the injected size
distribution, for layer optical depths tau_448 from the 1-Tg scale to the scenario range.

Experiment per (material, scene, illumination, tau):
  forward   the exact column with and without the layer -> the broadband top-of-atmosphere albedo A_tot that a
            radiometer reports and the true layer-free albedo A_b; the exact forcing -S mu0 (A_tot - A_b)
  inverse   the layer-free albedo recovered from A_tot by
              'none'      no unmixing (A_tot taken as the scene)
              'gray'      Eq. albedo_unmix with r_bar = Phi tau (the paper's inverse)
              'spectral'  the imprint taken from the chain itself: the scene parameter p solving
                          A_scene(p) + |F_chain(p, tau)| / (S mu0) = A_tot, by the iteration of
                          paper2_layer_imprint.fixed_point (round 49: the form adopted for a deployment)
  scene     the scene parameter (surface albedo in clear sky, cloud optical depth over the cloud) solved to the
            recovered albedo, as the product solves its scene to the albedo it is given (the solve uses the same
            layer-free column, so the solve itself is exact and the test isolates the unmixing)
  forcing   the operational adding kernel on the solved scene against the same kernel on the true scene:
            residual = F_kernel(p_hat) / F_kernel(p_true) - 1
and separately the finite-depth factors: exact [F(tau)/tau] / [F(tau0)/tau0] (tau0 = 1e-3) against the chain's
f_sat-weighted kernel over its linear kernel, times 1 / (1 - A_b Phi tau).

Illumination: fixed solar cosines, and the equinox day at latitudes 0, 30, 60 (8-point quadrature in hour angle;
the daily albedo is the insolation-weighted mean, one scene parameter is solved to it, the forcing is the daily mean).
Grids (coarse, stated in the record): 36 wavelengths 0.25-4 um, 32 Gauss cosines, scene tables of 19 surface
albedos and 25 cloud depths with monotone cubic interpolation.

Writes outputs/paper2/unmix_closure.json.   Usage: python scripts/paper2_unmix_closure.py [--summary-only]
(about 19 min; --summary-only rebuilds the summary blocks from the stored cases)
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
sys.path.insert(0, str(_THIS.parent)); sys.path.insert(0, str(_PARENT))
OUT = _PARENT / "outputs" / "paper2"


def _load(name):
    sp = importlib.util.spec_from_file_location(name, _THIS.parent / f"{name}.py")
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


MATERIALS = ["silica", "calcite", "dolomite", "alumina"]
TAUS = [0.0075, 0.01, 0.03, 0.05, 0.08, 0.10, 0.15]
TAU0 = 1.0e-3
MU0_FIXED = [0.2, 0.5, 0.9]
LAT_DAILY = [0.0, 30.0, 60.0]
AS_GRID = np.linspace(0.0, 0.90, 19)                       # clear-sky scene parameter (gray surface albedo)
TC_GRID = np.unique(np.concatenate([np.geomspace(0.25, 100.0, 22), [1.0, 5.0, 20.0]]))   # cloud optical depth
A_S_UNDER_CLOUD = 0.05
SCENES = [("clear, surface 0.05", "clear", 0.05), ("clear, surface 0.30", "clear", 0.30), ("clear, surface 0.80", "clear", 0.80),
          ("cloud 1", "cloud", 1.0), ("cloud 5", "cloud", 5.0), ("cloud 20", "cloud", 20.0)]
CLOUD_Z_KM = 2.5
G_CLOUD = 0.85
LAT_COLUMN = 20.0                                          # the latitude of the model reference state whose water columns are used


def main() -> None:
    import netCDF4 as nc
    t00 = time.time()
    fa = _load("paper2_modtran_fixed_angle")
    import paper2_layer_imprint as li
    srfgeo, ext2alb, specscene, rx, ak, ca, gasabs = fa.srfgeo, fa.ext2alb, fa.specscene, fa.rx, fa.ak, fa.ca, fa.gasabs
    A1 = json.load(open(OUT / "block_a_calibrated.json"))["A1"]
    S0 = specscene.S0

    # ---- the column: the operational above-layer column of the product (specscene.above_layer_top) on both sides
    tabs = {m: specscene.material_tables(m, ext2alb.NOMINAL_RMED_NM, ext2alb.NOMINAL_SIGMA) for m in MATERIALS}
    lam = tabs["silica"]["lam"]; nl = len(lam)
    s_l = ext2alb.solar_spectrum(lam)
    sig_o3 = np.nan_to_num(specscene.xsec_ozone_serdyuchenko(lam), nan=0.0)
    n_o3 = specscene.O3_DU * specscene.DU_M2
    n_ab, n_below = n_o3 * specscene.O3_ABOVE_FRAC, n_o3 * (1.0 - specscene.O3_ABOVE_FRAC)
    f_below = 1.0 - np.exp(-specscene.Z_LAYER_KM / specscene.H_RAYLEIGH_KM)
    tau_rb = specscene.rayleigh_tau(lam) * f_below
    tau_ra = specscene.rayleigh_tau(lam) * (1.0 - f_below)
    frac_above = (np.exp(-CLOUD_Z_KM / specscene.H_RAYLEIGH_KM) - np.exp(-specscene.Z_LAYER_KM / specscene.H_RAYLEIGH_KM)) / f_below
    # water columns of the model reference state at LAT_COLUMN (g cm-2), total and above the cloud level
    ds = nc.Dataset(fa.MOD_DIR / "rad_ref.nc")
    lat_ref = ds.variables["lat"][:].filled(np.nan); lev = ds.variables["lev"][:].filled(np.nan); q_ref = ds.variables["q"][:].filled(0.0)
    ds.close()
    i_lat = int(np.argmin(np.abs(lat_ref - LAT_COLUMN)))
    mid = 0.5 * (lev[:-1] + lev[1:]); edges = np.concatenate([[0.0], mid, [1013.25]]) * 100.0
    p_c = 1013.25e2 * np.exp(-CLOUD_Z_KM / specscene.H_RAYLEIGH_KM); p_frac = p_c / edges[-1]
    fr_edge = np.clip((p_c - edges[:-1]) / np.diff(edges), 0.0, 1.0)
    W_col = float((q_ref[i_lat] * np.diff(edges)).sum() / 9.80665 / 10.0)
    W_above = float((q_ref[i_lat] * np.diff(edges) * fr_edge).sum() / 9.80665 / 10.0)
    G = gasabs.GasTable(lam, s_l)
    print(f"column: ozone {specscene.O3_DU:.0f} DU ({specscene.O3_ABOVE_FRAC:.2f} above the layer), water {W_col:.2f} g cm-2 "
          f"({W_above:.2f} above the cloud at {CLOUD_Z_KM} km), {nl} wavelengths", flush=True)

    mu, w = ca.gauss01(ca.N_MU); flux_w = 2.0 * w * mu; Id = np.eye(len(mu)); nm = len(mu)
    path_ij = 1.0 / mu[:, None] + 1.0 / mu[None, :]
    P_ray = rx._phase_m0(mu, mu)
    ray_all = [ca.layer_by_doubling(tau_rb[j], 1.0, P_ray, P_ray, mu, w) for j in range(nl)]
    ray_ab = [ca.layer_by_doubling(tau_rb[j] * frac_above, 1.0, P_ray, P_ray, mu, w) for j in range(nl)]
    ray_be = [ca.layer_by_doubling(tau_rb[j] * (1.0 - frac_above), 1.0, P_ray, P_ray, mu, w) for j in range(nl)]
    ray_top = [ca.layer_by_doubling(tau_ra[j], 1.0, P_ray, P_ray, mu, w) for j in range(nl)]
    th_c = np.linspace(0.0, np.pi, 4001)
    P_hg_r = ca.phase_m0(ca.hg_phase(th_c, G_CLOUD), th_c, mu, True); P_hg_t = ca.phase_m0(ca.hg_phase(th_c, G_CLOUD), th_c, mu, False)
    cloud_ops = {float(tc): ca.layer_by_doubling(float(tc), 1.0, P_hg_r, P_hg_t, mu, w) for tc in TC_GRID}
    Dm_s = G.darkening_matrix(mu, W_col, 1.0); Dm_c = G.darkening_matrix(mu, W_above, p_frac)
    D_ab = [np.exp(-sig_o3[j] * n_ab * path_ij) for j in range(nl)]
    D_be = [np.exp(-sig_o3[j] * n_below * path_ij) for j in range(nl)]

    def scene_ops(kind, p):
        """the reflection operator of the scene below the layer (ozone below it included), per wavelength."""
        ops = []
        for j in range(nl):
            if kind == "clear":
                r_s = p * np.ones((nm, 1)) @ flux_w[None, :] * Dm_s[j]
                r_R, t_R = ray_all[j]
                r_sc = r_R + t_R @ np.linalg.inv(Id - r_s @ r_R) @ r_s @ t_R
            else:
                r_s = A_S_UNDER_CLOUD * np.ones((nm, 1)) @ flux_w[None, :]
                r_a_, t_a_ = ray_ab[j]; r_b_, t_b_ = ray_be[j]; r_c, t_c = cloud_ops[float(p)]
                r_bs = r_b_ + t_b_ @ np.linalg.inv(Id - r_s @ r_b_) @ r_s @ t_b_
                r_cbs = (r_c + t_c @ np.linalg.inv(Id - r_bs @ r_c) @ r_bs @ t_c) * Dm_c[j]
                r_sc = r_a_ + t_a_ @ np.linalg.inv(Id - r_cbs @ r_a_) @ r_cbs @ t_a_
            ops.append(r_sc * D_be[j])
        return ops

    def toa(r_below, j):
        """a reflection operator below the ozone above the layer -> the plane albedo at the top of the atmosphere (n_mu,)."""
        r = r_below * D_ab[j]
        r_t, t_t = ray_top[j]
        r = r_t + t_t @ np.linalg.inv(Id - r @ r_t) @ r @ t_t
        return flux_w @ r / flux_w

    def albedo_free(ops):
        """broadband layer-free plane albedo at the Gauss cosines (n_mu,)."""
        return np.trapezoid(s_l[None, :] * np.stack([toa(ops[j], j) for j in range(nl)], axis=1), lam, axis=1)

    def albedo_with(ops, layer_ops):
        a = np.empty((nm, nl))
        for j in range(nl):
            r_a, t_a = layer_ops[j]
            a[:, j] = toa(r_a + t_a @ np.linalg.inv(Id - ops[j] @ r_a) @ ops[j] @ t_a, j)
        return np.trapezoid(s_l[None, :] * a, lam, axis=1)

    # ---- the scene tables (layer-free broadband albedo against the scene parameter, at the Gauss cosines)
    print("scene tables ...", flush=True)
    t0 = time.time()
    ops_clear = {float(a): scene_ops("clear", float(a)) for a in AS_GRID}
    ops_cloud = {float(tc): scene_ops("cloud", float(tc)) for tc in TC_GRID}
    A_clear = np.stack([albedo_free(ops_clear[float(a)]) for a in AS_GRID])           # (n_as, n_mu)
    A_cloud = np.stack([albedo_free(ops_cloud[float(tc)]) for tc in TC_GRID])         # (n_tc, n_mu)
    print(f"  done ({time.time() - t0:.0f} s)", flush=True)

    # ---- illuminations: (label, cosines, weights); weights sum to 1 over the 24 h for the daily cases
    illum = [(f"mu0 = {m:g}", np.array([m]), np.array([1.0])) for m in MU0_FIXED]
    xh, wh = np.polynomial.legendre.leggauss(8)
    h = 0.5 * np.pi * 0.5 * (xh + 1.0); wq = 0.5 * np.pi * 0.5 * wh                  # hour angle 0..pi/2 (symmetric day)
    for la in LAT_DAILY:
        illum.append((f"equinox day, latitude {la:g}", np.cos(np.radians(la)) * np.cos(h), 2.0 * wq / (2.0 * np.pi)))

    def at(mu0s, A_nodes):
        return np.array([np.interp(m, mu, A_nodes) for m in mu0s])

    def mean_albedo(mu0s, wts, A_nodes):
        """insolation-weighted albedo over the illumination."""
        return float(np.sum(wts * mu0s * at(mu0s, A_nodes)) / np.sum(wts * mu0s))

    def table_fn(kind, mu0s, wts):
        """the scene parameter x (surface albedo, or ln of the cloud depth) -> insolation-weighted layer-free albedo; and its inverse."""
        x = AS_GRID if kind == "clear" else np.log(TC_GRID)
        y = np.array([mean_albedo(mu0s, wts, A) for A in (A_clear if kind == "clear" else A_cloud)])
        return PchipInterpolator(x, y), x

    # ---- the chain: the operational kernel on a scene parameter
    def make_chain(m):
        tab = tabs[m]; ens = tab["ens"]; K = tab["kernel"]; beta_mu = tab["beta_mu"]
        k_ratio = ens["k_ext"] / np.interp(ext2alb.ANCHOR_NM * 1e-9, lam, ens["k_ext"]); omega = ens["omega"]
        phi = float(A1[m]["phi_448"])

        def beta(mu0):
            return np.array([np.interp(mu0, srfgeo.MU0_GRID, beta_mu[:, j]) for j in range(nl)])

        def dR_unit(mu0, kind, x):
            """kernel dR per unit tau(lambda) on the scene (clear: surface albedo x; cloud: ln tau_c = x), gases below included."""
            if kind == "clear":
                dR = K.delta_R(np.array([mu0]), tau_rb, np.full(nl, x))[0]
                dR0 = K.delta_R(np.array([mu0]), tau_rb, np.zeros(nl))[0]
                D = G.darkening(mu0, W_col, 1.0)
            else:
                dR = K.delta_R_cloud(np.array([mu0]), float(np.exp(x)), tau_rb[None, :], frac_above, np.full((1, nl), A_S_UNDER_CLOUD))[0, 0]
                dR0 = K.delta_R(np.array([mu0]), tau_rb * frac_above, np.zeros(nl))[0]
                D = G.darkening(mu0, W_above, p_frac)
            return dR0 + D * (dR - dR0)

        def F(mu0s, wts, kind, x, tau, sat=True):
            """mean forcing over the illumination (W m-2), the kernel with or without the in-layer saturation."""
            tot = 0.0
            for m0, wt in zip(mu0s, wts):
                u = tau * k_ratio * omega * beta(m0) / m0
                fs = (-np.expm1(-np.clip(u, 1e-12, None)) / np.clip(u, 1e-12, None)) if sat else 1.0
                tot += wt * (-S0 * m0 * np.trapezoid(s_l * tau * k_ratio * dR_unit(m0, kind, x) * fs, lam))
            return float(tot)
        return dict(F=F, phi=phi, k_ratio=k_ratio, omega=omega, ens=ens)

    rec = dict(
        note="forward/inverse closure of the finite-optical-depth operations of Sect. 3 on the exact spectral, angular column "
             "(referee report 1, comment 3); see the module docstring for the experiment",
        setup=dict(materials=MATERIALS, tau_448=TAUS, tau0=TAU0, mu0_fixed=MU0_FIXED, latitudes_daily=LAT_DAILY, n_lambda=nl, n_mu=nm,
                   o3_du=specscene.O3_DU, o3_above_frac=specscene.O3_ABOVE_FRAC, water_g_cm2=W_col, water_above_cloud_g_cm2=W_above,
                   cloud_z_km=CLOUD_Z_KM, g_cloud=G_CLOUD, surface_under_cloud=A_S_UNDER_CLOUD, scenes=[s[0] for s in SCENES],
                   surface_albedo_grid=AS_GRID.tolist(), cloud_depth_grid=TC_GRID.tolist(), rmed_nm=ext2alb.NOMINAL_RMED_NM, sigma=ext2alb.NOMINAL_SIGMA,
                   gray_inverse="A_b = (A_tot - r) / (1 - 2 r + A_tot r), r = Phi tau_448 (Eq. albedo_unmix)",
                   spectral_inverse="scene parameter p solving A_scene(p) + |F_chain(p, tau)| / (S mu0) = A_tot; F_chain = kernel x f_sat / (1 - A_scene Phi tau)",
                   residual="F_kernel(p_hat) / F_kernel(p_true) - 1, the linear kernel on the solved against the true scene"),
        cases=[])
    for m in MATERIALS:
        ch = make_chain(m); ens = ch["ens"]; phi = ch["phi"]
        P_ens = ens["P_ens"]; theta = ens["theta"]
        if P_ens.shape[0] != nl:
            P_ens = P_ens.T
        Pr = [ca.phase_m0(P_ens[j], theta, mu, True) for j in range(nl)]; Pt = [ca.phase_m0(P_ens[j], theta, mu, False) for j in range(nl)]
        layers = {}
        for tau in [TAU0] + TAUS:
            layers[tau] = [ca.layer_by_doubling(tau * ch["k_ratio"][j], ch["omega"][j], Pr[j], Pt[j], mu, w) for j in range(nl)]
        print(f"{m}: Phi {phi:.4f}; layer operators done ({time.time() - t00:.0f} s)", flush=True)
        for name, kind, p_true in SCENES:
            ops = ops_clear[min(ops_clear, key=lambda a: abs(a - p_true))] if kind == "clear" else ops_cloud[float(p_true)]
            x_true = float(p_true) if kind == "clear" else float(np.log(p_true))
            A_free_nodes = albedo_free(ops)
            A_with_nodes = {tau: albedo_with(ops, layers[tau]) for tau in layers}
            for label, mu0s, wts in illum:
                fn, xg = table_fn(kind, mu0s, wts)
                insol = float(np.sum(wts * mu0s)) * S0                               # mean insolation of the illumination, W m-2
                A_b = mean_albedo(mu0s, wts, A_free_nodes)
                Fk_true_lin = lambda tau: ch["F"](mu0s, wts, kind, x_true, tau, sat=False)

                def solve(target):
                    lo, hi = float(xg[0]), float(xg[-1])
                    if target <= fn(lo):
                        return lo, True
                    if target >= fn(hi):
                        return hi, True
                    return float(brentq(lambda x: float(fn(x)) - target, lo, hi, xtol=1e-10)), False

                def chain_full(x, tau):
                    return ch["F"](mu0s, wts, kind, x, tau, sat=True) / (1.0 - float(fn(x)) * phi * tau)

                F_x0 = -insol * (mean_albedo(mu0s, wts, A_with_nodes[TAU0]) - A_b)
                for tau in TAUS:
                    A_tot = mean_albedo(mu0s, wts, A_with_nodes[tau])
                    F_exact = -insol * (A_tot - A_b)
                    r = phi * tau
                    A_gray = (A_tot - r) / (1.0 - 2.0 * r + A_tot * r)
                    x_none, c0 = solve(A_tot); x_gray, c1 = solve(A_gray)
                    # round 49: the chain's own imprint through the shared iteration of paper2_layer_imprint (the product's code path)
                    A_spec, _n = li.fixed_point(A_tot, lambda A: chain_full(solve(float(A))[0], tau), insol)
                    x_spec, c2 = solve(float(A_spec))
                    Fl = Fk_true_lin(tau)
                    res = {k: (ch["F"](mu0s, wts, kind, x, tau, sat=False) / Fl - 1.0) if np.isfinite(x) else float("nan")
                           for k, x in (("none", x_none), ("gray", x_gray), ("spectral", x_spec))}
                    # the finite-depth factors: exact against the chain's
                    f_exact = (F_exact / tau) / (F_x0 / TAU0)
                    f_sat = ch["F"](mu0s, wts, kind, x_true, tau, sat=True) / Fl
                    f_sat0 = ch["F"](mu0s, wts, kind, x_true, TAU0, sat=True) / Fk_true_lin(TAU0)
                    f_ref0 = 1.0 / (1.0 - A_b * phi * TAU0)
                    f_refl = 1.0 / (1.0 - A_b * r)
                    rec["cases"].append(dict(
                        material=m, scene=name, kind=kind, illumination=label, tau_448=tau,
                        albedo_layer_free=A_b, albedo_with_layer=A_tot, imprint=A_tot - A_b,
                        gray_imprint=float(r * (1.0 - A_b) ** 2 / (1.0 - A_b * r)), gray_over_true_imprint=float(r * (1.0 - A_b) ** 2 / (1.0 - A_b * r) / (A_tot - A_b)),
                        albedo_recovered=dict(none=A_tot, gray=A_gray, spectral=(float(fn(x_spec)) if np.isfinite(x_spec) else None)),
                        albedo_error=dict(none=A_tot - A_b, gray=A_gray - A_b, spectral=(float(fn(x_spec)) - A_b if np.isfinite(x_spec) else None)),
                        scene_parameter=dict(true=float(p_true), none=(x_none if kind == "clear" else float(np.exp(x_none))),
                                             gray=(x_gray if kind == "clear" else float(np.exp(x_gray))),
                                             spectral=(None if not np.isfinite(x_spec) else (x_spec if kind == "clear" else float(np.exp(x_spec))))),
                        clipped=dict(none=bool(c0), gray=bool(c1), spectral=bool(c2)),
                        forcing_residual=res,
                        forcing_exact_W_m2=F_exact, forcing_kernel_linear_W_m2=Fl, kernel_full_over_exact=float(f_sat * f_refl * Fl / F_exact),
                        finite_depth=dict(exact=f_exact, chain_saturation=f_sat / f_sat0, chain_reflection=f_refl / f_ref0,
                                          chain_both=f_sat * f_refl / (f_sat0 * f_ref0),
                                          chain_both_over_exact=f_sat * f_refl / (f_sat0 * f_ref0) / f_exact,
                                          saturation_only_over_exact=f_sat / f_sat0 / f_exact, none_over_exact=1.0 / f_exact)))
        print(f"  {m} done ({time.time() - t00:.0f} s)", flush=True)

    summarize(rec)
    with open(OUT / "unmix_closure.json", "w") as fh:
        json.dump(rec, fh, indent=1)
    print(f"wrote outputs/paper2/unmix_closure.json ({time.time() - t00:.0f} s, {len(rec['cases'])} cases)")
    report(rec)


def summarize(rec: dict) -> None:
    """the summary blocks of the record from its cases (also run alone with --summary-only)."""
    C = rec["cases"]; pc = 100.0

    def summ(sel, key):
        v = np.array([key(c) for c in sel], float); v = v[np.isfinite(v)]
        return dict(n=int(len(v)), median=float(np.median(v)), min=float(v.min()), max=float(v.max()), max_abs=float(np.abs(v).max())) if len(v) else dict(n=0)

    def block(pred):
        sel = [c for c in C if pred(c) and not any(c["clipped"].values())]
        out = {}
        for tau in TAUS:
            s = [c for c in sel if c["tau_448"] == tau]
            fd = lambda k: summ(s, lambda c, k=k: (c["finite_depth"][k] - 1.0) * pc)
            out[f"tau={tau:g}"] = dict(
                n=len(s),
                forcing_exact_W_m2=summ(s, lambda c: c["forcing_exact_W_m2"]),
                residual_pct={k: summ(s, lambda c, k=k: c["forcing_residual"][k] * pc) for k in ("none", "gray", "spectral")},
                residual_W_m2={k: summ(s, lambda c, k=k: c["forcing_residual"][k] * c["forcing_kernel_linear_W_m2"]) for k in ("none", "gray", "spectral")},
                gray_over_true_imprint=summ(s, lambda c: c["gray_over_true_imprint"]),
                finite_depth_pct=dict(exact=fd("exact"), chain_both_over_exact=fd("chain_both_over_exact"),
                                      saturation_only_over_exact=fd("saturation_only_over_exact"), none_over_exact=fd("none_over_exact"),
                                      chain_saturation=fd("chain_saturation"), chain_reflection=fd("chain_reflection")))
        return out
    daily = lambda c: c["illumination"].startswith("equinox")
    scenes = rec["setup"]["scenes"]
    main_scenes = [s for s in scenes if s not in ("clear, surface 0.80", "cloud 20")]
    rec["summary"] = dict(
        rule="per tau: median, range and largest magnitude over the cases of the group (cases with a clipped scene solve excluded). "
             "residual_pct = forcing residual of the unmixing in % of the forcing (linear kernel on the solved over the true scene, minus 1); "
             "residual_W_m2 = the same as a forcing error; gray_over_true_imprint = the gray adding imprint r (1 - A_b)^2 / (1 - A_b r), "
             "r = Phi tau, over the exact imprint A_tot - A_b; finite_depth_pct = the exact factor [F(tau)/tau] / [F(tau0)/tau0] minus 1 and "
             "the chain's factors (saturation x multiple reflection, saturation alone, none) over it minus 1.  'main' scenes = clear sky over "
             "surfaces of 0.05 and 0.30 and clouds of optical depth 1 and 5; the surface of 0.80 and the cloud of depth 20 are near-zero "
             "forcing residuals where ratios are not meaningful and are listed by themselves",
        n_cases=len(C), n_clipped=int(sum(any(c["clipped"].values()) for c in C)),
        clipped_cases=[dict(material=c["material"], scene=c["scene"], illumination=c["illumination"], tau_448=c["tau_448"]) for c in C if any(c["clipped"].values())],
        daily_main=block(lambda c: daily(c) and c["scene"] in main_scenes),
        fixed_main=block(lambda c: not daily(c) and c["scene"] in main_scenes),
        daily_by_scene={sc: block(lambda c, sc=sc: daily(c) and c["scene"] == sc) for sc in scenes},
        fixed_by_scene={sc: block(lambda c, sc=sc: not daily(c) and c["scene"] == sc) for sc in scenes},
        daily_main_by_material={m: block(lambda c, m=m: daily(c) and c["scene"] in main_scenes and c["material"] == m) for m in MATERIALS},
        daily_main_by_latitude={f"{la:g}": block(lambda c, la=la: c["illumination"] == f"equinox day, latitude {la:g}" and c["scene"] in main_scenes) for la in LAT_DAILY})
    try:
        rec["config"] = __import__("paper2_config").record_meta()
    except Exception:
        pass


def report(rec: dict) -> None:
    S = rec["summary"]
    f = lambda d: f"{d['median']:+.2f} [{d['min']:+.2f}, {d['max']:+.2f}]" if d.get("n") else "n/a"
    groups = [("daily_main", S["daily_main"]), ("fixed_main", S["fixed_main"])] + [(f"daily, {k}", v) for k, v in S["daily_by_scene"].items()]
    for name, B in groups:
        print(f"\n{name}: tau | F exact W m-2 | unmix residual % none / gray / spectral | gray/true imprint | finite depth: exact-1 % | chain both / sat only / none over exact - 1 %")
        for tau in TAUS:
            b = B[f"tau={tau:g}"]; r = b["residual_pct"]; d = b["finite_depth_pct"]; g = b["gray_over_true_imprint"]
            if not b["n"]:
                continue
            print(f"  {tau:6.4f} | {f(b['forcing_exact_W_m2'])} | {f(r['none'])} / {f(r['gray'])} / {f(r['spectral'])} | {g['median']:.2f} [{g['min']:.2f}, {g['max']:.2f}] | "
                  f"{f(d['exact'])} | {f(d['chain_both_over_exact'])} / {f(d['saturation_only_over_exact'])} / {f(d['none_over_exact'])}")
    print(f"\nclipped solves: {S['n_clipped']} of {S['n_cases']}")


if __name__ == "__main__":
    if "--summary-only" in sys.argv:                     # the summary blocks from the stored cases (no radiative transfer)
        _rec = json.load(open(OUT / "unmix_closure.json")); summarize(_rec)
        json.dump(_rec, open(OUT / "unmix_closure.json", "w"), indent=1); report(_rec)
    else:
        main()
