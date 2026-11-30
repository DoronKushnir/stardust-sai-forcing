"""paper2_column_adding.py -- the exact thin-layer column at fixed solar angle
by adding with full angular resolution (Paper 2 round 24): the arbiter
between Eq. (3) and the two-stream RRTMG-SW column of
paper2_rrtmg_column_test.py.

For every wavelength of the chain's grid, every mu0 and every gray surface
albedo of the column test: the conservative Rayleigh column below the layer
(doubling, azimuth-averaged phase function, 32 Gauss nodes, as
rayleigh_exact.py) over a Lambertian surface, with the fresh-silica layer on
top built by doubling from its own azimuth-averaged ensemble phase function
(so multiple scattering inside the layer, between the layer and the column,
and the angular redistribution of the forward-scattered beam are all in),
at tau449 = inputs tau449.  The forcing is -S0 int s(lambda) [R_with -
R_without](mu0, lambda) dlambda, no ozone (compare with the o3-off RRTMG
runs), reported in total and per RRTMG band.

Round 32: the RRTMG column carries climlab's default water vapour (0.72 g
cm-2, 0.04 above the 600-hPa cloud) and mixed gases, so the exact column and
the kernel carry the same gas absorption below the layer by default
(scripts/gas_absorption.py; --no-gas for the pre-round-32 columns, outputs
with suffix _nogas).  The chain's kernel is re-evaluated here with the gas
(the 'chain' field; 'chain_nogas' keeps the --prepare value).

Writes outputs/paper2/rrtmg_column_exact.json and prints the comparison
RRTMG / chain / chain + forward term / exact for the black and the 0.3
surfaces.  Usage: python scripts/paper2_column_adding.py [--cloud] [--no-gas]
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
sys.path.insert(0, str(_PARENT))
_spec = importlib.util.spec_from_file_location("vsm", _THIS.parent / "validate_srf_model.py")
vsm = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(vsm)
srfgeo, ext2alb, specscene = vsm.srfgeo, vsm.ext2alb, vsm.specscene
rx = specscene.rx
gasabs = specscene.gasabs
COL = _PARENT / "outputs" / "paper2" / "rrtmg_column"
P_CLOUD_HPA = 600.0                     # the RRTMG test's overcast cloud level
N_MU = 32
N_PHI = 181


def gauss01(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def phase_m0(P_theta: np.ndarray, theta: np.ndarray, mu: np.ndarray, reflection: bool) -> np.ndarray:
    """Azimuth-averaged phase function P0(mu_i, mu_j) on the node grid for
    reflection (incident downward mu_j, scattered upward mu_i: cos Theta =
    -mu_i mu_j + s_i s_j cos phi) or transmission (+mu_i mu_j ...), with the
    phase function normalised to (1/2) int_{-1}^{1} P0 dmu = 1."""
    norm = np.trapezoid(P_theta * np.sin(theta), theta) / 2.0          # (1/2) int P sin dth
    Pn = P_theta / norm
    phi = np.linspace(0.0, np.pi, N_PHI)
    s = np.sqrt(1.0 - mu ** 2)
    sign = -1.0 if reflection else 1.0
    cos_t = sign * mu[:, None, None] * mu[None, :, None] + s[:, None, None] * s[None, :, None] * np.cos(phi)[None, None, :]
    th_q = np.arccos(np.clip(cos_t, -1.0, 1.0))
    Pq = np.interp(th_q, theta, Pn)
    return np.trapezoid(Pq, phi, axis=2) / np.pi                        # (n, n)


def layer_by_doubling(tau: float, omega: float, P_refl: np.ndarray, P_trans: np.ndarray, mu: np.ndarray, w: np.ndarray):
    """r, t operators (van de Hulst convention of rayleigh_exact.py) of a
    homogeneous layer of optical depth tau, single-scattering albedo omega."""
    n = len(mu)
    Wq = 2.0 * np.diag(w * mu)
    Id = np.eye(n)
    if tau <= 0.0:
        return np.zeros((n, n)), Id.copy()
    # the single-scattering start must be thin at the grazing nodes too:
    # 0.25 w dtau P/(mu_i mu_j) << 1 for the largest kernel element
    kmax = 0.25 * omega * max(P_refl.max(), P_trans.max()) / mu.min() ** 2
    ndbl = max(0, int(np.ceil(np.log2(tau * kmax / 1e-3))))
    dtau = tau / 2 ** ndbl
    R = 0.25 * omega * dtau * P_refl / (mu[:, None] * mu[None, :])
    T = 0.25 * omega * dtau * P_trans / (mu[:, None] * mu[None, :])
    r = R @ Wq
    t = T @ Wq + np.diag(np.exp(-dtau / mu))
    for _ in range(ndbl):
        Q = np.linalg.inv(Id - r @ r)
        r, t = r + t @ Q @ r @ t, t @ Q @ t
    return r, t


def conservation(r, t, mu, w):
    """max |reflected + transmitted flux - 1| over the incidence nodes (conservative layer)."""
    fw = 2.0 * w * mu
    return float(np.max(np.abs((fw @ (r + t)) / fw - 1.0)))


def hg_phase(theta, g):
    """Henyey-Greenstein phase function normalised to (1/2) int P sin dth = 1."""
    return (1.0 - g ** 2) / (1.0 + g ** 2 - 2.0 * g * np.cos(theta)) ** 1.5


def cloudy_column(K_kernel, ens, lam, mu, w, mu0s, tau_c: float, g_c: float, a_s: float, frac_above: float, tau449: float,
                  gas: dict | None = None):
    """The cloudy column at fixed angle (Paper 2 round 26, the author: can we do
    the cloudy-column test).  Exact: the silica layer over [Rayleigh above
    the cloud] over [a scattering cloud of optical depth tau_c, HG phase
    function g_c, by doubling] over [Rayleigh below the cloud + Lambertian
    surface a_s].  Chain: the adding kernel on the App.-A2 scene, the cloud a
    Lambertian reflector whose reflectance r_c is solved so the stack's
    plane albedo at mu0 reproduces the exact stack's (per angle, the best
    case for the Lambertian form) and, as the product does it, matched once
    at the flux-weighted mean over the angles.  Returns dict of forcings
    (W m-2 at tau449) per mu0."""
    import importlib.util
    _ss = importlib.util.spec_from_file_location("ss", _THIS.parent / "analyze_spectral_scene_correction.py")
    ss = importlib.util.module_from_spec(_ss); _ss.loader.exec_module(ss)
    flux_w = 2.0 * w * mu
    s_l = ext2alb.solar_spectrum(lam); s_l /= np.trapezoid(s_l, lam)
    k_ratio = ens["k_ext"] / np.interp(ext2alb.STORED_COLUMN_ANCHOR_NM * 1e-9, lam, ens["k_ext"])   # the stored test layer: tau(449 nm)
    omega = ens["omega"]; theta = ens["theta"]; P_ens = ens["P_ens"]
    if P_ens.shape[0] != len(lam):
        P_ens = P_ens.T
    f_below = 1.0 - np.exp(-20.0 / 8.0)
    tau_rb = ss.rayleigh_tau(lam) * f_below
    P_ray = rx._phase_m0(mu, mu)
    th_c = np.linspace(0.0, np.pi, 4001)
    P_hg_refl = phase_m0(hg_phase(th_c, g_c), th_c, mu, True)
    P_hg_trans = phase_m0(hg_phase(th_c, g_c), th_c, mu, False)
    r_cloud, t_cloud = layer_by_doubling(tau_c, 1.0, P_hg_refl, P_hg_trans, mu, w)   # gray cloud, all lambda
    Id = np.eye(len(mu))
    r_s0 = a_s * np.ones((len(mu), 1)) @ flux_w[None, :]
    # round 32: gas absorption below the layer -- the surface under the full water column, the cloud under the
    # column above it (gas = dict(G=GasTable, W_col, W_above, p_frac)); exact: per pair of directions
    Dm_s = Dm_c = None
    if gas is not None:
        Dm_s = gas["G"].darkening_matrix(mu, gas["W_col"], 1.0)
        Dm_c = gas["G"].darkening_matrix(mu, gas["W_above"], gas["p_frac"])
    exact = np.zeros((len(mu0s), len(lam))); A_exact = np.zeros_like(exact)
    for j in range(len(lam)):
        P_refl = phase_m0(P_ens[j], theta, mu, True); P_trans = phase_m0(P_ens[j], theta, mu, False)
        r_a, t_a = layer_by_doubling(tau449 * k_ratio[j], omega[j], P_refl, P_trans, mu, w)
        r_ab, t_ab = layer_by_doubling(tau_rb[j] * frac_above, 1.0, P_ray, P_ray, mu, w)
        r_be, t_be = layer_by_doubling(tau_rb[j] * (1.0 - frac_above), 1.0, P_ray, P_ray, mu, w)
        r_s = r_s0 if Dm_s is None else r_s0 * Dm_s[j]
        # below-cloud column over the surface, then the cloud, then the above-cloud column
        Q = np.linalg.inv(Id - r_s @ r_be); r_bs = r_be + t_be @ Q @ r_s @ t_be
        Q = np.linalg.inv(Id - r_bs @ r_cloud); r_cbs = r_cloud + t_cloud @ Q @ r_bs @ t_cloud
        if Dm_c is not None:
            r_cbs = r_cbs * Dm_c[j]
        Q = np.linalg.inv(Id - r_cbs @ r_ab); r_scene = r_ab + t_ab @ Q @ r_cbs @ t_ab
        Q = np.linalg.inv(Id - r_scene @ r_a); r_tot = r_a + t_a @ Q @ r_scene @ t_a
        pw, p0 = flux_w @ r_tot / flux_w, flux_w @ r_scene / flux_w
        for im, mu0 in enumerate(mu0s):
            exact[im, j] = np.interp(mu0, mu, pw) - np.interp(mu0, mu, p0)
            A_exact[im, j] = np.interp(mu0, mu, p0)
    # the chain: Lambertian cloud under the above-cloud column; r_c solved per angle to the exact scene albedo
    r_pl_be = rx.plane_albedo(mu[:, None], (tau_rb * (1.0 - frac_above))[None, :]); rbar_be = rx.spherical_albedo(tau_rb * (1.0 - frac_above))
    A3 = rbar_be + a_s * (1.0 - rbar_be) ** 2 / (1.0 - a_s * rbar_be)                 # diffuse albedo of below-cloud + surface (lam,)
    tau_ab = tau_rb * frac_above
    out = dict(mu0=list(mu0s), exact=[], chain_matched_per_angle=[], chain_matched_mean=[], A_exact=[], r_c_per_angle=[])
    S0 = 1361.0
    def chain_forcing(mu0, r_c_lam):
        A23 = r_c_lam + (1.0 - r_c_lam) ** 2 * A3 / (1.0 - r_c_lam * A3)
        dR = K_kernel.delta_R(np.array([mu0]), tau_ab, A23)[0]
        return -S0 * mu0 * np.trapezoid(s_l * k_ratio * dR, lam) * tau449
    def stack_albedo(mu0, r_c_lam):
        A23 = r_c_lam + (1.0 - r_c_lam) ** 2 * A3 / (1.0 - r_c_lam * A3)
        parts = K_kernel.delta_R(np.array([mu0]), tau_ab, A23, parts=True)
        return parts["A_scene"][0]
    # per-angle match of the broadband (solar-weighted) scene albedo by bisection on a gray r_c
    rc_angle = []
    for im, mu0 in enumerate(mu0s):
        target = np.trapezoid(s_l * A_exact[im], lam)
        lo, hi = 0.0, 0.98
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if np.trapezoid(s_l * stack_albedo(mu0, np.full_like(lam, mid)), lam) < target: lo = mid
            else: hi = mid
        rc_angle.append(0.5 * (lo + hi))
        out["exact"].append(float(-S0 * mu0 * np.trapezoid(s_l * exact[im], lam)))
        out["chain_matched_per_angle"].append(float(chain_forcing(mu0, np.full_like(lam, rc_angle[-1]))))
        out["A_exact"].append(float(target))
    out["r_c_per_angle"] = [float(x) for x in rc_angle]
    # one r_c for all angles, matched at the insolation-weighted mean over the mu0 grid (as the product's monthly match)
    wmu = np.array(mu0s) / np.sum(mu0s)
    target = float(np.sum(wmu * np.array(out["A_exact"])))
    lo, hi = 0.0, 0.98
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        val = float(np.sum(wmu * np.array([np.trapezoid(s_l * stack_albedo(mu0, np.full_like(lam, mid)), lam) for mu0 in mu0s])))
        if val < target: lo = mid
        else: hi = mid
    rc_mean = 0.5 * (lo + hi)
    out["r_c_mean"] = float(rc_mean)
    out["chain_matched_mean"] = [float(chain_forcing(mu0, np.full_like(lam, rc_mean))) for mu0 in mu0s]
    # round 27: the chain's scattering cloud (adding_kernel.delta_R_cloud, the tabulated
    # stack), at the true optical depth and with the optical depth solved per angle to the
    # exact stack's albedo as the product solves it to the all-sky albedo
    a_lam = np.full((1, len(lam)), a_s)

    def gas_lin(mu0, x, x_black):
        if gas is None:
            return x
        return x_black + gas["G"].darkening(mu0, gas["W_above"], gas["p_frac"]) * (x - x_black)

    def sc_albedo(mu0, tc):
        A = K_kernel.cloud_albedo(np.array([mu0]), tc, tau_rb[None, :], frac_above, a_lam)[0, 0]
        A0 = K_kernel.delta_R(np.array([mu0]), tau_ab, np.zeros(len(lam)), parts=True)["A_scene"][0] if gas is not None else None
        return float(np.trapezoid(s_l * gas_lin(mu0, A, A0), lam))

    def sc_forcing(mu0, tc):
        dR = K_kernel.delta_R_cloud(np.array([mu0]), tc, tau_rb[None, :], frac_above, a_lam)[0, 0]
        dR0 = K_kernel.delta_R(np.array([mu0]), tau_ab, np.zeros(len(lam)))[0] if gas is not None else None
        return float(-S0 * mu0 * np.trapezoid(s_l * k_ratio * gas_lin(mu0, dR, dR0), lam) * tau449)

    out["chain_scattering_true_tauc"] = [sc_forcing(mu0, tau_c) for mu0 in mu0s]
    tc_solved = []
    for im, mu0 in enumerate(mu0s):
        lo, hi = np.log(0.03), np.log(300.0)
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if sc_albedo(mu0, np.exp(mid)) < out["A_exact"][im]: lo = mid
            else: hi = mid
        tc_solved.append(float(np.exp(0.5 * (lo + hi))))
    out["tau_c_solved_per_angle"] = tc_solved
    out["chain_scattering_solved"] = [sc_forcing(mu0, tc) for mu0, tc in zip(mu0s, tc_solved)]
    out["scattering_solved_over_exact"] = [x / y for x, y in zip(out["chain_scattering_solved"], out["exact"])]
    return out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloud", action="store_true", help="round 26: the cloudy column (exact scattering cloud vs the Lambertian cloud of the chain)")
    ap.add_argument("--no-gas", action="store_true", help="without the gas absorption below the layer (the pre-round-32 columns)")
    args = ap.parse_args()
    gas_on = not args.no_gas; tag = "" if gas_on else "_nogas"
    W_col = gasabs.climlab_default_column()
    print(f"gas absorption {'on' if gas_on else 'off'}: climlab default column, water {W_col:.3f} g/cm2")
    if args.cloud:
        import importlib.util
        _ak = importlib.util.spec_from_file_location("ak", _THIS.parent / "adding_kernel.py"); ak = importlib.util.module_from_spec(_ak); _ak.loader.exec_module(ak)
        mu, w = gauss01(N_MU)
        r0, s0 = srfgeo.NOMINAL_RMED_NM, srfgeo.NOMINAL_SIGMA
        ens = srfgeo.ensemble_phase("silica", r0, s0); lam = ens["lam_m"]
        K = ak.Kernel(ens, f"silica_r{r0:.0f}_s{s0:.2f}")
        mu0s = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]
        res = {}
        cases = [(5.0, 0.85, 0.1, 0.45), (20.0, 0.85, 0.1, 0.45), (50.0, 0.85, 0.1, 0.45), (20.0, 0.85, 0.1, 0.25),
                 # round 27: thin clouds and bright surfaces (the solved clouds of the operational scene are tau_c ~ 1-4)
                 (0.5, 0.85, 0.3, 0.45), (1.0, 0.85, 0.1, 0.45), (2.0, 0.85, 0.1, 0.45), (2.0, 0.85, 0.5, 0.45), (20.0, 0.85, 0.5, 0.45)]
        s_l0 = ext2alb.solar_spectrum(lam); s_l0 /= np.trapezoid(s_l0, lam)
        G = specscene.gas_table(lam, s_l0) if gas_on else None
        for tau_c, g_c, a_s, frac in cases:
            key = f"tau_c={tau_c}|g={g_c}|a_s={a_s}|frac_above={frac}"
            print(f"  {key} ...", flush=True)
            gas = None
            if gas_on:
                f_below = 1.0 - np.exp(-20.0 / 8.0)
                p_c = 1013.25 * (frac * f_below + np.exp(-20.0 / 8.0))                       # the cloud pressure of this above-cloud fraction
                gas = dict(G=G, W_col=W_col, W_above=gasabs.climlab_default_column(p_top_hpa=p_c), p_frac=p_c / 1013.25)
            res[key] = cloudy_column(K, ens, lam, mu, w, mu0s, tau_c, g_c, a_s, frac, 0.01, gas=gas)
            r = res[key]
            print("   mu0   exact  chain(per-angle r_c)  ratio   chain(mean r_c)  ratio   A_exact  r_c")
            for i, m0 in enumerate(mu0s):
                print(f"   {m0:4.2f} {r['exact'][i]:+8.4f} {r['chain_matched_per_angle'][i]:+8.4f} {r['chain_matched_per_angle'][i]/r['exact'][i]:6.3f} "
                      f"{r['chain_matched_mean'][i]:+8.4f} {r['chain_matched_mean'][i]/r['exact'][i]:6.3f}  {r['A_exact'][i]:.3f} {r['r_c_per_angle'][i]:.3f}")
            print(f"   r_c matched at the mean: {r['r_c_mean']:.3f}")
            print("   scattering cloud, tau_c solved per angle:", " ".join(f"{x:.2f}" for x in r["scattering_solved_over_exact"]), "of exact")
        # summary of the scattering-cloud chain against the exact column over all cases
        ratios = {m0: [] for m0 in mu0s}
        for r in res.values():
            for m0, x in zip(mu0s, r["scattering_solved_over_exact"]):
                ratios[m0].append(x)
        summary = {f"mu0={m0}": dict(min=float(min(v)), max=float(max(v))) for m0, v in ratios.items()}
        lo2 = [x for m0, v in ratios.items() if m0 >= 0.2 for x in v]
        summary["mu0>=0.2"] = dict(min=float(min(lo2)), max=float(max(lo2)))
        with open(_PARENT / "outputs" / "paper2" / f"rrtmg_column_cloudy{tag}.json", "w") as fh:
            json.dump(dict(note="cloudy column at fixed angle, tau449 = 0.01: exact doubling-adding (HG cloud) vs the chain's Lambertian cloud with "
                                "the adding kernel (rounds 11-26; r_c solved per angle to the exact scene albedo or once at the insolation-weighted mean) "
                                "and vs the chain's scattering cloud (round 27; adding_kernel.delta_R_cloud at the true tau_c and with tau_c solved per angle)"
                                + ("; round 32: with the gas absorption of climlab's default column below the layer in the exact column and the scattering-cloud kernel" if gas_on else ""),
                           gas=gas_on, water_column_gcm2=W_col, results=res, scattering_solved_over_exact_summary=summary), fh, indent=1)
        print(f"wrote outputs/paper2/rrtmg_column_cloudy{tag}.json")
        return
    inp = json.load(open(COL / "inputs.json"))
    vmo = json.load(open(COL / "rrtmg_out.json"))["out"]
    mu, w = gauss01(N_MU)
    flux_w = 2.0 * w * mu                                               # sum = 1
    r0, s0 = srfgeo.NOMINAL_RMED_NM, srfgeo.NOMINAL_SIGMA
    ens = srfgeo.ensemble_phase("silica", r0, s0)
    lam, theta = ens["lam_m"], ens["theta"]
    P_ens = ens["P_ens"]
    if P_ens.shape[0] != len(lam):
        P_ens = P_ens.T
    s_l = ext2alb.solar_spectrum(lam); s_l /= np.trapezoid(s_l, lam)
    k_ratio = ens["k_ext"] / np.interp(ext2alb.STORED_COLUMN_ANCHOR_NM * 1e-9, lam, ens["k_ext"])   # the stored test layer: tau(449 nm)
    omega = ens["omega"]
    tau449 = inp["tau449"]
    f_below = 1.0 - np.exp(-20.0 / 8.0)
    tau_rb = specscene.rayleigh_tau(lam) * f_below
    P_ray = rx._phase_m0(mu, mu)                                        # same for reflection and transmission
    mu0s, albs = inp["mu0"], inp["albedo"]
    bands = inp["rrtmg_sw_bands_cm"]
    nu = 1e-2 / lam
    band_of = np.full(len(lam), -1)
    for b, (lo, hi) in enumerate(bands):
        band_of[(nu >= lo) & (nu < hi)] = b

    dR = np.zeros((len(mu0s), len(albs), len(lam)))                    # TOA reflectance change at tau449
    dR_vac = np.zeros((len(mu0s), len(lam)))                           # the layer alone over black space
    tab = specscene.material_tables("silica", r0, s0)
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("ak_mod", _THIS.parent / "adding_kernel.py"); ak_mod = _ilu.module_from_spec(_spec); _spec.loader.exec_module(ak_mod)
    G = specscene.gas_table(lam, s_l) if gas_on else None
    Dm = G.darkening_matrix(mu, W_col, 1.0) if gas_on else None
    for j, l in enumerate(lam):
        P_refl = phase_m0(P_ens[j], theta, mu, True)
        P_trans = phase_m0(P_ens[j], theta, mu, False)
        r_a, t_a = layer_by_doubling(tau449 * k_ratio[j], omega[j], P_refl, P_trans, mu, w)
        plane_vac = flux_w @ r_a / flux_w
        for im, mu0 in enumerate(mu0s):
            dR_vac[im, j] = np.interp(mu0, mu, plane_vac)
        r_c, t_c = layer_by_doubling(tau_rb[j], 1.0, P_ray, P_ray, mu, w)
        if j == 0:
            print(f"  conservation check (lam {l*1e6:.3f} um): layer {conservation(r_a, t_a, mu, w):.2e}, "
                  f"Rayleigh column {conservation(r_c, t_c, mu, w):.2e}", flush=True)
        Id = np.eye(N_MU)
        for ia, a_s in enumerate(albs):
            r_s = a_s * np.ones((N_MU, 1)) @ flux_w[None, :]            # Lambertian: isotropic, a_s x incident flux
            if Dm is not None:
                r_s = r_s * Dm[j]
            Q = np.linalg.inv(Id - r_s @ r_c)
            r_cs = r_c + t_c @ Q @ r_s @ t_c                            # column + surface
            Q2 = np.linalg.inv(Id - r_cs @ r_a)
            r_tot = r_a + t_a @ Q2 @ r_cs @ t_a                         # layer + column + surface
            plane_with = flux_w @ r_tot / flux_w                        # plane albedo at the nodes
            plane_without = flux_w @ r_cs / flux_w
            for im, mu0 in enumerate(mu0s):
                dR[im, ia, j] = np.interp(mu0, mu, plane_with) - np.interp(mu0, mu, plane_without)
        if (j + 1) % 6 == 0:
            print(f"  {j + 1}/{len(lam)} wavelengths", flush=True)

    S0 = inp["S0"]
    # check: the layer alone over black space must give -S0 int s beta(mu0) w tau dlambda (Eq. 3 with A = 0)
    print("\n  layer over black space, exact adding vs Eq. 3 beam term (W m-2):")
    for im, mu0 in enumerate(mu0s):
        if mu0 in (0.05, 0.2, 0.5, 1.0):
            beta = np.array([np.interp(mu0, srfgeo.MU0_GRID, tab["beta_mu"][:, j]) for j in range(len(lam))])
            f_exact = -S0 * mu0 * np.trapezoid(s_l * dR_vac[im], lam)
            f_eq3 = -S0 * np.trapezoid(s_l * beta * omega * k_ratio, lam) * tau449
            print(f"    mu0 {mu0:4.2f}: exact {f_exact:+.4f}  Eq. 3 {f_eq3:+.4f}  ratio {f_exact / f_eq3:.3f}")
    out = dict(note="exact thin-layer column by adding (32 Gauss nodes, azimuth-averaged phase functions, doubling for the "
                    "silica layer and the Rayleigh column, Lambertian surface), no ozone; forcing in W m-2 at tau449 = "
                    f"{tau449}; compared with the o3-off RRTMG runs and the chain"
                    + ("; round 32: gas absorption of climlab's default column below the layer in the exact column and the kernel ('chain'; "
                       "'chain_nogas' the --prepare value)" if gas_on else ""), gas=gas_on, water_column_gcm2=W_col, rows=[])
    # round 33b: the kernel without the above-layer column (this column has no ozone and nothing above the layer);
    # tab["kernel"] is the operational kernel, which carries the column now
    K = ak_mod.Kernel(ens, f"silica_r{r0:.0f}_s{s0:.2f}")

    def kernel_gas(mu0, a_s):
        dRk = K.delta_R(np.array([mu0]), tau_rb, np.full(len(lam), a_s))[0]
        if gas_on:
            dR0 = K.delta_R(np.array([mu0]), tau_rb, np.zeros(len(lam)))[0]
            dRk = dR0 + G.darkening(mu0, W_col, 1.0) * (dRk - dR0)
        return float(-S0 * mu0 * np.trapezoid(s_l * k_ratio * dRk, lam) * tau449)
    print(f"\n{'mu0':>5} {'a_s':>5} {'RRTMG':>8} {'chain':>8} {'ch+fwd':>8} {'exact':>8} | {'ch/ex':>6} {'RR/ex':>6} | vis 0.44-0.62 um: {'RR/ex':>6} {'ch/ex':>6}")
    for im, mu0 in enumerate(mu0s):
        for ia, a_s in enumerate(albs):
            key = f"mu0={mu0}|a_s={a_s}|o3=0"
            ex_lam = -S0 * mu0 * s_l * dR[im, ia]                     # incident flux S0 mu0 times the albedo change
            exact = float(np.trapezoid(ex_lam, lam))
            per_band = [float(np.trapezoid(np.where(band_of == b, ex_lam, 0.0), lam)) if (band_of == b).sum() > 1 else 0.0 for b in range(14)]
            rr = vmo[key]["total"]; rrb = vmo[key]["per_band"]
            ch = inp["chain"][key + "|banded=0"]; chb = ch["per_band"]
            ch_tot = kernel_gas(mu0, a_s) if gas_on else ch["total"]
            row = dict(mu0=mu0, a_s=a_s, exact=exact, rrtmg=rr, chain=ch_tot, chain_nogas=ch["total"], chain_with_fwd=ch["total_with_fwd"],
                       per_band_exact=per_band, chain_over_exact=ch_tot / exact, chain_fwd_over_exact=ch["total_with_fwd"] / exact,
                       rrtmg_over_exact=rr / exact, vis_band_rrtmg_over_exact=rrb[9] / per_band[9] if per_band[9] else None,
                       vis_band_chain_over_exact=chb[9] / per_band[9] if per_band[9] else None)
            out["rows"].append(row)
            if a_s in (0.0, 0.3):
                print(f"{mu0:5.2f} {a_s:5.2f} {rr:8.4f} {ch_tot:8.4f} {ch['total_with_fwd']:8.4f} {exact:8.4f} | "
                      f"{row['chain_over_exact']:6.2f} {row['rrtmg_over_exact']:6.2f} | {row['vis_band_rrtmg_over_exact']:6.2f} {row['vis_band_chain_over_exact']:6.2f}")
    with open(_PARENT / "outputs" / "paper2" / f"rrtmg_column_exact{tag}.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote outputs/paper2/rrtmg_column_exact{tag}.json")


if __name__ == "__main__":
    main()
