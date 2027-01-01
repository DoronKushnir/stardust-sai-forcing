"""
paper2_lw_fdh_column.py -- round 48 (referee comment 4): the local longwave adjustment of the chain against a
FULL-COLUMN fixed-dynamical-heating (FDH) adjustment, line by line, on six model atmospheres.

The chain's longwave factor (analyze_lw_above_layer.sarf_profiles, 'exact' form) is LOCAL: the heating H of the
aerosol layer is returned by the extra emission of the warmed AEROSOL alone, a fraction kappa of it upward through
the column above:

  IRF  = int tbar D tau [U - pi B(T_lay)] dl
  H    = int D tau [U + W - 2 pi B(T_lay)] dl
  SARF = IRF - kappa H,     kappa = int tbar tau pi B'(T_lay) dl / int 2 tau pi B'(T_lay) dl

A real stratosphere returns H through the GAS: the warmed layers cool in the CO2, O3 and H2O bands, exchange with
their neighbours, and only part of the compensating emission leaves to space.  This script solves that problem:

  * layered line-by-line column (HITRAN + MT-CKD, the machinery of validate_q_lbl.py; 0.05 cm^-1, 340-2300 cm^-1,
    N_MU Gauss angles, isothermal layers of 1 km in the lower stratosphere), six AFGL atmospheres
    (tropical, midlatitude summer/winter, subarctic summer/winter, US standard), clear sky, and an overcast
    variant with a black cloud top;
  * the aerosol enters as an absorption optical depth in the layers of a prescribed vertical distribution;
    instantaneous flux and heating perturbations dF_n, dH_i at every interface and layer (finite difference);
  * the temperature Jacobian J_ik = dH_i/dT_k of the longwave heating of every layer to the temperature of every
    layer, with the gas optical depths held fixed (the Planck Jacobian; the temperature dependence of the line
    strengths is NOT included);
  * full-column FDH: the stratospheric layers adjust until their heating perturbation vanishes,
    J_SS dT_S = -dH_S, the troposphere and the surface are held fixed;
    SARF = -(dF_TOA + sum_k dF_TOA/dT_k dT_k)  (equal at the tropopause, printed as the check);
  * the local form on the SAME column with the column's own fluxes at the layer (U, W), tbar = exp(-1.66 tau_above),
    with the secants of the code (D_a = D_e = 1.66) and the physical ones (D_a = 1.83 or 1.90, D_e = 2);
    the product's construction from the column's top-of-atmosphere spectrum (U carried down); and the compact
    form of the manuscript's appendix.

Also written per atmosphere: the heating observable q_hat, exact (actinic fluxes) against the observed-scene form
D_phys (U + W) - 4 pi B  (the single-column test of validate_q_lbl.py on six columns), and the window secant.

Usage:
  python scripts/paper2_lw_fdh_column.py --prepare "tropical"     # layer spectra of one atmosphere (cached)
  python scripts/paper2_lw_fdh_column.py                          # the analysis -> outputs/paper2/lw_fdh_column.json
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))
sys.path.insert(0, str(_THIS.parent))

from sage3 import trace_gases as tg

_spec = importlib.util.spec_from_file_location("lwab", _THIS.parent / "analyze_lw_above_layer.py")
lwab = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lwab)
srflw = lwab.srflw
ext2alb = lwab.ext2alb

GASES = lwab.GASES
NU_STEP = lwab.NU_STEP
NU_MIN, NU_MAX = 340.0, 2300.0
N_MU = 4
D_LW = lwab.D_LW
CACHE_DIR = lwab.CACHE_DIR
OUT_JSON = _PARENT / "outputs" / "paper2" / "lw_fdh_column.json"
AFGL = Path(tg.AFGL_DIR)
ATMS = {"tropical": "afglt.dat", "midlatitude summer": "afglms.dat", "midlatitude winter": "afglmw.dat",
        "subarctic summer": "afglss.dat", "subarctic winter": "afglsw.dat", "US standard": "afglus.dat.libradtran"}
EDGES_KM = [0, 1.5, 3, 4.5, 6, 7.5, 9, 10.5, 12] + list(range(13, 31)) + [32.5, 35, 40, 45, 50, 60]
SAI = ext2alb.SAI_MATERIALS
TAU_REF = 0.01                         # tau_448 of the test layer (linear regime; ~1.3 Tg of silica)
_H, _C, _K = 6.62607015e-34, 2.99792458e8, 1.380649e-23


def tag(atm: str) -> str:
    return atm.replace(" ", "_")


def load_atm(atm: str) -> dict:
    """AFGL profile on a fine altitude grid (0-60 km): T, p, air and gas number densities [m^-3].
    O3, H2O, CO2 from the atmosphere's own file; CH4 and N2O from the US-standard mixing ratios."""
    a = np.loadtxt(AFGL / ATMS[atm], comments="#")[::-1]            # ascending z
    zk, p, T, air, o3, _o2, h2o, co2 = (a[:, i] for i in range(8))
    z = np.linspace(0.0, 60e3, 481)
    li = lambda y: np.exp(np.interp(z, zk * 1e3, np.log(np.maximum(y, 1e-300))))
    out = dict(z=z, T=np.interp(z, zk * 1e3, T), p=li(p) * 100.0, air=li(air) * 1e6,
               o3=li(o3) * 1e6, h2o=li(h2o) * 1e6, co2=li(co2) * 1e6)
    us = tg.load_afgl_columns()
    o = np.argsort(us["z_m"])
    for g in ("ch4", "n2o"):
        out[g] = np.interp(z, us["z_m"][o], us[f"{g}_vmr"][o]) * out["air"]
    # thermal tropopause (WMO: lowest level with lapse rate <= 2 K/km, and the mean to any level within 2 km above)
    zz = np.arange(5.0, 25.0, 0.25) * 1e3; Tz = np.interp(zz, z, out["T"])
    zt = 12e3
    for i in range(len(zz) - 9):
        if (Tz[i] - Tz[i + 1]) / 0.25 <= 2.0 and all((Tz[i] - Tz[i + j]) / (0.25 * j) <= 2.0 for j in range(1, 9)):
            zt = zz[i]; break
    out["z_trop_km"] = float(zt / 1e3)
    return out


N_SUB = 257                            # sub-grid points per layer for the column integrals


def interval_column(prof: dict, n: np.ndarray, z_lo_m: float, z_hi_m: float) -> tuple[float, float, float]:
    """(T, p, column) of a gas on the physical interval [z_lo, z_hi] ONLY: the profile is interpolated to the layer
    edges (number density and pressure log-linear in altitude, temperature linear) and integrated on a sub-grid of the
    interval.  Round 51: the earlier version masked the profile to the layer, both endpoints included, and integrated
    over the whole altitude grid, which added half a grid cell at each layer boundary (referee report 2, comment 1)."""
    zz = np.linspace(z_lo_m, z_hi_m, N_SUB)
    ni = np.exp(np.interp(zz, prof["z"], np.log(np.maximum(n, 1e-300))))
    Ti = np.interp(zz, prof["z"], prof["T"]); pi = np.exp(np.interp(zz, prof["z"], np.log(prof["p"])))
    col = float(np.trapezoid(ni, zz))
    return float(np.trapezoid(ni * Ti, zz) / col), float(np.trapezoid(ni * pi, zz) / col), col


def cache_path(atm: str, z_lo_km: float, z_hi_km: float) -> Path:
    return CACHE_DIR / f"fdh2_{tag(atm)}_z{z_lo_km:g}-{z_hi_km:g}_s{NU_STEP}.npz"      # 'fdh2': the round-51 columns


def layer_spectra(atm: str, z_lo_km: float, z_hi_km: float, prof: dict | None = None) -> dict:
    cache = cache_path(atm, z_lo_km, z_hi_km)
    if cache.exists():
        d = np.load(cache)
        return {k: d[k] for k in d.files}
    prof = prof or load_atm(atm)
    hapi = lwab.hapi_local()
    nu = np.arange(NU_MIN, NU_MAX + NU_STEP, NU_STEP)

    def colw(n):
        return interval_column(prof, n, z_lo_km * 1e3, z_hi_km * 1e3)

    t_air, p_air, col_air = colw(prof["air"])
    out = {"nu": nu, "t_emis": np.array(t_air), "p_pa": np.array(p_air), "col_air": np.array(col_air)}
    vmr_h2o = colw(prof["h2o"])[2] / col_air
    for gas, tables in GASES.items():
        t_rep, p_rep, col = colw(prof[gas])
        sig = np.zeros_like(nu)
        for table in tables:
            nu_t, coef = hapi.absorptionCoefficient_Voigt(SourceTables=table, Environment={"T": t_rep, "p": p_rep / 101325.0},
                                                          WavenumberStep=NU_STEP, HITRAN_units=True)
            m = (nu >= nu_t.min()) & (nu <= nu_t.max())
            sig[m] += np.interp(nu[m], nu_t, coef) * 1.0e-4
        if gas == "h2o":
            sig += tg.mt_ckd_h2o_continuum(1.0e-2 / nu, t_rep, p_rep, vmr_h2o)
        out[f"tau_{gas}"] = sig * col; out[f"col_{gas}"] = np.array(col)
    print(f"  {atm} {z_lo_km:5.1f}-{z_hi_km:5.1f} km: T {t_air:6.1f} K, max tau {sum(out[f'tau_{g}'] for g in GASES).max():9.2f}", flush=True)
    np.savez_compressed(cache, **out)
    return out


def planck_nu(nu_cm: np.ndarray, T: float) -> np.ndarray:
    """B_nu [W m^-2 sr^-1 per cm^-1]."""
    nu = nu_cm * 100.0
    return 2.0 * _H * _C**2 * nu**3 / np.expm1(_H * _C * nu / (_K * T)) * 100.0


def dplanck_nu(nu_cm: np.ndarray, T: float) -> np.ndarray:
    return (planck_nu(nu_cm, T + 0.5) - planck_nu(nu_cm, T - 0.5))


def set_angles(n_mu: int) -> None:
    global MU, WQ
    x, w = np.polynomial.legendre.leggauss(n_mu); MU, WQ = 0.5 * (x + 1.0), 0.5 * w


set_angles(N_MU)
EDGES_HALF_KM = EDGES_KM[:8] + [12 + 0.5 * i for i in range(37)] + EDGES_KM[27:]      # 0.5-km layers from 12 to 30 km (convergence)
assert EDGES_HALF_KM[8] == 12 and EDGES_HALF_KM[44] == 30.0 and EDGES_KM[26] == 30


def field(tau: np.ndarray, Bl: np.ndarray, Bs: np.ndarray, want_spectral: bool = False) -> dict:
    """Spectral up/down fluxes and actinic fluxes at every interface of a column of isothermal layers.
    tau (N, nnu), Bl (N, nnu) layer Planck intensities, Bs (nnu) surface.  Returns nu-integrated net flux
    (positive upward) per interface, and the spectral fields when asked."""
    N, nn = tau.shape
    Fu = np.zeros((N + 1, nn)); Fd = np.zeros((N + 1, nn)); Pu = np.zeros((N + 1, nn)); Pd = np.zeros((N + 1, nn))
    for m, w in zip(MU, WQ):
        t = np.exp(-tau / m)
        I = Bs.copy(); Fu[0] += 2 * np.pi * w * m * I; Pu[0] += 2 * np.pi * w * I
        for i in range(N):
            I = I * t[i] + Bl[i] * (1.0 - t[i]); Fu[i + 1] += 2 * np.pi * w * m * I; Pu[i + 1] += 2 * np.pi * w * I
        I = np.zeros(nn)
        for i in range(N - 1, -1, -1):
            I = I * t[i] + Bl[i] * (1.0 - t[i]); Fd[i] += 2 * np.pi * w * m * I; Pd[i] += 2 * np.pi * w * I
    out = dict(Fnet=(Fu - Fd).sum(axis=1) * NU_STEP)
    if want_spectral:
        out.update(Fu=Fu, Fd=Fd, Pu=Pu, Pd=Pd)
    return out


def jacobian(tau: np.ndarray, dB: np.ndarray) -> np.ndarray:
    """dFnet_n/dT_k (N+1, N): the net upward flux at interface n per kelvin of layer k, gas optical depths fixed."""
    N, nn = tau.shape
    G = np.zeros((N + 1, N))
    for m, w in zip(MU, WQ):
        t = np.exp(-tau / m)
        for k in range(N):
            src = dB[k] * (1.0 - t[k]) * (2 * np.pi * w * m)
            I = src.copy(); G[k + 1, k] += I.sum()
            for i in range(k + 1, N):
                I = I * t[i]; G[i + 1, k] += I.sum()
            I = src.copy(); G[k, k] -= I.sum()
            for i in range(k - 1, -1, -1):
                I = I * t[i]; G[i, k] -= I.sum()
    return G * NU_STEP


def weights(kind: str, edges: np.ndarray, z_trop: float) -> np.ndarray:
    """Fraction of the aerosol optical depth per layer; stratospheric layers only (renormalised)."""
    zc = 0.5 * (edges[:-1] + edges[1:]); dz = np.diff(edges)
    if kind.startswith("shell"):                 # Gaussian of 5-km FWHM (the operational shell) at the given altitude
        z0 = float(kind[5:]); s = 5.0 / 2.3548
        w = np.exp(-0.5 * ((zc - z0) / s) ** 2) * dz
    elif kind.startswith("broad"):               # Gaussian of 10-km FWHM
        z0 = float(kind[5:]); s = 10.0 / 2.3548
        w = np.exp(-0.5 * ((zc - z0) / s) ** 2) * dz
    else:                                        # thinNN: the layer(s) between NN and NN + 1 km
        z0 = float(kind[4:]); w = ((edges[:-1] >= z0 - 1e-6) & (edges[1:] <= z0 + 1.0 + 1e-6)) * dz
    w = np.where(edges[:-1] >= z_trop - 1e-6, w, 0.0)
    return w / w.sum()


def conservation(atm: str, EDGES_KM: list | None = None) -> dict:
    """Sum of the layer columns over the integral of the profile on the same altitude range, per gas: (a) against the
    profile on the native 125-m grid (plain trapezoid), (b) against the same interpolant on a fine grid."""
    EDGES_KM = EDGES_KM or globals()["EDGES_KM"]
    prof = load_atm(atm); z = prof["z"]
    layers = [layer_spectra(atm, EDGES_KM[i], EDGES_KM[i + 1]) for i in range(len(EDGES_KM) - 1)]
    m = (z >= EDGES_KM[0] * 1e3 - 1e-6) & (z <= EDGES_KM[-1] * 1e3 + 1e-6)
    out = {}
    for g in list(GASES) + ["air"]:
        tot = sum(float(la[f"col_{g}"]) if g != "air" else float(la["col_air"]) for la in layers)
        native = float(np.trapezoid(prof[g][m], z[m]))
        fine = interval_column(dict(prof), prof[g], EDGES_KM[0] * 1e3, EDGES_KM[-1] * 1e3)[2] if False else \
            float(sum(interval_column(prof, prof[g], a * 1e3, b * 1e3)[2] for a, b in zip(np.arange(EDGES_KM[0], EDGES_KM[-1], 0.125), np.arange(EDGES_KM[0], EDGES_KM[-1], 0.125) + 0.125)))
        # the construction of the earlier version, for the record
        old = 0.0
        for a, b in zip(EDGES_KM[:-1], EDGES_KM[1:]):
            inl = (z >= a * 1e3) & (z <= b * 1e3); old += float(np.trapezoid(np.where(inl, prof[g], 0.0), z))
        out[g] = dict(sum_layers_over_native_trapezoid=tot / native, sum_layers_over_same_interpolant=tot / fine, earlier_version_over_native_trapezoid=old / native)
    return out


def analyse(atm: str, cloud_top_km: float | None = None, EDGES_KM: list | None = None) -> dict:
    EDGES_KM = EDGES_KM or globals()["EDGES_KM"]
    prof = load_atm(atm)
    layers = [layer_spectra(atm, EDGES_KM[i], EDGES_KM[i + 1]) for i in range(len(EDGES_KM) - 1)]
    edges = np.array(EDGES_KM, float)
    T_s = float(prof["T"][0])
    if cloud_top_km is not None:                 # overcast: a black cloud top replaces the surface
        i0 = EDGES_KM.index(cloud_top_km)
        layers = layers[i0:]; edges = edges[i0:]; T_s = float(np.interp(cloud_top_km * 1e3, prof["z"], prof["T"]))
    nu = layers[0]["nu"]; lam = 1.0e-2 / nu
    N = len(layers)
    tau = np.array([sum(la[f"tau_{g}"] for g in GASES) for la in layers])
    Tl = np.array([float(la["t_emis"]) for la in layers])
    Bl = np.array([planck_nu(nu, t) for t in Tl]); Bs = planck_nu(nu, T_s)
    dB = np.array([dplanck_nu(nu, t) for t in Tl])
    base = field(tau, Bl, Bs, want_spectral=True)
    G = jacobian(tau, dB)                         # (N+1, N)
    J = G[:-1, :] - G[1:, :]                      # dH_i/dT_k
    z_trop = prof["z_trop_km"]
    i_trop = int(np.argmax(edges >= z_trop - 1e-6))       # first interface at or above the tropopause
    S = np.arange(i_trop, N)
    intg = lambda y: float(np.sum(y) * NU_STEP)

    lam_c = np.geomspace(4.0e-6, 50.0e-6, srflw.N_LAM_LW)
    fresh = [(srflw.NOMINAL_RMED_NM, srflw.NOMINAL_SIGMA, 1.0)]
    eq8 = [(srflw.NOMINAL_RMED_NM * n ** (1 / 3), srflw.NOMINAL_SIGMA, f / n) for n, f in ext2alb.COAG_EQUILIBRIUM_FN["8 Tg/yr"].items()]
    states = {m: fresh for m in SAI}; states["silica eq8"] = eq8
    R = dict(atmosphere=atm, cloud_top_km=cloud_top_km, z_trop_km=z_trop, first_adjusted_layer_km=float(edges[i_trop]),
             T_surface_or_cloud=T_s, olr_domain=float(base["Fnet"][-1]), n_layers=N, cases={})
    # window secant of this column at 20 km (flux-weighted, 800-1250 cm^-1)
    i20 = int(np.argmin(np.abs(edges - 20.0)))
    mw = (nu >= 800.0) & (nu <= 1250.0)
    R["D_window_20km"] = float(base["Pu"][i20][mw].sum() / base["Fu"][i20][mw].sum())

    for kind in ("shell20", "thin20", "thin17", "thin25", "broad21"):
        if cloud_top_km is not None and kind not in ("shell20",):
            continue
        a = weights(kind, edges, z_trop)
        jj = np.where(a > 0)[0]
        for name, psd in states.items():
            mat = name.split()[0]
            r = np.interp(lam, lam_c, srflw.lw_abs_ratio(mat, psd, lam_c), left=0.0, right=0.0)   # tau_abs(nu)/tau_448
            dtau = TAU_REF * a[:, None] * r[None, :]
            pert = field(tau + dtau, Bl, Bs)
            dF = pert["Fnet"] - base["Fnet"]                    # per interface
            dH = dF[:-1] - dF[1:]                               # per layer
            irf_toa, irf_trop = -dF[-1] / TAU_REF, -dF[i_trop] / TAU_REF
            # full-column FDH
            dT = np.zeros(N); dT[S] = np.linalg.solve(J[np.ix_(S, S)], -dH[S])
            sarf_toa = -(dF[-1] + G[-1] @ dT) / TAU_REF; sarf_trop = -(dF[i_trop] + G[i_trop] @ dT) / TAU_REF
            # the same with only the aerosol-bearing layers adjusting (no vertical coupling beyond them)
            Sa = np.intersect1d(S, jj); dTa = np.zeros(N); dTa[Sa] = np.linalg.solve(J[np.ix_(Sa, Sa)], -dH[Sa])
            sarf_layer_only = -(dF[-1] + G[-1] @ dTa) / TAU_REF
            H_strat = float(dH[S].sum() / TAU_REF); H_aer = float(dH[jj].sum() / TAU_REF)
            # ---- the local form on the same column ----
            loc = {k: 0.0 for k in ("code_166", "phys_183", "phys_190", "irf_166", "irf_190", "H_166", "H_190", "compact_166", "product_166")}
            kap_m = 0.0
            for j in jj:
                tau_ab = tau[j + 1:].sum(axis=0) + 0.5 * tau[j]
                tbar = np.exp(-D_LW * tau_ab)
                U = 0.5 * (base["Fu"][j] + base["Fu"][j + 1]); W = 0.5 * (base["Fd"][j] + base["Fd"][j + 1])
                piB = np.pi * Bl[j]; pidB = np.pi * dB[j]
                kappa = intg(tbar * r * pidB) / (2.0 * intg(r * pidB)); kap_m += a[j] * kappa
                for key, da, de in (("166", 1.66, 1.66), ("183", 1.83, 2.0), ("190", 1.90, 2.0)):
                    irf = intg(tbar * r * (da * U - de * piB)); H = intg(r * (da * (U + W) - 2.0 * de * piB))
                    lab = "code_166" if key == "166" else f"phys_{key}"
                    loc[lab] += a[j] * (irf - kappa * H)
                    if key in ("166", "190"):
                        loc[f"irf_{key}"] += a[j] * irf; loc[f"H_{key}"] += a[j] * H
                # the product's construction: the column's top-of-atmosphere spectrum carried down through the slab above
                tw = sum(t_i * T_i for t_i, T_i in zip(tau[j + 1:], Tl[j + 1:])) + 0.5 * tau[j] * Tl[j]
                T_dw = np.where(tau_ab > 1e-12, tw / np.where(tau_ab > 0, tau_ab, 1.0), 230.0)
                nu_m = nu * 100.0
                Wsl = (1.0 - tbar) * np.pi * (2.0 * _H * _C**2 * nu_m**3 / np.expm1(_H * _C * nu_m / (_K * T_dw)) * 100.0)
                F_toa = base["Fu"][-1]
                ok = tbar >= lwab.TBAR_MIN
                Uo = np.where(ok, (F_toa - Wsl) / np.where(ok, tbar, 1.0), piB)
                irf = intg(tbar * r * D_LW * (Uo - piB)); H = intg(r * D_LW * (Uo + Wsl - 2.0 * piB))
                loc["product_166"] += a[j] * (irf - kappa * H)
                loc["compact_166"] += a[j] * (D_LW / 2.0) * intg(r * (F_toa - (1.0 + tbar) * Wsl))
            # ---- the heating observable on this column (thin layer at an interface): exact against the form ----
            c = dict(weights_km={f"{edges[j]:g}": float(a[j]) for j in jj},
                     full=dict(sarf_toa=float(sarf_toa), sarf_tropopause=float(sarf_trop), irf_toa=float(irf_toa), irf_tropopause=float(irf_trop),
                               sarf_aerosol_layers_only=float(sarf_layer_only), H_stratosphere=H_strat, H_aerosol_layers=H_aer,
                               escape_fraction=float((irf_toa - sarf_toa) / H_strat) if abs(H_strat) > 1e-9 else None,
                               dT_max_K_per_tau=float(np.max(np.abs(dT)) / TAU_REF), dT_at_layer_K_per_tau=float(dT[jj[np.argmax(a[jj])]] / TAU_REF)),
                     local=dict(**{k: float(v) for k, v in loc.items()}, kappa=float(kap_m)))
            c["ratio_local_over_full"] = {k: float(loc[k] / sarf_toa) for k in ("code_166", "phys_183", "phys_190", "product_166", "compact_166")}
            c["irf_local_over_full"] = dict(code_166=float(loc["irf_166"] / irf_toa), phys_190=float(loc["irf_190"] / irf_toa))
            c["H_local_over_full"] = dict(code_166=float(loc["H_166"] / H_strat) if abs(H_strat) > 1e-9 else None,
                                          phys_190=float(loc["H_190"] / H_strat) if abs(H_strat) > 1e-9 else None)
            R["cases"].setdefault(kind, {})[name] = c
    # heating observable at 20 km: exact (actinic) against the observed-scene form built from this column's own TOA spectrum
    R["q_hat_20km"] = {}
    tau_ab = tau[i20:].sum(axis=0); tbar = np.exp(-D_LW * tau_ab)
    tw = sum(t_i * T_i for t_i, T_i in zip(tau[i20:], Tl[i20:]))
    T_dw = np.where(tau_ab > 1e-12, tw / np.where(tau_ab > 0, tau_ab, 1.0), 230.0)
    nu_m = nu * 100.0
    Wsl = (1.0 - tbar) * np.pi * (2.0 * _H * _C**2 * nu_m**3 / np.expm1(_H * _C * nu_m / (_K * T_dw)) * 100.0)
    T20 = float(np.interp(20e3, prof["z"], prof["T"])); piB = np.pi * planck_nu(nu, T20)
    ok = tbar >= lwab.TBAR_MIN
    Uo = np.where(ok, (base["Fu"][-1] - Wsl) / np.where(ok, tbar, 1.0), piB)
    for name, psd in states.items():
        r = np.interp(lam, lam_c, srflw.lw_abs_ratio(name.split()[0], psd, lam_c), left=0.0, right=0.0)
        ex = intg(r * (base["Pu"][i20] + base["Pd"][i20] - 4.0 * piB))
        f190 = intg(r * (1.90 * (Uo + Wsl) - 4.0 * piB)); f183 = intg(r * (1.83 * (Uo + Wsl) - 4.0 * piB))
        fld = intg(r * (R["D_window_20km"] * (base["Fu"][i20] + base["Fd"][i20]) - 4.0 * piB))
        absorbed = intg(r * (base["Pu"][i20] + base["Pd"][i20])); emitted = intg(r * 4.0 * piB)
        R["q_hat_20km"][name] = dict(exact=ex, form_190=f190, form_183=f183, form_190_minus_exact=f190 - ex,
                                     form_190_over_exact=(f190 / ex) if abs(ex) > 0.3 else None,
                                     absorbed=absorbed, emitted=emitted, form_190_error_over_absorbed=(f190 - ex) / absorbed,
                                     dq_dT_per_K=-4.0 * intg(r * np.pi * dplanck_nu(nu, T20)), T_layer=T20)
    return R


def main() -> None:
    if "--prepare" in sys.argv:
        atm = sys.argv[sys.argv.index("--prepare") + 1]
        prof = load_atm(atm)
        E = EDGES_HALF_KM if "--half-km" in sys.argv else EDGES_KM
        print(f"{atm}: tropopause {prof['z_trop_km']:.2f} km; {len(E) - 1} layers", flush=True)
        for i in range(len(E) - 1):
            layer_spectra(atm, E[i], E[i + 1], prof)
        return
    out = dict(note=__doc__.split("Usage:")[0].strip(), tau_448_test=TAU_REF, domain_cm=[NU_MIN, NU_MAX], n_mu=N_MU, edges_km=EDGES_KM,
               limitations=["gas optical depths fixed in the temperature Jacobian (no temperature dependence of line strengths)",
                            "layer columns integrated on the physical interval of each layer (round 51; column_conservation per column)",
                            "domain 340-2300 cm^-1 (the H2O line list starts at 333 cm^-1): the far infrared beyond 29.4 um is absent on both sides of the comparison",
                            "AFGL constituent profiles (CO2 330 ppm), isothermal layers, clear sky or a black cloud top, no aerosol scattering",
                            "shortwave heating by the aerosol not included (the adjustment is the longwave one)"],
               columns={})
    for atm in ATMS:
        if not all(cache_path(atm, a, b).exists() for a, b in zip(EDGES_KM[:-1], EDGES_KM[1:])):
            print(f"skip {atm}: layer spectra not prepared"); continue
        for ct in (None, 6.0):
            if ct is not None and atm not in ("tropical", "midlatitude winter"):
                continue
            key = atm + ("" if ct is None else f", overcast top {ct:g} km")
            R = analyse(atm, ct); out["columns"][key] = R
            if ct is None:
                R["column_conservation"] = conservation(atm)
            print(f"\n== {key}: tropopause {R['z_trop_km']:.1f} km, OLR(domain) {R['olr_domain']:.1f} W/m2, D_win {R['D_window_20km']:.3f}")
            for kind, cs in R["cases"].items():
                for name, c in cs.items():
                    f, l, q = c["full"], c["local"], c["ratio_local_over_full"]
                    print(f"  {kind:8s} {name:11s} full SARF {f['sarf_toa']:7.3f} (trop {f['sarf_tropopause']:7.3f}; IRF {f['irf_toa']:7.3f}; aerosol layers only {f['sarf_aerosol_layers_only']:7.3f}; "
                          f"escape {f['escape_fraction'] if f['escape_fraction'] is None else round(f['escape_fraction'], 3)} vs kappa {l['kappa']:.3f}) | local/full: code {q['code_166']:.3f}, "
                          f"D1.83 {q['phys_183']:.3f}, D1.90 {q['phys_190']:.3f}, product {q['product_166']:.3f}, compact {q['compact_166']:.3f}")
            for name, q in R["q_hat_20km"].items():
                print(f"  q_hat 20 km {name:11s} exact {q['exact']:7.3f}  form(1.90) {q['form_190']:7.3f}  diff {q['form_190_minus_exact']:+.3f}  "
                      f"ratio {q['form_190_over_exact']}  err/absorbed {q['form_190_error_over_absorbed']:+.4f}")
    # summary: range of local/full over columns per material, operational shell
    summ = {}
    for name in list(SAI) + ["silica eq8"]:
        for key in ("code_166", "phys_183", "phys_190", "product_166"):
            v = [c["cases"]["shell20"][name]["ratio_local_over_full"][key] for c in out["columns"].values() if "shell20" in c["cases"]]
            va = [cc[name]["ratio_local_over_full"][key] for c in out["columns"].values() for cc in c["cases"].values()]
            if v:
                summ.setdefault(name, {})[key] = dict(shell20_min=min(v), shell20_max=max(v), shell20_median=float(np.median(v)),
                                                      all_cases_min=min(va), all_cases_max=max(va), n_all=len(va))
    out["summary_local_over_full"] = summ
    # ---- convergence (round 51): 8 against 4 Gauss angles on every column; 0.5-km against 1-km layers (12-30 km) where prepared
    def pick(R):
        o = {}
        for kind in ("shell20", "broad21", "thin17", "thin20", "thin25"):
            if kind in R["cases"]:
                o[kind] = {m: dict(local_over_full=R["cases"][kind][m]["ratio_local_over_full"]["code_166"], full_sarf=R["cases"][kind][m]["full"]["sarf_toa"],
                                   escape_fraction=R["cases"][kind][m]["full"]["escape_fraction"]) for m in R["cases"][kind]}
        o["D_window_20km"] = R["D_window_20km"]
        o["q_form_error_over_absorbed"] = {m: v["form_190_error_over_absorbed"] for m, v in R["q_hat_20km"].items()}
        return o
    conv = {}
    for atm in ATMS:
        if atm not in out["columns"]:
            continue
        c = dict(layers_1km_angles_4=pick(out["columns"][atm]))
        set_angles(8); c["layers_1km_angles_8"] = pick(analyse(atm)); set_angles(N_MU)
        if all(cache_path(atm, a, b).exists() for a, b in zip(EDGES_HALF_KM[:-1], EDGES_HALF_KM[1:])):
            c["layers_0p5km_angles_4"] = pick(analyse(atm, None, EDGES_HALF_KM))
            c["column_conservation_0p5km"] = conservation(atm, EDGES_HALF_KM)
        dmax = {}
        for v in ("layers_1km_angles_8", "layers_0p5km_angles_4"):
            if v in c:
                dmax[v] = {kind: max(abs(c[v][kind][m]["local_over_full"] - c["layers_1km_angles_4"][kind][m]["local_over_full"]) for m in c[v][kind])
                           for kind in c[v] if kind in ("shell20", "broad21", "thin17", "thin20", "thin25")}
        c["max_abs_change_of_local_over_full"] = dmax
        conv[atm] = c
        print(f"convergence {atm}: {json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in dmax.items()})}", flush=True)
    out["convergence"] = conv
    # ---- the absorption secant in the product (referee comment 4, T2): the product's net conversion with D_a = 1.66 (the code),
    # and what the physical absorption secant alone, or the full-column result, would make of it.  Pure D_a scaling of the stored
    # longwave factor; the emission-side residual of the masked form is given from the columns (local phys / code against D/1.66).
    try:
        g = json.load(open(_PARENT / "outputs" / "paper2" / "srf_geometry.json"))["per_tg"]
        clear = [c for k, c in out["columns"].items() if "overcast" not in k]
        sec = {}
        for mat in SAI:
            # round 62: the 'code' values are those of the local form (srf_geometry.json '*_local' keys since the product carries the full column)
            lw, net, tpt = g[mat].get("lw_per_tau_local", g[mat]["lw_per_tau"]), g[mat].get("net_per_tau_spectral_local", g[mat]["net_per_tau_spectral"]), g[mat]["tau449_per_tg"]
            sw = net - lw
            e = dict(sw_per_tau=sw, lw_per_tau_code_166=lw, net_per_tau_code_166=net, net_per_tg_code_166=net * tpt)
            for D in (1.83, 1.90):
                lwD = lw * D / 1.66
                e[f"D_{D:g}"] = dict(lw_per_tau=lwD, net_per_tau=sw + lwD, net_per_tg=(sw + lwD) * tpt, change_of_net_magnitude_pct=100.0 * (lwD - lw) / abs(net),
                                     change_of_lw_pct=100.0 * (D / 1.66 - 1.0))
            if clear:
                rc = [c["cases"]["shell20"][mat]["local"] for c in clear]
                e["columns_local_phys190_over_code166"] = dict(median=float(np.median([x["phys_190"] / x["code_166"] for x in rc])), pure_secant_ratio=1.90 / 1.66)
                e["columns_local_phys183_over_code166"] = dict(median=float(np.median([x["phys_183"] / x["code_166"] for x in rc])), pure_secant_ratio=1.83 / 1.66)
                q = [c["cases"]["shell20"][mat]["ratio_local_over_full"]["code_166"] for c in clear]
                lwF = lw / float(np.median(q))
                e["full_column_fdh"] = dict(code_over_full_median=float(np.median(q)), code_over_full_min=min(q), code_over_full_max=max(q),
                                            lw_per_tau=lwF, net_per_tau=sw + lwF, net_per_tg=(sw + lwF) * tpt,
                                            change_of_net_magnitude_pct=100.0 * (lwF - lw) / abs(net),
                                            range_of_change_of_net_magnitude_pct=[100.0 * (lw / max(q) - lw) / abs(net), 100.0 * (lw / min(q) - lw) / abs(net)])
            # three-zone area weighting of the clear columns (|lat| < 30: tropical; 30-60: the two midlatitude columns;
            # > 60: the two subarctic columns), SARF-weighted: sum(w local) / sum(w full).  A coarse stand-in for a global mean.
            cols = out["columns"]; zw = {"tropical": 0.5, "midlatitude summer": 0.183, "midlatitude winter": 0.183,
                                         "subarctic summer": 0.067, "subarctic winter": 0.067}
            if all(k in cols for k in zw):
                for key in ("code_166", "phys_183", "phys_190"):
                    num = sum(w * cols[k]["cases"]["shell20"][mat]["local"][key] for k, w in zw.items())
                    den = sum(w * cols[k]["cases"]["shell20"][mat]["full"]["sarf_toa"] for k, w in zw.items())
                    e.setdefault("zone_weighted_local_over_full", {})[key] = float(num / den)
                q3 = e["zone_weighted_local_over_full"]["code_166"]
                e["zone_weighted_full_column"] = dict(lw_per_tau=lw / q3, net_per_tau=sw + lw / q3, net_per_tg=(sw + lw / q3) * tpt,
                                                      change_of_net_magnitude_pct=100.0 * (lw / q3 - lw) / abs(net), weights=zw)
            sec[mat] = e
        out["secant_and_net"] = sec
    except Exception as ex:
        out["secant_and_net"] = dict(error=str(ex))
    try:
        out["config"] = __import__("paper2_config").record_meta()
    except Exception:
        pass
    OUT_JSON.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {OUT_JSON}")


if __name__ == "__main__":
    main()
