"""paper2_modtran_fixed_angle.py -- the chain against MODTRAN at fixed solar
angle (Paper 2 round 31; the author: "OK, let's do it. We should be able to run
MODTRAN").

The model group's MODTRAN runs behind Fig. 3 of Lederer et al. (2026) were
made per latitude at a set of fixed solar cosines and integrated over the day
afterwards (the model group's MODTRAN run archive, sim_results_inst/just_df/
dayNNN/param_df.csv: case, latitude, cosine, and 'asr' = the TOA absorbed
solar radiation with the layer minus without, W m-2; the columns are those of
rad_ref.nc: the model's T, q, O3 and surface albedo per latitude; 10 Tg of
silica, r = 250 nm, 18-22 km; clear sky).  Those per-angle values were never
used as such: they are a MODTRAN reference at fixed angle for the clear-sky
column of Fig. column_test(a), on 1097 columns of day 91 instead of two
surfaces.  Here the chain is evaluated on every one of them (the adding
kernel, the Eq.-3 bracket, and the exact doubling-adding column on a subset),
with the same layer (Fig.-3 setup of reproduce_lederer_fig3.py), the gray
surface albedo of the column, the Rayleigh column below 20 km and the ozone
column above 20 km of that latitude's profile.

Round 32: the water-vapour and mixed-gas absorption below the layer
(scripts/gas_absorption.py) is in both columns by default, with the model's
water column of the case's latitude (rad_ref.nc q): the exact column darkens
the surface operator per pair of directions, the kernel uses the linear
form; --no-gas gives the pre-round-32 columns (outputs with suffix _nogas).

Writes outputs/paper2/modtran_fixed_angle.json (per-case values and the
ratios binned by cosine and by latitude band) and figures/modtran_fixed_angle.png.
Usage: python scripts/paper2_modtran_fixed_angle.py [--days 91 ...] [--no-exact] [--no-gas]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
sys.path.insert(0, str(_PARENT))
_spec = importlib.util.spec_from_file_location("rl", _THIS.parent / "reproduce_lederer_fig3.py")
rl = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(rl)
srfgeo, ext2alb, specscene = rl.srfgeo, rl.ext2alb, rl.specscene
rx, ak = specscene.rx, specscene.ak
_ca = importlib.util.spec_from_file_location("ca", _THIS.parent / "paper2_column_adding.py")
ca = importlib.util.module_from_spec(_ca); _ca.loader.exec_module(ca)
xsec_ozone_serdyuchenko = specscene.xsec_ozone_serdyuchenko
gasabs = specscene.gasabs

MOD_DIR = _PARENT / "CSVFiles" / "modtran_python_runs"
OUT = _PARENT / "outputs" / "paper2"
Z_LAYER_KM = 20.0
M_AIR = 4.81e-26          # kg per air molecule
G = 9.80665
MU_BINS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.01]
LAT_BANDS = [(0, 15), (15, 35), (35, 55), (55, 75), (75, 91)]


def ozone_above(ds, z_km: float) -> np.ndarray:
    """ozone column above z_km [molecules m-2] per latitude from the model's vmr profile (lev in hPa)."""
    lev = np.asarray(ds["lev"]); o3 = np.asarray(ds["O3"])                        # (lat, lev)
    p_top = 1013.25 * np.exp(-z_km / 8.0)
    # layer bounds at the midpoints between levels, top at 0
    mid = 0.5 * (lev[:-1] + lev[1:]); edges = np.concatenate([[0.0], mid, [1013.25]])
    dp = np.diff(edges) * 100.0                                                    # Pa
    frac = np.clip((p_top - edges[:-1]) / dp * 100.0, 0.0, 1.0)                   # fraction of each slab above z
    return np.sum(o3 * dp[None, :] * frac[None, :], axis=1) / (M_AIR * G)


# --- round 33: the three terms tested against the per-angle MODTRAN columns -------------------------------------
SAP_TAU_CSV = _PARENT / "CSVFiles" / "modtran_layer_tau_sap.csv"
SAP_NODES_UM = [0.2, 0.3, 0.3371, 0.55, 0.6943, 1.06, 1.536, 2.0, 2.25, 2.5, 2.7, 3.0, 3.3923, 3.75, 4.5]
MODTRAN_SUN = Path.home() / "MODTRAN6" / "MODTRAN6.0" / "DATA" / "SUN05med2irradwnNormt.dat"
MODTRAN_SUN_COPY = _PARENT / "external_data" / "solar" / "modtran6_sun05med2_irradiance.dat"


def sap_optics(ens: dict, N_col: float) -> dict:
    """The layer as MODTRAN sees it (round 33).  The aerosol-toolkit file of the model group tabulates the Mie
    optics at the 40 wavelengths of sap_wlens (no node between 337 and 550 nm) and MODTRAN interpolates
    linearly in wavelength between them: k_ext from the realized vertical optical depth of a MODTRAN
    transmittance run with the layer (CSVFiles/modtran_layer_tau_sap.csv, 250-2550 nm; outside that range the
    chain's own values scaled at the edge), the phase function and beta_bar interpolated linearly in wavelength
    between the file's nodes (beta is linear in the phase function)."""
    lam = ens["lam_m"]; out = {k: np.array(v, copy=True) for k, v in ens.items()}
    d = np.loadtxt(SAP_TAU_CSV, delimiter=","); lam_s, tau_s = d[:, 0] * 1e-9, d[:, 1]
    k_true = ens["k_ext"]; k_sap = np.empty_like(k_true)
    inside = (lam >= lam_s.min()) & (lam <= lam_s.max())
    k_sap[inside] = np.interp(lam[inside], lam_s, tau_s) / N_col
    for side, edge in ((lam < lam_s.min(), lam_s.min()), (lam > lam_s.max(), lam_s.max())):
        if side.any():
            k_sap[side] = k_true[side] * (np.interp(edge, lam_s, tau_s) / N_col) / np.interp(edge, lam, k_true)
    out["k_ext"] = k_sap
    nodes = np.array(SAP_NODES_UM) * 1e-6
    P = ens["P_ens"]; P = P if P.shape[0] == len(lam) else P.T
    P_nodes = np.array([[np.interp(x, lam, P[:, t]) for t in range(P.shape[1])] for x in nodes])      # (node, theta)
    bb_nodes = np.interp(nodes, lam, ens["beta_bar"])
    P_sap = np.empty_like(P); bb_sap = np.empty_like(ens["beta_bar"])
    for j, x in enumerate(lam):
        k = int(np.clip(np.searchsorted(nodes, x) - 1, 0, len(nodes) - 2)); f = (x - nodes[k]) / (nodes[k + 1] - nodes[k])
        P_sap[j] = (1.0 - f) * P_nodes[k] + f * P_nodes[k + 1]; bb_sap[j] = (1.0 - f) * bb_nodes[k] + f * bb_nodes[k + 1]
    out["P_ens"] = P_sap; out["beta_bar"] = bb_sap
    return out


def solar_spectrum(lam: np.ndarray, kind: str = "planck") -> np.ndarray:
    """solar weight s_lambda on the chain grid, unit integral: the chain's 6000-K Planck, or MODTRAN's default
    TOA irradiance (Fontenla 'medium2' activity, 1361 W m-2, the file MODTRAN 6 uses with the 5 cm-1 band model),
    band-averaged between the geometric midpoints of the grid so that the trapezoid integral keeps the band energy."""
    if kind == "planck":
        s = ext2alb.planck_B(lam, srfgeo.T_SUN_K)
    elif kind == "modtran":
        src = MODTRAN_SUN if MODTRAN_SUN.exists() else MODTRAN_SUN_COPY
        d = np.loadtxt(src, skiprows=2); nu, E = d[:, 0], d[:, 1]                      # cm-1, W cm-2 / cm-1
        ok = nu > 0; nu, E = nu[ok], E[ok]
        lam_f = (1e-2 / nu)[::-1]; E_lam = (E * nu ** 2)[::-1]                          # per unit wavelength (any constant)
        edges = np.sqrt(lam[:-1] * lam[1:])
        edges = np.concatenate([[lam[0] ** 2 / edges[0]], edges, [lam[-1] ** 2 / edges[-1]]])
        lf = np.geomspace(edges[0], edges[-1], 400001); Ef = np.interp(lf, lam_f, E_lam)
        s = np.array([Ef[(lf >= a) & (lf < b)].mean() for a, b in zip(edges[:-1], edges[1:])])
        if MODTRAN_SUN.exists() and not MODTRAN_SUN_COPY.exists():
            MODTRAN_SUN_COPY.write_text(MODTRAN_SUN.read_text())
    else:
        raise ValueError(kind)
    return s / np.trapezoid(s, lam)


def variant_tag(args) -> str:
    return ("" if not args.no_gas else "_nogas") + ("_sap" if args.sap_optics else "") + \
           ("_planck" if args.solar == "planck" else "") + ("_o3b" if args.o3_below else "") + \
           ("_rab" if args.ray_above else "") + ("_o3m" if args.o3_matrix else "") + \
           ("_notop" if getattr(args, "no_top", False) else "") + \
           (("_kt" + getattr(args, "top_terms", "").replace(",", "")) if getattr(args, "top_terms", "rab,o3m,o3b") != "rab,o3m,o3b" else "") + \
           (f"_l{args.n_lam}" if args.n_lam != srfgeo.N_LAM_GEO else "")


def add_variant_options(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--sap-optics", action="store_true", help="the layer with MODTRAN's wavelength sampling of the aerosol file (round 33)")
    ap.add_argument("--solar", choices=["planck", "modtran"], default="modtran", help="solar weight: MODTRAN's TOA irradiance (the chain's since round 33) or the 6000-K Planck of rounds 1-32")
    ap.add_argument("--no-top", action="store_true", help="the kernel without the above-layer terms of round 33 (the kernel of rounds 25-32)")
    ap.add_argument("--top-terms", default="rab,o3m,o3b", help="which of the above-layer terms the kernel carries (diagnostic): rab, o3m, o3b")
    ap.add_argument("--o3-below", action="store_true", help="ozone below the layer as a slab under it, darkening the reflection from below (round 33)")
    ap.add_argument("--ray-above", action="store_true", help="exact column: the Rayleigh column above the layer as a slab over the layer (round 33)")
    ap.add_argument("--o3-matrix", action="store_true", help="exact column: the ozone above the layer per pair of directions on the layer-plus-scene stack "
                                                             "instead of the (1/mu0 + 2) factor (round 33)")
    ap.add_argument("--n-lam", type=int, default=srfgeo.N_LAM_GEO, help="wavelength nodes of the chain's spectral grid (default: the chain's)")


def set_spectral_grid(n_lam: int) -> str:
    """the chain's spectral grid is a module constant of analyze_srf_geometry; returns the kernel/cache suffix."""
    srfgeo.N_LAM_GEO = int(n_lam)
    return f"_l{n_lam}" if n_lam != 36 else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, nargs="*", default=[91])
    ap.add_argument("--no-exact", action="store_true")
    ap.add_argument("--no-gas", action="store_true", help="without the gas absorption below the layer (round 32)")
    add_variant_options(ap)
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()
    gas = not args.no_gas; tag = variant_tag(args)
    import netCDF4 as nc
    import pandas as pd
    t0 = time.time()
    ds = nc.Dataset(MOD_DIR / "rad_ref.nc")
    lat_ref = ds.variables["lat"][:].filled(np.nan); alb_ref = ds.variables["albedo"][:].filled(np.nan)
    dsd = {"lev": ds.variables["lev"][:].filled(np.nan), "O3": ds.variables["O3"][:].filled(0.0)}
    S0_model = float(ds.variables["S0"][:]) if "S0" in ds.variables else np.nan
    q_ref = ds.variables["q"][:].filled(0.0)                                       # (lat, lev) kg/kg
    ds.close()
    n_o3 = ozone_above(dsd, Z_LAYER_KM)                                            # (lat,)
    n_o3_below = ozone_above(dsd, 0.0) - n_o3 if args.o3_below else np.zeros_like(n_o3)
    # the water column per latitude [g cm-2] (layer edges at the midpoints between levels, as ozone_above)
    lev = dsd["lev"]; mid = 0.5 * (lev[:-1] + lev[1:]); edges = np.concatenate([[0.0], mid, [1013.25]]) * 100.0
    W_ref = (q_ref * np.diff(edges)[None, :]).sum(axis=1) / 9.80665 / 10.0        # (lat,)

    lsuf = set_spectral_grid(args.n_lam)
    ens = srfgeo.ensemble_phase("silica", rl.R_PART_NM, rl.SIGMA)
    lam = ens["lam_m"]
    m_p = rl.RHO * (4.0 / 3.0) * np.pi * (rl.R_PART_NM * 1e-9) ** 3
    N_col = (rl.M_TOT_TG * 1e9 / rl.A_EARTH) / m_p
    ktag = f"valsrf_r{rl.R_PART_NM:.0f}_s{rl.SIGMA:.2f}{lsuf}"
    if args.sap_optics:
        ens = sap_optics(ens, N_col); ktag = f"valsrf_sap_r{rl.R_PART_NM:.0f}_s{rl.SIGMA:.2f}{lsuf}"
    K = ak.Kernel(ens, ktag)                                                        # the kernel without the above-layer terms (Eq.-3 bracket, tables)
    s_l = solar_spectrum(lam, args.solar)
    _kernels = {}

    def kernel_for(n_ab_du: float, n_below_du: float):
        """the operational kernel (round 33: with the column above the layer and the ozone below it, built per
        10-DU bin of the column's ozone) or, with --no-top, the kernel of rounds 25-32."""
        if args.no_top:
            return K
        key = (int(round(n_ab_du / 10.0)), int(round(n_below_du / 10.0)))
        if key not in _kernels:
            n_ab_q, n_be_q = key[0] * 10.0 * specscene.DU_M2, key[1] * 10.0 * specscene.DU_M2
            terms = set(args.top_terms.split(","))
            top = ak.above_layer_top(lam, tau_ra_ if "rab" in terms else 0.0 * tau_ra_, sig_o3_ * n_ab_q if "o3m" in terms else 0.0 * sig_o3_,
                                     sig_o3_ * n_be_q if "o3b" in terms else 0.0 * sig_o3_)
            _kernels[key] = ak.Kernel(ens, ktag, top=top)
        return _kernels[key]
    tau = N_col * ens["k_ext"]; omega = ens["omega"]; bbar = ens["beta_bar"]
    tau449 = float(np.interp(ext2alb.ANCHOR_NM * 1e-9, lam, tau))
    cache = ext2alb.CACHE_DIR / (f"valsrf_beta_mu_r{rl.R_PART_NM:.0f}_s{rl.SIGMA:.2f}{lsuf}.npz" if not args.sap_optics
                                 else f"valsrf_beta_mu_sap_r{rl.R_PART_NM:.0f}_s{rl.SIGMA:.2f}{lsuf}.npz")
    if cache.exists():
        beta_mu = np.load(cache)["beta_mu"]                                             # (mu grid, lam)
    else:
        beta_mu = srfgeo.beta_of_mu0(ens); np.savez_compressed(cache, beta_mu=beta_mu)
    f_below = 1.0 - np.exp(-Z_LAYER_KM / specscene.H_RAYLEIGH_KM)
    tau_rb = specscene.rayleigh_tau(lam) * f_below
    tau_ra = specscene.rayleigh_tau(lam) * (1.0 - f_below)                       # the Rayleigh column above the layer
    sig_o3 = np.nan_to_num(xsec_ozone_serdyuchenko(lam), nan=0.0)
    tau_ra_, sig_o3_ = tau_ra, sig_o3                                            # for kernel_for (defined above)
    n_o3_below_all = ozone_above(dsd, 0.0) - n_o3                                  # the ozone below the layer, every latitude
    S0 = rl.S0
    print(f"layer: N_col {N_col:.3e} m-2, tau449 {tau449:.4f}; S0 chain {S0}, model {S0_model}; gas absorption {'on' if gas else 'off'}"
          + (f" (water column {W_ref.min():.2f}-{W_ref.max():.2f} g/cm2)" if gas else "")
          + f"; layer optics {'MODTRAN SAP grid' if args.sap_optics else 'chain Mie'}; solar {args.solar}; ozone below the layer {'on' if args.o3_below else 'off'}; tag '{tag}'")
    G = gasabs.GasTable(lam, s_l) if gas else None

    def f_sat(u):
        u = np.clip(u, 1e-12, None); return -np.expm1(-u) / u

    mu, w = ca.gauss01(ca.N_MU); flux_w = 2.0 * w * mu
    P_ray = rx._phase_m0(mu, mu)
    P_ens = ens["P_ens"]; theta = ens["theta"]
    if P_ens.shape[0] != len(lam):
        P_ens = P_ens.T
    layer_ops = None

    _Dm_cache = {}

    path_ij = 1.0 / mu[:, None] + 1.0 / mu[None, :]                                # two-way slant path between quadrature directions

    ray_above_ops = [ca.layer_by_doubling(tau_ra[j], 1.0, P_ray, P_ray, mu, w) for j in range(len(lam))] if args.ray_above else None

    def exact_forcing(mu0, a_s, t_o3, W_col=0.0, n_below=0.0, n_ab=0.0):
        nonlocal layer_ops
        if layer_ops is None:                                                      # the layer's operators per lambda (once)
            layer_ops = []
            for j in range(len(lam)):
                Pr = ca.phase_m0(P_ens[j], theta, mu, True); Pt = ca.phase_m0(P_ens[j], theta, mu, False)
                layer_ops.append(ca.layer_by_doubling(tau[j], omega[j], Pr, Pt, mu, w))
        Dm = None
        if gas:
            key = round(float(W_col), 3)
            if key not in _Dm_cache:
                _Dm_cache[key] = G.darkening_matrix(mu, key, 1.0)                 # (lam, i, j)
            Dm = _Dm_cache[key]
        Id = np.eye(len(mu)); dR = np.zeros(len(lam))
        for j in range(len(lam)):
            r_a, t_a = layer_ops[j]
            r_R, t_R = ca.layer_by_doubling(tau_rb[j], 1.0, P_ray, P_ray, mu, w)
            r_s = a_s * np.ones((len(mu), 1)) @ flux_w[None, :]
            if Dm is not None:
                r_s = r_s * Dm[j]
            Q = np.linalg.inv(Id - r_s @ r_R); r_sc = r_R + t_R @ Q @ r_s @ t_R
            if n_below > 0.0:                                                      # round 33: ozone below the layer as a slab under it
                r_sc = r_sc * np.exp(-sig_o3[j] * n_below * path_ij)
            Q = np.linalg.inv(Id - r_sc @ r_a); r_tot = r_a + t_a @ Q @ r_sc @ t_a
            if args.o3_matrix:                                                     # round 33: the ozone above the layer per pair of directions
                D_ab = np.exp(-sig_o3[j] * n_ab * path_ij); r_tot = r_tot * D_ab; r_sc = r_sc * D_ab
            if ray_above_ops is not None:                                          # round 33: the Rayleigh column above the layer as a slab over it
                r_ab, t_ab = ray_above_ops[j]
                Q = np.linalg.inv(Id - r_tot @ r_ab); r_tot = r_ab + t_ab @ Q @ r_tot @ t_ab
                Q = np.linalg.inv(Id - r_sc @ r_ab); r_sc = r_ab + t_ab @ Q @ r_sc @ t_ab
            dR[j] = np.interp(mu0, mu, flux_w @ r_tot / flux_w) - np.interp(mu0, mu, flux_w @ r_sc / flux_w)
        return -S0 * mu0 * np.trapezoid(s_l * (np.ones(len(lam)) if args.o3_matrix else t_o3) * dR, lam)

    rows = []
    for day in args.days:
        df = pd.read_csv(MOD_DIR / "sim_results_inst" / "just_df" / f"day{day:03d}" / "param_df.csv")
        lat_c = df["lat"].values; mu0_c = df["coszen"].values; asr_c = df["asr"].values
        il = np.array([int(np.argmin(np.abs(lat_ref - x))) for x in lat_c])
        a_s = alb_ref[il]; n_ab = n_o3[il]
        t_o3 = np.exp(-sig_o3[None, :] * n_ab[:, None] * (1.0 / mu0_c[:, None] + 2.0))    # (case, lam): the (1/mu0 + 2) form of rounds 11-32
        # the adding kernel on the Rayleigh column over the gray surface (round 33: with the column above the layer and the
        # ozone below it inside the kernel, the beam attenuated to the layer by K.t_down; the ozone per 10-DU bin of the column)
        Ks = [kernel_for(float(n_ab[i] / specscene.DU_M2), float(n_o3_below_all[il][i] / specscene.DU_M2)) for i in range(len(mu0_c))]
        dR = np.array([Kc.delta_R(np.array([m]), tau_rb, np.full(len(lam), a))[0] for Kc, m, a in zip(Ks, mu0_c, a_s)])  # (case, lam)
        t_k = t_o3 if args.no_top else np.array([Kc.t_down(np.array([m]))[0] for Kc, m in zip(Ks, mu0_c)])
        if not args.no_top and "o3m" not in set(args.top_terms.split(",")):
            t_k = t_k * t_o3                                                          # the ozone above in the old form when the kernel's top has none
        if gas or (args.o3_below and args.no_top):
            # round 32: dR_gas = dR_black + D (dR - dR_black) with the water column of the case's latitude;
            # the ozone below the layer in the linear form only for the kernel without the above-layer terms
            dR0 = np.array([Kc.delta_R(np.array([m]), tau_rb, np.zeros(len(lam)))[0] for Kc, m in zip(Ks, mu0_c)])
            D = np.array([G.darkening(m, Wc, 1.0) for m, Wc in zip(mu0_c, W_ref[il])]) if gas else np.ones((len(mu0_c), len(lam)))
            if args.o3_below and args.no_top:
                D = D * np.exp(-sig_o3[None, :] * n_o3_below[il][:, None] * (1.0 / mu0_c[:, None] + gasabs.D_DIFFUSE))
            dR = dR0 + D * (dR - dR0)
        B = np.array([np.interp(m, srfgeo.MU0_GRID, beta_mu[:, j]) for m in mu0_c for j in range(len(lam))]).reshape(len(mu0_c), len(lam))
        u = tau[None, :] * omega[None, :] * B / mu0_c[:, None]
        F_k = -S0 * mu0_c * np.trapezoid(s_l[None, :] * tau[None, :] * t_k * dR * f_sat(u), lam, axis=1)
        # the Eq.-3 bracket on the same scene (Lambertian-albedo form)
        r_pl = rx.plane_albedo(mu0_c[:, None], tau_rb[None, :]); rbar = rx.spherical_albedo(tau_rb)
        A = r_pl + a_s[:, None] * (1.0 - r_pl) * (1.0 - rbar[None, :]) / (1.0 - a_s[:, None] * rbar[None, :])
        bracket = (1.0 - A) * (B - 2.0 * A * bbar[None, :] * mu0_c[:, None])
        F_e = -S0 * np.trapezoid(s_l[None, :] * omega[None, :] * tau[None, :] * t_o3 * bracket * f_sat(u), lam, axis=1)
        F_x = np.full(len(mu0_c), np.nan)
        if not args.no_exact:
            sub = list(range(len(mu0_c)))                                             # all columns (a second per day)
            print(f"  day {day}: {len(mu0_c)} cases, exact column on {len(sub)} ({time.time() - t0:.0f} s)", flush=True)
            for i in sub:
                F_x[i] = exact_forcing(float(mu0_c[i]), float(a_s[i]), t_o3[i], float(W_ref[il][i]) if gas else 0.0, float(n_o3_below[il][i]), float(n_ab[i]))
        for i in range(len(mu0_c)):
            rows.append(dict(day=day, lat=float(lat_c[i]), mu0=float(mu0_c[i]), a_s=float(a_s[i]), o3_above_DU=float(n_ab[i] / specscene.DU_M2),
                             modtran=float(asr_c[i]), kernel=float(F_k[i]), eq3=float(F_e[i]), exact=(None if np.isnan(F_x[i]) else float(F_x[i]))))
        print(f"  day {day} done ({time.time() - t0:.0f} s)", flush=True)

    mu0 = np.array([r["mu0"] for r in rows]); lat = np.array([r["lat"] for r in rows])
    mod = np.array([r["modtran"] for r in rows]); ker = np.array([r["kernel"] for r in rows]); eq3 = np.array([r["eq3"] for r in rows])
    exa = np.array([np.nan if r["exact"] is None else r["exact"] for r in rows])
    ok = mod < -0.05

    def stats(x, sel):
        v = x[sel]; v = v[np.isfinite(v)]
        return dict(n=int(v.size), median=float(np.median(v)), p10=float(np.percentile(v, 10)), p90=float(np.percentile(v, 90))) if v.size else None
    rec = dict(note="chain / MODTRAN at fixed solar angle on the per-latitude columns of the model group's MODTRAN runs "
                    "(day of year, latitude, cosine; 'asr' = TOA dASR with the layer, W m-2); kernel = adding kernel on the "
                    "Rayleigh column over the column's gray surface albedo with the ozone column above 20 km, eq3 = the "
                    "Lambertian-albedo bracket on the same scene, exact = doubling-adding column (subset); ratios on cases "
                    "with |dASR| > 0.05 W m-2",
               setup=dict(M_Tg=rl.M_TOT_TG, r_nm=rl.R_PART_NM, sigma=rl.SIGMA, tau449=tau449, z_layer_km=Z_LAYER_KM, S0_chain=S0, S0_model=S0_model,
                          days=args.days, n_cases=len(rows), gas=gas, sap_optics=bool(args.sap_optics), solar=args.solar, o3_below=bool(args.o3_below),
                          ray_above=bool(args.ray_above), o3_matrix=bool(args.o3_matrix), kernel_top=not args.no_top),
               by_mu0={}, by_lat_band={}, all=dict(kernel=stats(ker / mod, ok), eq3=stats(eq3 / mod, ok), exact=stats(exa / mod, ok)),
               cases=rows)
    for lo, hi in zip(MU_BINS[:-1], MU_BINS[1:]):
        sel = ok & (mu0 >= lo) & (mu0 < hi)
        rec["by_mu0"][f"{lo:.1f}-{min(hi, 1.0):.1f}"] = dict(kernel=stats(ker / mod, sel), eq3=stats(eq3 / mod, sel), exact=stats(exa / mod, sel))
    for lo, hi in LAT_BANDS:
        sel = ok & (np.abs(lat) >= lo) & (np.abs(lat) < hi)
        rec["by_lat_band"][f"{lo}-{hi}"] = dict(kernel=stats(ker / mod, sel), eq3=stats(eq3 / mod, sel), exact=stats(exa / mod, sel))
    with open(OUT / f"modtran_fixed_angle{tag}.json", "w") as fh:
        rec["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
        json.dump(rec, fh, indent=1)
    print("all cases: kernel/MODTRAN", rec["all"]["kernel"], "\n           eq3/MODTRAN", rec["all"]["eq3"], "\n           exact/MODTRAN", rec["all"]["exact"])
    for k, v in rec["by_mu0"].items():
        print(f"  mu0 {k}: kernel {v['kernel']['median']:.3f} ({v['kernel']['p10']:.2f}-{v['kernel']['p90']:.2f}, n={v['kernel']['n']})  eq3 {v['eq3']['median']:.3f}"
              + (f"  exact {v['exact']['median']:.3f} (n={v['exact']['n']})" if v["exact"] else ""))

    if args.no_figure:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.3 / 2.54 * 1.6, 8.3 / 2.54 * 1.2))
    day0 = np.array([r["day"] for r in rows]) == args.days[0]
    ok = ok & day0
    sc = ax.scatter(mu0[ok], (ker / mod)[ok], c=np.abs(lat[ok]), s=6, cmap="viridis", label="chain, adding kernel")
    ax.scatter(mu0[ok], (eq3 / mod)[ok], s=4, color="0.6", marker="x", label="chain, Eq. (3) bracket")
    okx = ok & np.isfinite(exa)
    ax.scatter(mu0[okx], (exa / mod)[okx], s=5, color="k", marker=".", label="exact doubling--adding column")
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set_xlabel(r"$\mu_0$"); ax.set_ylabel("chain / MODTRAN"); ax.set_ylim(0.3, 2.2)
    ax.set_title(f"clear sky, {int(np.sum(np.array([r['day'] for r in rows]) == args.days[0]))} MODTRAN columns of day {args.days[0]} (10 Tg silica)", fontsize=10)
    fig.colorbar(sc, ax=ax, label="|latitude| [deg]")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(_PARENT / "figures" / f"modtran_fixed_angle{tag}.png", dpi=200)
    print(f"saved -> figures/modtran_fixed_angle{tag}.png ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
