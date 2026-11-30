"""paper2_modtran_cloudy_compare.py -- the chain against MODTRAN 6 at fixed solar
angle over a water cloud (Paper 2 round 32; the author: run MODTRAN ourselves with
the Stardust license).

MODTRAN 6.0.3 (a licensed installation, ~/MODTRAN6) ran the 100 cases of
outputs/paper2/modtran_cloudy_request (scripts/paper2_modtran_cloudy_request.py):
the equatorial column of the model's reference state, a gray surface of albedo
0.1 or 0.3, the MODTRAN stratus water cloud (base 2 km, thickness 1 km) scaled
to a 550-nm optical depth of 0, 1, 2, 5 or 20, solar zenith cosines 0.1-1.0,
with and without the Fig.-3 silica layer (10 Tg, r = 250 nm, 18-22 km; the
aerosol toolkit of MODTRAN on the model group's house silica index, as in
the model group's MODTRAN run archive).  Per case the TOA scattered-solar
flux up of the 'INTEGRATED COOLING RATES AND VERTICAL FLUXES' table of TAPE6
gives the scene albedo (no layer) and the forcing (-[up with - up without]).

The chain side on the same cases: the exact doubling-adding column (silica
layer at 20 km over Rayleigh over a conservative HG cloud of asymmetry g over
Rayleigh over the Lambertian surface, ozone above the layer as in
paper2_modtran_fixed_angle.py), the operational kernel with its scattering
cloud at the true tau_c (adding_kernel.delta_R_cloud), and the kernel with
tau_c solved to the scene albedo as the product solves it (to MODTRAN's
albedo, and to the exact column's).  Clear-sky rows (tau_c = 0) repeat the
Fig.-9a column on this atmosphere.

Inputs: outputs/paper2/modtran_cloudy_runs/{nolayer,layer}/*.tp6 (the
MODTRAN outputs; the inputs, SAP file and logs are kept alongside).
Writes outputs/paper2/modtran_cloudy.json and figures/modtran_cloudy.png.
--gas (round 32): water-vapour and mixed-gas absorption below the layer in
both chain columns (scripts/gas_absorption.py): in the exact column the
surface and the cloud-plus-below operators are darkened by the two-way
band transmittance of the path (per pair of quadrature directions), in the
kernel by the linear form dR_black + D (dR - dR_black); the water column is
that of the equatorial profile of the request (full column for the surface,
the part above the cloud for the cloud).  Outputs get the suffix _gas.
Usage: python scripts/paper2_modtran_cloudy_compare.py [--runs DIR] [--gas] [--cloud-z-km 2.5] [--g 0.85] [--no-figure]
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
sys.path.insert(0, str(_PARENT))
_fa = importlib.util.spec_from_file_location("fa", _THIS.parent / "paper2_modtran_fixed_angle.py")
fa = importlib.util.module_from_spec(_fa); _fa.loader.exec_module(fa)
rl, srfgeo, ext2alb, specscene, rx, ak, ca = fa.rl, fa.srfgeo, fa.ext2alb, fa.specscene, fa.rx, fa.ak, fa.ca
_gs = importlib.util.spec_from_file_location("gasabs", _THIS.parent / "gas_absorption.py")
gasabs = importlib.util.module_from_spec(_gs); _gs.loader.exec_module(gasabs)
REQUEST = _PARENT / "outputs" / "paper2" / "modtran_cloudy_request" / "input_sw_cloudy.json"

RUNS = _PARENT / "outputs" / "paper2" / "modtran_cloudy_runs"
OUT = _PARENT / "outputs" / "paper2"
FIG = _PARENT / "figures"
HDR = "INTEGRATED COOLING RATES AND VERTICAL FLUXES"


def parse_tp6_toa(fn: str) -> dict:
    """TOA row of the flux table: direct solar incident, scattered-solar flux up, thermal flux up [W m-2]."""
    L = open(fn).read().splitlines()
    k = [i for i, l in enumerate(L) if HDR in l][0]
    rows = []
    for l in L[k + 5:]:
        s = l.split()
        if len(s) < 9:
            break
        v = [float(x) for x in s]
        if len(v) == 10:
            v = v[1:]
        rows.append(v)
    alt, p, c1, c2, updndir, th_up, th_dn, sol_up, sol_dn = rows[-1]
    direct = th_up + sol_up - th_dn - sol_dn - updndir
    return dict(alt_km=alt, direct=direct, solar_up=sol_up, thermal_up=th_up)


def read_runs(runs: Path) -> dict:
    """{(alb, tau_c, zen): dict(direct, up_nolayer, up_layer, albedo, forcing)}"""
    rec = {}
    for sub, key in (("nolayer", "up_nolayer"), ("layer", "up_layer")):
        for fn in glob.glob(str(runs / sub / "*.tp6")):
            m = re.search(r"ALB(\d+)_TAUC([\d.]+)_ZNTH(\d+)", fn)
            k = (int(m.group(1)) / 100, float(m.group(2)), int(m.group(3)))
            t = parse_tp6_toa(fn)
            d = rec.setdefault(k, dict(direct=t["direct"]))
            d[key] = t["solar_up"]
    for k, d in rec.items():
        d["albedo"] = d["up_nolayer"] / d["direct"]
        d["forcing"] = -(d["up_layer"] - d["up_nolayer"])
        d["mu0"] = float(np.cos(np.radians(k[2]))) if k[2] != 0 else 1.0
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RUNS))
    ap.add_argument("--cloud-z-km", type=float, default=2.5, help="height of the cloud slab in the chain's column (MODTRAN cloud 2-3 km)")
    ap.add_argument("--g", type=float, default=0.85, help="HG asymmetry of the exact column's cloud (the kernel's tables use 0.85)")
    ap.add_argument("--no-figure", action="store_true")
    ap.add_argument("--no-gas", action="store_true", help="without the gas absorption below the layer (the pre-round-32 columns)")
    ap.add_argument("--no-top", action="store_true", help="the kernel without the above-layer column terms of round 33 (the kernel of rounds 25-32, Planck weight)")
    ap.add_argument("--tag", default=None, help="output suffix (default: '' ; '_nogas' with --no-gas)")
    args = ap.parse_args()
    args.gas = not args.no_gas
    tag = args.tag if args.tag is not None else ("" if args.gas else "_nogas")
    t0 = time.time()
    mod = read_runs(Path(args.runs))
    albs = sorted({k[0] for k in mod}); taucs = sorted({k[1] for k in mod}); zens = sorted({k[2] for k in mod}, reverse=True)
    mu0s = [1.0 if z == 0 else float(np.cos(np.radians(z))) for z in zens]
    # the nominal cosines of the request (0.1, 0.3, 0.5, 0.7, 1.0) from the rounded zenith angles of the file names
    mu0s = [float(round(m, 1)) for m in mu0s]
    print(f"MODTRAN cases: albedos {albs}, tau_c {taucs}, mu0 {mu0s}")

    import netCDF4 as nc
    ds = nc.Dataset(fa.MOD_DIR / "rad_ref.nc")
    lat_ref = ds.variables["lat"][:].filled(np.nan)
    dsd = {"lev": ds.variables["lev"][:].filled(np.nan), "O3": ds.variables["O3"][:].filled(0.0)}
    ds.close()
    i0 = int(np.argmin(np.abs(lat_ref)))
    n_o3 = float(fa.ozone_above(dsd, fa.Z_LAYER_KM)[i0])
    n_o3_below = float(fa.ozone_above(dsd, 0.0)[i0]) - n_o3

    ens = srfgeo.ensemble_phase("silica", rl.R_PART_NM, rl.SIGMA)
    lam = ens["lam_m"]
    if args.no_top:
        K = ak.Kernel(ens, f"valsrf_r{rl.R_PART_NM:.0f}_s{rl.SIGMA:.2f}")
    else:                                                                  # round 33: the column above the layer and the ozone below it in the kernel
        _sig = np.nan_to_num(fa.xsec_ozone_serdyuchenko(lam), nan=0.0)
        _tau_ra = specscene.rayleigh_tau(lam) * np.exp(-fa.Z_LAYER_KM / specscene.H_RAYLEIGH_KM)
        K = ak.Kernel(ens, f"valsrf_r{rl.R_PART_NM:.0f}_s{rl.SIGMA:.2f}", top=ak.above_layer_top(lam, _tau_ra, _sig * n_o3, _sig * n_o3_below))
    lam = ens["lam_m"]
    s_l = fa.solar_spectrum(lam, "planck" if args.no_top else "modtran")       # round 33: the chain's measured solar weight
    m_p = rl.RHO * (4.0 / 3.0) * np.pi * (rl.R_PART_NM * 1e-9) ** 3
    N_col = (rl.M_TOT_TG * 1e9 / rl.A_EARTH) / m_p
    tau = N_col * ens["k_ext"]; omega = ens["omega"]
    tau449 = float(np.interp(ext2alb.ANCHOR_NM * 1e-9, lam, tau))
    cache = ext2alb.CACHE_DIR / f"valsrf_beta_mu_r{rl.R_PART_NM:.0f}_s{rl.SIGMA:.2f}.npz"
    beta_mu = np.load(cache)["beta_mu"] if cache.exists() else srfgeo.beta_of_mu0(ens)
    f_below = 1.0 - np.exp(-fa.Z_LAYER_KM / specscene.H_RAYLEIGH_KM)
    tau_rb = specscene.rayleigh_tau(lam) * f_below
    frac_above = (np.exp(-args.cloud_z_km / specscene.H_RAYLEIGH_KM) - np.exp(-fa.Z_LAYER_KM / specscene.H_RAYLEIGH_KM)) / f_below
    sig_o3 = np.nan_to_num(fa.xsec_ozone_serdyuchenko(lam), nan=0.0)
    S0 = rl.S0
    print(f"layer: N_col {N_col:.3e} m-2, tau449 {tau449:.4f}; ozone above {fa.Z_LAYER_KM} km {n_o3 / specscene.DU_M2:.1f} DU; "
          f"Rayleigh fraction above the cloud {frac_above:.3f}; S0 {S0}")
    # round 32: the water column of the request's profile (ppmv H2O on the pressure grid), full and above the cloud
    G = W_col = W_above = p_frac = None
    if args.gas:
        prof = {p["TYPE"]: np.array(p["PROFILE"], float) for p in json.load(open(REQUEST))["MODTRAN"][0]["MODTRANINPUT"]["ATMOSPHERE"]["PROFILES"]}
        z_km, p_hpa, h2o_ppmv = prof["PROF_ALTITUDE"], prof["PROF_PRESSURE"], prof["PROF_H2O"]
        q = h2o_ppmv * 1e-6 * 18.015 / 28.96                                            # mass mixing ratio
        order = np.argsort(p_hpa); p_s, q_s, z_s = p_hpa[order] * 100.0, q[order], z_km[order]
        W_col = float(np.trapezoid(q_s, p_s) / 9.80665 / 10.0)
        p_c = float(np.interp(args.cloud_z_km, z_km[np.argsort(z_km)], p_hpa[np.argsort(z_km)])) * 100.0
        sel = p_s <= p_c
        W_above = float(np.trapezoid(q_s[sel], p_s[sel]) / 9.80665 / 10.0)
        p_frac = p_c / (p_s[-1])
        G = gasabs.GasTable(lam, s_l)
        print(f"gas absorption on: water column {W_col:.2f} g/cm2, above the cloud ({args.cloud_z_km} km, {p_c / 100:.0f} hPa) {W_above:.2f} g/cm2")

    def t_o3(mu0):
        return np.exp(-sig_o3 * n_o3 * (1.0 / mu0 + 2.0))

    def t_k(mu0):                                                           # the kernel's outer ozone factor: none with the above-layer terms inside the kernel
        return 1.0 if K.top is not None else t_o3(mu0)

    def f_sat(u):
        u = np.clip(u, 1e-12, None); return -np.expm1(-u) / u

    def beta(mu0):
        return np.array([np.interp(mu0, srfgeo.MU0_GRID, beta_mu[:, j]) for j in range(len(lam))])

    mu, w = ca.gauss01(ca.N_MU); flux_w = 2.0 * w * mu; Id = np.eye(len(mu))
    P_ray = rx._phase_m0(mu, mu)
    P_ens = ens["P_ens"]; theta = ens["theta"]
    if P_ens.shape[0] != len(lam):
        P_ens = P_ens.T
    print("  layer operators ...", flush=True)
    layer_ops = []
    for j in range(len(lam)):
        Pr = ca.phase_m0(P_ens[j], theta, mu, True); Pt = ca.phase_m0(P_ens[j], theta, mu, False)
        layer_ops.append(ca.layer_by_doubling(tau[j], omega[j], Pr, Pt, mu, w))
    ray_ab = [ca.layer_by_doubling(tau_rb[j] * frac_above, 1.0, P_ray, P_ray, mu, w) for j in range(len(lam))]
    ray_be = [ca.layer_by_doubling(tau_rb[j] * (1.0 - frac_above), 1.0, P_ray, P_ray, mu, w) for j in range(len(lam))]
    ray_all = [ca.layer_by_doubling(tau_rb[j], 1.0, P_ray, P_ray, mu, w) for j in range(len(lam))]
    th_c = np.linspace(0.0, np.pi, 4001)
    P_hg_r = ca.phase_m0(ca.hg_phase(th_c, args.g), th_c, mu, True); P_hg_t = ca.phase_m0(ca.hg_phase(th_c, args.g), th_c, mu, False)
    cloud_ops = {tc: ca.layer_by_doubling(tc, 1.0, P_hg_r, P_hg_t, mu, w) for tc in taucs if tc > 0}
    # round 33b: the complete above-layer column in the exact column (as the kernel carries it): the Rayleigh slab above the
    # layer, the ozone above per pair of directions, the ozone below the layer
    path_ij = 1.0 / mu[:, None] + 1.0 / mu[None, :]
    tau_ra = specscene.rayleigh_tau(lam) * (1.0 - f_below)
    ray_top = [ca.layer_by_doubling(tau_ra[j], 1.0, P_ray, P_ray, mu, w) for j in range(len(lam))]

    Dm_s = G.darkening_matrix(mu, W_col, 1.0) if args.gas else None                   # (lam, i, j) two-way transmittance
    Dm_c = G.darkening_matrix(mu, W_above, p_frac) if args.gas else None

    def exact(mu0s_, a_s, tau_c):
        """exact column: per mu0 the forcing [W m-2] and the broadband scene albedo (solar-weighted, with the ozone column)."""
        r_s0 = a_s * np.ones((len(mu), 1)) @ flux_w[None, :]
        dR = np.zeros((len(mu0s_), len(lam))); A = np.zeros_like(dR)
        for j in range(len(lam)):
            r_a, t_a = layer_ops[j]
            r_s = r_s0 if Dm_s is None else r_s0 * Dm_s[j]
            if tau_c > 0:
                r_ab, t_ab = ray_ab[j]; r_be, t_be = ray_be[j]; r_c, t_c = cloud_ops[tau_c]
                Q = np.linalg.inv(Id - r_s @ r_be); r_bs = r_be + t_be @ Q @ r_s @ t_be
                Q = np.linalg.inv(Id - r_bs @ r_c); r_cbs = r_c + t_c @ Q @ r_bs @ t_c
                if Dm_c is not None:
                    r_cbs = r_cbs * Dm_c[j]
                Q = np.linalg.inv(Id - r_cbs @ r_ab); r_scene = r_ab + t_ab @ Q @ r_cbs @ t_ab
            else:
                r_R, t_R = ray_all[j]
                Q = np.linalg.inv(Id - r_s @ r_R); r_scene = r_R + t_R @ Q @ r_s @ t_R
            if n_o3_below > 0.0:                                               # round 33b: the ozone below the layer darkens the scene
                r_scene = r_scene * np.exp(-sig_o3[j] * n_o3_below * path_ij)
            Q = np.linalg.inv(Id - r_scene @ r_a); r_tot = r_a + t_a @ Q @ r_scene @ t_a
            A_sc = flux_w @ r_scene / flux_w                                    # the scene albedo for the solve: the product's ozone convention
            D_ab = np.exp(-sig_o3[j] * n_o3 * path_ij); r_tot = r_tot * D_ab; r_scene = r_scene * D_ab   # ozone above per pair of directions
            r_t, t_t = ray_top[j]                                               # the Rayleigh column above the layer as a slab over it
            Q = np.linalg.inv(Id - r_tot @ r_t); r_tot = r_t + t_t @ Q @ r_tot @ t_t
            Q = np.linalg.inv(Id - r_scene @ r_t); r_scene = r_t + t_t @ Q @ r_scene @ t_t
            pw, p0 = flux_w @ r_tot / flux_w, flux_w @ r_scene / flux_w
            for i, m0 in enumerate(mu0s_):
                dR[i, j] = np.interp(m0, mu, pw) - np.interp(m0, mu, p0); A[i, j] = np.interp(m0, mu, A_sc)
        F = [float(-S0 * m0 * np.trapezoid(s_l * dR[i], lam)) for i, m0 in enumerate(mu0s_)]
        Ab = [float(np.trapezoid(s_l * t_o3(m0) * A[i], lam)) for i, m0 in enumerate(mu0s_)]
        return F, Ab

    a_lam = lambda a_s: np.full((1, len(lam)), a_s)

    def gas_mix(mu0, tau_c, x, x_black):
        """linear form of the kernel with gas absorption: black stack + D (stack - black stack)."""
        if not args.gas:
            return x
        D = G.darkening(mu0, W_above, p_frac) if tau_c > 0 else G.darkening(mu0, W_col, 1.0)
        return x_black + D * (x - x_black)

    def kernel_F(mu0, a_s, tau_c):
        """the operational chain: adding kernel with the scattering cloud (tau_c > 0) or on the Rayleigh column (tau_c = 0)."""
        if tau_c > 0:
            dR = K.delta_R_cloud(np.array([mu0]), tau_c, tau_rb[None, :], frac_above, a_lam(a_s))[0, 0]
            dR0 = K.delta_R(np.array([mu0]), tau_rb * frac_above, np.zeros(len(lam)))[0] if args.gas else None
        else:
            dR = K.delta_R(np.array([mu0]), tau_rb, np.full(len(lam), a_s))[0]
            dR0 = K.delta_R(np.array([mu0]), tau_rb, np.zeros(len(lam)))[0] if args.gas else None
        dR = gas_mix(mu0, tau_c, dR, dR0)
        u = tau * omega * beta(mu0) / mu0
        return float(-S0 * mu0 * np.trapezoid(s_l * tau * t_k(mu0) * dR * f_sat(u), lam))

    def kernel_A(mu0, a_s, tau_c):
        if tau_c > 0:
            A = K.cloud_albedo(np.array([mu0]), tau_c, tau_rb[None, :], frac_above, a_lam(a_s))[0, 0]
            A0 = K.delta_R(np.array([mu0]), tau_rb * frac_above, np.zeros(len(lam)), parts=True)["A_scene"][0] if args.gas else None
        else:
            A = K.delta_R(np.array([mu0]), tau_rb, np.full(len(lam), a_s), parts=True)["A_scene"][0]
            A0 = K.delta_R(np.array([mu0]), tau_rb, np.zeros(len(lam)), parts=True)["A_scene"][0] if args.gas else None
        A = gas_mix(mu0, tau_c, A, A0)
        return float(np.trapezoid(s_l * t_o3(mu0) * A, lam))

    def solve_tau_c(mu0, a_s, target):
        lo, hi = np.log(0.03), np.log(300.0)
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if kernel_A(mu0, a_s, float(np.exp(mid))) < target: lo = mid
            else: hi = mid
        return float(np.exp(0.5 * (lo + hi)))

    rows = []
    for a_s in albs:
        for tc in taucs:
            print(f"  a_s {a_s} tau_c {tc} ({time.time() - t0:.0f} s)", flush=True)
            F_x, A_x = exact(mu0s, a_s, tc)
            for i, (m0, zen) in enumerate(zip(mu0s, zens)):
                d = mod[(a_s, tc, zen)]
                r = dict(a_s=a_s, tau_c=tc, mu0=m0, zen_deg=zen, modtran_forcing=d["forcing"], modtran_albedo=d["albedo"], modtran_direct=d["direct"],
                         exact_forcing=F_x[i], exact_albedo=A_x[i], kernel_true_forcing=kernel_F(m0, a_s, tc), kernel_albedo=kernel_A(m0, a_s, tc))
                if tc > 0:
                    r["tau_c_solved_to_modtran"] = solve_tau_c(m0, a_s, d["albedo"]); r["kernel_solved_to_modtran_forcing"] = kernel_F(m0, a_s, r["tau_c_solved_to_modtran"])
                    r["tau_c_solved_to_exact"] = solve_tau_c(m0, a_s, A_x[i]); r["kernel_solved_to_exact_forcing"] = kernel_F(m0, a_s, r["tau_c_solved_to_exact"])
                rows.append(r)
    print(f"\n{'a_s':>4} {'tau_c':>5} {'mu0':>4} | {'F_mod':>7} {'F_exact':>7} {'x/m':>5} | {'A_mod':>5} {'A_ex':>5} {'A_ker':>5} | {'F_ker(true)':>11} {'k/m':>5} | {'tc->mod':>7} {'F_ker':>7} {'k/m':>5} | {'tc->ex':>7} {'k/x':>5}")
    for r in rows:
        s = f"{r['a_s']:4.1f} {r['tau_c']:5.0f} {r['mu0']:4.1f} | {r['modtran_forcing']:7.3f} {r['exact_forcing']:7.3f} {r['exact_forcing'] / r['modtran_forcing']:5.2f} | " \
            f"{r['modtran_albedo']:5.3f} {r['exact_albedo']:5.3f} {r['kernel_albedo']:5.3f} | {r['kernel_true_forcing']:11.3f} {r['kernel_true_forcing'] / r['modtran_forcing']:5.2f}"
        if r["tau_c"] > 0:
            s += f" | {r['tau_c_solved_to_modtran']:7.2f} {r['kernel_solved_to_modtran_forcing']:7.3f} {r['kernel_solved_to_modtran_forcing'] / r['modtran_forcing']:5.2f}" \
                 f" | {r['tau_c_solved_to_exact']:7.2f} {r['kernel_solved_to_exact_forcing'] / r['exact_forcing']:5.2f}"
        print(s)

    def summ(sel_fn, num, den):
        v = np.array([r[num] / r[den] for r in rows if sel_fn(r)])
        return dict(n=int(v.size), min=float(v.min()), median=float(np.median(v)), max=float(v.max())) if v.size else None
    summary = {}
    for name, sel in (("clear", lambda r: r["tau_c"] == 0), ("cloudy", lambda r: r["tau_c"] > 0), ("cloudy_mu0>=0.3", lambda r: r["tau_c"] > 0 and r["mu0"] >= 0.3)):
        summary[name] = dict(exact_over_modtran=summ(sel, "exact_forcing", "modtran_forcing"), kernel_true_over_modtran=summ(sel, "kernel_true_forcing", "modtran_forcing"))
        if name != "clear":
            summary[name]["kernel_solved_to_modtran_over_modtran"] = summ(sel, "kernel_solved_to_modtran_forcing", "modtran_forcing")
            summary[name]["kernel_solved_to_exact_over_exact"] = summ(sel, "kernel_solved_to_exact_forcing", "exact_forcing")
    for tc in taucs:
        if tc > 0:
            summary[f"tau_c={tc:g}"] = dict(exact_over_modtran=summ(lambda r: r["tau_c"] == tc, "exact_forcing", "modtran_forcing"),
                                           kernel_solved_to_modtran_over_modtran=summ(lambda r: r["tau_c"] == tc, "kernel_solved_to_modtran_forcing", "modtran_forcing"))
    print("\nsummary:", json.dumps(summary, indent=1))
    rec = dict(note="chain vs MODTRAN 6.0.3 at fixed solar angle over the MODTRAN stratus cloud (base 2 km, 1 km thick, 550-nm optical depth tau_c) "
                    "on the equatorial column of the model's reference state with a gray surface; forcing = TOA solar-flux-up change of the "
                    "Fig.-3 silica layer [W m-2], albedo = TOA scene albedo without the layer; exact = doubling-adding column with a "
                    "conservative HG cloud; kernel = the operational adding kernel with its scattering cloud at the true tau_c, and at the "
                    "tau_c solved to the scene albedo (MODTRAN's, as the product does with the observed albedo; or the exact column's)",
               setup=dict(M_Tg=rl.M_TOT_TG, r_nm=rl.R_PART_NM, sigma=rl.SIGMA, tau449_chain=tau449, z_layer_km=fa.Z_LAYER_KM, cloud_z_km=args.cloud_z_km,
                          frac_rayleigh_above_cloud=float(frac_above), g_cloud=args.g, o3_above_DU=n_o3 / specscene.DU_M2, S0=S0, runs=str(args.runs),
                          gas=args.gas, W_h2o_gcm2=W_col, W_h2o_above_cloud_gcm2=W_above, mixed_gas_fraction_above_cloud=p_frac),
               summary=summary, cases=rows)
    with open(OUT / f"modtran_cloudy{tag}.json", "w") as fh:
        rec["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
        json.dump(rec, fh, indent=1)
    print(f"wrote outputs/paper2/modtran_cloudy{tag}.json")
    if not args.no_figure:
        make_figure(rows, albs, taucs, tag)


def make_figure(rows, albs, taucs, tag=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(albs), figsize=(4.2 * len(albs), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    cols = {0.0: "0.3", 1.0: "#4477AA", 2.0: "#66CCEE", 5.0: "#228833", 20.0: "#CCBB44"}
    for ax, a_s in zip(axes, albs):
        for tc in taucs:
            sel = [r for r in rows if r["a_s"] == a_s and r["tau_c"] == tc]
            mu = [r["mu0"] for r in sel]
            c = cols.get(tc, "k")
            ax.plot(mu, [r["exact_forcing"] / r["modtran_forcing"] for r in sel], "-o", color=c, ms=4, label=f"exact, $\\tau_c$={tc:g}")
            if tc > 0:
                ax.plot(mu, [r["kernel_solved_to_modtran_forcing"] / r["modtran_forcing"] for r in sel], "--s", color=c, ms=4, mfc="none", label=f"kernel ($\\tau_c$ solved), $\\tau_c$={tc:g}")
            else:
                ax.plot(mu, [r["kernel_true_forcing"] / r["modtran_forcing"] for r in sel], "--s", color=c, ms=4, mfc="none", label="kernel, clear")
        ax.axhline(1.0, color="0.6", lw=0.8)
        ax.set_xlabel(r"$\mu_0$"); ax.set_title(f"surface albedo {a_s:g}"); ax.set_xlim(0, 1.05); ax.grid(alpha=0.3)
    axes[0].set_ylabel("chain / MODTRAN forcing")
    axes[-1].legend(fontsize=6.5, ncol=2, loc="best")
    fig.tight_layout(); FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"modtran_cloudy{tag}.png", dpi=160); print(f"wrote figures/modtran_cloudy{tag}.png")


if __name__ == "__main__":
    main()
