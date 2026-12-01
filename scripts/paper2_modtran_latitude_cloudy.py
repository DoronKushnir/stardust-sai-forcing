"""paper2_modtran_latitude_cloudy.py -- the cloudy analogue of the Fig.-3
reproduction (Paper 2 round 33; the author: "Can we add to the paper a figure like
Figure 8, but for cloudy sky?").

MODTRAN 6 is run in-house (~/MODTRAN6, see paper2_modtran_cloudy_compare.py)
on every latitude of the model's reference state (CSVFiles/modtran_python_runs/
rad_ref.nc: T, q, O3 profiles, surface temperature and gray surface albedo per
latitude) on day 91, at the daytime cosines of the model group's clear-sky
columns (every second one where there are more than eight), with the MODTRAN
stratus cloud at 2-3 km scaled to tau_c = 0, 5 and 20 at 550 nm, with and
without the Fig.-3 silica layer (the aerosol-toolkit file of the round-32
runs).  The chain's exact doubling--adding column and adding kernel are
evaluated on the same columns (the cloud as a conservative Henyey--Greenstein
layer of the same optical depth, the gases below the layer, the ozone above
it), and both sides are integrated over the day with the hour-angle quadrature
of paper2_fig3_decomposition.py, giving the forcing per unit burden against
latitude in clear and overcast sky.

  build    write the case files (outputs/paper2/modtran_latitude_runs/cases/)
  run      run MODTRAN on them (--workers N; resumable; keeps only the TOA flux row per case, toa/<name>.json)
  compare  the chain on the same columns, the daily integrals, the record and the figure
           (--sap-optics / --solar modtran / --o3-below as in paper2_modtran_fixed_angle.py)

Writes outputs/paper2/modtran_latitude_cloudy<tag>.json and figures/modtran_latitude_cloudy<tag>.png.
Usage: python scripts/paper2_modtran_latitude_cloudy.py build|run|compare [options]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
sys.path.insert(0, str(_PARENT))
MOD_DIR = _PARENT / "CSVFiles" / "modtran_python_runs"
RUNS = _PARENT / "outputs" / "paper2" / "modtran_latitude_runs"
OUT = _PARENT / "outputs" / "paper2"
FIG = _PARENT / "figures"
SAP = _PARENT / "outputs" / "paper2" / "modtran_cloudy_runs" / "aerosol_toolkit" / "stardust_manual.sap"
MODTRAN_BIN = Path.home() / "MODTRAN6" / "MODTRAN6.0" / "bin" / "macos" / "mod6c_cons"
MODTRAN_DATA = Path.home() / "MODTRAN6" / "MODTRAN6.0" / "DATA"
DAY = 91
TAU_C = [0.0, 5.0, 20.0]
CLOUD = dict(ICLD="CLOUD_STRATUS", CALT=2.0, CTHIK=1.0)
CLOUD_Z_KM = 2.5
G_CLOUD = 0.85
AIR_MOLAR, H2O_MOLAR = 28.96, 18.0
HDR = "INTEGRATED COOLING RATES AND VERTICAL FLUXES"


def _load(name: str):
    sp = importlib.util.spec_from_file_location(name, _THIS.parent / f"{name}.py")
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


def interp_prof(lev, prof, p_mbar):
    ind = np.argsort(lev)
    return [float(x) for x in np.interp(p_mbar, lev[ind], prof[ind])]


def cosines_of(lat: float, df) -> np.ndarray:
    g = df[df["lat"] == lat]
    mu = np.sort(g["coszen"].values)
    if len(mu) > 8:
        mu = np.unique(np.concatenate([mu[::2], mu[-1:]]))
    return mu


def case_name(lat: float, tc: float, zen: float, layer: bool) -> str:
    return f"lat_L{int(round(lat)):+03d}_TAUC{tc:g}_ZNTH{zen:05.1f}" + ("_LAYER" if layer else "")


def build() -> None:
    import netCDF4 as nc
    import pandas as pd
    base = json.load(open(MOD_DIR / "base_input_sw.json"))
    case0 = base["MODTRAN"][0]["MODTRANINPUT"]
    ds = nc.Dataset(MOD_DIR / "rad_ref.nc")
    lat_ref = ds.variables["lat"][:].filled(np.nan); lev = ds.variables["lev"][:].filled(np.nan)
    T = ds.variables["T"][:].filled(np.nan); q = ds.variables["q"][:].filled(0.0); o3 = ds.variables["O3"][:].filled(0.0)
    Ts = ds.variables["Ts"][:].filled(np.nan); alb = ds.variables["albedo"][:].filled(np.nan)
    ghg = {k: float(ds.variables[k][:]) for k in ("CO2", "CH4", "N2O")}
    ds.close()
    df = pd.read_csv(MOD_DIR / "sim_results_inst" / "just_df" / f"day{DAY:03d}" / "param_df.csv")
    profiles = case0["ATMOSPHERE"]["PROFILES"]
    idx = {p["TYPE"]: k for k, p in enumerate(profiles)}
    p_mbar = np.array(profiles[idx["PROF_PRESSURE"]]["PROFILE"]); nz = len(p_mbar)
    cdir = RUNS / "cases"; cdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for lat in sorted(df["lat"].unique()):
        i = int(np.argmin(np.abs(lat_ref - lat)))
        for tc in TAU_C:
            for mu0 in cosines_of(lat, df):
                zen = float(np.degrees(np.arccos(mu0)))
                for layer in (False, True):
                    c = deepcopy(case0)
                    c["NAME"] = case_name(lat, tc, zen, layer)
                    c["DESCRIPTION"] = f"Paper 2 latitude cloudy test: lat {lat}, tau_c {tc}, mu0 {mu0:.4f}, layer {layer}"
                    c["RTOPTIONS"]["IEMSCT"] = "RT_SOLAR_AND_THERMAL"
                    c["SURFACE"]["SURREF"] = float(alb[i]); c["SURFACE"]["TPTEMP"] = float(Ts[i])
                    c["GEOMETRY"]["PARM2"] = zen; c["GEOMETRY"]["IDAY"] = DAY
                    if "PARM1" in c["GEOMETRY"]:
                        c["GEOMETRY"]["PARM1"] = 0.0
                    aer = c["AEROSOLS"]
                    if tc > 0:
                        aer["ICLD"] = CLOUD["ICLD"]; aer["CALT"] = CLOUD["CALT"]; aer["CTHIK"] = CLOUD["CTHIK"]
                        aer["CEXT"] = tc / CLOUD["CTHIK"]; aer["CWAVLN"] = 0.55
                    else:
                        aer["ICLD"] = "CLOUD_NONE"
                    if layer:
                        aer["ARUSS"] = "SAP"; aer["SAPFILE"] = "stardust_manual.sap"
                    c["SPECTRAL"]["FILTNM"] = ""
                    pr = c["ATMOSPHERE"]["PROFILES"]
                    pr[idx["PROF_TEMPERATURE"]]["PROFILE"] = interp_prof(lev, T[i], p_mbar)
                    pr[idx["PROF_O3"]]["PROFILE"] = interp_prof(lev, 1e6 * o3[i], p_mbar)
                    pr[idx["PROF_H2O"]]["PROFILE"] = interp_prof(lev, 1e6 * AIR_MOLAR / H2O_MOLAR * q[i], p_mbar)
                    for key, name in (("PROF_N2O", "N2O"), ("PROF_CO2", "CO2"), ("PROF_CH4", "CH4")):
                        pr[idx[key]]["PROFILE"] = [ghg[name] * 1e6] * nz
                    pr[idx["PROF_CO"]]["PROFILE"] = [0.0] * nz
                    c["FILEOPTIONS"] = {"NOFILE": "FC_TAPE6ONLY"}
                    with open(cdir / (c["NAME"] + ".json"), "w") as fh:
                        json.dump({"MODTRAN": [{"MODTRANINPUT": c}]}, fh)
                    rows.append(dict(name=c["NAME"], lat=float(lat), lat_ref=float(lat_ref[i]), tau_c=tc, mu0=float(mu0), zen=zen, layer=layer,
                                     a_s=float(alb[i]), Ts=float(Ts[i])))
    with open(RUNS / "cases.json", "w") as fh:
        json.dump(rows, fh, indent=0)
    print(f"wrote {len(rows)} case files to {cdir}")


def parse_tp6_toa(fn: str) -> dict:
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
    return dict(alt_km=alt, direct=direct, solar_up=sol_up, solar_down_scat=sol_dn, thermal_up=th_up)


def _run_one(name: str) -> str:
    toa = RUNS / "toa" / f"{name}.json"
    if toa.exists():
        return "skip"
    work = RUNS / "work" / name
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    shutil.copy(RUNS / "cases" / f"{name}.json", work / f"{name}.json")
    os.symlink(SAP, work / "stardust_manual.sap")
    env = dict(os.environ, MODTRAN_DATA=str(MODTRAN_DATA))
    with open(work / "run.log", "w") as log:
        r = subprocess.run([str(MODTRAN_BIN), f"{name}.json"], cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
    tp6 = work / f"{name}.tp6"
    if not tp6.exists():
        return f"FAILED {name} (rc {r.returncode})"
    try:
        d = parse_tp6_toa(str(tp6))
    except Exception as e:                                                        # noqa: BLE001
        return f"PARSE FAILED {name}: {e}"
    d["name"] = name
    toa.parent.mkdir(parents=True, exist_ok=True)
    with open(toa, "w") as fh:
        json.dump(d, fh)
    shutil.rmtree(work)
    return "ok"


def run(workers: int) -> None:
    from multiprocessing import Pool
    names = sorted(p.stem for p in (RUNS / "cases").glob("*.json"))
    todo = [n for n in names if not (RUNS / "toa" / f"{n}.json").exists()]
    print(f"{len(names)} cases, {len(todo)} to run, {workers} workers", flush=True)
    t0 = time.time(); n_ok = n_fail = 0
    with Pool(workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_run_one, todo, chunksize=4)):
            if res == "ok":
                n_ok += 1
            elif res != "skip":
                n_fail += 1; print(res, flush=True)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(todo)} done ({time.time() - t0:.0f} s, {n_fail} failed)", flush=True)
    print(f"finished: {n_ok} run, {n_fail} failed ({time.time() - t0:.0f} s)", flush=True)
    (RUNS / "ALL_DONE").write_text(f"{n_ok} ok, {n_fail} failed\n")


def compare(args) -> None:
    import netCDF4 as nc
    fa = _load("paper2_modtran_fixed_angle"); dec = _load("paper2_fig3_decomposition")
    rl, srfgeo, ext2alb, specscene, rx, ak, ca = fa.rl, fa.srfgeo, fa.ext2alb, fa.specscene, fa.rx, fa.ak, fa.ca
    gasabs = fa.gasabs
    gas = not args.no_gas; tag = fa.variant_tag(args) + (f"_b{args.burden_scale:g}" if args.burden_scale != 1.0 else "")
    # round 48 (referee comment 6): --material runs the chain's kernel and exact column for another material in the same layer
    # geometry (same mass, radius and width; its own density and optical constants).  MODTRAN was run with the silica layer
    # only, so for another material only kernel/exact is a test and the record's MODTRAN ratios are meaningless.
    MAT = args.material; mtag = "" if MAT == "silica" else f"_{MAT}"; tag += mtag
    rho_mat = rl.RHO if MAT == "silica" else ext2alb.MATERIALS[MAT]["rho_kg_m3"]
    t0 = time.time()
    cases = json.load(open(RUNS / "cases.json"))
    toa = {}
    for c in cases:
        fn = RUNS / "toa" / f"{c['name']}.json"
        if fn.exists():
            toa[c["name"]] = json.load(open(fn))
    print(f"{len(toa)} of {len(cases)} MODTRAN cases available")
    # MODTRAN forcing per (lat, tau_c, zen)
    mod = {}
    for c in cases:
        if c["layer"]:
            continue
        k = (c["lat"], c["tau_c"], round(c["zen"], 1))
        a = toa.get(c["name"]); b = toa.get(case_name(c["lat"], c["tau_c"], c["zen"], True))
        if a is None or b is None:
            continue
        mod[k] = dict(mu0=c["mu0"], a_s=c["a_s"], lat_ref=c["lat_ref"], direct=a["direct"], albedo=a["solar_up"] / a["direct"],
                      forcing=-(b["solar_up"] - a["solar_up"]))
    print(f"{len(mod)} complete (layer on/off) columns")

    # the model's columns: ozone above / below the layer and the water columns per latitude
    ds = nc.Dataset(MOD_DIR / "rad_ref.nc")
    lat_ref = ds.variables["lat"][:].filled(np.nan)
    dsd = {"lev": ds.variables["lev"][:].filled(np.nan), "O3": ds.variables["O3"][:].filled(0.0)}
    q_ref = ds.variables["q"][:].filled(0.0); alb_ref = ds.variables["albedo"][:].filled(np.nan)
    ds.close()
    n_o3 = fa.ozone_above(dsd, fa.Z_LAYER_KM); n_o3_below = (fa.ozone_above(dsd, 0.0) - n_o3) if args.o3_below else np.zeros_like(n_o3)
    lev = dsd["lev"]; mid = 0.5 * (lev[:-1] + lev[1:]); edges = np.concatenate([[0.0], mid, [1013.25]]) * 100.0
    base = json.load(open(MOD_DIR / "base_input_sw.json"))["MODTRAN"][0]["MODTRANINPUT"]["ATMOSPHERE"]["PROFILES"]
    prof = {p["TYPE"]: np.array(p["PROFILE"], float) for p in base}
    oz = np.argsort(prof["PROF_ALTITUDE"])
    p_c = float(np.interp(CLOUD_Z_KM, prof["PROF_ALTITUDE"][oz], prof["PROF_PRESSURE"][oz])) * 100.0       # Pa at the cloud
    p_frac = p_c / edges[-1]
    frac_above_edge = np.clip((p_c - edges[:-1]) / np.diff(edges), 0.0, 1.0)                                # fraction of each slab above the cloud
    W_col = (q_ref * np.diff(edges)[None, :]).sum(axis=1) / 9.80665 / 10.0
    W_above = (q_ref * (np.diff(edges) * frac_above_edge)[None, :]).sum(axis=1) / 9.80665 / 10.0

    # the kernel is always the operational chain (its own Mie optics, the 6000-K Planck weight, ozone above the layer
    # at secant 2, no above-layer Rayleigh attenuation); the exact column follows the variant options
    ens_k = srfgeo.ensemble_phase(MAT, rl.R_PART_NM, rl.SIGMA)
    lam = ens_k["lam_m"]
    m_p = rho_mat * (4.0 / 3.0) * np.pi * (rl.R_PART_NM * 1e-9) ** 3
    N_col = (rl.M_TOT_TG * 1e9 / rl.A_EARTH) / m_p * args.burden_scale
    K = ak.Kernel(ens_k, f"valsrf{mtag}_r{rl.R_PART_NM:.0f}_s{rl.SIGMA:.2f}")
    s_lk = fa.solar_spectrum(lam, "planck" if args.no_top else "modtran")      # round 33: the chain's solar weight
    _kernels = {}
    tau_ra_k = specscene.rayleigh_tau(lam) * (1.0 - (1.0 - np.exp(-fa.Z_LAYER_KM / specscene.H_RAYLEIGH_KM)))
    sig_o3_k = np.nan_to_num(fa.xsec_ozone_serdyuchenko(lam), nan=0.0)

    def kernel_for(n_ab_du, n_below_du):
        """the operational kernel with the above-layer column (round 33), per 10-DU bin of the column's ozone."""
        if args.no_top:
            return K
        key = (int(round(n_ab_du / 10.0)), int(round(n_below_du / 10.0)))
        if key not in _kernels:
            top = ak.above_layer_top(lam, tau_ra_k, sig_o3_k * key[0] * 10.0 * specscene.DU_M2, sig_o3_k * key[1] * 10.0 * specscene.DU_M2)
            _kernels[key] = ak.Kernel(ens_k, f"valsrf{mtag}_r{rl.R_PART_NM:.0f}_s{rl.SIGMA:.2f}", top=top)
        return _kernels[key]
    tau_k = N_col * ens_k["k_ext"]; omega_k = ens_k["omega"]
    cache = ext2alb.CACHE_DIR / f"valsrf{mtag}_beta_mu_r{rl.R_PART_NM:.0f}_s{rl.SIGMA:.2f}.npz"
    beta_mu = np.load(cache)["beta_mu"] if cache.exists() else srfgeo.beta_of_mu0(ens_k)
    ens = fa.sap_optics(ens_k, N_col) if args.sap_optics else ens_k
    s_l = fa.solar_spectrum(lam, args.solar)
    tau = N_col * ens["k_ext"]; omega = ens["omega"]
    tau449 = float(np.interp(ext2alb.ANCHOR_NM * 1e-9, lam, tau))
    f_below = 1.0 - np.exp(-fa.Z_LAYER_KM / specscene.H_RAYLEIGH_KM)
    tau_rb = specscene.rayleigh_tau(lam) * f_below
    frac_above = (np.exp(-CLOUD_Z_KM / specscene.H_RAYLEIGH_KM) - np.exp(-fa.Z_LAYER_KM / specscene.H_RAYLEIGH_KM)) / f_below
    sig_o3 = np.nan_to_num(fa.xsec_ozone_serdyuchenko(lam), nan=0.0)
    S0 = rl.S0
    G = gasabs.GasTable(lam, s_l) if gas else None
    G_k = gasabs.GasTable(lam, s_lk) if gas else None
    print(f"layer tau449 {tau449:.4f} ({'SAP grid' if args.sap_optics else 'chain Mie'}); solar {args.solar}; gas {'on' if gas else 'off'}; "
          f"ozone below {'on' if args.o3_below else 'off'}; cloud at {CLOUD_Z_KM} km ({p_c / 100:.0f} hPa), Rayleigh fraction above {frac_above:.3f}; tag '{tag}'")

    def f_sat(u):
        u = np.clip(u, 1e-12, None); return -np.expm1(-u) / u

    def beta(mu0):
        return np.array([np.interp(mu0, srfgeo.MU0_GRID, beta_mu[:, j]) for j in range(len(lam))])

    mu, w = ca.gauss01(ca.N_MU); flux_w = 2.0 * w * mu; Id = np.eye(len(mu))
    path_ij = 1.0 / mu[:, None] + 1.0 / mu[None, :]
    P_ray = rx._phase_m0(mu, mu)
    P_ens = ens["P_ens"]; theta = ens["theta"]
    if P_ens.shape[0] != len(lam):
        P_ens = P_ens.T
    print("  operators ...", flush=True)
    layer_ops = []
    for j in range(len(lam)):
        Pr = ca.phase_m0(P_ens[j], theta, mu, True); Pt = ca.phase_m0(P_ens[j], theta, mu, False)
        layer_ops.append(ca.layer_by_doubling(tau[j], omega[j], Pr, Pt, mu, w))
    ray_ab = [ca.layer_by_doubling(tau_rb[j] * frac_above, 1.0, P_ray, P_ray, mu, w) for j in range(len(lam))]
    ray_be = [ca.layer_by_doubling(tau_rb[j] * (1.0 - frac_above), 1.0, P_ray, P_ray, mu, w) for j in range(len(lam))]
    ray_all = [ca.layer_by_doubling(tau_rb[j], 1.0, P_ray, P_ray, mu, w) for j in range(len(lam))]
    th_c = np.linspace(0.0, np.pi, 4001)
    P_hg_r = ca.phase_m0(ca.hg_phase(th_c, G_CLOUD), th_c, mu, True); P_hg_t = ca.phase_m0(ca.hg_phase(th_c, G_CLOUD), th_c, mu, False)
    cloud_ops = {tc: ca.layer_by_doubling(tc, 1.0, P_hg_r, P_hg_t, mu, w) for tc in TAU_C if tc > 0}
    tau_ra = specscene.rayleigh_tau(lam) * (1.0 - f_below)
    ray_top = [ca.layer_by_doubling(tau_ra[j], 1.0, P_ray, P_ray, mu, w) for j in range(len(lam))] if args.ray_above else None

    def exact(mu0s_, a_s, tau_c, Dm_s, Dm_c, t_o3_fn, n_below, n_ab):
        r_s0 = a_s * np.ones((len(mu), 1)) @ flux_w[None, :]
        dR = np.zeros((len(mu0s_), len(lam))); A = np.zeros_like(dR); A0 = np.zeros_like(dR)   # round 33b: the layer-free albedo too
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
            p_noo3 = flux_w @ r_scene / flux_w                                      # the scene before any ozone (the solves of rounds 11-33)
            if n_below > 0.0:
                r_scene = r_scene * np.exp(-sig_o3[j] * n_below * path_ij)
            Q = np.linalg.inv(Id - r_scene @ r_a); r_tot = r_a + t_a @ Q @ r_scene @ t_a
            if args.o3_matrix:                                                     # the ozone above the layer per pair of directions
                D_ab = np.exp(-sig_o3[j] * n_ab * path_ij); r_tot = r_tot * D_ab; r_scene = r_scene * D_ab
            if ray_top is not None:                                                # the Rayleigh column above the layer as a slab over it
                r_t, t_t = ray_top[j]
                Q = np.linalg.inv(Id - r_tot @ r_t); r_tot = r_t + t_t @ Q @ r_tot @ t_t
                Q = np.linalg.inv(Id - r_scene @ r_t); r_scene = r_t + t_t @ Q @ r_scene @ t_t
            pw, p0 = flux_w @ r_tot / flux_w, flux_w @ r_scene / flux_w
            for i, m0 in enumerate(mu0s_):
                dR[i, j] = np.interp(m0, mu, pw) - np.interp(m0, mu, p0); A[i, j] = np.interp(m0, mu, p0); A0[i, j] = np.interp(m0, mu, p_noo3)
        t_fn = (lambda m0: np.ones(len(lam))) if args.o3_matrix else t_o3_fn
        F = [float(-S0 * m0 * np.trapezoid(s_l * t_fn(m0) * dR[i], lam)) for i, m0 in enumerate(mu0s_)]
        # the layer-free broadband albedo of the column: complete (ozone per direction, slab), without any ozone, and with the
        # product's solve convention (the two-way transmission of the whole ozone column at 1/mu0 + 1.66 on the ozone-free scene)
        n_tot = n_ab + n_below
        alb = [dict(exact_albedo=float(np.trapezoid(s_l * A[i], lam)), exact_albedo_noo3=float(np.trapezoid(s_l * A0[i], lam)),
                    exact_albedo_tsc=float(np.trapezoid(s_l * np.exp(-sig_o3 * n_tot * (1.0 / m0 + 1.66)) * A0[i], lam)))
               for i, m0 in enumerate(mu0s_)]
        return F, alb

    a_lam = lambda a_s: np.full((1, len(lam)), a_s)

    def kernel_F(mu0, a_s, tau_c, Wc, Wa, t_o3_fn, Kc):
        """the operational chain on the column (independent of the exact column's variant options)."""
        if tau_c > 0:
            dR = Kc.delta_R_cloud(np.array([mu0]), tau_c, tau_rb[None, :], frac_above, a_lam(a_s))[0, 0]
            dR0 = Kc.delta_R(np.array([mu0]), tau_rb * frac_above, np.zeros(len(lam)))[0]
        else:
            dR = Kc.delta_R(np.array([mu0]), tau_rb, np.full(len(lam), a_s))[0]
            dR0 = Kc.delta_R(np.array([mu0]), tau_rb, np.zeros(len(lam)))[0]
        D = (G_k.darkening(mu0, Wa, p_frac) if tau_c > 0 else G_k.darkening(mu0, Wc, 1.0)) if gas else np.ones(len(lam))
        dR = dR0 + D * (dR - dR0)
        u = tau_k * omega_k * beta(mu0) / mu0
        t_k = t_o3_fn(mu0) if Kc.top is None else Kc.t_down(np.array([mu0]))[0]
        return float(-S0 * mu0 * np.trapezoid(s_lk * tau_k * t_k * dR * f_sat(u), lam))

    rows = []
    lats = sorted({k[0] for k in mod})
    for n_lat, lat in enumerate(lats):
        i = int(np.argmin(np.abs(lat_ref - lat)))
        a_s = float(alb_ref[i]); nb = float(n_o3_below[i]); n_ab = float(n_o3[i])
        t_o3_fn = lambda m0, n_ab=n_ab: np.exp(-sig_o3 * n_ab * (1.0 / m0 + 2.0))
        Kc = kernel_for(n_ab / specscene.DU_M2, float((fa.ozone_above(dsd, 0.0) - n_o3)[i]) / specscene.DU_M2)
        Dm_s = G.darkening_matrix(mu, float(W_col[i]), 1.0) if gas else None
        Dm_c = G.darkening_matrix(mu, float(W_above[i]), p_frac) if gas else None
        for tc in TAU_C:
            keys = sorted([k for k in mod if k[0] == lat and k[1] == tc], key=lambda k: mod[k]["mu0"])
            if not keys:
                continue
            mu0s = [mod[k]["mu0"] for k in keys]
            F_x, alb_x = exact(mu0s, a_s, tc, Dm_s, Dm_c, t_o3_fn, nb, n_ab)
            for k, m0, fx, ax_ in zip(keys, mu0s, F_x, alb_x):
                d = mod[k]
                rows.append(dict(lat=lat, tau_c=tc, mu0=m0, a_s=a_s, modtran=d["forcing"] * args.burden_scale, modtran_albedo=d["albedo"], exact=fx, **ax_,
                                 kernel=kernel_F(m0, a_s, tc, float(W_col[i]), float(W_above[i]), t_o3_fn, Kc)))
        if (n_lat + 1) % 10 == 0:
            print(f"  {n_lat + 1}/{len(lats)} latitudes ({time.time() - t0:.0f} s)", flush=True)

    # the model group's clear-sky columns on the same (lat, mu0): consistency of the in-house MODTRAN layer
    import pandas as pd
    df = pd.read_csv(MOD_DIR / "sim_results_inst" / "just_df" / f"day{DAY:03d}" / "param_df.csv")
    ref = {(float(a), round(float(b), 4)): float(c) for a, b, c in zip(df["lat"], df["coszen"], df["asr"])}
    ratios = [r["modtran"] / args.burden_scale / ref[(r["lat"], round(r["mu0"], 4))] for r in rows if r["tau_c"] == 0 and (r["lat"], round(r["mu0"], 4)) in ref
              and ref[(r["lat"], round(r["mu0"], 4))] < -0.05]
    print(f"in-house clear-sky MODTRAN / model group's: median {np.median(ratios):.4f} ({np.percentile(ratios, 10):.3f}-{np.percentile(ratios, 90):.3f}, n={len(ratios)})")

    # round 33b: the layer-free albedo of the column against MODTRAN's (the scene-solve convention test)
    alb_test = {}
    for tc in TAU_C:
        sel = [r for r in rows if r["tau_c"] == tc and r["modtran_albedo"] > 0.02]
        alb_test[f"tau_c={tc:g}"] = {k: dict(median=float(np.median([r[k] / r["modtran_albedo"] for r in sel])),
                                             p10=float(np.percentile([r[k] / r["modtran_albedo"] for r in sel], 10)),
                                             p90=float(np.percentile([r[k] / r["modtran_albedo"] for r in sel], 90)))
                                     for k in ("exact_albedo", "exact_albedo_noo3", "exact_albedo_tsc")}
        print(f"  layer-free albedo / MODTRAN, tau_c {tc:g}: " + "  ".join(f"{k[13:] or 'complete'} {v['median']:.4f} ({v['p10']:.3f}-{v['p90']:.3f})" for k, v in alb_test[f'tau_c={tc:g}'].items()))
    # daily integrals per latitude and cloud depth
    daily = {}
    for tc in TAU_C:
        sel = [r for r in rows if r["tau_c"] == tc]
        tab = dec.daily_table(sel, keys=("modtran", "exact", "kernel"), doy=DAY)
        daily[f"tau_c={tc:g}"] = {str(L): tab[L] for L in tab}
    bands = {}
    for tc in TAU_C:
        tab = {float(L): v for L, v in daily[f"tau_c={tc:g}"].items()}
        bands[f"tau_c={tc:g}"] = {}
        for lo, hi in dec.BANDS:
            key = f"{lo}-{hi}" if (lo, hi) != (0, 80) else "global_le80"
            M, e, k = (dec.band_mean(tab, x, lo, hi) for x in ("modtran", "exact", "kernel"))
            bands[f"tau_c={tc:g}"][key] = dict(modtran=M, exact=e, kernel=k, exact_over_modtran=e / M, kernel_over_modtran=k / M)
    print(f"\n{'tau_c':>6} {'band':>11} | {'MODTRAN':>8} {'exact':>8} {'kernel':>8} | {'exact/M':>8} {'kernel/M':>8}")
    for tc in TAU_C:
        for key, b in bands[f"tau_c={tc:g}"].items():
            print(f"{tc:6g} {key:>11} | {b['modtran']:8.4f} {b['exact']:8.4f} {b['kernel']:8.4f} | {b['exact_over_modtran']:8.3f} {b['kernel_over_modtran']:8.3f}")
    # per-angle medians
    by_mu = {}
    mu_bins = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.01]
    for tc in TAU_C:
        by_mu[f"tau_c={tc:g}"] = {}
        for lo, hi in zip(mu_bins[:-1], mu_bins[1:]):
            sel = [r for r in rows if r["tau_c"] == tc and lo <= r["mu0"] < hi and r["modtran"] < -0.05]
            if sel:
                by_mu[f"tau_c={tc:g}"][f"{lo:.1f}-{min(hi, 1.0):.1f}"] = dict(
                    n=len(sel), exact=float(np.median([r["exact"] / r["modtran"] for r in sel])), kernel=float(np.median([r["kernel"] / r["modtran"] for r in sel])))
    rec = dict(note="the cloudy analogue of the Fig.-3 reproduction: MODTRAN 6 run in-house on every latitude of the model's reference "
                    "state (day 91, the daytime cosines of the model group's clear-sky columns, every second one) with the MODTRAN stratus "
                    "cloud at 2-3 km scaled to tau_c at 550 nm, the Fig.-3 silica layer on/off; chain = exact doubling-adding column "
                    "(conservative HG cloud) and adding kernel at the cloud's optical depth on the same columns; 'daily' = 24-h mean "
                    "forcing per Tg by hour-angle quadrature; bands = cos-weighted means over |latitude|",
               setup=dict(material=MAT, M_Tg=rl.M_TOT_TG * args.burden_scale, burden_scale=args.burden_scale, r_nm=rl.R_PART_NM, sigma=rl.SIGMA, tau449_chain=tau449, z_layer_km=fa.Z_LAYER_KM, cloud_z_km=CLOUD_Z_KM,
                          g_cloud=G_CLOUD, tau_c=TAU_C, day=DAY, S0=S0, gas=gas, sap_optics=bool(args.sap_optics), solar=args.solar,
                          o3_below=bool(args.o3_below), ray_above=bool(args.ray_above), o3_matrix=bool(args.o3_matrix), n_columns=len(mod),
                          inhouse_clear_over_model_group=dict(median=float(np.median(ratios)), p10=float(np.percentile(ratios, 10)),
                                                              p90=float(np.percentile(ratios, 90)), n=len(ratios))),
               bands=bands, by_mu0=by_mu, daily=daily, albedo_test=alb_test, cases=rows)
    with open(OUT / f"modtran_latitude_cloudy{tag}.json", "w") as fh:
        rec["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
        json.dump(rec, fh, indent=1)
    print(f"wrote outputs/paper2/modtran_latitude_cloudy{tag}.json ({time.time() - t0:.0f} s)")
    make_figure(rec, tag)


def add_rrtmg(rec: dict) -> dict | None:
    """Round 34 (the author: "can we add RRTMG comparison to here?"): the RRTMG variants run with the model group's own
    code on the same latitudes and day, clear sky and under an overcast liquid cloud of the same visible optical
    depth (scripts/paper2_model_fig3_test.py on the VM -> outputs/paper2/model_fig3_test.json; RRTMG's own liquid
    cloud at the level nearest 750 hPa, not MODTRAN's stratus model), per Tg at the solar constant of the MODTRAN
    runs.  Adds rec['rrtmg'] (per latitude and band means with the ratios to MODTRAN) and returns the curves."""
    fn = OUT / "model_fig3_test.json"
    if not fn.exists():
        return None
    rj = json.load(open(fn))
    nrm = rec["setup"]["S0"] / rj["S0"] / rj["distance_factor"] / rj["mass_Tg"]
    lat_r = np.array(rj["lat"], float)
    dec = _load("paper2_fig3_decomposition")
    schemes = ("twostream_hourly", "twostream_daily", "bypass_daily", "bypass_hourly")
    out = {}; rr = dict(note="RRTMG variants with the model group's code (twostream = RRTMG-SW's own aerosol, bypass = the published "
                             "modified scheme; hourly = instantaneous cosines averaged over the day, daily = one call at the daily-mean "
                             "cosine), daily forcing per Tg; the cloud is RRTMG's liquid cloud of the same visible optical depth "
                             f"(r_liq {rj['r_liq_um']} um, level {rj['cloud_level_hPa']:.0f} hPa)", bands={})
    for key in rec["daily"]:
        tc = key.split("=")[1]
        if tc not in rj["cases"]:
            continue
        tab = {float(L): v for L, v in rec["daily"][key].items()}
        Lm = np.array(sorted(tab))
        cur = {s: np.array(rj["cases"][tc][s], float) * nrm for s in schemes}
        out[key] = dict(lat=lat_r, **cur)
        rr["bands"][key] = {}
        for lo, hi in dec.BANDS:
            bk = f"{lo}-{hi}" if (lo, hi) != (0, 80) else "global_le80"
            sel = (np.abs(Lm) >= lo) & (np.abs(Lm) < hi); w = np.cos(np.deg2rad(Lm[sel]))
            M = float(np.sum(w * np.array([tab[l]["modtran"] for l in Lm[sel]])) / w.sum())
            b = {}
            for s in schemes:
                v = float(np.sum(w * np.interp(Lm[sel], lat_r, cur[s])) / w.sum())
                b[s] = v; b[s + "_over_modtran"] = v / M
            b["kernel_over_bypass_daily"] = rec["bands"][key][bk]["kernel"] / b["bypass_daily"]
            b["kernel_over_twostream_hourly"] = rec["bands"][key][bk]["kernel"] / b["twostream_hourly"]
            rr["bands"][key][bk] = b
        g = rr["bands"][key]["global_le80"]
        print(f"  RRTMG / MODTRAN, {key}: " + ", ".join(f"{s} {g[s + '_over_modtran']:.3f}" for s in schemes)
              + " | by band (hourly original / modified daily): "
              + " ".join(f"{bk} {b['twostream_hourly_over_modtran']:.2f}/{b['bypass_daily_over_modtran']:.2f}" for bk, b in rr["bands"][key].items()))
    rec["rrtmg"] = rr
    return out


def make_figure(rec: dict, tag: str = "") -> None:
    rr_curves = add_rrtmg(rec)
    if rr_curves is not None:
        with open(OUT / f"modtran_latitude_cloudy{tag}.json", "w") as fh:
            rec["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
            json.dump(rec, fh, indent=1)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(_THIS.parent))
    try:
        from paper2_style import SINGLE_IN
    except Exception:                                                              # noqa: BLE001
        SINGLE_IN = 8.3 / 2.54
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(SINGLE_IN, SINGLE_IN * 1.35), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1.0]))
    cols = {"tau_c=0": "k", "tau_c=5": "#4477AA", "tau_c=20": "#228833"}
    labels = {"tau_c=0": "clear sky", "tau_c=5": r"overcast, $\tau_c = 5$", "tau_c=20": r"overcast, $\tau_c = 20$"}
    for key, c in cols.items():
        tab = rec["daily"].get(key)
        if not tab:
            continue
        L = np.array(sorted(float(x) for x in tab)); get = lambda k: np.array([tab[str(l) if str(l) in tab else str(float(l))][k] for l in L])
        M, e, k = get("modtran"), get("exact"), get("kernel")
        ax.plot(L, M, "-", color=c, lw=1.8, label=f"MODTRAN, {labels[key]}")
        ax.plot(L, e, "--", color=c, lw=1.2, label="exact column" if key == "tau_c=0" else None)
        ax.plot(L, k, ":", color=c, lw=1.2, label="chain, adding kernel" if key == "tau_c=0" else None)
        ok = M < -0.02
        bx.plot(L[ok], (e / M)[ok], "--", color=c, lw=1.2)
        bx.plot(L[ok], (k / M)[ok], ":", color=c, lw=1.2)
        if rr_curves is not None and key in rr_curves:
            rc = rr_curves[key]
            th, bd = np.interp(L, rc["lat"], rc["twostream_hourly"]), np.interp(L, rc["lat"], rc["bypass_daily"])
            ax.plot(L, th, "-.", color=c, lw=0.9, label="original RRTMG, hourly" if key == "tau_c=0" else None)
            ax.plot(L, bd, "-", color=c, lw=0.6, label="modified RRTMG, daily call" if key == "tau_c=0" else None)
            bx.plot(L[ok], (th / M)[ok], "-.", color=c, lw=0.9)
            bx.plot(L[ok], (bd / M)[ok], "-", color=c, lw=0.6)
    ax.axhline(0, color="0.6", lw=0.6)
    ax.set_ylabel(r"forcing per burden [W m$^{-2}$ Tg$^{-1}$]")
    ax.legend(fontsize=6.5, loc="lower center", ncol=1, frameon=False)
    bx.axhline(1, color="0.6", lw=0.8)
    bx.set_ylabel("ratio to MODTRAN"); bx.set_xlabel("latitude [deg]"); bx.set_ylim(0.5, 2.0); bx.set_xlim(-90, 90)
    bx.set_xticks([-90, -60, -30, 0, 30, 60, 90])
    fig.tight_layout(h_pad=0.4)
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"modtran_latitude_cloudy{tag}.png", dpi=300)
    print(f"saved -> figures/modtran_latitude_cloudy{tag}.png")
    if tag == "_sap_o3b_rab_o3m":                                              # the paper's figure (the complete exact column)
        fig.savefig(FIG / "modtran_latitude_cloudy.png", dpi=300)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "run", "compare", "figure"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-gas", action="store_true")
    ap.add_argument("--material", default="silica", choices=["silica", "calcite", "dolomite", "alumina"],
                    help="round 48: the chain's kernel and exact column for another material in the same layer geometry (record tag _<material>; kernel/exact only)")
    ap.add_argument("--burden-scale", type=float, default=1.0,
                    help="scale the layer burden (round 33b: 0.1 = the monitoring scale, tau449 0.01); MODTRAN, run at 10 Tg, is scaled linearly, so only kernel/exact is a test")
    fa_mod = _load("paper2_modtran_fixed_angle") if "compare" in sys.argv or "figure" in sys.argv else None
    if fa_mod is not None:
        fa_mod.add_variant_options(ap)
    args = ap.parse_args()
    if args.mode == "build":
        build()
    elif args.mode == "run":
        run(args.workers)
    elif args.mode == "compare":
        compare(args)
    else:
        tag = fa_mod.variant_tag(args)
        make_figure(json.load(open(OUT / f"modtran_latitude_cloudy{tag}.json")), tag)


if __name__ == "__main__":
    main()
