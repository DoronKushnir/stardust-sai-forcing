"""paper2_fig3_spectral_bands.py -- the chain's exact column against MODTRAN band
by band on two clear columns (Paper 2 round 33).

MODTRAN 6 was run in-house with the spectral flux file (FLAGS[6] = 'T',
MLFLX = 1: TOA fluxes per 5 nm with a 10-nm slit) on two clear-sky columns
of the model's reference state on day 91 (the equator at mu0 = 0.47 and 44 N
at mu0 = 0.46, the columns' own gray surface albedo, the Fig.-3 silica layer
on and off; outputs/paper2/modtran_spectral_runs/, the inputs are the case
files of paper2_modtran_latitude_cloudy.py with the flux output switched on;
the equatorial column also without ozone, with 16 and 32 DISORT streams, and
at 540-560 nm).  The chain's exact doubling--adding column is evaluated per
wavelength on the same columns in the variants of paper2_modtran_fixed_angle.py
(the reference's layer sampling and solar spectrum, the Rayleigh column above
the layer, the ozone above it per direction and below it as a slab), and the
forcing is compared per band.

Writes outputs/paper2/fig3_spectral_bands.json.
Usage: python scripts/paper2_fig3_spectral_bands.py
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
_sp = importlib.util.spec_from_file_location("fa", _THIS.parent / "paper2_modtran_fixed_angle.py")
fa = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(fa)
rl, srfgeo, ext2alb, specscene, rx, ca, gasabs = fa.rl, fa.srfgeo, fa.ext2alb, fa.specscene, fa.rx, fa.ca, fa.gasabs
RUNS = _PARENT / "outputs" / "paper2" / "modtran_spectral_runs"
OUT = _PARENT / "outputs" / "paper2"
BANDS = [(300, 350), (350, 400), (400, 450), (450, 500), (500, 550), (550, 600), (600, 700), (700, 850), (850, 1000), (1000, 1500), (1500, 2500)]
COLUMNS = (("spec_lat_Lp00_TAUC0_ZNTH061.8", 0.0), ("spec_lat_Lp44_TAUC0_ZNTH062.5", 44.0))


def read_flx(fn: Path):
    """TOA upward diffuse and direct solar flux per nm [W m-2 nm-1] against wavelength [nm], ascending."""
    L = open(fn).read().splitlines(); k = [i for i, l in enumerate(L) if l.strip().startswith("WAVLEN")][0]
    rows = []
    for l in L[k + 3:]:
        s = l.split()
        if len(s) < 7:
            break
        try:
            rows.append([float(x) for x in s])
        except ValueError:
            break
    A = np.array(rows); A = A[np.argsort(A[:, 0])]
    return A[:, 0], A[:, 4] * 1e4, A[:, 6] * 1e4


def main() -> None:
    import netCDF4 as nc
    ds = nc.Dataset(fa.MOD_DIR / "rad_ref.nc")
    lat_ref = ds.variables["lat"][:].filled(np.nan)
    dsd = {"lev": ds.variables["lev"][:].filled(np.nan), "O3": ds.variables["O3"][:].filled(0.0)}; q_ref = ds.variables["q"][:].filled(0.0); ds.close()
    n_o3 = fa.ozone_above(dsd, fa.Z_LAYER_KM); n_tot = fa.ozone_above(dsd, 0.0)
    lev = dsd["lev"]; mid = 0.5 * (lev[:-1] + lev[1:]); edges = np.concatenate([[0.0], mid, [1013.25]]) * 100.0
    W_ref = (q_ref * np.diff(edges)[None, :]).sum(axis=1) / 9.80665 / 10.0
    ens0 = srfgeo.ensemble_phase("silica", rl.R_PART_NM, rl.SIGMA); lam = ens0["lam_m"]
    m_p = rl.RHO * (4.0 / 3.0) * np.pi * (rl.R_PART_NM * 1e-9) ** 3; N_col = (rl.M_TOT_TG * 1e9 / rl.A_EARTH) / m_p
    f_below = 1.0 - np.exp(-fa.Z_LAYER_KM / specscene.H_RAYLEIGH_KM)
    tau_rb = specscene.rayleigh_tau(lam) * f_below; tau_ra = specscene.rayleigh_tau(lam) * (1.0 - f_below)
    sig_o3 = np.nan_to_num(fa.xsec_ozone_serdyuchenko(lam), nan=0.0)
    mu, w = ca.gauss01(ca.N_MU); flux_w = 2.0 * w * mu; Id = np.eye(len(mu)); P_ray = rx._phase_m0(mu, mu)
    path_ij = 1.0 / mu[:, None] + 1.0 / mu[None, :]
    ens_sap = fa.sap_optics(ens0, N_col)

    def chain(ens, s_l, mu0, a_s, W, n_ab, n_below, ozone=True, ray_above=False, o3_matrix=False):
        """the exact column's forcing per unit wavelength [W m-2 m-1] and the scene albedo (no layer) per wavelength."""
        tau = N_col * ens["k_ext"]; omega = ens["omega"]; P_ens = ens["P_ens"]; theta = ens["theta"]
        G = gasabs.GasTable(lam, s_l); Dm = G.darkening_matrix(mu, W, 1.0)
        t_o3 = np.exp(-sig_o3 * n_ab * (1.0 / mu0 + 2.0)) if (ozone and not o3_matrix) else np.ones(len(lam))
        dR = np.zeros(len(lam)); A0 = np.zeros(len(lam))
        for j in range(len(lam)):
            Pr = ca.phase_m0(P_ens[j], theta, mu, True); Pt = ca.phase_m0(P_ens[j], theta, mu, False)
            r_a, t_a = ca.layer_by_doubling(tau[j], omega[j], Pr, Pt, mu, w)
            r_R, t_R = ca.layer_by_doubling(tau_rb[j], 1.0, P_ray, P_ray, mu, w)
            r_s = a_s * np.ones((len(mu), 1)) @ flux_w[None, :] * Dm[j]
            Q = np.linalg.inv(Id - r_s @ r_R); r_sc = r_R + t_R @ Q @ r_s @ t_R
            if ozone and n_below > 0:
                r_sc = r_sc * np.exp(-sig_o3[j] * n_below * path_ij)
            Q = np.linalg.inv(Id - r_sc @ r_a); r_tot = r_a + t_a @ Q @ r_sc @ t_a
            if ozone and o3_matrix:
                D_ab = np.exp(-sig_o3[j] * n_ab * path_ij); r_tot = r_tot * D_ab; r_sc = r_sc * D_ab
            if ray_above:
                r_ab, t_ab = ca.layer_by_doubling(tau_ra[j], 1.0, P_ray, P_ray, mu, w)
                Q = np.linalg.inv(Id - r_tot @ r_ab); r_tot = r_ab + t_ab @ Q @ r_tot @ t_ab
                Q = np.linalg.inv(Id - r_sc @ r_ab); r_sc = r_ab + t_ab @ Q @ r_sc @ t_ab
            dR[j] = np.interp(mu0, mu, flux_w @ r_tot / flux_w) - np.interp(mu0, mu, flux_w @ r_sc / flux_w)
            A0[j] = np.interp(mu0, mu, flux_w @ r_sc / flux_w)
        return -rl.S0 * mu0 * s_l * t_o3 * dR, t_o3 * A0

    def bands_of(F_lam, wl, dF_mod):
        lf = np.arange(300.0, 2500.1, 1.0) * 1e-9; Ff = np.interp(lf, lam, F_lam)
        out = {}
        for lo, hi in BANDS:
            sm = (wl >= lo) & (wl <= hi); sc = (lf >= lo * 1e-9) & (lf <= hi * 1e-9)
            m = float(np.trapezoid(dF_mod[sm], wl[sm])); c = float(np.trapezoid(Ff[sc], lf[sc]))
            out[f"{lo}-{hi}"] = dict(modtran=m, chain=c, ratio=c / m, modtran_share=m / float(np.trapezoid(dF_mod, wl)))
        return out

    VARIANTS = [("column as in round 32", dict(ens="mie", sun="planck")),
                ("+ the reference's layer sampling", dict(ens="sap", sun="planck")),
                ("+ MODTRAN's solar spectrum", dict(ens="sap", sun="modtran")),
                ("+ Rayleigh above the layer", dict(ens="sap", sun="modtran", ray_above=True)),
                ("+ ozone above per direction", dict(ens="sap", sun="modtran", ray_above=True, o3_matrix=True)),
                ("+ ozone below the layer (complete)", dict(ens="sap", sun="modtran", ray_above=True, o3_matrix=True, o3_below=True))]
    rec = dict(note="band-by-band forcing of the Fig.-3 silica layer: MODTRAN 6 spectral fluxes (outputs/paper2/modtran_spectral_runs) against "
                    "the chain's exact doubling-adding column on the same columns, the column terms of round 33 added one by one; "
                    "'ratio' = chain / MODTRAN per band, 'broadband' over 300-2500 nm (MODTRAN) and the chain's full grid",
               bands=[f"{lo}-{hi}" for lo, hi in BANDS], columns={})
    for base, latv in COLUMNS:
        c = json.load(open(RUNS / f"{base}.json"))["MODTRAN"][0]["MODTRANINPUT"]
        mu0 = float(np.cos(np.radians(c["GEOMETRY"]["PARM2"]))); a_s = float(c["SURFACE"]["SURREF"]); i = int(np.argmin(np.abs(lat_ref - latv)))
        wl, up0, d0 = read_flx(RUNS / f"{base}.flx"); _, up1, _ = read_flx(RUNS / f"{base}_LAYER.flx"); dF = -(up1 - up0)
        col = dict(lat=latv, mu0=mu0, a_s=a_s, modtran_broadband=float(np.trapezoid(dF, wl)), modtran_albedo=float(np.trapezoid(up0, wl) / np.trapezoid(d0, wl)), variants={})
        print(f"\n### lat {latv}, mu0 {mu0:.3f}, a_s {a_s:.3f}: MODTRAN broadband {col['modtran_broadband']:.4f} W/m2, albedo {col['modtran_albedo']:.4f}")
        print(f"  {'variant':36s} {'bb':>8} {'ratio':>6} | " + " ".join(f"{lo:>5d}" for lo, hi in BANDS))
        for name, opt in VARIANTS:
            ens = ens_sap if opt["ens"] == "sap" else ens0
            s_l = fa.solar_spectrum(lam, opt["sun"])
            F_lam, A_lam = chain(ens, s_l, mu0, a_s, float(W_ref[i]), float(n_o3[i]), float(n_tot[i] - n_o3[i]) if opt.get("o3_below") else 0.0,
                                 ray_above=opt.get("ray_above", False), o3_matrix=opt.get("o3_matrix", False))
            bb = float(np.trapezoid(F_lam, lam)); b = bands_of(F_lam, wl, dF)
            col["variants"][name] = dict(broadband=bb, broadband_ratio=bb / col["modtran_broadband"], scene_albedo=float(np.trapezoid(s_l * A_lam, lam)), bands=b)
            print(f"  {name:36s} {bb:8.4f} {bb / col['modtran_broadband']:6.3f} | " + " ".join(f"{b[k]['ratio']:5.2f}" for k in rec["bands"]))
        # the no-ozone and stream-count checks of the equatorial column
        if (RUNS / f"{base}_NOO3.flx").exists():
            _, u0, _ = read_flx(RUNS / f"{base}_NOO3.flx"); _, u1, _ = read_flx(RUNS / f"{base}_NOO3_LAYER.flx"); dFn = -(u1 - u0)
            s_l = fa.solar_spectrum(lam, "modtran")
            F_lam, _ = chain(ens_sap, s_l, mu0, a_s, float(W_ref[i]), float(n_o3[i]), 0.0, ozone=False, ray_above=True)
            b = bands_of(F_lam, wl, dFn)
            col["no_ozone"] = dict(modtran_broadband=float(np.trapezoid(dFn, wl)), chain_broadband=float(np.trapezoid(F_lam, lam)), bands=b)
            print(f"  {'no ozone (complete column)':36s} {col['no_ozone']['chain_broadband']:8.4f} {col['no_ozone']['chain_broadband'] / col['no_ozone']['modtran_broadband']:6.3f} | "
                  + " ".join(f"{b[k]['ratio']:5.2f}" for k in rec["bands"]))
        for n in (16, 32):
            if (RUNS / f"{base}_NSTR{n}.flx").exists():
                _, u0, _ = read_flx(RUNS / f"{base}_NSTR{n}.flx"); _, u1, _ = read_flx(RUNS / f"{base}_NSTR{n}_LAYER.flx")
                col[f"nstr{n}_over_nstr8"] = float(np.trapezoid(-(u1 - u0), wl) / col["modtran_broadband"])
                print(f"  DISORT {n} streams / 8 streams: {col[f'nstr{n}_over_nstr8']:.4f}")
        rec["columns"][base] = col
    with open(OUT / "fig3_spectral_bands.json", "w") as fh:
        rec["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
        json.dump(rec, fh, indent=1)
    print("\nwrote outputs/paper2/fig3_spectral_bands.json")


if __name__ == "__main__":
    main()
