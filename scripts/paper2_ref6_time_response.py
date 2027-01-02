#!/usr/bin/env python3
"""paper2_ref6_time_response.py -- equilibrium against monthly response.

Part A.  The time response of paper2_adjustment_time.py (the same equations, copied here so that it runs on all
six clear line-by-line columns and the four materials): the stratospheric layers S obey
    C_i d(dT_i)/dt = dH_i + sum_k J_ik dT_k ,   C_i = c_p dp_i / g ,
with dH the instantaneous longwave heating perturbation of the shell at 20 km and J the longwave temperature Jacobian
at fixed gas optical depths.  Reported: the fraction of the final change of the longwave flux at the top
(instantaneous -> adjusted) reached 10, 30, 90 and 180 days after the layer appears.

Part B.  The same linear response driven by a seasonally varying heating.  With the vertical shape of the heating
perturbation fixed, the adjustment at the top is the convolution of its equilibrium value with the impulse response,
    A(t) = int_0^inf r(s) A_eq(t - s) ds ,   r(s) = dR/ds ,   R(s) = 1 - sum_j c_j exp(w_j s)  (the step response of Part A),
so a periodic A_eq with Fourier coefficients a_k gives A_k = a_k sum_j c_j (-w_j) / (i omega_k - w_j).
A_eq of a month is e H of that month on the observed AIRS scene (monthly climatology; forms and deployed e of
paper2_lw_full_column.py), averaged over a latitude band; the layer temperature is the annual one (as in the monthly
product) or the monthly reanalysis climatology (variant).  Reported per month: the instantaneous value I, the
equilibrium adjusted value L_eq = I - A_eq, the time-dependent value L_t = I - A, the departure of L_t from L_eq, and
whether L_t lies outside the interval between I and L_eq of that month (it does whenever A is not between 0 and A_eq).

Not a climate calculation: longwave only, fixed gas optical depths, no dynamics, a single column's response kernel
for a latitude band, a steady layer (burden constant through the year), and the monthly means taken as mid-month
samples of a 12-point periodic series.

Output: outputs/paper2/ref6_time_response.json
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent


def _load(name, fn):
    sp = importlib.util.spec_from_file_location(name, _THIS.parent / fn)
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m


lwfull = _load("lwfull", "paper2_lw_full_column.py")
fdh = _load("fdh", "paper2_lw_fdh_column.py")
qp, srflw, ext2alb = lwfull.qp, lwfull.srflw, lwfull.ext2alb

REC = _PARENT / "outputs" / "paper2"
OUT = REC / "ref6_time_response.json"
CP, G0, DAY, YEAR = 1004.0, 9.80665, 86400.0, 365.25
DAYS = (10.0, 30.0, 90.0, 180.0)
MATS = ("silica", "calcite", "dolomite", "alumina")
CLEAR = ("tropical", "midlatitude summer", "midlatitude winter", "subarctic summer", "subarctic winter", "US standard")
# latitude bands of the demonstration and the column whose response kernel is used for each
DEMO = {"tropical, 0-20 N": dict(band=(0.0, 20.0), kernels=("tropical",)),
        "midlatitude, 40-60 N": dict(band=(40.0, 60.0), kernels=("midlatitude summer", "midlatitude winter"))}
DEMO_MATS = ("silica", "alumina")
D_A = lwfull.D_A


def kernel(atm: str) -> dict:
    """Modes of the stratospheric response of one column, and the step-response weights of every material."""
    E = fdh.EDGES_KM
    prof = fdh.load_atm(atm)
    layers = [fdh.layer_spectra(atm, E[i], E[i + 1]) for i in range(len(E) - 1)]
    edges = np.array(E, float)
    nu = layers[0]["nu"]; lam = 1.0e-2 / nu
    N = len(layers)
    tau = np.array([sum(la[f"tau_{g}"] for g in fdh.GASES) for la in layers])
    Tl = np.array([float(la["t_emis"]) for la in layers])
    Bl = np.array([fdh.planck_nu(nu, t) for t in Tl]); Bs = fdh.planck_nu(nu, float(prof["T"][0]))
    dB = np.array([fdh.dplanck_nu(nu, t) for t in Tl])
    base = fdh.field(tau, Bl, Bs)
    Gm = fdh.jacobian(tau, dB)
    J = Gm[:-1, :] - Gm[1:, :]
    i_trop = int(np.argmax(edges >= prof["z_trop_km"] - 1e-6))
    S = np.arange(i_trop, N)
    p_edge = np.exp(np.interp(edges * 1e3, prof["z"], np.log(prof["p"])))
    C = CP * (p_edge[:-1] - p_edge[1:]) / G0
    a = fdh.weights("shell20", edges, prof["z_trop_km"])
    lam_c = np.geomspace(4.0e-6, 50.0e-6, srflw.N_LAM_LW)
    fresh = [(srflw.NOMINAL_RMED_NM, srflw.NOMINAL_SIGMA, 1.0)]
    M = J[np.ix_(S, S)] / C[S][:, None]
    w, V = np.linalg.eig(M)
    Vinv = np.linalg.inv(V)
    j_pk = int(np.argmax(a[S]))
    out = dict(z_trop_km=prof["z_trop_km"], slowest_time_days=float(-1.0 / (np.max(w.real) * DAY)),
               max_imag_over_real_of_eigenvalues=float(np.max(np.abs(w.imag) / np.abs(w.real))), w=w, materials={})
    for mat in MATS:
        r = np.interp(lam, lam_c, srflw.lw_abs_ratio(mat, fresh, lam_c), left=0.0, right=0.0)
        pert = fdh.field(tau + fdh.TAU_REF * a[:, None] * r[None, :], Bl, Bs)
        dF = pert["Fnet"] - base["Fnet"]
        dH = dF[:-1] - dF[1:]
        b = dH[S] / C[S]
        x_inf = np.linalg.solve(M, -b)
        c0 = Vinv @ (-x_inf)                                     # x(t) = x_inf + V exp(w t) c0
        top_inf = float(Gm[-1][S] @ x_inf)
        cj = -(Gm[-1][S] @ V) * c0 / top_inf                     # R(t) = 1 - sum_j cj exp(w_j t)
        fr = {}
        for d in DAYS:
            x = (x_inf + (V * np.exp(w * d * DAY)[None, :]) @ c0).real
            fr[f"{d:.0f} d"] = dict(toa_longwave_adjustment=float((Gm[-1][S] @ x) / top_inf),
                                    layer_temperature=float(x[j_pk] / x_inf[j_pk]))
        # transfer function of the top adjustment at the annual and semi-annual frequencies
        tf = {}
        for k in (1, 2):
            om = 2.0 * np.pi * k / (YEAR * DAY)
            Tk = np.sum(cj * (-w) / (1j * om - w))
            tf[f"harmonic_{k}"] = dict(amplitude=float(abs(Tk)), lag_days=float(-np.angle(Tk) / om / DAY))
        out["materials"][mat] = dict(fractions=fr, transfer=tf, cj=cj, sum_cj=float(np.sum(cj).real),
                                     irf_toa=float(-dF[-1] / fdh.TAU_REF), adjustment_toa=float(top_inf / fdh.TAU_REF),
                                     sarf_toa=float(-(dF[-1] + top_inf) / fdh.TAU_REF))
    return out


def monthly_forms(lat: np.ndarray, r_c: np.ndarray, lam_c: np.ndarray, T_of_month) -> tuple[np.ndarray, np.ndarray]:
    """I and H of paper2_lw_full_column.forms for each month: (12, lat)."""
    lw = qp.lwab_module()
    lam, tbar, W = qp.above_slab(20.0)
    r = qp.on_grid(lam, lam_c, r_c)
    ok = tbar >= lw.TBAR_MIN
    I = np.zeros((12, len(lat))); H = np.zeros((12, len(lat)))
    for m in range(12):
        T = T_of_month(m)
        U_toa = lw.airs.scene_U_toa(lam, lat, "all", months=[m])
        B = np.array([np.pi * ext2alb.planck_B(lam, float(t)) for t in T])
        U = np.where(ok[None, :], (U_toa - W[None, :]) / np.where(ok, tbar, 1.0)[None, :], B)
        I[m] = np.trapezoid(tbar[None, :] * r[None, :] * (D_A * U - 2.0 * B), lam, axis=1)
        H[m] = np.trapezoid(r[None, :] * (D_A * (U + W[None, :]) - 4.0 * B), lam, axis=1)
    return I, H


def respond(A_eq: np.ndarray, w: np.ndarray, cj: np.ndarray) -> np.ndarray:
    """Periodic steady response of the top adjustment to the 12 monthly equilibrium values."""
    ak = np.fft.rfft(A_eq)
    om = 2.0 * np.pi * np.arange(len(ak)) / (YEAR * DAY)
    Tk = np.array([np.sum(cj * (-w) / (1j * o - w)) for o in om])
    return np.fft.irfft(ak * Tk, n=12)


def main() -> None:
    R: dict = dict(note=__doc__.split("Output:")[0].strip(), days=DAYS, columns={}, seasonal={})
    K = {}
    for atm in CLEAR:
        K[atm] = kernel(atm)
        k = K[atm]
        R["columns"][atm] = dict(z_trop_km=k["z_trop_km"], slowest_time_days=k["slowest_time_days"],
                                 max_imag_over_real_of_eigenvalues=k["max_imag_over_real_of_eigenvalues"],
                                 materials={m: {kk: v for kk, v in d.items() if kk != "cj"} for m, d in k["materials"].items()})
        print(f"{atm:20s} slowest mode {k['slowest_time_days']:.0f} d | " + " | ".join(
            f"{m}: 30 d {d['fractions']['30 d']['toa_longwave_adjustment']:.3f}, 90 d {d['fractions']['90 d']['toa_longwave_adjustment']:.3f}"
            for m, d in k["materials"].items()), flush=True)
    rng = {}
    for d in ("30 d", "90 d"):
        for grp, mats in (("silica", ("silica",)), ("all_materials", MATS)):
            for cset, cols in (("archived_four_columns", ("tropical", "midlatitude summer", "midlatitude winter", "US standard")), ("six_columns", CLEAR)):
                v = [K[c]["materials"][m]["fractions"][d]["toa_longwave_adjustment"] for c in cols for m in mats]
                rng.setdefault(d, {})[f"{grp}, {cset}"] = [float(min(v)), float(max(v))]
    R["toa_adjustment_fraction_range"] = rng
    print("ranges of the top-of-atmosphere fraction:", json.dumps(rng))
    arch = json.load(open(REC / "adjustment_time.json"))["columns"]
    R["check_against_archived_record_max_abs"] = float(max(
        abs(K[c]["materials"]["silica"]["fractions"][d]["toa_longwave_adjustment"] - arch[c]["fractions"][d]["toa_longwave_adjustment"])
        for c in arch for d in arch[c]["fractions"]))
    print("max |difference| from the archived record (silica, four columns):", R["check_against_archived_record_max_abs"])

    # ---------------- Part B: seasonal driving ----------------
    full = json.load(open(REC / "lw_full_column.json"))
    tl = json.load(open(REC / "layer_temperature.json"))
    lat = np.arange(-89.5, 90.0, 1.0)
    wgt = np.cos(np.deg2rad(lat))
    T_ann = srflw.t_layer(lat)
    T_mon = np.array([np.interp(lat, np.array(tl["lat"], float), np.array(tl["T_monthly_K"], float)[m]) for m in range(12)])
    lam_c = np.geomspace(4.0e-6, 50.0e-6, srflw.N_LAM_LW)
    fresh = [(srflw.NOMINAL_RMED_NM, srflw.NOMINAL_SIGMA, 1.0)]
    for mat in DEMO_MATS:
        r_c = srflw.lw_abs_ratio(mat, fresh, lam_c)
        e_i = np.array(full["states"][mat]["by_lat"]["e"], float)
        for tvar, Tfun in (("annual_layer_temperature", lambda m: T_ann), ("monthly_layer_temperature", lambda m: T_mon[m])):
            I, H = monthly_forms(lat, r_c, lam_c, Tfun)
            if tvar == "annual_layer_temperature":
                chk = float(np.max(np.abs(I.mean(axis=0) - np.array(full["states"][mat]["by_lat"]["I"])) / np.abs(np.array(full["states"][mat]["by_lat"]["I"]))))
                R.setdefault("check_mean_of_months_against_annual_I_max_rel", {})[mat] = chk
            for name, cfg in DEMO.items():
                lo, hi = cfg["band"]
                msk = (lat >= lo) & (lat < hi)
                bm = lambda x: np.sum(x[:, msk] * wgt[msk][None, :], axis=1) / np.sum(wgt[msk])   # noqa: E731
                Ib, Hb, Aeq = bm(I), bm(H), bm(e_i[None, :] * H)
                Leq = Ib - Aeq
                for kn in cfg["kernels"]:
                    km = K[kn]["materials"][mat]
                    A = respond(Aeq, K[kn]["w"], km["cj"])
                    Lt = Ib - A
                    lo_i, hi_i = np.minimum(Ib, Leq), np.maximum(Ib, Leq)
                    outside = (Lt < lo_i - 1e-12) | (Lt > hi_i + 1e-12)
                    dep = Lt - Leq
                    rec = dict(band_deg=[lo, hi], response_kernel_column=kn, material=mat, layer_temperature=tvar,
                               units="W m^-2 per unit 448-nm optical depth, months January..December",
                               I=Ib.tolist(), H=Hb.tolist(), A_equilibrium=Aeq.tolist(), A_time_dependent=A.tolist(),
                               L_equilibrium=Leq.tolist(), L_time_dependent=Lt.tolist(),
                               departure=dep.tolist(), departure_over_L_equilibrium=(dep / Leq).tolist(),
                               departure_over_I_minus_L_equilibrium=(dep / (Ib - Leq)).tolist(),
                               outside_interval_between_I_and_L_equilibrium=[bool(x) for x in outside],
                               n_months_outside=int(outside.sum()),
                               H_annual_mean=float(Hb.mean()), H_min=float(Hb.min()), H_max=float(Hb.max()),
                               H_seasonal_half_range_over_mean=float(0.5 * (Hb.max() - Hb.min()) / abs(Hb.mean())),
                               max_abs_departure=float(np.max(np.abs(dep))),
                               max_abs_departure_over_L_equilibrium=float(np.max(np.abs(dep / Leq))),
                               rms_departure_over_L_equilibrium=float(np.sqrt(np.mean((dep / Leq) ** 2))),
                               annual_mean_departure=float(dep.mean()),
                               annual_harmonic=km["transfer"]["harmonic_1"])
                    R["seasonal"].setdefault(mat, {}).setdefault(tvar, {}).setdefault(name, {})[kn] = rec
                    print(f"\n{mat}, {name}, kernel {kn}, {tvar}: H {Hb.min():.2f}..{Hb.max():.2f} (mean {Hb.mean():.2f}); annual harmonic "
                          f"amplitude {km['transfer']['harmonic_1']['amplitude']:.3f}, lag {km['transfer']['harmonic_1']['lag_days']:.0f} d")
                    print("   month  I      L_eq   L_t    (L_t-L_eq)/L_eq   outside")
                    for m in range(12):
                        print(f"   {m + 1:3d} {Ib[m]:7.3f} {Leq[m]:7.3f} {Lt[m]:7.3f}   {100 * dep[m] / Leq[m]:+6.2f} %        {'yes' if outside[m] else 'no'}")
                    print(f"   max |departure| {rec['max_abs_departure']:.3f} ({100 * rec['max_abs_departure_over_L_equilibrium']:.2f} % of L_eq), "
                          f"months outside the interval: {rec['n_months_outside']} of 12, annual-mean departure {rec['annual_mean_departure']:+.2e}")
    OUT.write_text(json.dumps(R, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
