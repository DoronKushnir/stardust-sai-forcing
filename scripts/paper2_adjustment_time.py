#!/usr/bin/env python3
"""Time scale of the stratospheric temperature adjustment to the silica layer (Sect. 4 of the paper:
the fraction of the final layer warming reached after 10, 30, 90 and 180 days).

The line-by-line columns and the longwave temperature Jacobian of paper2_lw_fdh_column.py are used
as they stand.  The stratospheric layers S obey
    C_i d(dT_i)/dt = dH_i + sum_k J_ik dT_k ,     C_i = c_p dp_i / g ,
with dH the instantaneous heating perturbation of the layer (shell at 20 km) and J the longwave
Jacobian at fixed gas optical depths.  The steady state is the full-column adjustment of the paper.
The script reports, at 10, 30, 90 and 180 days after the layer appears, the fraction of the final
temperature change at the layer and the fraction of the final change of the longwave flux at the
top (instantaneous -> adjusted).  Longwave only: the change of solar heating is not included.

Check only.  Output: outputs/paper2/adjustment_time.json
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
_sp = importlib.util.spec_from_file_location("fdh", _THIS.parent / "paper2_lw_fdh_column.py")
fdh = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(fdh)

OUT = _PARENT / "outputs" / "paper2" / "adjustment_time.json"
CP, G0, DAY = 1004.0, 9.80665, 86400.0
DAYS = (10.0, 30.0, 90.0, 180.0)


def run(atm: str, mat: str = "silica") -> dict:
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
    C = CP * (p_edge[:-1] - p_edge[1:]) / G0                      # J m^-2 K^-1 per layer

    a = fdh.weights("shell20", edges, prof["z_trop_km"])
    lam_c = np.geomspace(4.0e-6, 50.0e-6, fdh.srflw.N_LAM_LW)
    fresh = [(fdh.srflw.NOMINAL_RMED_NM, fdh.srflw.NOMINAL_SIGMA, 1.0)]
    r = np.interp(lam, lam_c, fdh.srflw.lw_abs_ratio(mat, fresh, lam_c), left=0.0, right=0.0)
    pert = fdh.field(tau + fdh.TAU_REF * a[:, None] * r[None, :], Bl, Bs)
    dF = pert["Fnet"] - base["Fnet"]
    dH = dF[:-1] - dF[1:]

    # d x/dt = M x + b on S, x = dT ;  M = C^-1 J_SS, b = C^-1 dH_S
    M = J[np.ix_(S, S)] / C[S][:, None]
    b = dH[S] / C[S]
    x_inf = np.linalg.solve(M, -b)
    w, V = np.linalg.eig(M)
    c0 = np.linalg.solve(V, -x_inf)                                # x(t) = x_inf + V exp(w t) c0
    j_pk = int(np.argmax(a[S]))
    top_inf = float(Gm[-1][S] @ x_inf)
    out = dict(atmosphere=atm, material=mat, z_trop_km=prof["z_trop_km"],
               dT_layer_final_K_per_tau448=float(x_inf[j_pk] / fdh.TAU_REF),
               slowest_time_days=float(-1.0 / (np.max(w.real) * DAY)),
               layer_local_time_days=float(-1.0 / (M[j_pk, j_pk] * DAY)), fractions={})
    for d in DAYS:
        x = (x_inf + (V * np.exp(w * d * DAY)[None, :]) @ c0).real
        out["fractions"][f"{d:.0f} d"] = dict(layer_temperature=float(x[j_pk] / x_inf[j_pk]),
                                              toa_longwave_adjustment=float((Gm[-1][S] @ x) / top_inf))
    # e-folding time of the layer temperature (time to reach 1 - 1/e of the final change)
    ts = np.linspace(0.5, 400.0, 800)
    fr = np.array([((x_inf + (V * np.exp(w * t * DAY)[None, :]) @ c0).real)[j_pk] / x_inf[j_pk] for t in ts])
    out["layer_time_to_63pct_days"] = float(np.interp(1.0 - np.exp(-1.0), fr, ts))
    return out


def main() -> None:
    R = {"note": __doc__.split("\n\n")[1], "columns": {}}
    for atm in ("tropical", "midlatitude summer", "midlatitude winter", "US standard"):
        o = run(atm)
        R["columns"][atm] = o
        print(f"{atm:20s} time to 63 %: {o['layer_time_to_63pct_days']:5.1f} d (local {o['layer_local_time_days']:.1f} d, slowest mode "
              f"{o['slowest_time_days']:.0f} d) | " + " | ".join(f"{k}: T {v['layer_temperature']:.2f}, flux {v['toa_longwave_adjustment']:.2f}"
                                                               for k, v in o["fractions"].items()))
    OUT.write_text(json.dumps(R, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
