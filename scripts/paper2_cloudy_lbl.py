#!/usr/bin/env python3
"""The heating form of Paper 2 against the exact line-by-line heating on cloudy columns (item 9 of
an internal verification note: the earlier check was on clear columns only).

The column is that of validate_q_lbl.py (US standard, HITRAN line by line, four-node angular
quadrature).  A cloud of longwave emissivity eps is placed with its top at an interface z_c: the
upward radiance leaving z_c is (1 - eps) I_below + eps B(T(z_c)).  For each cloud the exact heating
of the thin layer at 20 km,  int r_abs [Phi_up + Phi_dn - 4 pi B(T_lay)],  is compared with the form
of the chain built on the column's own top-of-atmosphere spectrum,
    U = (F_toa - W) / tbar ,   q = int r_abs [1.90 (U + W) - 4 pi B(T_lay)] ,
and with the conventions of the forcing chain (D = 1.66, 2 D pi B).  It also gives the reduction of
the heating and of the instantaneous effect by the cloud, with the reduction of the window flux, so
that the cloud sensitivity can be compared with radiative-transfer runs on model columns.

Check only.  Output: outputs/paper2/cloudy_lbl.json
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
_sp = importlib.util.spec_from_file_location("vq", _THIS.parent / "validate_q_lbl.py")
vq = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(vq)
ext2alb, srflw, lwab = vq.ext2alb, vq.srflw, vq.lwab

OUT = _PARENT / "outputs" / "paper2" / "cloudy_lbl.json"
CLOUDS = [(None, 0.0)] + [(z, e) for z in (3.0, 6.0, 9.0, 12.0, 16.0) for e in (1.0, 0.5)]


def field(layers, lam, t_s, z_c, eps):
    x, w = np.polynomial.legendre.leggauss(vq.N_MU)
    mu, wq = 0.5 * (x + 1.0), 0.5 * w
    tau = np.array([sum(la[f"tau_{g}"] for g in vq.GASES) for la in layers])
    B_lay = np.array([ext2alb.planck_B(lam, float(la["t_emis"])) for la in layers])
    i_int = vq.EDGES_KM.index(vq.Z_INTERFACE_M / 1e3)
    i_c = None if z_c is None else vq.EDGES_KM.index(z_c)
    t_c = None if z_c is None else 0.5 * (float(layers[i_c - 1]["t_emis"]) + float(layers[i_c]["t_emis"]))

    def upward(at):
        I = np.zeros((vq.N_MU, len(lam)))
        for k, m in enumerate(mu):
            Ik = ext2alb.planck_B(lam, t_s).copy()
            for i in range(0, at):
                if i_c is not None and i == i_c:
                    Ik = (1.0 - eps) * Ik + eps * ext2alb.planck_B(lam, t_c)
                t_i = np.exp(-tau[i][::-1] / m)
                Ik = Ik * t_i + B_lay[i] * (1.0 - t_i)
            I[k] = Ik
        return I

    def downward(at):
        I = np.zeros((vq.N_MU, len(lam)))
        for k, m in enumerate(mu):
            t_cum = np.ones(len(lam))
            for i in range(at, len(layers)):
                t_i = np.exp(-tau[i][::-1] / m)
                I[k] += B_lay[i] * (1.0 - t_i) * t_cum
                t_cum = t_cum * t_i
        return I

    I_up, I_dn, I_toa = upward(i_int), downward(i_int), upward(len(layers))
    f = lambda I: 2.0 * np.pi * np.einsum("k,k,kl->l", wq, mu, I)       # noqa: E731
    p = lambda I: 2.0 * np.pi * np.einsum("k,kl->l", wq, I)             # noqa: E731
    return dict(F_up=f(I_up), Phi_up=p(I_up), F_dn=f(I_dn), Phi_dn=p(I_dn), F_toa=f(I_toa), t_cloud=t_c)


def main() -> None:
    layers = [vq.layer_spectra(vq.EDGES_KM[i], vq.EDGES_KM[i + 1]) for i in range(len(vq.EDGES_KM) - 1)]
    nu = layers[0]["nu"]
    lam = (1.0e-2 / nu)[::-1]
    nu_a = 1e-2 / lam
    win = (nu_a >= 800.0) & (nu_a <= 1250.0)
    t_s = float(vq.us_standard_atmosphere(np.linspace(0.0, 60e3, 241)).temperature_k[0])

    above = layers[vq.EDGES_KM.index(20.0):]
    tau_ab_i = [sum(la[f"tau_{g}"] for g in vq.GASES)[::-1] for la in above]
    tau_above = sum(tau_ab_i)
    t_dw = np.where(tau_above > 1e-12, sum(t * float(la["t_emis"]) for t, la in zip(tau_ab_i, above))
                    / np.where(tau_above > 0, tau_above, 1.0), 230.0)
    W = (1.0 - np.exp(-vq.D_LW * tau_above)) * np.pi * ext2alb.planck_B(lam, 1.0) * 0.0
    _H, _C, _K = 6.62607015e-34, 2.99792458e8, 1.380649e-23
    W = (1.0 - np.exp(-vq.D_LW * tau_above)) * np.pi * (2.0 * _H * _C**2 / lam**5) / np.expm1(_H * _C / (lam * _K * t_dw))
    tbar = np.exp(-vq.D_LW * tau_above)
    B_l = np.pi * ext2alb.planck_B(lam, vq.T_LAY)

    lam_c = np.geomspace(4.0e-6, 50.0e-6, srflw.N_LAM_LW)
    fresh = [(srflw.NOMINAL_RMED_NM, srflw.NOMINAL_SIGMA, 1.0)]
    r = {m: np.interp(lam, lam_c, srflw.lw_abs_ratio(m, fresh, lam_c), left=0.0, right=0.0) for m in ("silica", "alumina", "calcite")}

    R: dict = {"column": "US standard, HITRAN line by line, 4 Gauss nodes", "T_lay": vq.T_LAY, "cases": []}
    clear = None
    for z_c, eps in CLOUDS:
        fl = field(layers, lam, t_s, z_c, eps)
        ok = tbar >= lwab.TBAR_MIN
        U = np.where(ok, (fl["F_toa"] - W) / np.where(ok, tbar, 1.0), B_l)
        c = dict(cloud_top_km=z_c, emissivity=eps, cloud_top_T=fl["t_cloud"],
                 olr=float(np.trapezoid(fl["F_toa"], lam)), window_flux_toa=float(np.trapezoid(np.where(win, fl["F_toa"], 0), lam)),
                 D_window=float(np.trapezoid(np.where(win, fl["Phi_up"], 0), lam) / np.trapezoid(np.where(win, fl["F_up"], 0), lam)))
        for m, ra in r.items():
            exact = float(np.trapezoid(ra * (fl["Phi_up"] + fl["Phi_dn"] - 4.0 * B_l), lam))
            form = float(np.trapezoid(ra * (1.9 * (U + W) - 4.0 * B_l), lam))
            conv = float(np.trapezoid(ra * (vq.D_LW * (U + W) - 2.0 * vq.D_LW * B_l), lam))
            # instantaneous effect above the layer: exact (flux absorbed from below minus upward emission)
            top_exact = float(np.trapezoid(ra * (fl["Phi_up"] - 2.0 * B_l), lam))
            c[m] = dict(exact=exact, form_phys19=form, form_conv166=conv, top_exact=top_exact,
                        D_absorption_weighted=float(np.trapezoid(ra * fl["Phi_up"], lam) / np.trapezoid(ra * fl["F_up"], lam)))
        if z_c is None:
            clear = c
        R["cases"].append(c)

    print(f"{'cloud':>14s} {'OLR':>6s} {'win':>6s} {'D_win':>6s} | silica: exact  form  form/exact  H/clear  top/clear  win/clear | "
          "alumina form/exact H/clear | calcite exact form")
    for c in R["cases"]:
        tag = "clear" if c["cloud_top_km"] is None else f"{c['cloud_top_km']:.0f} km e={c['emissivity']:.1f}"
        s, a, ca = c["silica"], c["alumina"], c["calcite"]
        for m in ("silica", "alumina"):
            c[m]["form_over_exact"] = c[m]["form_phys19"] / c[m]["exact"]
            c[m]["heating_over_clear"] = c[m]["exact"] / clear[m]["exact"]
            c[m]["top_over_clear"] = c[m]["top_exact"] / clear[m]["top_exact"]
        c["window_over_clear"] = c["window_flux_toa"] / clear["window_flux_toa"]
        print(f"{tag:>14s} {c['olr']:6.1f} {c['window_flux_toa']:6.1f} {c['D_window']:6.3f} | {s['exact']:6.2f} {s['form_phys19']:6.2f} "
              f"{s['form_over_exact']:7.3f} {s['heating_over_clear']:8.3f} {s['top_over_clear']:8.3f} {c['window_over_clear']:8.3f} | "
              f"{a['form_over_exact']:7.3f} {a['heating_over_clear']:7.3f} | {ca['exact']:6.2f} {ca['form_phys19']:6.2f}")
    # sensitivity of the silica heating to the window flux, across the clouds: d ln H / d ln F_win
    sl = [(np.log(c["silica"]["heating_over_clear"]) / np.log(c["window_over_clear"])) for c in R["cases"][1:]]
    R["silica_dlnH_dlnFwin"] = dict(min=float(min(sl)), max=float(max(sl)))
    st = [(np.log(c["silica"]["top_over_clear"]) / np.log(c["window_over_clear"])) for c in R["cases"][1:]]
    R["silica_dlnTop_dlnFwin"] = dict(min=float(min(st)), max=float(max(st)))
    print("silica d ln H / d ln F_win:", R["silica_dlnH_dlnFwin"], "  d ln top / d ln F_win:", R["silica_dlnTop_dlnFwin"])
    OUT.write_text(json.dumps(R, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
