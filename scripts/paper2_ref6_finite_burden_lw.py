"""paper2_ref6_finite_burden_lw.py -- the adopted longwave factor of a layer that is not thin.

The adopted factor (paper2_lw_full_column.py) is, per unit optical depth at 448 nm and per latitude,

    L = I - e H,   I = int tbar r [D_a U - 2 B] dl,   H = int r [D_a (U + W) - 4 B] dl,     D_a = 1.90, B = pi B_lambda(T_layer)

with r(lambda) the absorption per unit extinction at 448 nm.  Both are the thin limit of a slab of absorption optical
depth x = r tau.  Here the thin absorptance D_a x and the thin emissivity 2 x are replaced, per wavelength, by those of an
isothermal, purely absorbing slab:

    absorptance of the upwelling (and of the downwelling) flux
        a(x) = 1 - [E3(x) + b E4(x)] / (1/2 + b/3),     intensity  ~ 1 + b mu  over the hemisphere,
        b = 0.375 fixed so that a(x) -> D_a x with D_a = 1.90 (the chain's secant; an isotropic field, b = 0, has 2)
    flux emissivity of each face (isotropic source)
        eps(x) = 1 - 2 E3(x) -> 2 x

    I(tau) = int tbar [a U - eps B] dl,     H(tau) = int [a (U + W) - 2 eps B] dl,     L(tau) = I(tau) - e H(tau)

with the scene (U, W, tbar), the layer temperature and e(latitude) exactly those of the adopted record.  Variant
'single_secant': a = 1 - exp(-D_a x), eps = 1 - exp(-2 x) (one effective direction; saturates less).

Assumptions, stated: no scattering in the longwave (as in the chain); the layer is isothermal; the gas inside the layer
is not mixed with the particles; the effective coefficient e of the thin layer is kept (it was fitted on thin line-by-line
columns; its dependence on the layer depth is not computed here).

Also: the monochromatic check of the referee (the absorption optical depth at the band peak at the thin-slope deployment
burden, and the isotropic isothermal slab absorptance over its thin estimate).

Output: outputs/paper2/ref6_finite_burden_lw.json.   Usage: python scripts/paper2_ref6_finite_burden_lw.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expn

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
sys.path.insert(0, str(_THIS.parent)); sys.path.insert(0, str(_PARENT))
REC = _PARENT / "outputs" / "paper2"
OUT = REC / "ref6_finite_burden_lw.json"
MATS = ("silica", "calcite", "dolomite", "alumina")
TAUS = np.r_[1e-5, np.arange(0.005, 0.4501, 0.005)]


def _load(name):
    sp = importlib.util.spec_from_file_location(name, _THIS.parent / f"{name}.py")
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


def b_of_secant(D):
    """slope b of an intensity ~ 1 + b mu whose thin flux secant is D: D = (1 + b/2)/(1/2 + b/3)."""
    return (1.0 - D / 2.0) / (D / 3.0 - 0.5)


def absorptance(x, D):
    b = b_of_secant(D)
    x = np.clip(x, 1e-300, None)
    return 1.0 - (expn(3, x) + b * expn(4, x)) / (0.5 + b / 3.0)


def emissivity(x):
    return 1.0 - 2.0 * expn(3, np.clip(x, 1e-300, None))


def main():
    fc = _load("paper2_lw_full_column")
    qp, srflw = fc.qp, fc.srflw
    D_A = fc.D_A
    full = json.load(open(REC / "lw_full_column.json"))
    geo = json.load(open(REC / "srf_geometry.json"))["per_tg"]
    lat = np.arange(-89.5, 90.0, 1.0); w = np.cos(np.deg2rad(lat))
    assert np.allclose(lat, full["lat"])
    mean = lambda x: float(np.sum(x * w) / np.sum(w))
    T0 = srflw.t_layer(lat)
    lam_c = np.geomspace(4.0e-6, 50.0e-6, srflw.N_LAM_LW)
    fresh = [(srflw.NOMINAL_RMED_NM, srflw.NOMINAL_SIGMA, 1.0)]
    lam, U, W, B, dB, tbar = fc.scene(lat, "all", T0)
    tr = np.trapezoid
    b = b_of_secant(D_A)
    R = dict(note=__doc__.split("Output:")[0].strip(), D_absorption=D_A, limb_darkening_b=b, tau_448=TAUS.tolist(), materials={})
    for m in MATS:
        r_c = srflw.lw_abs_ratio(m, fresh, lam_c)
        r = qp.on_grid(lam, lam_c, r_c)
        S = full["states"][m]
        e_i = np.array(S["by_lat"]["e"], float)
        # thin forms, as in the adopted record (check)
        I0 = tr(tbar[None, :] * r[None, :] * (D_A * U - 2.0 * B), lam, axis=1)
        H0 = tr(r[None, :] * (D_A * (U + W[None, :]) - 4.0 * B), lam, axis=1)
        L0 = I0 - e_i * H0
        chk = dict(I=mean(I0) / S["global_mean"]["I"] - 1, H=mean(H0) / S["global_mean"]["H"] - 1, full=mean(L0) / S["global_mean"]["full"] - 1,
                   full_vs_srf_geometry=mean(L0) / geo[m]["lw_per_tau"] - 1)
        out = {k: {q: [] for q in ("I", "H", "L", "I_ratio", "H_ratio", "L_ratio")} for k in ("slab", "single_secant")}
        zonal = {}
        for tau in TAUS:
            x = r * tau
            for k in out:
                if k == "slab":
                    a, eps = absorptance(x, D_A), emissivity(x)
                else:
                    a, eps = -np.expm1(-D_A * x), -np.expm1(-2.0 * x)
                I = tr(tbar[None, :] * (a[None, :] * U - eps[None, :] * B), lam, axis=1)
                H = tr(a[None, :] * (U + W[None, :]) - 2.0 * eps[None, :] * B, lam, axis=1)
                L = I - e_i * H
                o = out[k]
                o["I"].append(mean(I)); o["H"].append(mean(H)); o["L"].append(mean(L))
                o["I_ratio"].append(mean(I) / (mean(I0) * tau)); o["H_ratio"].append(mean(H) / (mean(H0) * tau)); o["L_ratio"].append(mean(L) / (mean(L0) * tau))
                if k == "slab":
                    zonal[f"{tau:g}"] = (L / (L0 * tau))
        tpt = geo[m]["tau449_per_tg"]; M_dep = 3.7 / abs(geo[m]["net_per_tg_spectral"]); t_dep = M_dep * tpt
        at = {}
        for k in out:
            at[k] = {q: float(np.interp(t_dep, TAUS, out[k][q])) for q in out[k]}
        # zonal range of the saturation ratio at the deployment depth
        x = r * t_dep; a, eps = absorptance(x, D_A), emissivity(x)
        I = tr(tbar[None, :] * (a[None, :] * U - eps[None, :] * B), lam, axis=1); H = tr(a[None, :] * (U + W[None, :]) - 2.0 * eps[None, :] * B, lam, axis=1)
        Lr = (I - e_i * H) / (L0 * t_dep); sel = np.abs(lat) <= 60
        at["slab"]["L_ratio_zonal_le60_min_max"] = [float(Lr[sel].min()), float(Lr[sel].max())]
        # the absorption-weighted outgoing-spectrum proxy of the local uncertainty experiment (absorption of U alone)
        Uw = np.einsum("nl,n->l", U, w) / w.sum()
        at["proxy_absorbed_U_ratio"] = float(tr(absorptance(x, D_A) * Uw, lam) / tr(D_A * x * Uw, lam))
        # monochromatic peak
        j = int(np.argmax(r_c)); xp = float(r_c[j] * t_dep)
        peak = dict(lambda_um=float(lam_c[j] * 1e6), abs_per_ext448=float(r_c[j]), abs_optical_depth_at_deployment=xp,
                    isotropic_slab_over_thin=float(emissivity(xp) / (2.0 * xp)),
                    limb_darkened_1p90_over_thin=float(absorptance(xp, D_A) / (D_A * xp)),
                    single_secant_1p90_over_thin=float(-np.expm1(-D_A * xp) / (D_A * xp)))
        R["materials"][m] = dict(thin_global_per_tau=dict(I=mean(I0), H=mean(H0), L=mean(L0)), check_against_lw_full_column=chk,
                                 deployment=dict(burden_tg=M_dep, tau_448=t_dep), at_deployment=at, band_peak=peak, curves=out)
        print(f"{m}: thin I {mean(I0):.3f} H {mean(H0):.3f} L {mean(L0):.3f} (check {chk['full']:+.1e}); deployment tau {t_dep:.4f}: "
              f"L ratio slab {at['slab']['L_ratio']:.4f} (I {at['slab']['I_ratio']:.4f}, H {at['slab']['H_ratio']:.4f}), single secant {at['single_secant']['L_ratio']:.4f}; "
              f"zonal {Lr[sel].min():.3f}-{Lr[sel].max():.3f}; peak {peak['lambda_um']:.2f} um x = {xp:.3f}, isotropic slab/thin {peak['isotropic_slab_over_thin']:.3f}")
    try:
        R["config"] = __import__("paper2_config").record_meta()
    except Exception:
        pass
    OUT.write_text(json.dumps(R, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
