"""paper2_cloud_state_average.py — the cloud-state averaging term of the
operational scene (Paper 2 round 20).

The observed scene of analyze_spectral_scene_correction.py evaluates the
conversion at the cloud-fraction-mean spectral albedo A_lambda =
(1-f) A_clr + f A_cld. The forcing is quadratic in the albedo, so the
average over cloud states, (1-f) SRF(A_clr) + f SRF(A_cld), is stronger
than SRF at the mean albedo by (per unit insolation) 2 mu bbar f(1-f)
(A_cld - A_clr)^2 in the linear form. This script evaluates both on the
operational scene (monthly zonal CERES pair, MODIS cloud fraction and
pressure, TEMIS surface) for the four materials and writes
outputs/paper2/cloud_state_average.json.  Round 22 (the author): the state
average is now the product's evaluation (specscene.CLOUD_STATE_AVERAGE);
this script records the term by evaluating both forms explicitly.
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
_spec = importlib.util.spec_from_file_location("ss", _THIS.parent / "analyze_spectral_scene_correction.py")
ss = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ss)
from sage3.atmosphere import xsec_ozone_serdyuchenko   # noqa: E402

srfgeo, ext2alb, S0 = ss.srfgeo, ss.ext2alb, ss.S0
OUT = _PARENT / "outputs" / "paper2" / "cloud_state_average.json"


def main() -> None:
    c = ss.load_ceres_albedos()
    lat, A_all, A_clr = c["lat"], c["A_all"], c["A_clr"]
    aux = ss.load_scene_aux()
    geom = ss.month_geometry(lat)
    out = {"note": "annual global SRF per unit tau_meas(449) on the observed scene: at the cloud-fraction-mean "
                   "albedo (the chain until round 21) vs the cloud-state average (the chain since round 22); "
                   "C = SRF/SRF(broadband); round 25: both evaluated with the Eq. 3 bracket (kernel='eq3'), the product now "
                   "uses the adding kernel (srf_kernel_global, kernel_over_eq3_state_average)",
           "product_uses_state_average": bool(ss.CLOUD_STATE_AVERAGE)}
    for mat in list(ext2alb.SAI_MATERIALS):
        tab = ss.material_tables(mat, srfgeo.NOMINAL_RMED_NM, srfgeo.NOMINAL_SIGMA)
        lam, spec_w, bbar = tab["lam"], tab["spec_w"], tab["ens"]["beta_bar"]
        mean_srf, state_srf, bb_srf, kern_srf = [], [], [], []
        for m, tag in enumerate(ss.MONTHS):
            mu_c, W = geom[tag]
            aux_m = ss.aux_month(aux, m)
            diag: dict = {}
            s_mean = ss.srf_month(tab, mu_c, W, A_all[m], "spectral_obs", A_clr[m], aux=aux_m, diag=diag,
                                  state_average=False, kernel="eq3")
            s_bb = ss.srf_month(tab, mu_c, W, A_all[m], "broadband")
            B = np.array([np.interp(mu_c, srfgeo.MU0_GRID, tab["beta_mu"][:, j]) for j in range(len(lam))])
            mu_s = np.clip(mu_c, 0.02, None)
            sig_o3 = np.nan_to_num(xsec_ozone_serdyuchenko(lam), nan=0.0)
            t_o3 = np.exp(-(sig_o3 * ss.O3_DU * ss.DU_M2 * ss.O3_ABOVE_FRAC)[None, None, :]
                          * (1.0 / mu_s[None, :, None] + 2.0))

            def integral(A_lam):
                bracket = B.T[None, :, :] - 2.0 * A_lam * bbar[None, None, :] * mu_c[None, :, None]
                integ_l = np.einsum("nb,nbl->nl", W, t_o3 * (1.0 - A_lam) * bracket)
                return -S0 * np.trapezoid(spec_w[None, :] * integ_l, lam, axis=1)

            assert np.allclose(integral(diag["A_lam"]), s_mean, rtol=1e-6)
            f = diag["f_cloud"]
            s_state = (1.0 - f) * integral(diag["A_clr_lam"]) + f * integral(diag["A_cld_lam"])
            s_prod = ss.srf_month(tab, mu_c, W, A_all[m], "spectral_obs", A_clr[m], aux=aux_m, kernel="eq3")
            assert np.allclose(s_prod, s_state if ss.CLOUD_STATE_AVERAGE else s_mean, rtol=1e-9)
            kern_srf.append(ss.srf_month(tab, mu_c, W, A_all[m], "spectral_obs", A_clr[m], aux=aux_m))
            mean_srf.append(s_mean)
            state_srf.append(s_state)
            bb_srf.append(s_bb)
        g = lambda y: ss.gmean(lat, np.mean(y, axis=0))
        zm, zs = np.mean(mean_srf, axis=0), np.mean(state_srf, axis=0)
        sel = np.abs(lat) <= 60
        out[mat] = dict(srf_kernel_global=g(kern_srf), kernel_over_eq3_state_average=g(kern_srf) / g(state_srf),
                        srf_mean_albedo_global=g(mean_srf), srf_state_average_global=g(state_srf),
                        state_over_mean_global=g(state_srf) / g(mean_srf),
                        C_spec_mean=g(mean_srf) / g(bb_srf), C_spec_state=g(state_srf) / g(bb_srf),
                        state_over_mean_zonal_range_le60=[float((zs / zm)[sel].min()), float((zs / zm)[sel].max())])
        print(mat, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[mat].items()})
    with open(OUT, "w") as fh:
        out["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
        json.dump(out, fh, indent=1)
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
