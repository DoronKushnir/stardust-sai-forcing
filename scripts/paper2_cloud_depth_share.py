"""paper2_cloud_depth_share.py -- round 51 (referee report 2, comment 3): how much of the operational forcing is carried by
thick cloud.

The operational scene distributes the cloud optical depth of each zonal monthly cell as a lognormal (the MODIS daytime mean,
the spread solved to the all-sky albedo), evaluated at eight quadrature nodes.  The adding kernel was tested against the exact
column over overcast clouds of optical depth 5 and 20; its local error is within about 12 % over the first and much larger over
the second, where the forcing is a small residual.  This script evaluates the share of the product that sits on depths above
a threshold: the operational monthly zonal scene of analyze_spectral_scene_correction.srf_month (silica, nominal PSD) is run
unchanged, then with the kernel's cloudy-state reflectance change set to zero for the quadrature nodes above the threshold,
and with it set to zero for all nodes.  With the gas term the cloudy-state forcing is F = F0 + sum_i w_i G_i (F0 the
black-reflector part, common to the nodes), so the part on nodes above the threshold is
(F - F_masked) + p (F_allmasked), p the quadrature weight of those nodes.

Output: outputs/paper2/cloud_depth_share.json
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
sys.path.insert(0, str(_PARENT)); sys.path.insert(0, str(_THIS.parent))
_ss = importlib.util.spec_from_file_location("ss", _THIS.parent / "analyze_spectral_scene_correction.py")
ss = importlib.util.module_from_spec(_ss); _ss.loader.exec_module(ss)
srfgeo = ss.srfgeo
THRESHOLDS = (5.0, 10.0, 20.0)


def main() -> None:
    c = ss.load_ceres_albedos(); lat, A_all, A_clr = c["lat"], c["A_all"], c["A_clr"]
    aux = ss.load_scene_aux(); geom = ss.month_geometry(lat)
    tab = ss.material_tables("silica", srfgeo.NOMINAL_RMED_NM, srfgeo.NOMINAL_SIGMA)
    z_q, w_q = ss.lognormal_nodes()
    orig = ss.ak.Kernel.delta_R_cloud
    state = dict(thr=None, taus=[])

    def patched(self, mu_c, tau, *a, **k):
        out = orig(self, mu_c, tau, *a, **k)
        tau = np.asarray(tau, float)
        state["taus"].append(tau.copy())
        if state["thr"] is not None:
            out = np.where((tau > state["thr"])[:, None, None], 0.0, out)
        return out
    ss.ak.Kernel.delta_R_cloud = patched

    def run(m, tag, thr):
        state["thr"] = thr; state["taus"] = []
        d: dict = {}
        mu_c, W = geom[tag]
        s = ss.srf_month(tab, mu_c, W, A_all[m], "spectral_obs", A_clr[m], aux=ss.aux_month(aux, m), diag=d, cloud_spread="lognormal")
        return s, d, np.array(state["taus"][-len(w_q):])                      # (nodes, lat)
    acc = {k: [] for k in ("full", "clr", "cld", "f", "none")}; part = {t: [] for t in THRESHOLDS}; wshare = {t: [] for t in THRESHOLDS}; tau_all = []
    for m, tag in enumerate(ss.MONTHS):
        s, d, taus = run(m, tag, None)
        assert taus.shape[0] == len(w_q), "the scene did not use the lognormal quadrature"
        f = d["f_cloud"]; cld = d["srf_cloudy_state"]
        _, d0, _ = run(m, tag, -1.0)                                          # all nodes masked: the black-reflector part
        acc["full"].append(s); acc["clr"].append(d["srf_clear_state"]); acc["cld"].append(cld); acc["f"].append(f); acc["none"].append(d0["srf_cloudy_state"])
        tau_all.append(taus)
        for t in THRESHOLDS:
            _, dt, _ = run(m, tag, t)
            p = (w_q[:, None] * (taus > t)).sum(axis=0)
            part[t].append((cld - dt["srf_cloudy_state"]) + p * d0["srf_cloudy_state"]); wshare[t].append(p)
        print(f"  {tag}: global {ss.gmean(lat, s):.3f}, cloudy-state {ss.gmean(lat, f * cld):.3f} W m-2 per unit tau", flush=True)
    ss.ak.Kernel.delta_R_cloud = orig
    A = {k: np.array(v) for k, v in acc.items()}                              # (12, lat)
    g = lambda x: float(np.mean([ss.gmean(lat, x[m]) for m in range(12)]))
    tot = g(A["full"]); cloudy = g(A["f"] * A["cld"]); clear = g((1 - A["f"]) * A["clr"])
    R = dict(note=__doc__.split("Output:")[0].strip(), material="silica, nominal PSD", n_nodes=len(w_q),
             global_annual=dict(total_W_m2_per_tau=tot, clear_state_part=clear, cloudy_state_part=cloudy, cloudy_state_share_of_total=cloudy / tot,
                                cloud_fraction=g(A["f"]), check_total_minus_parts=tot - clear - cloudy),
             thresholds={})
    lit = np.abs(lat) <= 60.0
    ko = None
    try:
        vd = json.load(open(_PARENT / "outputs" / "paper2" / "validation_domain.json"))["kernel_over_exact_monitoring_burden"]
        ko = {tc: [min(vd[m]["bands"][tc]["global_le80"] for m in vd), max(vd[m]["bands"][tc]["global_le80"] for m in vd)] for tc in ("5", "20")}
    except Exception:
        pass
    for t in THRESHOLDS:
        P = np.array(part[t]); Wt = np.array(wshare[t])
        thick = g(A["f"] * P)
        e = dict(forcing_on_depths_above=thick, share_of_cloudy_state_forcing=thick / cloudy, share_of_total_forcing=thick / tot,
                 share_of_cloud_cover=g(A["f"] * Wt) / g(A["f"]),
                 share_of_total_by_latitude_band={b: float(np.mean([ss.gmean(lat[s_], (A["f"] * P)[m][s_]) for m in range(12)]) / np.mean([ss.gmean(lat[s_], A["full"][m][s_]) for m in range(12)]))
                                                  for b, s_ in (("0-15", np.abs(lat) < 15), ("15-35", (np.abs(lat) >= 15) & (np.abs(lat) < 35)), ("35-55", (np.abs(lat) >= 35) & (np.abs(lat) < 55)), ("55-75", (np.abs(lat) >= 55) & (np.abs(lat) < 75)))},
                 share_of_total_zonal_monthly_max=float(np.nanmax(np.where(lit[None, :] & (np.abs(A["full"]) > 1e-3), A["f"] * P / A["full"], np.nan))))
        if ko is not None and t == 20.0:
            e["implied_product_bias_pct"] = dict(rule="share of the total forcing on depths above 20 times (kernel/exact - 1) of the overcast tau_c = 20 test at the monitoring burden "
                                                      "(global ratios of the four materials); an estimate, since the kernel's error is evaluated at one depth and the nodes above 20 are deeper",
                                                 range=[(thick / tot) * (ko["20"][0] - 1) * 100, (thick / tot) * (ko["20"][1] - 1) * 100])
        R["thresholds"][f"{t:g}"] = e
    T = np.array(tau_all)                                                     # (12, nodes, lat)
    R["node_depths"] = dict(max=float(T[:, :, lit].max()), median_of_cell_means=float(np.median((w_q[None, :, None] * T).sum(axis=1)[:, lit])))
    R["config"] = __import__("paper2_config").record_meta()
    json.dump(R, open(_PARENT / "outputs" / "paper2" / "cloud_depth_share.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in R.items() if k not in ("note", "config")}, indent=1))


if __name__ == "__main__":
    main()
