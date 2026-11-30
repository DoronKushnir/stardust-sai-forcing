"""
analyze_q_maps.py — the (lat, lon) map of the heating-rate observable,
the Q analogue of the SRF map (analyze_srf_maps.py panel b).

q_hat = Q / k_ext(449) per CERES cell, silica fresh, annual mean.  The
per-cell scene follows the same recipe as the zonal chain
(analyze_q_profile.py): T_win fitted so the piecewise-Planck flux matches
the cell's annual-mean CLEAR-sky OLR, the cloud deficit removed from the
window band (c_win per cell), CO2-band downwelling, layer temperature
T_lay(lat), and the solar term with the cell's annual CERES albedo.

The spectral integrals are decomposed once onto temperature lookup tables
(window / far-IR / CO2 / emission pieces), so the 1-deg map costs only
interpolation:

  q_hat = D [c_win I_win(T_win) + I_fir(T_win - 35) + 2 I_co2]
          - E(T_lay) + I_sw G_sw(A).

Outputs: figures/q_maps.png

Usage:  python scripts/analyze_q_maps.py
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))

_spec = importlib.util.spec_from_file_location(
    "qp", _THIS.parent / "analyze_q_profile.py")
qp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qp)
srflw = qp.srflw
srfmaps = qp.srfmaps
ext2alb = qp.ext2alb

D_LW = qp.D_LW
T_GRID = np.arange(180.0, 340.1, 2.0)
FIG_DIR = _PARENT / "figures"


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    lam = np.geomspace(qp.LAM_LW_UM[0] * 1e-6, qp.LAM_LW_UM[1] * 1e-6,
                       qp.N_LAM_LW)
    nu = 1e-2 / lam
    m_win = (nu >= 800.0) & (nu <= 1250.0)
    m_co2 = (nu >= 600.0) & (nu < 800.0)
    m_fir = ~(m_win | m_co2)

    print("aerosol spectrum + temperature lookup tables ...")
    fresh = [(qp.NOMINAL_RMED_NM, qp.NOMINAL_SIGMA, 1.0)]
    r_abs = qp.lw_abs_ratio_anchored("silica", fresh, lam, qp.ANCHOR_NM)

    def tab(mask_or_none, weight_r=True, factor=1.0):
        out = np.empty(len(T_GRID))
        w = r_abs if weight_r else np.ones_like(r_abs)
        for j, t in enumerate(T_GRID):
            B = np.pi * ext2alb.planck_B(lam, t)
            integ = np.where(mask_or_none, w * B, 0.0) \
                if mask_or_none is not None else w * B
            out[j] = factor * np.trapezoid(integ, lam)
        return out

    I_win = tab(m_win)                       # aerosol-weighted window flux
    I_fir = tab(m_fir)                       # (evaluated at T_win - 35)
    E_full = tab(None, factor=2.0 * D_LW)    # emission 2 D int r piB(T)
    B220 = np.pi * ext2alb.planck_B(lam, srflw.T_CO2)
    I_co2 = float(np.trapezoid(np.where(m_co2, r_abs * B220, 0.0), lam))
    F_win = tab(m_win, weight_r=False)       # full window flux (for c_win)
    # OLR(T_win) lookup for the inverse fit (wide-grid piecewise flux)
    lam_fit = np.geomspace(1e-6, 200e-6, 600)
    olr_of_t = np.array([np.trapezoid(
        srflw.piecewise_B_fast(lam_fit, t), lam_fit) for t in T_GRID])

    # solar term
    lam_sw, r_sw = qp.sw_abs_ratio("silica", fresh, qp.ANCHOR_NM)
    S_sw = qp.S0_W_M2 * ext2alb.solar_fraction(lam_sw[0], lam_sw[-1]) * ext2alb.solar_spectrum(lam_sw)   # round 33
    I_sw = float(np.trapezoid(r_sw * S_sw, lam_sw))

    print("CERES per-cell scene ...")
    d = nc.Dataset(qp.ceres_path())
    lat = d.variables["lat"][:].filled(np.nan)
    lon = d.variables["lon"][:].filled(np.nan)
    olr = d.variables["toa_lw_all_mon"][:].filled(np.nan)
    olr_c = d.variables["toa_lw_clr_c_mon"][:].filled(np.nan)
    d.close()
    ok = lambda x: np.where((x >= 0.0) & (x < 2000.0), x, np.nan)
    olr_map = np.nanmean(ok(olr), axis=0)          # (lat, lon)
    olr_c_map = np.nanmean(ok(olr_c), axis=0)

    t_win = np.interp(olr_c_map, olr_of_t, T_GRID)
    c_win = np.clip(1.0 - (olr_c_map - olr_map)
                    / np.interp(t_win, T_GRID, F_win), 0.0, 1.0)
    T_lay = srflw.t_layer(lat)[:, None]

    c = srfmaps.load_ceres()
    A_map = np.nanmean(c["A_clim"], axis=0)        # (lat, lon)
    G_sw = 0.5 + 2.0 * A_map * qp.annual_mean_insolation(lat)[:, None] \
        / qp.S0_W_M2

    q_map = (D_LW * (c_win * np.interp(t_win, T_GRID, I_win)
                     + np.interp(t_win - srflw.DT_FIR, T_GRID, I_fir)
                     + 2.0 * I_co2)
             - np.interp(T_lay, T_GRID, E_full)
             + I_sw * G_sw)

    # Round 34: the zonal value from the observed scene (analyze_q_profile.observed_scene, the
    # physical form), the longitude structure from the per-cell CERES window scene about it: the
    # per-cell anomaly of the piecewise recipe from its zonal mean, rescaled from the recipe's
    # secant to the physical one (the emission term carries no longitude structure).  The AIRS
    # climatology is kept zonally (outputs/paper2/airs_lw_scene.npz).
    if qp.Q_SCENE == "airs":
        lam_f, U_f, W_f = qp.observed_scene(lat, t_lay=srflw.t_layer(lat))
        r_f = qp.on_grid(lam_f, lam, r_abs)
        q_obs = np.array([qp.q_lw_hat(r_f, U_f[i], W_f, float(srflw.t_layer(lat)[i]), lam_f) for i in range(len(lat))])
        q_pw_lw = q_map - I_sw * G_sw
        anom = q_pw_lw - np.nanmean(q_pw_lw, axis=1, keepdims=True)
        print(f"piecewise per-cell recipe: global {float(np.nansum(q_map * np.cos(np.deg2rad(lat))[:, None]) / np.nansum(np.where(np.isfinite(q_map), np.cos(np.deg2rad(lat))[:, None], 0.0))):.2f}")
        q_map = q_obs[:, None] + (qp.D_ABS / D_LW) * anom + I_sw * G_sw
        q_map_ceres_structure = q_map.copy()
        # Round 34 (second pass): the observed scene per cell.  With the per-cell AIRS climatology
        # (external_data/AIRS/airs_specolr_climatology_2003-2022.nc, 2 x 2 deg, paper2_airs_lw_scene.py) the
        # observed form is evaluated in every cell: it is linear in the cell's 199 band fluxes,
        #   q_LW(cell) = c(lat) + sum_b K_b F_b(cell),
        # K_b the response of the zonal machinery (observed_scene + q_lw_hat) to a unit flux in band b,
        # c(lat) its value at zero outgoing flux (the above-layer emission and the layer's own emission).
        clim = Path(__file__).resolve().parent.parent / "external_data" / "AIRS" / "airs_specolr_climatology_2003-2022.nc"
        if clim.exists() and os.environ.get("Q_MAP_CELLS", "airs") == "airs":
            lw = qp.lwab_module()
            dc = nc.Dataset(clim)
            lat_a = dc.variables["lat"][:].filled(np.nan); lon_a = dc.variables["lon"][:].filled(np.nan)
            wnum = dc.variables["wnum"][:].filled(np.nan)
            F_cell = np.nanmean(dc.variables["F_all"][:].filled(np.nan), axis=0)       # (lat, lon, band), annual mean
            dc.close()
            lam_s, tbar, wdown = qp.above_slab()
            okb = tbar >= lw.TBAR_MIN
            r_s = qp.on_grid(lam_s, lam, r_abs)
            nu_s = 1.0e-2 / lam_s
            K = np.zeros(len(wnum))
            for b in range(len(wnum)):
                e = np.zeros(len(wnum)); e[b] = 1.0
                u_toa = np.interp(nu_s, wnum, e, left=0.0, right=0.0) / lw.airs.DNU_CM * 1.0e-2 / lam_s**2
                K[b] = float(np.trapezoid(r_s * qp.D_ABS * np.where(okb, u_toa / np.where(okb, tbar, 1.0), 0.0), lam_s))
            t_a = srflw.t_layer(lat_a)
            c_lat = np.array([qp.q_lw_hat(r_s, np.where(okb, -wdown / np.where(okb, tbar, 1.0), np.pi * ext2alb.planck_B(lam_s, float(t))),
                                          wdown, float(t), lam_s) for t in t_a])
            q_lw_cell = c_lat[:, None] + F_cell @ K                                    # (lat, lon)
            # the zonal observed value on the same latitudes (the check of the linear form, and the fill of empty cells)
            _, U_a, W_a = qp.observed_scene(lat_a, t_lay=t_a)
            q_zon_a = np.array([qp.q_lw_hat(r_s, U_a[i], W_a, float(t_a[i]), lam_s) for i in range(len(lat_a))])
            n_empty = int(np.sum(~np.isfinite(q_lw_cell)))
            q_lw_cell = np.where(np.isfinite(q_lw_cell), q_lw_cell, q_zon_a[:, None])
            dz = np.nanmean(q_lw_cell, axis=1) - q_zon_a
            wa = np.cos(np.deg2rad(lat_a))
            print(f"per-cell AIRS scene: zonal mean of the cells minus the zonal-scene value: global {float(np.sum(dz * wa) / np.sum(wa)):+.3f}, "
                  f"max |.| {float(np.max(np.abs(dz))):.3f} W/m2; {n_empty} empty cells filled")
            # the solar term on the AIRS grid: the CERES albedo block-averaged to 2 x 2 deg
            A2 = np.full((len(lat_a), len(lon_a)), np.nan)
            lon_c = np.where(lon > 180.0, lon - 360.0, lon)
            for i, la in enumerate(lat_a):
                ii = np.abs(lat - la) <= 1.0
                for j, lo in enumerate(lon_a):
                    jj = np.abs(lon_c - lo) <= 1.0
                    A2[i, j] = np.nanmean(A_map[np.ix_(ii, jj)])
            G2 = 0.5 + 2.0 * A2 * qp.annual_mean_insolation(lat_a)[:, None] / qp.S0_W_M2
            # the CERES-structure map on the same grid, for the comparison of the two longitude structures
            old2 = np.full_like(A2, np.nan)
            for i, la in enumerate(lat_a):
                ii = np.abs(lat - la) <= 1.0
                for j, lo in enumerate(lon_a):
                    old2[i, j] = np.nanmean(q_map_ceres_structure[np.ix_(ii, np.abs(lon_c - lo) <= 1.0)])
            q_map = q_lw_cell + I_sw * G2
            lat, lon = lat_a, lon_a
            a_new = q_map - np.nanmean(q_map, axis=1, keepdims=True); a_old = old2 - np.nanmean(old2, axis=1, keepdims=True)
            w2 = np.broadcast_to(np.cos(np.deg2rad(lat_a))[:, None], a_new.shape); m2 = np.isfinite(a_new) & np.isfinite(a_old)
            cells = dict(source="AIRS per cell", n_empty_filled=n_empty,
                         zonal_check_global=float(np.sum(dz * wa) / np.sum(wa)), zonal_check_max=float(np.max(np.abs(dz))),
                         anomaly_rms_airs=float(np.sqrt(np.sum(w2[m2] * a_new[m2]**2) / np.sum(w2[m2]))),
                         anomaly_rms_ceres_structure=float(np.sqrt(np.sum(w2[m2] * a_old[m2]**2) / np.sum(w2[m2]))),
                         anomaly_correlation=float(np.sum(w2[m2] * a_new[m2] * a_old[m2]) / np.sqrt(np.sum(w2[m2] * a_new[m2]**2) * np.sum(w2[m2] * a_old[m2]**2))),
                         ceres_structure_map=dict(min=float(np.nanmin(q_map_ceres_structure)), max=float(np.nanmax(q_map_ceres_structure)),
                                                  p01=float(np.nanpercentile(q_map_ceres_structure, 1)), p99=float(np.nanpercentile(q_map_ceres_structure, 99))))
            print("longitude anomalies, AIRS cells vs CERES structure:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in cells.items() if not isinstance(v, dict)})
        else:
            cells = dict(source="zonal AIRS value with the per-cell CERES structure")

    glob_w = np.cos(np.deg2rad(lat))[:, None]
    g = float(np.nansum(q_map * glob_w) / np.nansum(
        np.where(np.isfinite(q_map), glob_w, 0.0)))
    q_zonal = np.nanmean(q_map, axis=1)
    print(f"global mean q_hat = {g:.2f} W/m^2 per unit k449; map range {np.nanmin(q_map):.1f} to {np.nanmax(q_map):.1f}, "
          f"1st/99th percentiles {np.nanpercentile(q_map, 1):.1f}/{np.nanpercentile(q_map, 99):.1f}")
    import json as _json
    with (_PARENT / "outputs" / "paper2" / "q_maps.json").open("w") as fh:
        _json.dump(dict(scene=qp.Q_SCENE, cells=(cells if qp.Q_SCENE == "airs" else None), global_mean=g, map_min=float(np.nanmin(q_map)), map_max=float(np.nanmax(q_map)),
                        p01=float(np.nanpercentile(q_map, 1)), p99=float(np.nanpercentile(q_map, 99)),
                        zonal=np.nanmean(q_map, axis=1).tolist(), lat=np.asarray(lat).tolist()), fh, indent=1)

    # ---------------- figure (paper style, round 35) ----------------
    sys.path.insert(0, str(_THIS.parent))
    from paper2_style import DOUBLE_IN, apply as _style, letter
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_IN, 0.44 * DOUBLE_IN), gridspec_kw=dict(width_ratios=[2.3, 1.0]))
    ax = axes[0]
    lon_p = np.where(np.asarray(lon) > 180.0, np.asarray(lon) - 360.0, np.asarray(lon)); o = np.argsort(lon_p)
    im = ax.pcolormesh(lon_p[o], lat, q_map[:, o], cmap="RdBu_r", shading="nearest", rasterized=True,
                       vmin=-float(np.nanpercentile(q_map, 99.5)), vmax=float(np.nanpercentile(q_map, 99.5)))
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("$\\hat{q}$ [W m$^{-2}$]")
    ax.set_xlabel("longitude [deg]"); ax.set_ylabel("latitude [deg]")
    ax.set_xticks([-120, 0, 120]); ax.set_yticks([-60, 0, 60]); ax.set_ylim(-90, 90)
    letter(ax, "(a)")

    ax = axes[1]
    ax.plot(q_zonal, lat, color="tab:blue", lw=1.2)
    ax.axvline(g, color="0.4", ls="--", lw=0.8)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("$\\hat{q}$ [W m$^{-2}$]")
    ax.set_yticks([-60, 0, 60]); ax.set_ylim(-90, 90); ax.set_yticklabels([])
    letter(ax, "(b)")

    fig.tight_layout()
    out = FIG_DIR / "q_maps.png"
    fig.savefig(out)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
