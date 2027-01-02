#!/usr/bin/env python3
"""paper2_model_paired_scenes.py -- the paired comparison of the model branch and the product branch of the chain on
the aerosol fields of the two-dimensional sweep (referee comment on Fig. 8 / Table 3: keep the decomposition of the
discrepancy distinct from a test of the product; a paired comparison on common scenes gives the size of the distinction).

The sweep comparison of the paper (validate_srf_model.py with SWEEP_CLOUD=model_state, --spectral-scene --lw-above
--lw-bands on the sweep of paper2_config.SWEEP_TAG) runs the chain on the model's own surface and clouds and with the
local longwave adjustment at the diffusivity 1.66 of the model's radiation code.  The product of the paper is another
branch: the observed scene (CERES albedo pair with the MODIS cloud fields and the spectral surface reflectance in the
shortwave, the AIRS outgoing spectrum in the longwave) and the full-column longwave adjustment L = I - e H
(paper2_lw_full_column.py).  Here the SAME per-bin aerosol fields of every case (same latitudes, levels and season) are
evaluated in four branches:

  A  model scene,    local adjustment (D = 1.66)      the comparison branch of the paper (reproduces its record)
  B  model scene,    full-column adjustment
  C  observed scene, local adjustment (D = 1.66)
  D  observed scene, full-column adjustment           the product branch

Shortwave.  Model scene: validate_srf_model.season_scene / sw_forcing unchanged.  Observed scene: the scene of
analyze_spectral_scene_correction.srf_month ('spectral_obs', the operational construction) solved month by month on the
zonal monthly CERES/MODIS/LER inputs averaged onto the model's 2-degree latitudes, the adding kernel of every size bin
evaluated on the solved scene (checked in the thin limit against srf_month itself for every bin), and the SAME finite-depth
evaluation validate_srf_model.sw_forcing applied; the forcing of a case is the mean over the three months of its season.
The adjustment does not enter the shortwave (B = A, D = C).

Longwave, per size bin b and altitude node k (the six above-layer nodes of the sweep comparison, every model level
assigned to the nearest), per unit column:

  local (as the sweep comparison)   (D/2) int tbar_k s_b (U - W_k) dl,             D = 1.66
  full column                       I - e H,  I = int tbar_k s_b [D_a U - 2 pi B(T)] dl,
                                              H = int s_b [D_a (U + W_k) - 4 pi B(T)] dl,   D_a = 1.90

with tbar_k and W_k the transmission and the downward emission of the gas column above the node, s_b the absorption
cross section and e(latitude) the escape share of paper2_lw_full_column.py for silica (lw_full_column.json, assigned to
latitude as there).  Model scene: U the piecewise spectrum fitted to the model's outgoing longwave radiation of the
season (as the sweep comparison), s_b averaged over the model's 16 longwave bands (as the sweep comparison), T the
model's reference temperature of the season at the node.  Observed scene: U the AIRS all-sky zonal spectrum of each month
of the season carried to the node, s_b line resolved, T the annual climatology of the layer temperature at the node
pressure; the integrals on the line-by-line grid of the above-layer column, as the product.

The record also holds the intermediate longwave steps on the model scene (line-resolved absorption on the coarse and on
the line-by-line grid), so that the scene change is separated from the emulation of the model's bands, and variants of
the product branch (layer temperature, seasonal e, the thin-limit shortwave).

Writes outputs/paper2/model_paired_scenes.json (nothing else; no existing record is touched).
Usage: python scripts/paper2_model_paired_scenes.py [--limit N] [--tag T]
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
sys.path.insert(0, str(_PARENT)); sys.path.insert(0, str(_THIS.parent))
import paper2_config as P2C

# the sweep of the paper and the model-state scene: set before validate_srf_model is loaded (it reads the environment)
os.environ.update(P2C.SWEEP_ENV)
os.environ["SWEEP_CLOUD"] = "model_state"
import netCDF4 as nc


def _load(name: str, fn: str):
    sp = importlib.util.spec_from_file_location(name, _THIS.parent / fn)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


vsm = _load("vsm_paired", "validate_srf_model.py")
ss, srfgeo, ext2alb, ak = vsm.specscene, vsm.srfgeo, vsm.ext2alb, vsm.ak
qp = _load("qp_paired", "analyze_q_profile.py")
srflw = qp.srflw

REC = _PARENT / "outputs" / "paper2"
D_LOCAL = vsm.D_LW                      # 1.66
D_A = 1.90                              # physical absorption secant of the full-column form
E_NODES_DEG = (15.0, 45.0, 60.0); E_ZONES = ("tropical", "midlatitude", "subarctic")
RRTMG_LW_EDGES_CM = np.array([10, 350, 500, 630, 700, 820, 980, 1080, 1180, 1390, 1480, 1800, 2080, 2250, 2390, 2600, 3250], float)
BANDS_INJ = [(0, 15), (15, 35), (35, 55), (55, 90)]
SEASONS = ("DJF", "MAM", "JJA", "SON")
EXISTING = f"validate_srf_model_spectral_lwabove_lwbands_modelstate{P2C.SWEEP_TAG}.json"
EXISTING_CSV = _PARENT / "outputs" / "validate_srf_model" / f"per_case_spectral_lwabove_lwbands_modelstate{P2C.SWEEP_TAG}.csv"

_H, _C, _K = 6.62607015e-34, 2.99792458e8, 1.380649e-23


def pi_planck(lam: np.ndarray, T: np.ndarray) -> np.ndarray:
    """pi B_lambda(T) [W m^-2 m^-1], (lat, lam) for T (lat,)."""
    T = np.asarray(T, float)[:, None]
    return np.pi * (2.0 * _H * _C ** 2 / lam[None, :] ** 5) / np.expm1(_H * _C / (lam[None, :] * _K * T))


def band_average(sig: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """the absorption spectrum replaced by its Planck-weighted (250 K) mean within each of the 16 longwave bands of the
    model's radiation code (the --lw-bands emulation of validate_srf_model.main)."""
    nu = 1e-2 / lam
    w250 = ext2alb.planck_B(lam, 250.0)
    out = sig.copy()
    for lo, hi in zip(RRTMG_LW_EDGES_CM[:-1], RRTMG_LW_EDGES_CM[1:]):
        m = (nu >= lo) & (nu < hi)
        if m.sum() >= 2:
            out[m] = np.trapezoid(sig[m] * w250[m], lam[m]) / np.trapezoid(w250[m], lam[m])
    return out


def e_of_lat(lat: np.ndarray, full: dict, season: str | None = None) -> np.ndarray:
    """escape share by latitude for silica, assigned as paper2_lw_full_column.e_of_lat(..., 'interp'); with a season the
    summer columns in the summer hemisphere and the winter columns in the winter hemisphere (annual at the equinoxes)."""
    S = full["states"]["silica"]
    ann = np.interp(np.abs(lat), E_NODES_DEG, [S["e_zone"][z] for z in E_ZONES])
    if season is None or season in ("MAM", "SON"):
        return ann
    smr = np.interp(np.abs(lat), E_NODES_DEG, [S["e_zone_summer"][z] for z in E_ZONES])
    wtr = np.interp(np.abs(lat), E_NODES_DEG, [S["e_zone_winter"][z] for z in E_ZONES])
    north_summer = season == "JJA"
    return np.where((lat > 0) == north_summer, smr, wtr)


# ------------------------------------------------------------------------------------------------------------------
# observed shortwave scene on the model latitudes
# ------------------------------------------------------------------------------------------------------------------

def pair_mean(x: np.ndarray, axis: int, w: np.ndarray | None = None) -> np.ndarray:
    """mean of the two 1-degree rows inside each 2-degree model band (NaN-aware; optional weights)."""
    x = np.moveaxis(x, axis, 0)
    x = x.reshape((x.shape[0] // 2, 2) + x.shape[1:])
    if w is None:
        with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore")
            out = np.nanmean(x, axis=1)
    else:
        ww = np.moveaxis(w, axis, 0); ww = ww.reshape(x.shape)
        ok = np.isfinite(x) & np.isfinite(ww)
        num = np.where(ok, x * ww, 0.0).sum(axis=1); den = np.where(ok, ww, 0.0).sum(axis=1)
        out = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    return np.moveaxis(out, 0, axis)


def observed_inputs(lat_model: np.ndarray) -> dict:
    c = ss.load_ceres_albedos()
    aux = ss.load_scene_aux()
    lat2 = pair_mean(c["lat"], 0)
    assert np.allclose(lat2, lat_model), "model latitudes are not the pair means of the 1-degree grid"
    f = pair_mean(aux["f_cld"], 1)
    p = pair_mean(aux["p_cld"], 1, aux["f_cld"]); t = pair_mean(aux["t_cld"], 1, aux["f_cld"])
    return dict(A_all=pair_mean(c["A_all"], 1), A_clr=pair_mean(c["A_clr"], 1), f_cld=f,
                p_cld=np.where(np.isfinite(p), p, 700.0), t_cld=np.where(np.isfinite(t), t, ss.TAU_C_FALLBACK),
                ler=pair_mean(aux["ler"], 1))


def bin_tab(bo: dict, lam: np.ndarray, s_l: np.ndarray, tag: str) -> dict:
    """the table dict srf_month expects, for one size bin of the sweep"""
    ens = bo["ens"]
    k_ratio = ens["k_ext"] / np.interp(vsm.ANCHOR_NM * 1e-9, lam, ens["k_ext"])
    return dict(ens=ens, beta_mu=bo["beta_mu"], lam=lam, ktag=tag, spec_w=s_l * ens["omega"] * k_ratio, s_k=s_l * k_ratio,
                kernel=bo["kernel"], kernels={})


def observed_sw_scene(m: int, lat: np.ndarray, opt: dict, obs: dict, check: list, check_all_bins: bool) -> dict:
    """the operational scene of month m (0-based) in the form validate_srf_model.sw_forcing evaluates: the scene is solved by
    srf_month itself (its diagnostics), the per-bin kernels are evaluated on the solved scene as srf_month evaluates them."""
    lam = opt["lam_sw"]; s_l = ext2alb.solar_spectrum(lam)
    mu_c, W = srfgeo.mu_weights(lat, f"M{m + 1:02d}")
    mean_mu = W @ mu_c
    lit = mean_mu > 1e-4
    aux = dict(f_cld=obs["f_cld"][m], p_cld=obs["p_cld"][m], t_cld=obs["t_cld"][m], ler=obs["ler"][m], lat=lat, month=m + 1)
    tabs = [bin_tab(bo, lam, s_l, f"paired_bin{b}") for b, bo in enumerate(opt["bins"])]
    diag: dict = {}
    srf_lin = [ss.srf_month(tabs[0], mu_c, W, obs["A_all"][m], "spectral_obs", obs["A_clr"][m], aux=aux, diag=diag)]
    assert diag["cloud_form"] == "scattering" and diag["cloud_spread"] == "lognormal" and diag["gas"] is True
    # the solved scene
    L = np.asarray(aux["ler"], float)
    miss = ~np.all(np.isfinite(L), axis=-1)
    L = np.clip(np.where(miss[:, None], 1.0, np.nan_to_num(L, nan=0.0)), 0.0, ss.LER_MAX)
    As_lam = np.clip(diag["c_scale"][:, None] * L, 0.0, ss.LER_MAX)
    f_below = 1.0 - np.exp(-ss.Z_LAYER_KM / ss.H_RAYLEIGH_KM)
    tau_rb = ss.rayleigh_tau(lam) * f_below
    frac_ab = diag["frac_rayleigh_above_cloud"]
    tau_ab = tau_rb[None, :] * frac_ab[:, None]
    mu_s = np.clip(mu_c, 0.02, None)
    p_c0 = np.nan_to_num(np.asarray(aux["p_cld"], float), nan=ss.P_SURF_HPA)
    Gt = ss.gas_table(lam, s_l)
    D_s = Gt.darkening(mu_s[None, :], diag["W_h2o"][:, None], 1.0)
    D_c = Gt.darkening(mu_s[None, :], diag["W_h2o_above_cloud"][:, None], (p_c0 / ss.P_SURF_HPA)[:, None])
    z_q, w_q = ss.lognormal_nodes()
    tau_nodes = ss.lognormal_tau_nodes(diag["tau_cloud"], diag["sigma_cloud"], z_q)
    dR_clr, dR_cld = [], []
    for bo in opt["bins"]:
        K = bo["kernel"]
        assert K.top is not None
        d1 = K.delta_R(mu_c, np.broadcast_to(tau_rb, As_lam.shape), As_lam)
        d2 = sum(w_q[i] * K.delta_R_cloud(mu_c, tau_nodes[:, i], tau_rb[None, :], frac_ab, As_lam) for i in range(len(w_q)))
        d0 = K.delta_R(mu_c, np.broadcast_to(tau_rb, As_lam.shape), np.zeros_like(As_lam)); d1 = d0 + D_s * (d1 - d0)
        d0 = K.delta_R(mu_c, tau_ab, np.zeros_like(tau_ab)); d2 = d0 + D_c * (d2 - d0)
        dR_clr.append(d1); dR_cld.append(d2)
    Wmu = W * mu_c[None, :]
    den = np.where(lit, mean_mu, 1.0)
    A_cld_fit = np.where(lit, np.trapezoid(s_l[None, :] * np.einsum("nm,nml->nl", Wmu, diag["A_cld_lam"]), lam, axis=1) / den, 0.0)
    B_tabs = [np.array([np.interp(mu_c, srfgeo.MU0_GRID, bo["beta_mu"][:, j]) for j in range(len(lam))]) for bo in opt["bins"]]
    ones = np.ones((len(mu_c), len(lam)))
    scene = dict(form="sect3", lat=lat, W=W, mu_c=mu_c, mean_mu=mean_mu, B_tabs=B_tabs, t_o3_mu=ones, t_down_mu=ones,
                 WB=np.array([W @ B.T for B in B_tabs]), dR_clr=np.array(dR_clr), dR_cld=np.array(dR_cld),
                 f_cld=np.asarray(diag["f_cloud"], float), A_clr_fit=np.where(lit, diag["A_clr_fit"], 0.0), A_cld_fit=A_cld_fit,
                 A_all_fit=np.where(lit, diag["A_all_fit"], 0.0), tau_cloud=diag["tau_cloud"], sigma_cloud=diag["sigma_cloud"])
    # check: the thin limit of sw_forcing on this scene against srf_month (global mean per unit optical depth), for the first
    # bin in every month and for every bin in the middle month of each season (each bin costs another solve of the scene)
    for b, bo in enumerate(opt["bins"] if check_all_bins else opt["bins"][:1]):
        if b > 0:
            srf_lin.append(ss.srf_month(tabs[b], mu_c, W, obs["A_all"][m], "spectral_obs", obs["A_clr"][m], aux=aux))
        s448 = np.interp(vsm.ANCHOR_NM * 1e-9, lam, bo["ens"]["k_ext"])
        N = np.zeros((len(opt["bins"]), len(lat))); N[b] = 1.0e-6 / s448
        mine = vsm.sw_forcing(N, scene, opt) / 1.0e-6
        g1, g2 = vsm.gmean(lat, mine), vsm.gmean(lat, srf_lin[b])
        check.append(dict(month=m + 1, bin=b, ratio_global=g1 / g2,
                          max_abs_zonal_diff_over_global=float(np.max(np.abs(mine - srf_lin[b])) / abs(g2))))
    return scene


# ------------------------------------------------------------------------------------------------------------------
# longwave kernels
# ------------------------------------------------------------------------------------------------------------------

def model_reference(season: str) -> dict:
    d = nc.Dataset(vsm.REF_TPL.with_name(vsm.REF_TPL.name.format(s=season)))
    out = dict(lat=d.variables["lat"][:].filled(np.nan), lev=d.variables["lev"][:].filled(np.nan),
               T=d.variables["Tatm"][:].filled(np.nan), olr=d.variables["OLR"][:].filled(np.nan)[:, 0],
               olr_clr=d.variables["OLRclr"][:].filled(np.nan)[:, 0])
    d.close()
    return out


def model_U(ref: dict, lam_coarse: np.ndarray, lam_out: np.ndarray) -> np.ndarray:
    """the upwelling spectrum of validate_srf_model.season_scene (piecewise spectrum fitted to the model's clear-sky
    outgoing longwave, the cloud deficit taken out of the window) on another wavelength grid."""
    lam_fit = np.geomspace(1e-6, 200e-6, 500)
    t_win = np.array([vsm.fit_t_win(o, lam_fit) for o in ref["olr_clr"]])
    m_c = (1e-2 / lam_coarse >= 800.0) & (1e-2 / lam_coarse <= 1250.0)
    Uc = np.array([vsm.piecewise_U(lam_coarse, tw) for tw in t_win])
    w_clr = np.trapezoid(np.where(m_c, Uc, 0.0), lam_coarse, axis=1)
    c = np.clip(1.0 - (ref["olr_clr"] - ref["olr"]) / np.where(w_clr > 0, w_clr, 1.0), 0.0, 1.0)
    m_o = (1e-2 / lam_out >= 800.0) & (1e-2 / lam_out <= 1250.0)
    U = np.array([vsm.piecewise_U(lam_out, tw) for tw in t_win])
    return np.where(m_o[None, :], U * c[:, None], U)


def T_at_nodes(lat: np.ndarray, node_p: np.ndarray, src: str, ref: dict | None = None) -> np.ndarray:
    """(node, lat) layer temperature: 'model' the model's reference state of the season; 'clim_levels' the annual
    reanalysis climatology of paper2_layer_temperature.py at the node pressure (log-pressure interpolation between its
    levels, held outside them); 'clim_55hPa' its value at the layer pressure of the product for every node."""
    if src == "model":
        o = np.argsort(ref["lev"])
        return np.array([[np.interp(np.log(p), np.log(ref["lev"][o]), ref["T"][i][o]) for i in range(len(lat))] for p in node_p])
    d = json.load(open(REC / "layer_temperature.json"))
    latc = np.array(d["lat"], float)
    if src == "clim_55hPa":
        return np.tile(np.interp(lat, latc, np.array(d["T_annual_K"], float)), (len(node_p), 1))
    ps = sorted(float(k) for k in d["T_annual_K_at_hPa"])
    Tl = np.array([np.interp(lat, latc, np.array(d["T_annual_K_at_hPa"][f"{p:.0f}"], float)) for p in ps])      # (level, lat)
    return np.array([[np.interp(np.log(p), np.log(ps), Tl[:, i]) for i in range(len(lat))] for p in node_p])


def kernels_coarse(U, nodes, sig, lam, T_nodes):
    """(node, lat, bin) kernels on the coarse grid of the sweep comparison: local, I and H."""
    loc, KI, KH = [], [], []
    tr = np.trapezoid
    for k, nd in enumerate(nodes):
        tb, wd = nd["tbar"][None, :], nd["wdown"][None, :]
        B = pi_planck(lam, T_nodes[k])
        loc.append((D_LOCAL / 2.0) * tr(sig[None, :, :] * (tb * (U - wd))[:, None, :], lam, axis=2))
        KI.append(tr(sig[None, :, :] * (tb * (D_A * U - 2.0 * B))[:, None, :], lam, axis=2))
        KH.append(tr(sig[None, :, :] * (D_A * (U + wd) - 4.0 * B)[:, None, :], lam, axis=2))
    return np.array(loc), np.array(KI), np.array(KH)


class FineGrid:
    """the line-by-line grid of the above-layer column, with the operator that integrates a (lat, lam) factor against the
    absorption spectra given on the coarse grid (linear interpolation, zero outside, as analyze_q_profile.on_grid)."""

    def __init__(self, lam_coarse: np.ndarray, node_km: list[float]):
        self.slabs = [qp.above_slab(z) for z in node_km]
        self.lam = self.slabs[0][0]
        wt = np.zeros_like(self.lam); wt[1:] += 0.5 * np.diff(self.lam); wt[:-1] += 0.5 * np.diff(self.lam)
        self.wt = wt
        self.Mint = np.array([np.interp(self.lam, lam_coarse, np.eye(len(lam_coarse))[j], left=0.0, right=0.0)
                              for j in range(len(lam_coarse))])                 # (lam_c, lam)
        self.tbar_min = qp.lwab_module().TBAR_MIN

    def integ(self, a: np.ndarray, sig: np.ndarray) -> np.ndarray:             # (lat, lam), (bin, lam_c) -> (lat, bin)
        return ((a * self.wt[None, :]) @ self.Mint.T) @ sig.T


def kernels_fine(F: FineGrid, U_of_node, sig, T_nodes, at_layer: bool):
    """(node, lat, bin) local, I and H kernels on the line-by-line grid.  U_of_node(k) -> (lat, lam): the upwelling
    spectrum at the node (at_layer) or the top-of-atmosphere spectrum to be carried to the node through the column
    above it, U = (U_toa - W) / tbar, the layer Planck function where that column is opaque (as the product)."""
    loc, KI, KH = [], [], []
    for k, (lam, tbar, wdown) in enumerate(F.slabs):
        B = pi_planck(lam, T_nodes[k])
        U = U_of_node(k)
        if not at_layer:
            ok = tbar >= F.tbar_min
            U = np.where(ok[None, :], (U - wdown[None, :]) / np.where(ok, tbar, 1.0)[None, :], B)
        loc.append((D_LOCAL / 2.0) * F.integ(tbar[None, :] * (U - wdown[None, :]), sig))
        KI.append(F.integ(tbar[None, :] * (D_A * U - 2.0 * B), sig))
        KH.append(F.integ(D_A * (U + wdown[None, :]) - 4.0 * B, sig))
    return np.array(loc), np.array(KI), np.array(KH)


# ------------------------------------------------------------------------------------------------------------------

def stats(x) -> dict:
    x = np.asarray(x, float)
    return dict(median=float(np.median(x)), p05=float(np.percentile(x, 5)), p95=float(np.percentile(x, 95)),
                p10=float(np.percentile(x, 10)), p90=float(np.percentile(x, 90)), mean=float(np.mean(x)), n=int(len(x)))


def grouped(x, inj, season) -> dict:
    x = np.asarray(x, float)
    out = dict(all=stats(x), by_injection_band={}, by_season={})
    for lo, hi in BANDS_INJ:
        s = (np.abs(inj) >= lo) & (np.abs(inj) < hi)
        if s.sum():
            out["by_injection_band"][f"{lo}-{hi}"] = stats(x[s])
    for sn in SEASONS:
        s = season == sn
        if s.sum():
            out["by_season"][sn] = stats(x[s])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="first N cases only (test)")
    ap.add_argument("--tag", default="", help="suffix of the record (test runs)")
    args = ap.parse_args()
    t0 = time.time()
    out_path = REC / f"model_paired_scenes{('_' + args.tag) if args.tag else ''}.json"
    assert vsm.MODEL_STATE and vsm.SET_TAG == P2C.SWEEP_TAG and vsm.KERNEL == "adding"
    full = json.load(open(REC / "lw_full_column.json"))

    rmap = np.load(vsm.PREP_DIR / "radius_mapping.npz")
    bin_names = sorted(rmap.files)
    radii_m = np.array([float(rmap[n]) for n in bin_names])
    nb = len(radii_m)
    opt = vsm.bin_optics(radii_m)
    lam_lw = opt["lam_lw"]
    sig_line = np.array([bo["sig_abs"].copy() for bo in opt["bins"]])           # (bin, lam) line resolved
    sig_band = np.array([band_average(s, lam_lw) for s in sig_line])
    for bo, sb in zip(opt["bins"], sig_band):                                   # the --lw-bands state of the sweep comparison
        bo["sig_abs"] = sb
    lw_nodes = vsm.lw_above_tables(lam_lw)
    assert lw_nodes is not None
    node_p = np.array([nd["p_hpa"] for nd in lw_nodes])
    F = FineGrid(lam_lw, vsm.LW_ABOVE_NODES_KM)
    airs = qp.lwab_module().airs
    m_mass = vsm.RHO_KG_M3 * (4.0 / 3.0) * np.pi * radii_m ** 3

    cases = sorted(vsm.PREP_DIR.glob("[mp]*deg_*hpa_*.nc"))
    cases = [c for c in cases if (vsm.SARF_DIR / c.name).exists()]
    if args.limit:
        cases = cases[:args.limit]
    seasons_needed = sorted({c.stem.rsplit("_", 1)[1] for c in cases})
    print(f"{len(cases)} cases, seasons {seasons_needed}", flush=True)

    obs_in = None
    S: dict = {}
    sw_check: list = []
    lw_check: dict = {}
    scene_diag: dict = {}
    for sn in seasons_needed:
        print(f"scene {sn} ... ({time.time() - t0:.0f} s)", flush=True)
        sc = vsm.season_scene(sn, opt, spectral=True, with_o3=True, lw_nodes=lw_nodes, scene_form="sect3")
        lat = sc["lat"]
        ref = model_reference(sn)
        assert np.allclose(ref["lat"], lat)
        Um_c = model_U(ref, lam_lw, lam_lw)
        assert np.allclose(Um_c, sc["U"], rtol=1e-10, atol=0.0), "model upwelling spectrum not reproduced"
        T_mod = T_at_nodes(lat, node_p, "model", ref)
        T_lev = T_at_nodes(lat, node_p, "clim_levels"); T_55 = T_at_nodes(lat, node_p, "clim_55hPa")
        # model scene, coarse grid (the sweep comparison's numerics): banded and line-resolved absorption
        locA, KI_B, KH_B = kernels_coarse(Um_c, lw_nodes, sig_band, lam_lw, T_mod)
        assert np.allclose(locA, sc["M_lw"], rtol=1e-10, atol=0.0), "local kernel of the sweep comparison not reproduced"
        locA_line, KI_Bl, KH_Bl = kernels_coarse(Um_c, lw_nodes, sig_line, lam_lw, T_mod)
        # model scene on the line-by-line grid (numerics of the observed branches)
        Um_f = model_U(ref, lam_lw, F.lam)
        locA_fine, KI_Bf, KH_Bf = kernels_fine(F, lambda k: Um_f, sig_line, T_mod, at_layer=True)
        # observed scene, monthly
        months = [m - 1 for m in vsm.SEASON_MONTHS[sn]]
        acc = {}
        for m in months:
            U_toa = airs.scene_U_toa(F.lam, lat, "all", months=[m])
            for key, T in (("lev", T_lev), ("55", T_55), ("mod", T_mod)):
                lo, KI, KH = kernels_fine(F, lambda k: U_toa, sig_line, T, at_layer=False)
                for nm, v in (("loc", lo), ("KI", KI), ("KH", KH)):
                    acc[f"{nm}_{key}"] = acc.get(f"{nm}_{key}", 0.0) + v / len(months)
            lo_b, KI_b, KH_b = kernels_fine(F, lambda k: U_toa, sig_band, T_lev, at_layer=False)
            for nm, v in (("loc", lo_b), ("KI", KI_b), ("KH", KH_b)):
                acc[f"{nm}_band"] = acc.get(f"{nm}_band", 0.0) + v / len(months)
        e_ann = e_of_lat(lat, full); e_sea = e_of_lat(lat, full, sn)
        ex = lambda e: e[None, :, None]
        K_lw = dict(
            A=locA, A_line=locA_line, A_line_fine=locA_fine,
            B=KI_B - ex(e_ann) * KH_B, B_line=KI_Bl - ex(e_ann) * KH_Bl, B_line_fine=KI_Bf - ex(e_ann) * KH_Bf,
            B_instantaneous=KI_B,
            C=acc["loc_lev"], C_bands=acc["loc_band"],
            D=acc["KI_lev"] - ex(e_ann) * acc["KH_lev"], D_bands=acc["KI_band"] - ex(e_ann) * acc["KH_band"],
            D_T55=acc["KI_55"] - ex(e_ann) * acc["KH_55"], D_Tmodel=acc["KI_mod"] - ex(e_ann) * acc["KH_mod"],
            D_e_season=acc["KI_lev"] - ex(e_sea) * acc["KH_lev"], D_instantaneous=acc["KI_lev"])
        if obs_in is None:
            obs_in = observed_inputs(lat)
        obs_scenes = []
        for j, m in enumerate(months):
            obs_scenes.append(observed_sw_scene(m, lat, opt, obs_in, sw_check, check_all_bins=(j == 1)))
            print(f"  observed shortwave scene month {m + 1} ({time.time() - t0:.0f} s)", flush=True)
        node_idx = np.argmin(np.abs(np.log(sc["lev_c_hpa"])[None, :] - np.log(node_p)[:, None]), axis=0)
        S[sn] = dict(scene=sc, K_lw=K_lw, obs=obs_scenes, node_idx=node_idx, lat=lat,
                     T=dict(model=T_mod, clim_levels=T_lev, clim_55hPa=T_55))
        w = np.cos(np.deg2rad(lat))

        def alb(scenes, key, lo=0.0, hi=90.01):
            """insolation-weighted mean of a scene albedo over the latitudes lo <= |lat| < hi (and over the scenes given)"""
            sel = (np.abs(lat) >= lo) & (np.abs(lat) < hi)
            num = sum(np.sum((w * x["mean_mu"] * x[key])[sel]) for x in scenes)
            return float(num / sum(np.sum((w * x["mean_mu"])[sel]) for x in scenes))

        zones = {"global": (0.0, 90.01), "0-30": (0.0, 30.0), "30-60": (30.0, 60.0), "60-90": (60.0, 90.01)}
        scene_diag[sn] = dict(
            model={z: dict(all_sky=alb([sc], "A_all_fit", *v), clear_sky=alb([sc], "A_clr_fit", *v), cloudy_state=alb([sc], "A_cld_fit", *v),
                           reported_all_sky=alb([sc], "A_all_target", *v), reported_clear_sky=alb([sc], "A_clr_target", *v),
                           cloud_fraction=float(np.sum((w * sc["f_cld"])[(np.abs(lat) >= v[0]) & (np.abs(lat) < v[1])])
                                                / np.sum(w[(np.abs(lat) >= v[0]) & (np.abs(lat) < v[1])]))) for z, v in zones.items()},
            observed={z: dict(all_sky=alb(obs_scenes, "A_all_fit", *v), clear_sky=alb(obs_scenes, "A_clr_fit", *v),
                              cloudy_state=alb(obs_scenes, "A_cld_fit", *v),
                              cloud_fraction=float(np.mean([np.sum((w * o["f_cld"])[(np.abs(lat) >= v[0]) & (np.abs(lat) < v[1])])
                                                            / np.sum(w[(np.abs(lat) >= v[0]) & (np.abs(lat) < v[1])]) for o in obs_scenes])))
                      for z, v in zones.items()})
        lw_check[sn] = dict(T_node_global_mean_K={k: [float(np.sum(v[i] * w) / w.sum()) for i in range(len(node_p))]
                                                  for k, v in S[sn]["T"].items()})

    agg = vsm.load_aggregated()
    LW_KEYS = list(S[seasons_needed[0]]["K_lw"].keys())
    rows = []
    node_share = []
    for i, prep in enumerate(cases):
        sn = prep.stem.rsplit("_", 1)[1]
        s = S[sn]; sc = s["scene"]; lat = s["lat"]
        pred = vsm.predict_case(prep, sc, opt, radii_m, bin_names)               # branch A exactly as the sweep comparison
        tgt = vsm.model_target(vsm.SARF_DIR / prep.name, agg)
        d = nc.Dataset(prep)
        mmr = np.array([d.variables[n][:].filled(0.0) for n in bin_names]); d.close()
        N_lev = mmr * sc["dp_pa"][None, None, :] / vsm.G_ACC / m_mass[:, None, None]       # (bin, lat, lev)
        N_col = N_lev.sum(axis=2)
        N_node = np.array([N_lev[:, :, s["node_idx"] == k].sum(axis=2) for k in range(len(node_p))])   # (node, bin, lat)
        g = lambda y: vsm.gmean(lat, y)
        r = dict(case=prep.stem, season=sn, inj_lat=tgt["inj_lat"], burden_Tg=pred["burden_Tg"], tau448_max=float(np.max(pred["tau449"])),
                 tau448_global=g(pred["tau449"]), model_net=tgt["forcing_attr"], model_sw=g(tgt["dasr"]), model_lw=-g(tgt["dolr"]))
        lw = {k: g(np.einsum("kbn,knb->n", N_node, s["K_lw"][k])) for k in LW_KEYS}
        assert abs(lw["A"] / g(pred["srf_lw"]) - 1.0) < 1e-9
        sw_model = g(pred["srf_sw"])
        sw_obs = float(np.mean([g(vsm.sw_forcing(N_col, o, opt)) for o in s["obs"]]))
        eps = 1.0e-6
        sw_model_lin = g(vsm.sw_forcing(N_col * eps, sc, opt)) / eps
        sw_obs_lin = float(np.mean([g(vsm.sw_forcing(N_col * eps, o, opt)) for o in s["obs"]])) / eps
        r.update(sw_model=sw_model, sw_obs=sw_obs, sw_model_thin=sw_model_lin, sw_obs_thin=sw_obs_lin)
        r.update({f"lw_{k}": v for k, v in lw.items()})
        rows.append(r)
        mass_node = np.einsum("kbn,b,n->k", N_node, m_mass, np.cos(np.deg2rad(lat)))
        node_share.append(mass_node / mass_node.sum())
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(cases)} ({time.time() - t0:.0f} s)", flush=True)

    col = lambda k: np.array([r[k] for r in rows], float)
    inj = col("inj_lat"); season = np.array([r["season"] for r in rows])
    M = dict(net=col("model_net"), sw=col("model_sw"), lw=col("model_lw"))

    def branch(sw_key, lw_key):
        sw, lw = col(sw_key), col(f"lw_{lw_key}")
        return dict(sw=sw, lw=lw, net=sw + lw)

    BR = dict(A=branch("sw_model", "A"), B=branch("sw_model", "B"), C=branch("sw_obs", "C"), D=branch("sw_obs", "D"))
    VAR = dict(A_line=branch("sw_model", "A_line"), A_line_fine=branch("sw_model", "A_line_fine"),
               B_line=branch("sw_model", "B_line"), B_line_fine=branch("sw_model", "B_line_fine"),
               C_bands=branch("sw_obs", "C_bands"), D_bands=branch("sw_obs", "D_bands"),
               D_T55=branch("sw_obs", "D_T55"), D_Tmodel=branch("sw_obs", "D_Tmodel"), D_e_season=branch("sw_obs", "D_e_season"),
               D_thin=branch("sw_obs_thin", "D"), A_thin=branch("sw_model_thin", "A"),
               B_instantaneous=branch("sw_model", "B_instantaneous"), D_instantaneous=branch("sw_obs", "D_instantaneous"))
    ALL = {**BR, **VAR}
    comps = ("net", "sw", "lw")

    def paired(num, den):
        return {c: grouped(ALL[num][c] / ALL[den][c], inj, season) for c in comps}

    rec: dict = dict(
        note="paired comparison of the chain's branches on the aerosol fields of the two-dimensional sweep "
             f"(sweep set '{P2C.SWEEP_TAG}', silica, 500 nm, coagulating): global-mean forcing of every case in four branches; "
             "ratios are per case, statistics over the cases (median, 5th-95th and 10th-90th percentiles, mean); injection bands in "
             "degrees of absolute injection latitude as the sweep record groups them",
        branches=dict(
            A="model scene (the model's surface, clouds and outgoing longwave; absorption on the model's 16 longwave bands), local "
              "longwave adjustment at D = 1.66: the comparison branch of the paper",
            B="model scene as A, full-column longwave adjustment L = I - e H (D_a = 1.90, e of silica by latitude, layer temperature of "
              "the model's reference state)",
            C="observed scene (CERES albedo pair, MODIS cloud fields, spectral surface reflectance; AIRS all-sky spectrum; monthly, "
              "zonal; line-resolved absorption), local longwave adjustment at D = 1.66 in the form of the comparison branch",
            D="observed scene as C, full-column longwave adjustment: the product branch"),
        n_cases=len(rows), sweep_tag=P2C.SWEEP_TAG,
        model_ratio={b: {c: grouped(BR[b][c] / M[c], inj, season) for c in comps} for b in BR},
        model_ratio_variants={b: {c: grouped(VAR[b][c] / M[c], inj, season) for c in comps} for b in VAR},
        paired={f"{n}_over_{d_}": paired(n, d_) for n, d_ in
                (("D", "A"), ("B", "A"), ("C", "A"), ("D", "B"), ("D", "C"))},
        paired_steps={f"{n}_over_{d_}": paired(n, d_) for n, d_ in
                      (("A_line", "A"), ("A_line_fine", "A_line"), ("C", "A_line_fine"), ("C", "A_line"), ("C_bands", "A"),
                       ("D_bands", "B"), ("D", "B_line_fine"), ("B_line", "B"), ("D_bands", "D"),
                       ("D_T55", "D"), ("D_Tmodel", "D"), ("D_e_season", "D"), ("D_thin", "D"), ("A_thin", "A"),
                       ("D_thin", "A_thin"), ("D_instantaneous", "D"), ("B_instantaneous", "B"))},
    )
    med = lambda n, d_, c: float(np.median(ALL[n][c] / ALL[d_][c]))
    rec["attribution_median"] = dict(
        note="per-case relative change of the global forcing, medians over the cases; the scene and the adjustment each on both "
             "sides of the other; 'interaction' = total - scene (local adjustment) - adjustment (model scene)",
        net=dict(total_D_over_A=med("D", "A", "net") - 1.0, scene_at_local_C_over_A=med("C", "A", "net") - 1.0,
                 scene_at_full_D_over_B=med("D", "B", "net") - 1.0, adjustment_on_model_scene_B_over_A=med("B", "A", "net") - 1.0,
                 adjustment_on_observed_scene_D_over_C=med("D", "C", "net") - 1.0,
                 interaction=med("D", "A", "net") - med("C", "A", "net") - med("B", "A", "net") + 1.0),
        sw=dict(scene_C_over_A=med("C", "A", "sw") - 1.0),
        lw=dict(total_D_over_A=med("D", "A", "lw") - 1.0, scene_at_local_C_over_A=med("C", "A", "lw") - 1.0,
                scene_at_full_D_over_B=med("D", "B", "lw") - 1.0, adjustment_on_model_scene_B_over_A=med("B", "A", "lw") - 1.0,
                adjustment_on_observed_scene_D_over_C=med("D", "C", "lw") - 1.0,
                bands_removed_on_model_scene_A_line_over_A=med("A_line", "A", "lw") - 1.0,
                grid_A_line_fine_over_A_line=med("A_line_fine", "A_line", "lw") - 1.0,
                observed_spectrum_C_over_A_line_fine=med("C", "A_line_fine", "lw") - 1.0),
        lw_over_sw_median={b: float(np.median(-BR[b]["lw"] / BR[b]["sw"])) for b in BR} | dict(model=float(np.median(-M["lw"] / M["sw"]))))

    # reproduction of the existing record of the comparison branch
    ex = json.load(open(REC / EXISTING))
    rep = dict(existing_record=EXISTING,
               existing=dict(net=ex["ratio_net"]["median"], sw=ex["ratio_sw"]["median"], lw=ex["ratio_lw"]["median"], n=ex["n_cases"],
                             by_injection_band_net={k: v["net"] for k, v in ex["by_injection_band"].items()}),
               here=dict(net=rec["model_ratio"]["A"]["net"]["all"]["median"], sw=rec["model_ratio"]["A"]["sw"]["all"]["median"],
                         lw=rec["model_ratio"]["A"]["lw"]["all"]["median"], n=len(rows),
                         by_injection_band_net={k: v["median"] for k, v in rec["model_ratio"]["A"]["net"]["by_injection_band"].items()}))
    if EXISTING_CSV.exists():
        old = {r["case"]: r for r in csv.DictReader(open(EXISTING_CSV))}
        common = [r for r in rows if r["case"] in old]
        rep["per_case_csv"] = dict(
            file=EXISTING_CSV.name, n_common=len(common),
            max_rel_diff_sw=float(max(abs(r["sw_model"] / float(old[r["case"]]["pred_sw"]) - 1.0) for r in common)),
            max_rel_diff_lw=float(max(abs(r["lw_A"] / float(old[r["case"]]["pred_lw"]) - 1.0) for r in common)),
            max_rel_diff_model_net=float(max(abs(r["model_net"] / float(old[r["case"]]["model_forcing_attr"]) - 1.0) for r in common)))
    rec["reproduction_of_branch_A"] = rep

    rec["checks"] = dict(
        observed_sw_kernel_thin_limit=dict(
            note="thin limit of the finite-depth evaluation on the reconstructed observed scene over the operational factor of "
                 "srf_month, per month and size bin: ratio of the global means, and the largest zonal difference over the global mean",
            n=len(sw_check), ratio_global_min=float(min(c["ratio_global"] for c in sw_check)),
            ratio_global_max=float(max(c["ratio_global"] for c in sw_check)),
            max_abs_zonal_diff_over_global=float(max(c["max_abs_zonal_diff_over_global"] for c in sw_check))),
        model_upwelling_and_local_kernel="asserted equal to validate_srf_model.season_scene (U and M_lw) at 1e-10",
        layer_temperature=lw_check,
        aerosol_mass_share_by_node=dict(node_km=vsm.LW_ABOVE_NODES_KM, node_hPa=node_p.tolist(),
                                        median=np.median(np.array(node_share), axis=0).tolist(),
                                        p05=np.percentile(np.array(node_share), 5, axis=0).tolist(),
                                        p95=np.percentile(np.array(node_share), 95, axis=0).tolist()))
    rec["scene_albedo"] = dict(
        note="albedo of everything below the layer on the two scenes, insolation-weighted means over the season and the latitudes "
             "(degrees of absolute latitude): the chain's all-sky, clear-sky and cloudy-state albedo on each scene, the cloud fraction "
             "(area mean), and for the model the albedo pair its own radiation reports (one call at the daily-mean cosine)",
        by_season=scene_diag)
    sib = REC / f"validate_srf_model_spectral_lwabove_lwbands{P2C.SWEEP_TAG}.json"
    if sib.exists():
        sj = json.load(open(sib))
        rec["existing_record_reported_albedo_scene"] = dict(
            note="existing record of the sweep comparison on the scene solved to the model's reported albedo pair with the MODIS cloud "
                 "fields (not a branch of this script): median ratio of chain to model",
            record=sib.name, net=sj["ratio_net"]["median"], sw=sj["ratio_sw"]["median"], lw=sj["ratio_lw"]["median"])
    Ss = full["states"]["silica"]; Se = full["states"]["silica eq8"]
    rec["product_reference"] = dict(
        note="the product's own record (lw_full_column.json) for the injected silica size distribution, annual, layer at 20 km: the "
             "full-column over the local longwave factor and the net with either, for comparison with D over C here",
        full_over_local_lw_global=Ss["full_over_local_global"], net_full_over_local=Ss["per_tg"]["net_full_over_local"],
        e_zone_silica=Ss["e_zone"], e_zone_silica_coagulated=Se["e_zone"])
    rec["approximations"] = [
        "escape share e: the product's annual value for the injected silica size distribution by latitude (tropical, midlatitude, "
        "subarctic columns, interpolated), applied to every size bin of the sweep and every season; the coagulated state of the "
        "product's record has the same e within 0.003 (product_reference); 'D_e_season' uses the summer and winter columns by hemisphere",
        "e is derived for a layer at 20 km on clear columns; here it is applied at each of the six altitude nodes and on both scenes",
        "layer temperature of the observed branches: annual climatology at the node pressure, interpolated in log pressure between "
        "70 and 30 hPa and held outside (nodes at 16, 25 and 28 km); 'D_T55' uses the 55-hPa value of the product at every node, "
        "'D_Tmodel' the model's reference state",
        "observed scene: zonal monthly means on the model's 2-degree latitudes (pairs of 1-degree rows averaged), the three months "
        "of the season averaged; the product evaluates the scene per 1-degree cell and annually",
        "finite optical depth: the in-layer saturation and the multiple-reflection closure of the comparison branch are applied on "
        "both scenes; the product factor is the thin limit ('D_thin')",
        "the local adjustment of branch C is the form of the comparison branch, (D/2) int tbar s (U - W), not the product's earlier "
        "local factor (escape share from the Planck derivative, layer at 20 km)",
        "branch B keeps the absorption on the model's 16 bands and the coarse wavelength grid of the comparison branch; branches C and "
        "D are line resolved on the line-by-line grid; the steps are separated in attribution_median.lw and paired_steps",
        "each bin of the sweep is a narrow lognormal (geometric width 1.06) at the bin's mass-equivalent radius, as in the sweep comparison"]
    rec["inputs"] = dict(sweep_record=EXISTING, full_column="lw_full_column.json", layer_temperature="layer_temperature.json",
                         airs="airs_lw_scene.npz", prep_dir=str(vsm.PREP_DIR.relative_to(_PARENT)),
                         bin_diameters_nm=(2e9 * radii_m).tolist(), D_local=D_LOCAL, D_absorption_full=D_A)
    rec["config"] = P2C.record_meta()
    rec["per_case"] = rows
    rec["runtime_s"] = time.time() - t0
    out_path.write_text(json.dumps(rec, indent=1))

    pr = lambda d: f"{d['median']:.3f} ({d['p05']:.3f}-{d['p95']:.3f})"
    print("\nreproduction of A:", json.dumps(rep, indent=1))
    print("\nratio to the model (median, 5-95 %):")
    for b in BR:
        print(f"  {b}: " + "  ".join(f"{c} {pr(rec['model_ratio'][b][c]['all'])}" for c in comps))
        print("     net by band: " + "  ".join(f"{k} {v['median']:.3f}" for k, v in rec["model_ratio"][b]["net"]["by_injection_band"].items()))
    print("\npaired ratios (median, 5-95 %):")
    for k, v in rec["paired"].items():
        print(f"  {k}: " + "  ".join(f"{c} {pr(v[c]['all'])}" for c in comps))
        print("     net by band: " + "  ".join(f"{kk} {vv['median']:.3f}" for kk, vv in v["net"]["by_injection_band"].items())
              + "   by season: " + "  ".join(f"{kk} {vv['median']:.3f}" for kk, vv in v["net"]["by_season"].items()))
    print("\nsteps (median net / sw / lw):")
    for k, v in rec["paired_steps"].items():
        print(f"  {k}: " + "  ".join(f"{c} {v[c]['all']['median']:.4f}" for c in comps))
    print("\nattribution:", json.dumps(rec["attribution_median"], indent=1))
    print("checks:", json.dumps(rec["checks"]["observed_sw_kernel_thin_limit"], indent=1))
    print(f"wrote {out_path}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
