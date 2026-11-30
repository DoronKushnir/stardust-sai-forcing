"""
paper2_epic_band_test.py -- band-by-band test of the Paper-2 spectral scene
against DSCOVR/EPIC level-1B images (round 11, 2026-10-14).

Data (Earthdata login; files in external_data/EPIC, not in the repository):
  * DSCOVR_EPIC_L1B v4: images in counts/s with per-pixel geometry; the
    official calibration factors (DSCOVR_EPIC_Calibration_Factors_V03.pdf,
    1-3 %) convert counts/s to the EPIC "reflectance" R = pi I / F, i.e.
    the bidirectional reflectance factor TIMES the cosine of the solar
    zenith angle (verified here: R/(BRF mu0) is flat in mu0 over clear
    ocean, R/BRF is not; and the full-disk means reproduce the values of
    Yang et al. 2018).  The ozone/aerosol teams use UV coefficients 6-7 %
    higher (CalibrationCoef of the L2 TO3 product); both are carried.
  * DSCOVR_EPIC_L2_CLOUD v03: cloud mask (1 clear high confidence .. 4
    cloud high confidence) and GEOS-5 surface type (1 land, 4 ocean, 9
    snow/ice) on the same 2048x2048 grid.
  * DSCOVR_EPIC_L2_TO3 v03: total ozone per pixel.

Checks:
  A. Clear ocean pixels (cloud mask 1, surface type 4, SZA and VZA < 75 deg):
     measured R against the scene model at the pixel's own geometry, the
     exact Rayleigh BRF (scripts/rayleigh_exact.py, three Fourier modes) over
     the GOME-2 mode-LER of the pixel's 1-deg cell and month, with the
     pixel's ozone column -- no cloud model and no free parameter.  Ratio
     per band and per mu0 bin.  Same for clear land (BRDF caveat).
  B. Full-disk means <R>_1 (pixel mean) and <R>_2 (cos(VZA)-weighted), SZA
     < 78 deg, measured, against the climatological scene of Sect. 3.1
     evaluated per pixel: clear part = exact BRF over the cell's scaled LER,
     cloudy part = Lambertian cloud layer of the zonal solve (fraction f,
     reflectance r_c, pressure p_c at the pixel's latitude and month) under
     the exact Rayleigh BRF of the above-cloud column, with a cloud hot-spot
     factor of 1.0 and 1.1 as the bracket.  Everything x mu0 to match the
     EPIC convention.

Writes outputs/paper2/epic_band_test.json and figures/epic_band_test.png.
Usage: python scripts/paper2_epic_band_test.py [--quick] [--figure-only]
"""
from __future__ import annotations

import glob
import importlib.util
import json
import sys
import time
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))
sys.path.insert(0, str(_THIS.parent))


def _load(name: str, fname: str):
    spec = importlib.util.spec_from_file_location(name, _THIS.parent / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ss = _load("specscene", "analyze_spectral_scene_correction.py")
rx = ss.rx
from sage3.atmosphere import xsec_ozone_serdyuchenko  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "external_data" / "EPIC"
OUT = _PARENT / "outputs" / "paper2" / "epic_band_test.json"
FIG = _PARENT / "figures" / "epic_band_test.png"
BANDS = (340, 388, 443, 551, 680, 780)
FAC_V03 = {317: 1.216e-4, 325: 1.111e-4, 340: 1.975e-5, 388: 2.685e-5, 443: 8.340e-6,
           551: 6.660e-6, 680: 9.300e-6, 688: 2.020e-5, 764: 2.360e-5, 780: 1.435e-5}
UV_TEAM_OVER_V03 = {340: 1.071, 388: 1.061}     # L2 TO3/AER coefficients x pi / V03 factor
MU0_BINS = [(0.9, 1.0), (0.7, 0.9), (0.5, 0.7), (0.3, 0.5)]
SZA_DISK_MAX = 78.0
N_SAMPLE = 80000
DU_M2 = 2.687e20
P_SURF = 1013.25
HOTSPOT = (1.0, 1.1)


def l1b_band(f: h5py.File, b: int) -> dict:
    g = f[f"Band{b}nm"]
    e = g["Geolocation/Earth"]
    return dict(R=g["Image"][:] * FAC_V03[b], lat=e["Latitude"][:], lon=e["Longitude"][:],
                sza=e["SunAngleZenith"][:], vza=e["ViewAngleZenith"][:],
                saa=e["SunAngleAzimuth"][:], vaa=e["ViewAngleAzimuth"][:], mask=e["Mask"][:])


def geometry(d: dict, idx: np.ndarray):
    mu0 = np.cos(np.deg2rad(d["sza"].ravel()[idx]))
    mu = np.cos(np.deg2rad(d["vza"].ravel()[idx]))
    dphi = np.deg2rad(np.abs(((d["saa"].ravel()[idx] - d["vaa"].ravel()[idx]) + 180.0) % 360.0 - 180.0))
    return np.clip(mu0, 1e-3, 1.0), np.clip(mu, 1e-3, 1.0), dphi


def cell_index(lat, lon):
    i = np.clip(np.round(lat + 89.5).astype(int), 0, 179)
    j = np.clip(np.round((lon % 360.0) - 0.5).astype(int), 0, 359)
    return i, j


def analyse_set(stamp: str, aux_c: dict, aux_z: dict, zonal: dict, quick: bool = False) -> dict:
    """One image time: returns per-band statistics (A) and disk means (B)."""
    month = int(stamp[4:6]) - 1
    f = h5py.File(DATA / f"epic_1b_{stamp}_04.h5")
    c = nc.Dataset(glob.glob(str(DATA / f"DSCOVR_EPIC_L2_CLOUD_03_{stamp}_*.nc4"))[0])
    cm = c["geophysical_data"]["Cloud_Mask"][:].filled(0)
    st = c["geolocation_data"]["surface_type"][:].filled(-99)
    c.close()
    t = h5py.File(glob.glob(str(DATA / f"DSCOVR_EPIC_L2_TO3_03_{stamp}_*.h5"))[0])
    o3 = t["Ozone"][:]
    t.close()
    o3 = np.where(np.isfinite(o3) & (o3 > 100) & (o3 < 700), o3, np.nan)
    L = aux_c["ler_native"][month]                        # (lat, lon, n_ler)
    ler_nm = aux_c["ler_nm"]
    rng = np.random.default_rng(int(stamp[:8]))
    res: dict = {"stamp": stamp, "bands": {}}
    for b in BANDS:
        d = l1b_band(f, b)
        lam = b * 1e-9
        tau = float(ss.rayleigh_tau(np.array([lam]))[0])
        sig = float(np.nan_to_num(xsec_ozone_serdyuchenko(np.array([lam])), nan=0.0)[0])
        out_b: dict = {}
        # ---- A: clear pixels by surface class ----
        for cls, stv in (("ocean", 4), ("land", 1)):
            ok = (np.isfinite(d["R"]) & (d["mask"] == 1) & (cm == 1) & (st == stv)
                  & (d["sza"] < 75) & (d["vza"] < 75) & np.isfinite(o3))
            idx = np.flatnonzero(ok)
            if len(idx) < 200:
                continue
            if len(idx) > (N_SAMPLE // (4 if quick else 1)):
                idx = rng.choice(idx, size=N_SAMPLE // (4 if quick else 1), replace=False)
            mu0, mu, dphi = geometry(d, idx)
            i1, j1 = cell_index(d["lat"].ravel()[idx], d["lon"].ravel()[idx])
            Lc = L[i1, j1]                                   # (n, n_ler)
            good = np.all(np.isfinite(Lc), axis=1)
            a_s = np.full(len(idx), np.nan)
            a_s[good] = np.array([np.interp(b, ler_nm, row) for row in Lc[good]])
            tO3 = np.exp(-sig * o3.ravel()[idx] * DU_M2 * (1.0 / mu0 + 1.0 / mu))
            brf = rx.brf_over_lambertian(mu, mu0, dphi, tau, np.nan_to_num(a_s, nan=0.0)) * tO3
            R = d["R"].ravel()[idx]
            g = good & (brf > 0) & (R > 0)
            ratio = R[g] / (brf[g] * mu0[g])
            stats = dict(n=int(g.sum()), median=float(np.median(ratio)),
                         p16=float(np.percentile(ratio, 16)), p84=float(np.percentile(ratio, 84)),
                         ler_median=float(np.nanmedian(a_s[g])), R_median=float(np.median(R[g])),
                         model_median=float(np.median(brf[g] * mu0[g])),
                         ratio_R_over_brf_median=float(np.median(R[g] / brf[g])), bins={})
            for lo, hi in MU0_BINS:
                s = (mu0[g] >= lo) & (mu0[g] < hi)
                if s.sum() >= 50:
                    stats["bins"][f"{lo}-{hi}"] = dict(n=int(s.sum()), median=float(np.median(ratio[s])),
                                                       R_median=float(np.median(R[g][s])),
                                                       model_median=float(np.median((brf[g] * mu0[g])[s])))
            out_b[cls] = stats
        # ---- B: full-disk means, measured and modelled ----
        ok = np.isfinite(d["R"]) & (d["mask"] == 1) & np.isfinite(d["sza"]) & (d["sza"] < SZA_DISK_MAX) & np.isfinite(d["vza"])
        idx = np.flatnonzero(ok)
        if len(idx) > N_SAMPLE * (1 if quick else 4):
            idx = rng.choice(idx, size=N_SAMPLE * (1 if quick else 4), replace=False)
        mu0, mu, dphi = geometry(d, idx)
        R = d["R"].ravel()[idx]
        lat_p = d["lat"].ravel()[idx]
        i1, j1 = cell_index(lat_p, d["lon"].ravel()[idx])
        Lc = L[i1, j1]
        good = np.all(np.isfinite(Lc), axis=1)
        a_s = np.full(len(idx), np.nan)
        a_s[good] = np.array([np.interp(b, ler_nm, row) for row in Lc[good]])
        a_s = np.where(good, a_s, np.interp(b, ler_nm, np.nanmean(L, axis=(0, 1))))
        # zonal scene at the pixel's latitude and month: c, f, r_c, p_c
        zl = zonal["lat"]
        cs = np.interp(lat_p, zl, zonal["c_scale"][month])
        fc = np.interp(lat_p, zl, zonal["f_cloud"][month])
        rc = np.interp(lat_p, zl, zonal["r_cloud"][month])
        pc = np.interp(lat_p, zl, aux_z["p_cld"][month])
        a_eff = np.clip(cs * a_s, 0.0, ss.LER_MAX)
        o3p = np.where(np.isfinite(o3.ravel()[idx]), o3.ravel()[idx], 300.0)
        tO3 = np.exp(-sig * o3p * DU_M2 * (1.0 / mu0 + 1.0 / mu))
        brf_clr = rx.brf_over_lambertian(mu, mu0, dphi, tau, a_eff)
        frac_ab = np.clip((pc / P_SURF - np.exp(-ss.Z_LAYER_KM / ss.H_RAYLEIGH_KM)) / (1.0 - np.exp(-ss.Z_LAYER_KM / ss.H_RAYLEIGH_KM)), 0, 1)
        tau_ab = tau * (1.0 - np.exp(-ss.Z_LAYER_KM / ss.H_RAYLEIGH_KM)) * frac_ab + tau * np.exp(-ss.Z_LAYER_KM / ss.H_RAYLEIGH_KM)
        tau_be = tau - tau_ab
        rbar3 = rx.spherical_albedo(tau_be)
        A3 = rbar3 + a_eff * (1 - rbar3) ** 2 / (1 - a_eff * rbar3)
        disk = {}
        for hs in HOTSPOT:
            rch = np.clip(rc * hs, 0, 0.98)
            A23 = rch + (1 - rch) ** 2 * A3 / (1 - rch * A3)
            brf_cld = rx.brf_over_lambertian(mu, mu0, dphi, tau_ab, A23)
            Rm = ((1 - fc) * brf_clr + fc * brf_cld) * tO3 * mu0
            disk[f"model_R1_hotspot{hs}"] = float(np.mean(Rm))
            disk[f"model_R2_hotspot{hs}"] = float(np.sum(mu * Rm) / np.sum(mu))
        disk["meas_R1"] = float(np.mean(R))
        disk["meas_R2"] = float(np.sum(mu * R) / np.sum(mu))
        disk["n"] = int(len(idx))
        out_b["disk"] = disk
        res["bands"][b] = out_b
    f.close()
    return res


def zonal_scene(aux_z: dict) -> dict:
    """Monthly zonal solves of the observed scene (c, f, r_c) for silica tables."""
    c = ss.load_ceres_albedos()
    lat, A_all, A_clr = c["lat"], c["A_all"], c["A_clr"]
    geom = ss.month_geometry(lat)
    tab = ss.material_tables("silica", ss.ext2alb.NOMINAL_RMED_NM, ss.ext2alb.NOMINAL_SIGMA)
    out = dict(lat=lat, c_scale=np.zeros((12, len(lat))), f_cloud=np.zeros((12, len(lat))), r_cloud=np.zeros((12, len(lat))))
    for m, tag in enumerate(ss.MONTHS):
        mu_c, W = geom[tag]
        d: dict = {}
        ss.srf_month(tab, mu_c, W, np.nan_to_num(A_all[m], nan=0.0), "spectral_obs",
                     np.nan_to_num(A_clr[m], nan=0.0), aux=ss.aux_month(aux_z, m), diag=d)
        lit = d["mean_mu"] > 1e-4
        for k, src in (("c_scale", "c_scale"), ("f_cloud", "f_cloud"), ("r_cloud", "r_cloud")):
            v = d[src]
            v = np.where(lit, v, np.nan)
            # fill polar night by nearest lit latitude
            ok = np.isfinite(v)
            out[k][m] = np.interp(lat, lat[ok], v[ok]) if ok.sum() > 2 else v
    return out


def main() -> None:
    quick = "--quick" in sys.argv
    OUT.parent.mkdir(parents=True, exist_ok=True)
    stamps = sorted({p.name.split("_")[2] for p in DATA.glob("epic_1b_*_04.h5")
                     if glob.glob(str(DATA / f"DSCOVR_EPIC_L2_CLOUD_03_{p.name.split('_')[2]}_*.nc4"))
                     and glob.glob(str(DATA / f"DSCOVR_EPIC_L2_TO3_03_{p.name.split('_')[2]}_*.h5"))})
    print(f"{len(stamps)} complete image sets: {stamps}")
    aux_c = ss.load_scene_aux(per_cell=True)
    aux_z = ss.load_scene_aux()
    zonal = zonal_scene(aux_z)
    t0 = time.time()
    sets = []
    for s in stamps:
        sets.append(analyse_set(s, aux_c, aux_z, zonal, quick=quick))
        r = sets[-1]["bands"]
        print(f"  {s}: clear-ocean R/(BRF mu0) median " + " ".join(f"{b}:{r[b]['ocean']['median']:.3f}" if "ocean" in r[b] else f"{b}:--" for b in BANDS)
              + f" | disk <R>_1 meas/model(1.0) " + " ".join(f"{b}:{r[b]['disk']['meas_R1'] / r[b]['disk']['model_R1_hotspot1.0']:.3f}" for b in BANDS)
              + f"  [{time.time() - t0:.0f} s]", flush=True)

    # ---- pool ----
    pooled: dict = {"n_sets": len(sets), "stamps": stamps, "calibration": "V03 factors; UV team factors = x1.071 (340), x1.061 (388)",
                    "convention": "R = pi I / F = BRF x mu0 (verified)", "bands": {}}
    for b in BANDS:
        pb: dict = {}
        for cls in ("ocean", "land"):
            vals = [s["bands"][b][cls] for s in sets if cls in s["bands"][b]]
            if not vals:
                continue
            med = np.array([v["median"] for v in vals])
            pb[cls] = dict(n_sets=len(vals), n_pixels=int(sum(v["n"] for v in vals)),
                           median_of_set_medians=float(np.median(med)), mean_of_set_medians=float(np.mean(med)),
                           sd_of_set_medians=float(np.std(med, ddof=1)) if len(med) > 1 else None,
                           p16_pooled=float(np.median([v["p16"] for v in vals])), p84_pooled=float(np.median([v["p84"] for v in vals])),
                           ler_median=float(np.median([v["ler_median"] for v in vals])),
                           bins={k: float(np.median([v["bins"][k]["median"] for v in vals if k in v["bins"]])) for k in [f"{lo}-{hi}" for lo, hi in MU0_BINS]
                                 if any(k in v["bins"] for v in vals)})
            if b in UV_TEAM_OVER_V03:
                pb[cls]["median_with_uv_team_calibration"] = pb[cls]["median_of_set_medians"] * UV_TEAM_OVER_V03[b]
        dk = [s["bands"][b]["disk"] for s in sets]
        pb["disk"] = {k: float(np.mean([d[k] for d in dk])) for k in dk[0] if k != "n"}
        pb["disk"]["meas_over_model_R1_hotspot1.0"] = pb["disk"]["meas_R1"] / pb["disk"]["model_R1_hotspot1.0"]
        pb["disk"]["meas_over_model_R1_hotspot1.1"] = pb["disk"]["meas_R1"] / pb["disk"]["model_R1_hotspot1.1"]
        pb["disk"]["meas_over_model_R2_hotspot1.0"] = pb["disk"]["meas_R2"] / pb["disk"]["model_R2_hotspot1.0"]
        pooled["bands"][b] = pb
        print(f"{b} nm: clear ocean R/(BRF mu0) = {pb['ocean']['median_of_set_medians']:.3f} (sets sd {pb['ocean']['sd_of_set_medians'] if pb['ocean']['sd_of_set_medians'] is not None else float('nan'):.3f}; "
              f"bins {', '.join(f'{k}:{v:.3f}' for k, v in pb['ocean']['bins'].items())})"
              + (f" | land {pb['land']['median_of_set_medians']:.3f}" if "land" in pb else "")
              + f" | disk <R>_1 meas {pb['disk']['meas_R1']:.3f} model {pb['disk']['model_R1_hotspot1.0']:.3f}/{pb['disk']['model_R1_hotspot1.1']:.3f} (ratio {pb['disk']['meas_over_model_R1_hotspot1.0']:.3f}/{pb['disk']['meas_over_model_R1_hotspot1.1']:.3f})")
    pooled["per_set"] = sets
    with OUT.open("w") as fh:
        json.dump(pooled, fh, indent=1, default=float)
    print(f"wrote {OUT}")

    make_figure(pooled)


def make_figure(pooled: dict) -> None:
    """Paper figure (round 13: body font, no titles, short legends, black /
    red for ocean / land, y range covering the 16-84 % bars)."""
    from paper2_style import DOUBLE_IN, letter, legend_height_in, legend_under
    leg_h = legend_height_in(3, 1)
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE_IN, 0.46 * DOUBLE_IN + leg_h))
    ax = axs[0]
    ymax = 1.0
    for cls, col, lab in (("ocean", "k", "clear ocean"), ("land", "C3", "clear land")):
        x = [b for b in BANDS if cls in pooled["bands"][b]]
        y = [pooled["bands"][b][cls]["median_of_set_medians"] for b in x]
        lo = [pooled["bands"][b][cls]["p16_pooled"] for b in x]
        hi = [pooled["bands"][b][cls]["p84_pooled"] for b in x]
        ymax = max(ymax, max(hi))
        ax.errorbar(x, y, yerr=[np.array(y) - np.array(lo), np.array(hi) - np.array(y)], fmt="o-", color=col,
                    ms=4, lw=1.0, capsize=2, label=lab)
    uvx = [340, 388]
    ax.plot(uvx, [pooled["bands"][b]["ocean"]["median_with_uv_team_calibration"] for b in uvx], "s", mfc="none",
            mec="k", ms=5, label="clear ocean, ozone-team calibration")
    ax.axhline(1.0, color="k", lw=0.6, ls=":")
    ax.set_xlabel("wavelength [nm]"); ax.set_ylabel("EPIC / scene")
    ax.set_ylim(0.6, 0.1 * np.ceil(10 * ymax + 1))
    letter(ax, "(a)")
    ax = axs[1]
    ax.plot(BANDS, [pooled["bands"][b]["disk"]["meas_R1"] for b in BANDS], "ko-", ms=4, label="EPIC, full-disk mean")
    ax.plot(BANDS, [pooled["bands"][b]["disk"]["model_R1_hotspot1.0"] for b in BANDS], "s--", color="C3", ms=4,
            label="scene, Lambertian cloud")
    ax.plot(BANDS, [pooled["bands"][b]["disk"]["model_R1_hotspot1.1"] for b in BANDS], "^:", color="C3", ms=4,
            label="scene, cloud hot spot 1.1")
    ax.set_xlabel("wavelength [nm]"); ax.set_ylabel("$\\langle \\pi I/F \\rangle$ over the sunlit disk")
    ax.set_ylim(0.14, 0.40)
    letter(ax, "(b)", x=0.88)
    fig.tight_layout(rect=(0, leg_h / fig.get_size_inches()[1], 1, 1))
    for a in axs:
        h, l = a.get_legend_handles_labels()
        if "clear ocean" in l:                       # ocean, land, then the calibration variant
            order = [l.index("clear ocean"), l.index("clear land"), l.index("clear ocean, ozone-team calibration")]
            h, l = [h[i] for i in order], [l[i] for i in order]
        legend_under(fig, a, h, l, ncol=1)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, dpi=300)
    print(f"figure -> {FIG}")


def figure_only() -> None:
    with OUT.open() as fh:
        pooled = json.load(fh)
    pooled["bands"] = {int(k): v for k, v in pooled["bands"].items()}   # JSON keys are strings
    make_figure(pooled)


if __name__ == "__main__":
    figure_only() if "--figure-only" in sys.argv else main()
