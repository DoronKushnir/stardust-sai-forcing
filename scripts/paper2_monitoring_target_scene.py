"""paper2_monitoring_target_scene.py -- the scene of 1000-km boxes for the monitoring-target study
(paper2_monitoring_target.py): stage 1, no Monte Carlo.

Boxes.  Each 10-degree band between 60S and 60N is cut along longitude into n_box equal boxes, n_box the nearest integer
to the length of the latitude circle at the centre of the band over 1000 km (40 boxes of 9 degrees at 5 degrees, 23 boxes
of 15.7 degrees at 55 degrees).  A box is 10 degrees (about 1100 km) by about 1000 km.

Shortwave.  The per-cell monthly conversion of the injected silica size distribution (srf_maps_cache.npz, the map of
analyze_srf_maps.py on the 1-degree CERES cells) averaged over the box with cosine weights, over the same average of the
whole band: R_box(month, band, box).  The study applies R_box to the zonal conversion of every particle state and
material (the particle state and the longitude structure of the scene are taken as separable; tested on a sample by
paper2_monitoring_target_boxcheck.py).
  interannual term   the standard deviation over the CERES years of the monthly all-sky albedo of the box (and of the
                     whole band), times the relative sensitivity of the band's conversion to the all-sky albedo at fixed
                     clear-sky albedo (the perturbation of analyze_srf_maps.py, zonal, silica).
  radiometric term   an assumed accuracy of the measured monthly box-mean reflected flux over the insolation of the box,
                     times the same sensitivity.

Longwave (instantaneous term I of paper2_ref6_lw_monthly.py).  I is linear in the top-of-atmosphere spectrum:
I = r . KUP - (terms independent of the scene), KUP = band mean of 1.90 ok(lam) U_toa(lam) on the longwave grid of the
absorption ratio r.  KUP is built here from the per-cell AIRS climatology (2-degree cells) for the band and for each box,
with the operations of paper2_ref6_lw_monthly.terms; the box value of I of a state is the band value of the record plus
r . (KUP_box - KUP_band).
  interannual term   the standard deviation over the AIRS years 2003-2022 of I of the injected size distribution in the
                     box (and in the band), from the monthly files.
  radiometric term   an assumed accuracy of the measured monthly box-mean outgoing longwave flux over the outgoing
                     longwave flux of the box, times r . KUP of the injected size distribution (a gray error of the spectrum).

Outputs: outputs/paper2/monitoring_target_scene.npz, outputs/paper2/monitoring_target_scene.json
Usage:   python scripts/paper2_monitoring_target_scene.py
"""
from __future__ import annotations

import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
sys.path.insert(0, str(_THIS.parent.parent)); sys.path.insert(0, str(_THIS.parent))
import paper2_ref6_common as C

OUT = C.OUT
NPZ = OUT / "monitoring_target_scene.npz"
MONTHS = [0, 3, 6, 9]; MONTH_NAMES = ["January", "April", "July", "October"]
BANDS = [(lo, lo + 10) for lo in range(-60, 60, 10)]
BAND_NAMES = [f"{lo:+d}..{hi:+d}" for lo, hi in BANDS]
D_A = 1.90
R_EARTH_KM = 6371.0
BOX_KM = 1000.0
AIRS_YEARS = (2003, 2022)
AIRS_DIR = Path.home() / "Data" / "AIRS"


def n_boxes() -> np.ndarray:
    return np.array([int(round(2 * np.pi * R_EARTH_KM * np.cos(np.deg2rad(0.5 * (lo + hi))) / BOX_KM)) for lo, hi in BANDS])


def overlap(lon_c: np.ndarray, n_box: int) -> np.ndarray:
    """(n_box, n_lon) length in degrees of each longitude cell (centres lon_c, equal widths) inside each of n_box equal boxes
    that start at longitude 0."""
    dl = float(np.median(np.diff(lon_c))); a = np.mod(lon_c - 0.5 * dl, 360.0); w = 360.0 / n_box
    ov = np.zeros((n_box, len(lon_c)))
    for k in range(n_box):
        c, d = k * w, (k + 1) * w
        for sh in (0.0, -360.0):
            ov[k] += np.clip(np.minimum(a + dl + sh, d) - np.maximum(a + sh, c), 0.0, None)
    assert np.allclose(ov.sum(axis=0), dl) and np.allclose(ov.sum(axis=1), w)
    return ov


def main() -> None:
    t0 = time.time()
    import netCDF4 as nc
    nb = n_boxes(); nmax = int(nb.max())
    R = dict(note=__doc__.split("Outputs:")[0].strip(), months=MONTH_NAMES, bands=BAND_NAMES, n_boxes_per_band=nb.tolist(),
             box_longitude_span_deg=(360.0 / nb).tolist(),
             box_length_km=[float(2 * np.pi * R_EARTH_KM * np.cos(np.deg2rad(0.5 * (lo + hi))) / n) for (lo, hi), n in zip(BANDS, nb)],
             n_boxes_total=int(nb.sum()))
    out = dict(n_box=nb)

    # ------------------------------------------------------------------ shortwave
    mp = C.load("srfmaps", "analyze_srf_maps.py"); ss = mp.specscene
    z = np.load(OUT / "srf_maps_cache.npz"); K = z["srf_map_sp_m"]; lat = z["lat"]; lon = z["lon"]
    wl = np.cos(np.deg2rad(lat)); bsel = [(lat >= lo) & (lat < hi) for lo, hi in BANDS]
    R_box = np.full((4, len(BANDS), nmax), np.nan); K_band_map = np.zeros((4, len(BANDS)))
    ovc = [overlap(lon, n) for n in nb]
    for im, mth in enumerate(MONTHS):
        for ib, b in enumerate(bsel):
            kb = np.nansum(K[mth][b] * wl[b, None], axis=0) / wl[b].sum()                 # (lon,) band-row mean per longitude
            K_band_map[im, ib] = kb.mean()
            R_box[im, ib, :nb[ib]] = (ovc[ib] @ kb) / ovc[ib].sum(axis=1) / kb.mean()
    P = np.load(OUT / "product_uncertainty_local_points.npz")
    pts = C.truth_points("silica"); ea = mp.ext2alb
    i_nom = next(i for i, p in enumerate(pts) if p["family"] == "coag" and p["N"] == 1.0 and abs(p["sigma"] - ea.NOMINAL_SIGMA) < 1e-9)
    kz = P[f"silica|{pts[i_nom]['rmed_nm']:.3f}|{pts[i_nom]['sigma']:.3f}"]                 # (4, lat) on the zonal scene
    K_band_zonal = np.array([[np.sum(kz[im][b] * wl[b]) / wl[b].sum() for b in bsel] for im in range(4)])
    R["shortwave"] = dict(
        rule="R_box = box mean over band mean of the per-cell monthly conversion of the injected silica size distribution",
        map_band_mean_over_zonal_scene_value=dict(
            rule="band mean of the per-cell map over the conversion on the zonal-mean scene of the band (the value of the experiment), silica; "
                 "the study keeps the zonal-scene value as the band value and uses the map only for R_box",
            min=float((K_band_map / K_band_zonal).min()), max=float((K_band_map / K_band_zonal).max()),
            median=float(np.median(K_band_map / K_band_zonal)), values=(K_band_map / K_band_zonal).tolist()),
        R_box=dict(min=float(np.nanmin(R_box)), max=float(np.nanmax(R_box)), p05=float(np.nanpercentile(R_box, 5)), p95=float(np.nanpercentile(R_box, 95)),
                   std_over_boxes_median_over_band_months=float(np.median(np.nanstd(R_box, axis=2)))))
    print(f"SW map: band-mean / zonal-scene {R['shortwave']['map_band_mean_over_zonal_scene_value']['min']:.3f}..{R['shortwave']['map_band_mean_over_zonal_scene_value']['max']:.3f}; "
          f"R_box {np.nanmin(R_box):.2f}..{np.nanmax(R_box):.2f}", flush=True)

    # sensitivity of the zonal conversion to the all-sky albedo (analyze_srf_maps.py: +sigma at fixed clear-sky albedo)
    c = mp.load_ceres(); assert np.allclose(c["lat"], lat)
    tab = ss.material_tables("silica", mp.srfgeo.NOMINAL_RMED_NM, mp.srfgeo.NOMINAL_SIGMA)
    geom = ss.month_geometry(lat); aux_z = ss.load_scene_aux()
    k0 = mp.spectral_zonal(tab, geom, c["A_zonal"], c["A_clr_zonal"], aux=aux_z)
    k1 = mp.spectral_zonal(tab, geom, c["A_zonal"] + c["sig_sector"], c["A_clr_zonal"], aux=aux_z)
    with np.errstate(invalid="ignore", divide="ignore"):
        dKdA = (k1 - k0) / c["sig_sector"]                                                # (12, lat)
    S_band = np.array([[abs(np.nansum(dKdA[mth][b] * wl[b]) / np.nansum(k0[mth][b] * wl[b])) for b in bsel] for mth in MONTHS])   # (4, band) per unit albedo
    # the published zonal term of the record, recomputed as a check (median over months of |dK|/|K| at sig_sector)
    frac = np.nanmedian(np.abs(k1 - k0) / np.abs(k0), axis=0)
    maps = C.J("srf_maps.json")
    chk_ia = float(np.nanmax(np.abs(frac[np.abs(lat) <= 60] - np.array(maps["interannual_albedo_term"]["srf_error_spectral"])[np.abs(lat) <= 60])))
    print(f"sensitivity done [{time.time() - t0:.0f} s]; check of the record's interannual term: max abs difference {chk_ia:.2e}", flush=True)

    # CERES years: albedo of the box and of the band per year and calendar month, insolation of the box
    d = nc.Dataset(mp.CERES_PATH)
    sw = d.variables["toa_sw_all_mon"][:].filled(np.nan); sol = d.variables["solar_mon"][:].filled(np.nan); d.close()
    okf = lambda x: np.where((x >= 0.0) & (x < 2000.0), x, np.nan)
    sw, sol = okf(sw), okf(sol)
    cal = (np.arange(sw.shape[0]) + (mp.START_MONTH - 1)) % 12
    sigA_box = np.full((4, len(BANDS), nmax), np.nan); sigA_band = np.zeros((4, len(BANDS))); sigA_sector_1deg = np.zeros((4, len(BANDS)))
    sol_box = np.full((4, len(BANDS), nmax), np.nan); A_box = np.full((4, len(BANDS), nmax), np.nan); n_years = []
    for im, mth in enumerate(MONTHS):
        sel = cal == mth; n_years.append(int(sel.sum()))
        for ib, b in enumerate(bsel):
            s_l = np.nansum(sw[sel][:, b] * wl[None, b, None], axis=1); o_l = np.nansum(sol[sel][:, b] * wl[None, b, None], axis=1)   # (year, lon)
            sb_, ob_ = s_l @ ovc[ib].T, o_l @ ovc[ib].T                                    # (year, box)
            A_y = sb_ / ob_
            sigA_box[im, ib, :nb[ib]] = A_y.std(axis=0, ddof=1); A_box[im, ib, :nb[ib]] = sb_.sum(axis=0) / ob_.sum(axis=0)
            sol_box[im, ib, :nb[ib]] = ob_.mean(axis=0) / (wl[b].sum() * ovc[ib].sum(axis=1))
            sigA_band[im, ib] = (s_l.sum(axis=1) / o_l.sum(axis=1)).std(ddof=1)
            sigA_sector_1deg[im, ib] = np.sum(c["sig_sector"][mth][b] * wl[b]) / wl[b].sum()
    R["shortwave"].update(
        albedo_sensitivity=dict(rule="|d(band conversion)/dA_all| / |band conversion| per unit all-sky albedo at fixed clear-sky albedo, zonal scene, silica; "
                                     "rows = the four months, columns = bands", values=S_band.tolist(),
                                check_against_record_interannual_term_max_abs=chk_ia),
        ceres_years_per_month=n_years,
        interannual_albedo_sigma=dict(
            rule="standard deviation over the CERES years of the monthly all-sky albedo: of the 1000-km box (median and range over boxes), of the whole "
                 "10-degree band, and the record's value (1-degree rows x 10-degree sectors, median over sectors, analyze_srf_maps.py) averaged over the band",
            box_median=float(np.nanmedian(sigA_box)), box_p90=float(np.nanpercentile(sigA_box, 90)), box_max=float(np.nanmax(sigA_box)),
            band_median=float(np.median(sigA_band)), band_max=float(sigA_band.max()), record_sector_median=float(np.median(sigA_sector_1deg))),
        interannual_term_pct_of_sw=dict(
            rule="sensitivity x sigma, per cent of the shortwave conversion",
            box=dict(median=float(np.nanmedian(S_band[:, :, None] * sigA_box) * 100), p90=float(np.nanpercentile(S_band[:, :, None] * sigA_box, 90) * 100),
                     max=float(np.nanmax(S_band[:, :, None] * sigA_box) * 100)),
            band=dict(median=float(np.median(S_band * sigA_band) * 100), max=float((S_band * sigA_band).max() * 100)),
            by_band_box_median=np.nanmedian(S_band[:, :, None] * sigA_box * 100, axis=(0, 2)).tolist(),
            by_band_band=np.median(S_band * sigA_band * 100, axis=0).tolist()))
    out.update(R_box=R_box, S_band=S_band, sigA_box=sigA_box, sigA_band=sigA_band, sol_box=sol_box, A_box=A_box, K_band_map_over_zonal=K_band_map / K_band_zonal)
    print(f"CERES years done [{time.time() - t0:.0f} s]: sigma_A box median {np.nanmedian(sigA_box):.4f}, band median {np.median(sigA_band):.4f}, "
          f"record sector {np.median(sigA_sector_1deg):.4f}", flush=True)

    # ------------------------------------------------------------------ longwave
    qp = C.load("qp", "analyze_q_profile.py"); srflw = qp.srflw
    lwm = qp.lwab_module()
    lam, tbar, wdown = qp.above_slab(20.0); lam_c = C.lam_grid(srflw); ok = tbar >= lwm.TBAR_MIN
    wt = np.zeros_like(lam); wt[1:] += 0.5 * np.diff(lam); wt[:-1] += 0.5 * np.diff(lam)
    dc = nc.Dataset(AIRS_DIR / f"airs_specolr_climatology_{AIRS_YEARS[0]}-{AIRS_YEARS[1]}.nc")
    alat = dc.variables["lat"][:].filled(np.nan); alon = dc.variables["lon"][:].filled(np.nan); wnum = dc.variables["wnum"][:].filled(np.nan)
    dnu = 10.0
    # Q: (AIRS band -> lam_c) the operations of paper2_airs_lw_scene.scene_U_toa and of paper2_ref6_lw_monthly.terms on one spectrum
    nu_out = 1.0e-2 / lam; fac = (1.0e-2 / lam ** 2) * D_A * ok * wt / dnu
    Q = np.zeros((len(wnum), len(lam_c)))
    for j in range(len(wnum)):
        e = np.zeros(len(wnum)); e[j] = 1.0
        y = np.interp(nu_out, wnum, e, left=0.0, right=0.0) * fac                           # (lam,)
        # integral of the piecewise-linear interpolant of r (on lam_c, zero outside) against y: sum_k r_k int y hat_k
        idx = np.searchsorted(lam_c, lam) - 1; inside = (lam >= lam_c[0]) & (lam <= lam_c[-1]); idx = np.clip(idx, 0, len(lam_c) - 2)
        t = (lam - lam_c[idx]) / (lam_c[idx + 1] - lam_c[idx])
        np.add.at(Q[j], idx[inside], (y * (1 - t))[inside]); np.add.at(Q[j], idx[inside] + 1, (y * t)[inside])
    L = np.array([np.interp(lat, alat, np.eye(len(alat))[k]) for k in range(len(alat))]).T   # (lat 1 deg, AIRS lat)
    BM = np.array([np.where(b, wl, 0.0) / wl[b].sum() for b in bsel])                       # (band, lat)
    PL = BM @ L                                                                             # (band, AIRS lat)
    ova = [overlap(alon, n) for n in nb]
    rows = np.where(np.abs(PL).sum(axis=0) > 0)[0]

    def kup(F):
        """F (AIRS lat, lon, nu) -> KUP of the bands (band, lam_c) and of the boxes (band, nmax, lam_c)."""
        kb = np.zeros((len(BANDS), len(lam_c))); kx = np.full((len(BANDS), nmax, len(lam_c)), np.nan)
        Fq = F[rows] @ Q                                                                     # (row, lon, lam_c)
        assert np.isfinite(Fq).all(), "AIRS cells without data inside the domain"
        for ib in range(len(BANDS)):
            g = np.einsum("r,rlc->lc", PL[ib, rows], Fq)                                    # (lon, lam_c)
            kb[ib] = g.mean(axis=0); kx[ib, :nb[ib]] = (ova[ib] @ g) / ova[ib].sum(axis=1)[:, None]
        return kb, kx

    KUP_band = np.zeros((4, len(BANDS), len(lam_c))); KUP_box = np.full((4, len(BANDS), nmax, len(lam_c)), np.nan)
    olr_band = np.zeros((4, len(BANDS))); olr_box = np.full((4, len(BANDS), nmax), np.nan)
    for im, mth in enumerate(MONTHS):
        F = dc.variables["F_all"][mth].filled(np.nan)
        KUP_band[im], KUP_box[im] = kup(F)
        o = dc.variables["olr_all"][mth].filled(np.nan)[rows]                               # (row, lon)
        for ib in range(len(BANDS)):
            g = PL[ib, rows] @ o; olr_band[im, ib] = g.mean(); olr_box[im, ib, :nb[ib]] = (ova[ib] @ g) / ova[ib].sum(axis=1)
    dc.close()
    # check against the record of the zonal experiment: I(month) - I(other month) = r . (KUP - KUP) for every state
    T = np.load(OUT / "ref6_lw_monthly_terms.npz"); rc = C.r_cache(); chk = {}
    for m in C.MATS:
        It = T[f"{m}|truth|I"]                                                               # (state, 5, band): annual and the four months
        a = np.einsum("sl,tbl->stb", rc[f"{m}|truth"], KUP_band)                            # (state, 4, band)
        dif = (a[:, 1:] - a[:, :1]) - (It[:, 2:] - It[:, 1:2])
        chk[m] = float(np.max(np.abs(dif)) / np.max(np.abs(It[:, 2:] - It[:, 1:2])))
    print(f"LW climatology done [{time.time() - t0:.0f} s]; month-difference check against ref6_lw_monthly_terms (relative): {chk}", flush=True)

    # AIRS years: I of the injected size distribution in the box and in the band
    i_noms = {}
    for m in C.MATS:
        pm = C.truth_points(m)
        i_noms[m] = next(i for i, p in enumerate(pm) if p["family"] == "coag" and p["N"] == 1.0 and abs(p["sigma"] - ea.NOMINAL_SIGMA) < 1e-9)
    r_nom = np.array([rc[f"{m}|truth"][i_noms[m]] for m in C.MATS])                          # (mat, lam_c)
    Iy_band = {im: [] for im in range(4)}; Iy_box = {im: [] for im in range(4)}
    files = sorted(glob.glob(str(AIRS_DIR / "AIRS.AQUA.AIRS.*.L3_SpecOLR.*.nc")))
    for f in files:
        stamp = Path(f).name.split(".")[3]; yr, mth = int(stamp[:4]), int(stamp[4:6]) - 1
        if not (AIRS_YEARS[0] <= yr <= AIRS_YEARS[1]) or mth not in MONTHS:
            continue
        try:
            dd = nc.Dataset(f)
        except OSError as e:
            print("  skip unreadable", Path(f).name, e); continue
        S = dd.variables["olr_spectral"][:]; O = dd.variables["olr"][:]; dd.close()
        valid = ~np.ma.getmaskarray(O); cnt = valid.sum(axis=0)
        pm_s = np.ma.filled(S, 0.0).sum(axis=0) / np.where(cnt > 0, cnt, 1)[None]           # (nu, lat, lon): the pass mean of the climatology builder
        F = np.where((cnt > 0)[..., None], np.moveaxis(pm_s, 0, -1), np.nan)
        # a cell without data in this month takes the mean of its valid neighbours along longitude (rare inside 60 degrees)
        bad = ~np.isfinite(F[rows]).all(axis=2)
        if bad.any():
            Fr = F[rows]
            for r_, l_ in zip(*np.where(bad)):
                Fr[r_, l_] = np.nanmean(Fr[r_], axis=0)
            F[rows] = Fr
        kb, kx = kup(F); im = MONTHS.index(mth)
        Iy_band[im].append(np.einsum("ml,bl->mb", r_nom, kb)); Iy_box[im].append(np.einsum("ml,bxl->mbx", r_nom, kx))
    sigI_band = np.array([np.std(Iy_band[im], axis=0, ddof=1) for im in range(4)])           # (4, mat, band)
    sigI_box = np.array([np.std(Iy_box[im], axis=0, ddof=1) for im in range(4)])             # (4, mat, band, box)
    Iup_band = np.einsum("ml,tbl->tmb", r_nom, KUP_band); Iup_box = np.einsum("ml,tbxl->tmbx", r_nom, KUP_box)
    R["longwave"] = dict(
        airs_years=list(AIRS_YEARS), airs_years_read_per_month=[len(Iy_band[im]) for im in range(4)],
        check_month_differences_against_ref6_lw_monthly_terms_relative=chk,
        interannual_sigma_of_I_over_upwelling_part_pct=dict(
            rule="standard deviation over the years of r . KUP of the injected size distribution over its climatological value, per cent "
                 "(the relative interannual change of the absorbed upwelling flux)",
            **{m: dict(box_median=float(np.nanmedian(sigI_box[:, k] / Iup_box[:, k]) * 100), box_p90=float(np.nanpercentile(sigI_box[:, k] / Iup_box[:, k], 90) * 100),
                       box_max=float(np.nanmax(sigI_box[:, k] / Iup_box[:, k]) * 100), band_median=float(np.median(sigI_band[:, k] / Iup_band[:, k]) * 100),
                       band_max=float(np.max(sigI_band[:, k] / Iup_band[:, k]) * 100)) for k, m in enumerate(C.MATS)}),
        olr_box_W_m2=dict(min=float(np.nanmin(olr_box)), max=float(np.nanmax(olr_box)), median=float(np.nanmedian(olr_box))))
    out.update(KUP_band=KUP_band, KUP_box=KUP_box.astype(np.float32), olr_band=olr_band, olr_box=olr_box,
               sigI_band=sigI_band, sigI_box=sigI_box, Iup_band=Iup_band, Iup_box=Iup_box, materials=np.array(C.MATS))
    np.savez_compressed(NPZ, **out)
    R["config"] = __import__("paper2_config").record_meta()
    json.dump(R, open(OUT / "monitoring_target_scene.json", "w"), indent=1, default=float)
    print(json.dumps(R["longwave"]["interannual_sigma_of_I_over_upwelling_part_pct"], indent=0))
    print(f"wrote {NPZ} [{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
