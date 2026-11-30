"""
paper2_airs_lw_scene.py -- the observed spectral longwave scene (Paper 2
round 15, the author: "use spectral satellite information as we did for the SW").

Builds a monthly zonal climatology of the top-of-atmosphere spectral
outgoing longwave flux, clear-sky and all-sky, from the AIRS level-3
monthly spectral OLR product (AIRSIL3MSOLR v6.1, Huang et al. 2008, 2014;
2 x 2 deg, 199 bands of 10 cm^-1 from 10 to 2000 cm^-1, ascending and
descending passes; files in external_data/AIRS, not in the repository), and exposes it
on the chain's wavelength grid.

  U_TOA(lambda; lat, month)  [W m^-2 m^-1]   = F_band / (10 cm^-1) * 1e-2 / lambda^2

The pass mean (01:30 / 13:30 local) stands in for the diurnal mean; the
band sums reproduce the product's own broadband OLR exactly, and the
climatology is compared with the CERES EBAF zonal OLR as a check.

Outputs
  external_data/AIRS/airs_specolr_climatology_2003-2022.nc  per-cell monthly means (not in the repository)
  outputs/paper2/airs_lw_scene.npz                   zonal monthly climatology (lat 2 deg x 199 bands):
                                                     F_all, F_clr [W m^-2 per band], counts, olr totals
  outputs/paper2/airs_lw_scene.json                  the check numbers

Usage:  python scripts/paper2_airs_lw_scene.py [--years 2003-2022]
Accessor (imported by analyze_srf_lw / analyze_lw_above_layer):
  lat1, U = scene_U_toa(lam_m, lat_out, which="all"|"clr", months=None)
"""
from __future__ import annotations

import glob
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

_PARENT = Path(__file__).resolve().parent.parent
DATA = Path(__file__).resolve().parent.parent / "external_data" / "AIRS"
NPZ = _PARENT / "outputs" / "paper2" / "airs_lw_scene.npz"
OUT = _PARENT / "outputs" / "paper2" / "airs_lw_scene.json"
DNU_CM = 10.0


def build(years: tuple[int, int] = (2003, 2022)) -> None:
    import netCDF4 as nc
    files = sorted(f for f in glob.glob(str(DATA / "AIRS.AQUA.AIRS.*.L3_SpecOLR.*.nc"))
                   if years[0] <= int(Path(f).name.split(".")[3][:4]) <= years[1])
    print(f"{len(files)} monthly files {years[0]}-{years[1]}")
    d0 = nc.Dataset(files[0])
    lat = d0.variables["lat"][:].filled(np.nan); lon = d0.variables["lon"][:].filled(np.nan)
    wnum = d0.variables["wnum"][:].filled(np.nan); d0.close()
    nlat, nlon, nb = len(lat), len(lon), len(wnum)
    sum_all = np.zeros((12, nlat, nlon, nb)); n_all = np.zeros((12, nlat, nlon))
    sum_clr = np.zeros((12, nlat, nlon, nb)); n_clr = np.zeros((12, nlat, nlon))
    sum_olr = np.zeros((12, nlat, nlon)); sum_olrc = np.zeros((12, nlat, nlon))
    t0 = time.time()
    for k, f in enumerate(files):
        m = int(Path(f).name.split(".")[3][4:6]) - 1
        try:
            d = nc.Dataset(f)
        except OSError as e:                           # incomplete download
            print(f"  SKIP unreadable {Path(f).name}: {e}"); continue
        sp = d.variables["olr_spectral"][:]            # (pass, band, lat, lon) masked
        spc = d.variables["olr_clr_spectral"][:]
        olr = d.variables["olr"][:]; olrc = d.variables["olr_clr"][:]
        d.close()
        # pass mean where both passes are valid, else the valid one
        for S, SS, O, SO, N in ((sp, sum_all, olr, sum_olr, n_all), (spc, sum_clr, olrc, sum_olrc, n_clr)):
            valid = ~np.ma.getmaskarray(O)                       # (pass, lat, lon)
            o = np.ma.filled(O, 0.0); s = np.ma.filled(S, 0.0)
            cnt = valid.sum(axis=0)                              # (lat, lon)
            pm_o = o.sum(axis=0) / np.where(cnt > 0, cnt, 1)
            pm_s = s.sum(axis=0) / np.where(cnt > 0, cnt, 1)[None]   # (band, lat, lon)
            ok = cnt > 0
            SS[m] += np.where(ok[..., None], np.moveaxis(pm_s, 0, -1), 0.0)
            SO[m] += np.where(ok, pm_o, 0.0); N[m] += ok
        if k % 24 == 0:
            print(f"  {Path(f).name.split('.')[3]} [{time.time() - t0:.0f} s]", flush=True)
    mean_all = sum_all / np.where(n_all > 0, n_all, np.nan)[..., None]
    mean_clr = sum_clr / np.where(n_clr > 0, n_clr, np.nan)[..., None]
    olr_all = sum_olr / np.where(n_all > 0, n_all, np.nan); olr_clr = sum_olrc / np.where(n_clr > 0, n_clr, np.nan)
    # per-cell climatology to ~/Data (large)
    out_nc = DATA / f"airs_specolr_climatology_{years[0]}-{years[1]}.nc"
    dn = nc.Dataset(out_nc, "w")
    for name, n in (("month", 12), ("lat", nlat), ("lon", nlon), ("wnum", nb)):
        dn.createDimension(name, n)
    for name, arr in (("lat", lat), ("lon", lon), ("wnum", wnum)):
        v = dn.createVariable(name, "f4", (name,)); v[:] = arr
    for name, arr, dims in (("F_all", mean_all, ("month", "lat", "lon", "wnum")), ("F_clr", mean_clr, ("month", "lat", "lon", "wnum")),
                            ("olr_all", olr_all, ("month", "lat", "lon")), ("olr_clr", olr_clr, ("month", "lat", "lon")),
                            ("n_all", n_all, ("month", "lat", "lon")), ("n_clr", n_clr, ("month", "lat", "lon"))):
        v = dn.createVariable(name, "f4", dims, zlib=True, complevel=4, fill_value=np.nan); v[:] = arr
    dn.source = "AIRSIL3MSOLR v6.1 (Huang & Chen, U. Michigan; GES DISC), pass-mean monthly climatology"
    dn.close()
    # zonal climatology (cell-weighted mean over valid longitudes)
    Fz_all = np.nanmean(mean_all, axis=2); Fz_clr = np.nanmean(mean_clr, axis=2)
    olrz_all = np.nanmean(olr_all, axis=2); olrz_clr = np.nanmean(olr_clr, axis=2)
    np.savez_compressed(NPZ, lat=lat, wnum=wnum, dnu_cm=DNU_CM, years=np.array(years),
                        F_all=Fz_all, F_clr=Fz_clr, olr_all=olrz_all, olr_clr=olrz_clr,
                        n_all=n_all.sum(axis=2), n_clr=n_clr.sum(axis=2))
    print(f"wrote {NPZ} and {out_nc}")
    checks(years)


def checks(years) -> None:
    """Closure of the band sum, global/zonal OLR against CERES EBAF."""
    z = np.load(NPZ)
    lat, F_all, olr_all = z["lat"], z["F_all"], z["olr_all"]
    w = np.cos(np.deg2rad(lat))
    ann = np.nanmean(olr_all, axis=0); glob = float(np.nansum(ann * w) / np.sum(w))
    band_sum = np.nanmean(F_all.sum(axis=2), axis=0); glob_b = float(np.nansum(band_sum * w) / np.sum(w))
    res = dict(years=list(map(int, years)), global_olr_all=glob, global_olr_all_from_bands=glob_b,
               global_olr_clr=float(np.nansum(np.nanmean(z["olr_clr"], axis=0) * w) / np.sum(w)))
    try:
        sys.path.insert(0, str(_PARENT / "scripts"))
        import analyze_srf_lw as srflw
        import netCDF4 as nc
        d = nc.Dataset(srflw.CERES_PATH)
        lat_c = d.variables["lat"][:].filled(np.nan)
        olr = d.variables["toa_lw_all_mon"][:].filled(np.nan); olrc = d.variables["toa_lw_clr_c_mon"][:].filled(np.nan); d.close()
        olr = np.where((olr >= 0) & (olr < 2000), olr, np.nan); olrc = np.where((olrc >= 0) & (olrc < 2000), olrc, np.nan)
        cz = np.nanmean(olr, axis=(0, 2)); ccz = np.nanmean(olrc, axis=(0, 2)); wc = np.cos(np.deg2rad(lat_c))
        res["ceres_global_olr_all"] = float(np.nansum(cz * wc) / np.sum(wc))
        res["ceres_global_olr_clr"] = float(np.nansum(ccz * wc) / np.sum(wc))
        a_on_c = np.interp(lat_c, lat, ann)
        res["airs_over_ceres_zonal_all"] = {f"{lt:+.0f}": float(a_on_c[np.argmin(np.abs(lat_c - lt))] / cz[np.argmin(np.abs(lat_c - lt))])
                                           for lt in (-60, -30, 0, 30, 60)}
        res["airs_over_ceres_global_all"] = glob / res["ceres_global_olr_all"]
    except Exception as e:                      # pragma: no cover
        res["ceres_check_error"] = repr(e)
    with OUT.open("w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


def scene_U_toa(lam_m: np.ndarray, lat_out: np.ndarray, which: str = "all", months=None) -> np.ndarray:
    """Top-of-atmosphere upwelling spectral flux density U(lat_out, lam)
    [W m^-2 m^-1] from the AIRS zonal climatology: annual mean over the
    given months (default all twelve), interpolated in latitude and,
    piecewise-linearly in wavenumber, in wavelength; zero outside
    10-2000 cm^-1 (less than 0.1 % of the flux)."""
    z = np.load(NPZ)
    lat, wnum = z["lat"], z["wnum"]
    F = z["F_all" if which == "all" else "F_clr"]           # (12, lat, band)
    sel = list(range(12)) if months is None else list(months)
    Fm = np.nanmean(F[sel], axis=0)                           # (lat, band)
    # polar rows with no data: fill from the nearest valid row
    ok = np.isfinite(Fm).all(axis=1)
    for i in np.where(~ok)[0]:
        j = np.argmin(np.abs(lat[ok] - lat[i])); Fm[i] = Fm[np.where(ok)[0][j]]
    F_nu = Fm / DNU_CM                                        # W m^-2 per cm^-1
    nu_out = 1.0e-2 / lam_m                                   # cm^-1
    Fnu_lam = np.array([np.interp(nu_out, wnum, row, left=0.0, right=0.0) for row in F_nu])   # (lat, lam)
    U = Fnu_lam * 1.0e-2 / lam_m[None, :] ** 2                # W m^-2 m^-1
    return np.array([np.interp(lat_out, lat, U[:, k]) for k in range(len(lam_m))]).T


if __name__ == "__main__":
    yrs = (2003, 2022)
    m = re.search(r"--years\s*(\d{4})-(\d{4})", " ".join(sys.argv[1:]))
    if m:
        yrs = (int(m.group(1)), int(m.group(2)))
    build(yrs)
