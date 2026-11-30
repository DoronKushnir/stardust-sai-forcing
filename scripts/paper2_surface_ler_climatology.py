"""
paper2_surface_ler_climatology.py -- spectral surface albedo climatology on
the CERES 1x1 degree grid (Paper 2, Sect. 3.1, round 11).

Source: the KNMI/TEMIS surface Lambertian-equivalent reflectivity (LER)
databases, which are retrieved with a Rayleigh-scattering + ozone atmosphere
over a Lambertian surface -- i.e. exactly the surface quantity a_s that
Eq. (A_clr) of the paper needs, but spectrally resolved:

  * GOME-2 (MetOp-A/B/C) surface LER v4.1, 0.25 deg, 27 wavelengths
    328-772 nm, monthly climatology 2007-2022 (Tilstra et al. 2017, 2021;
    doi:10.15770/EUM_SAF_AC_0050), file
    GOME-2_MetOp-ABC_MSC_025x025_surface_LER_v4.1.nc (2.3 GB);
  * TROPOMI surface DLER v2.3, 0.125 deg, 21 wavelengths 328-2314 nm,
    monthly climatology 2018-2025 (Tilstra et al. 2024), file
    TROPOMI_Sentinel-5P_0125x0125_surface_DLER_v2.3.nc (15 GB) -- used for
    the 2314-nm short-wave-infrared anchor only (GOME-2 stops at 772 nm).

Both are downloaded from https://www.temis.nl/surface/albedo/ (no login).
This script block-averages them onto the CERES grid (lat -89.5..89.5,
lon 0.5..359.5) and writes a compact climatology with, per month and
wavelength, the mode-LER (central; the most frequent clear-sky value) and
the min-LER (lower bound; the minimum, biased low by residual shadowing and
by the statistics of the minimum over ocean).

Output: <GlobalWarming>/SurfaceLER/surface_LER_1deg_climatology.nc
Usage:  python scripts/paper2_surface_ler_climatology.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import netCDF4 as nc
import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
DATA_DIR = Path(__file__).resolve().parent.parent / "external_data" / "TEMIS"
GOME2_FILE = DATA_DIR / "GOME-2_MetOp-ABC_MSC_025x025_surface_LER_v4.1.nc"
TROPOMI_FILE = DATA_DIR / "TROPOMI_Sentinel-5P_0125x0125_surface_DLER_v2.3.nc"
OUT_DIR = _PARENT / "external_data" / "SurfaceLER"          # next to ../CERES
OUT_FILE = OUT_DIR / "surface_LER_1deg_climatology.nc"
TROPOMI_ANCHOR_NM = 2314.0

N_LAT, N_LON = 180, 360
LAT_1DEG = np.arange(-89.5, 90.0, 1.0)
LON_1DEG = np.arange(0.5, 360.0, 1.0)


def block_mean_to_1deg(x_lonlat: np.ndarray, lon_src: np.ndarray, lat_src: np.ndarray) -> np.ndarray:
    """x_lonlat (lon, lat) on a regular grid with n per degree -> (lat, lon) on
    the CERES grid (lon 0.5..359.5), NaN-ignoring block mean."""
    n_per = int(round(len(lat_src) / N_LAT))
    assert len(lon_src) == N_LON * n_per and len(lat_src) == N_LAT * n_per, (len(lon_src), len(lat_src))
    x = x_lonlat.T                                                  # (lat, lon)
    if lat_src[0] > lat_src[-1]:
        x = x[::-1]
    # source longitudes start at -180: roll so the first column is 0..1 deg
    i0 = int(np.argmin(np.abs(lon_src - (-180.0 + 0.5 / n_per)))) if lon_src.min() < 0 else 0
    if lon_src.min() < 0:
        half = len(lon_src) // 2
        x = np.roll(x, -half, axis=1)                                # now 0..360
    xb = x.reshape(N_LAT, n_per, N_LON, n_per)
    with np.errstate(invalid="ignore"):
        s = np.nansum(xb, axis=(1, 3))
        n = np.sum(np.isfinite(xb), axis=(1, 3))
        out = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    return out


def aggregate_gome2() -> dict:
    d = nc.Dataset(GOME2_FILE)
    wl = d.variables["wavelength"][:].astype(float)
    lon = d.variables["longitude"][:].astype(float)
    lat = d.variables["latitude"][:].astype(float)
    out = {"wavelength_nm": wl}
    for key, var in (("mode", "mode_LER"), ("min", "minimum_LER")):
        arr = np.full((12, len(wl), N_LAT, N_LON), np.nan, dtype=np.float32)
        t0 = time.time()
        for m in range(12):
            for j in range(len(wl)):
                x = d.variables[var][m, j, :, :]
                x = np.ma.filled(x.astype(float), np.nan)
                arr[m, j] = block_mean_to_1deg(x, lon, lat)
            print(f"  GOME-2 {var} month {m + 1:2d} done [{time.time() - t0:.0f} s]", flush=True)
        out[key] = arr
    # snow_ice_field codes: 0 land, 1 permanent ice, 2 sea ice, 3 snow,
    # 127 changed nature within the month (temporary snow / sea ice), 255 water
    snow = np.full((12, N_LAT, N_LON), np.nan, dtype=np.float32)
    water = np.full_like(snow, np.nan)
    land = np.full_like(snow, np.nan)
    for m in range(12):
        s = np.ma.filled(d.variables["snow_ice_field"][m, :, :].astype(float), np.nan)
        s = np.where(s < 0, np.nan, s)
        snow[m] = block_mean_to_1deg(np.where(np.isfinite(s), np.isin(s, [1, 2, 3, 127]).astype(float), np.nan), lon, lat)
        water[m] = block_mean_to_1deg(np.where(np.isfinite(s), (s == 255).astype(float), np.nan), lon, lat)
        land[m] = block_mean_to_1deg(np.where(np.isfinite(s), (s == 0).astype(float), np.nan), lon, lat)
    out["snow_ice"] = snow
    out["water"] = water
    out["land"] = land
    d.close()
    return out


def aggregate_tropomi_anchor() -> dict | None:
    if not TROPOMI_FILE.exists() or TROPOMI_FILE.stat().st_size < 14e9:
        print(f"  TROPOMI file missing or incomplete ({TROPOMI_FILE}); SWIR anchor skipped")
        return None
    d = nc.Dataset(TROPOMI_FILE)
    wl = d.variables["wavelength"][:].astype(float)
    lon = d.variables["longitude"][:].astype(float)
    lat = d.variables["latitude"][:].astype(float)
    # TROPOMI v2.3 carries minimum_LER_clear (snow/ice-free) and
    # minimum_LER_snice; the anchor uses the clear field where it exists,
    # the snow/ice field otherwise, and serves both GOME-2 variants
    var_mode = ("minimum_LER_clear", "minimum_LER_snice")
    var_min = None
    j_anchor = int(np.argmin(np.abs(wl - TROPOMI_ANCHOR_NM)))
    j_772 = int(np.argmin(np.abs(wl - 772.0)))
    out = {"wavelength_nm": np.array([wl[j_772], wl[j_anchor]])}
    for key, var in (("mode", var_mode), ("min", var_min)):
        if var is None:
            continue
        arr = np.full((12, 2, N_LAT, N_LON), np.nan, dtype=np.float32)
        t0 = time.time()
        for m in range(12):
            for k, j in enumerate((j_772, j_anchor)):
                x = np.ma.filled(d.variables[var[0]][m, j, :, :].astype(float), np.nan)
                y = np.ma.filled(d.variables[var[1]][m, j, :, :].astype(float), np.nan)
                x = np.where(np.isfinite(x), x, y)
                arr[m, k] = block_mean_to_1deg(x, lon, lat)
            print(f"  TROPOMI {var[0]}/{var[1]} month {m + 1:2d} done [{time.time() - t0:.0f} s]", flush=True)
        out[key] = arr
    out["min"] = out["mode"]
    d.close()
    return out


def write(g2: dict, tr: dict | None) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = nc.Dataset(OUT_FILE, "w")
    d.createDimension("month", 12)
    d.createDimension("wavelength", len(g2["wavelength_nm"]))
    d.createDimension("lat", N_LAT)
    d.createDimension("lon", N_LON)
    d.createVariable("wavelength", "f4", ("wavelength",))[:] = g2["wavelength_nm"]
    d.createVariable("lat", "f4", ("lat",))[:] = LAT_1DEG
    d.createVariable("lon", "f4", ("lon",))[:] = LON_1DEG
    for key in ("mode", "min"):
        v = d.createVariable(f"ler_{key}", "f4", ("month", "wavelength", "lat", "lon"), zlib=True, complevel=4, fill_value=np.nan)
        v[:] = g2[key]
        v.long_name = f"GOME-2 surface {key}-LER v4.1, block mean on the CERES grid"
    for key, lname in (("snow_ice", "snow or ice (codes 1, 2, 3, 127)"), ("water", "water (code 255)"), ("land", "snow-free land (code 0)")):
        v = d.createVariable(f"{key}_fraction", "f4", ("month", "lat", "lon"), zlib=True, complevel=4, fill_value=np.nan)
        v[:] = g2[key]
        v.long_name = f"fraction of 0.25-deg cells flagged {lname} in the GOME-2 snow_ice_field"
    if tr is not None:
        d.createDimension("wavelength_swir", 2)
        d.createVariable("wavelength_swir", "f4", ("wavelength_swir",))[:] = tr["wavelength_nm"]
        for key in ("mode", "min"):
            if key in tr:
                v = d.createVariable(f"ler_swir_{key}", "f4", ("month", "wavelength_swir", "lat", "lon"), zlib=True, complevel=4, fill_value=np.nan)
                v[:] = tr[key]
                v.long_name = f"TROPOMI surface {key}-(D)LER v2.3 at 772 and 2314 nm, block mean on the CERES grid"
    d.source = ("KNMI/TEMIS GOME-2 surface LER v4.1 (Tilstra et al. 2017, 2021; doi:10.15770/EUM_SAF_AC_0050)"
                + ("; TROPOMI surface DLER v2.3 (Tilstra et al. 2024) for the SWIR anchor" if tr is not None else ""))
    d.acknowledgement = ("We acknowledge the free use of the GOME-2 surface LER database provided through the AC SAF of EUMETSAT "
                         "and of the TROPOMI surface DLER database provided through the Sentinel-5p+ Innovation project of ESA; "
                         "both were created by the Royal Netherlands Meteorological Institute (KNMI).")
    d.close()
    print(f"wrote {OUT_FILE} ({OUT_FILE.stat().st_size / 1e6:.0f} MB)")


def main() -> None:
    only_tropomi = "--tropomi-only" in sys.argv
    if only_tropomi and OUT_FILE.exists():
        # add / refresh the SWIR anchor in an existing climatology
        tr = aggregate_tropomi_anchor()
        if tr is None:
            return
        d = nc.Dataset(OUT_FILE)
        g2 = {"wavelength_nm": d.variables["wavelength"][:].astype(float),
              "mode": d.variables["ler_mode"][:].filled(np.nan), "min": d.variables["ler_min"][:].filled(np.nan),
              "snow_ice": d.variables["snow_ice_fraction"][:].filled(np.nan),
              "water": d.variables["water_fraction"][:].filled(np.nan), "land": d.variables["land_fraction"][:].filled(np.nan)}
        d.close()
        write(g2, tr)
        return
    print("GOME-2 ...")
    g2 = aggregate_gome2()
    print("TROPOMI SWIR anchor ...")
    tr = aggregate_tropomi_anchor()
    write(g2, tr)


if __name__ == "__main__":
    main()
