"""paper2_sweep_build_july_az.py <repo> -- round 42: the July sweep's model target with the matched zero control subtracted (A-Z).
The July per-case fields equal the zero-control field on aerosol-free latitudes (slope 1.00, correlation 1.00, 7327 points), so the same
controls (manuscript_ready_results_20261122/zero_controls, same reference states and protocol) apply.  Writes
Models/transport_paper_rerun2611/aggregated/july2026_silica_d500_coag_single_az.nc in the format of the July aggregate."""
import shutil, sys
import numpy as np, netCDF4 as nc
W = sys.argv[1]; D = W + "/Models/transport_paper_rerun2611"
src = W + "/Models/Aggregated data/aggregated_seasonal_n20/silica_d500_coag_single.nc"; dst = D + "/aggregated/july2026_silica_d500_coag_single_az.nc"
shutil.copy(src, dst); d = nc.Dataset(dst, "a"); seasons = [s for s in d["season"][:]]; lat = d["lat"][:]; w = np.cos(np.deg2rad(lat)); w = w / w.sum()
for i, s in enumerate(seasons):
    z = nc.Dataset(f"{D}/manuscript_ready_results_20261122/zero_controls/{s}/p1deg_51hpa_{s}.nc")
    for k in ("ASR", "ASRclr", "OLR", "OLRclr"):
        d[k][i] = d[k][i] - z[k][:].squeeze()[None, None, :]
    z.close()
d["forcing_W_m2"][:] = np.nansum((d["ASR"][:].filled(np.nan) - d["OLR"][:].filled(np.nan)) * w, axis=-1) + 0 * d["forcing_W_m2"][:].filled(np.nan)
d.reference_convention = "matched zero control subtracted pointwise (A-Z); derived in round 42 from the July aggregate"; d.close(); print("wrote", dst)
