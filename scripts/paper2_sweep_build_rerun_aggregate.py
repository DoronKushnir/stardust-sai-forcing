"""paper2_sweep_build_rerun_aggregate.py <Models/transport_paper_rerun2611> <July aggregate nc> -- round 42.
(1) checks that the 113 per-job radius mappings are identical and writes preprocessed_seasonal/<cfg>/radius_mapping.npz;
(2) writes the model target of the rerun sweep in the format of Models/Aggregated data/aggregated_seasonal_n20/<cfg>.nc
    (ASR, ASRclr, OLR, OLRclr anomalies per (season, lev_inj, lat_inj, lat), forcing_W_m2), in the two conventions:
      aggregated/<cfg>.nc     raw, perturbed - reference (A-R), from products/sarf_latitude.nc  (the convention of the July aggregate)
      aggregated/<cfg>_az.nc  matched zero control subtracted (A-Z), from manuscript_ready_results_20261122 paired_seasonal_fields.nc
    and cross-checks the raw target against the per-case output files (which store the anomalies)."""
import glob, os, sys
import numpy as np, netCDF4 as nc
D, JULY = sys.argv[1], sys.argv[2]; CFG = "silica_d500_coag_single"
rms = sorted(glob.glob(f"{D}/radius_mappings/*.npz")); r0 = np.load(rms[0])
for f in rms[1:]:
    r = np.load(f); assert sorted(r.files) == sorted(r0.files) and all(float(r[k]) == float(r0[k]) for k in r0.files), f
np.savez(f"{D}/preprocessed_seasonal/{CFG}/radius_mapping.npz", **{k: r0[k] for k in r0.files})
print(len(rms), "radius mappings identical;", {k: round(float(r0[k]) * 2e9) for k in sorted(r0.files)}, "(diameters, nm)")
j = nc.Dataset(JULY); seasons = [s for s in j["season"][:]]; lev_inj = j["lev_inj"][:].filled(-1); lat_inj = j["lat_inj"][:].filled(-999); lat = j["lat"][:].filled(np.nan)
july_ok = np.isfinite(j["forcing_W_m2"][:].filled(np.nan)); j.close()
w = np.cos(np.deg2rad(lat)); w = w / w.sum()
def write(path, fields, note):
    o = nc.Dataset(path, "w"); o.createDimension("season", 4); o.createDimension("lev_inj", len(lev_inj)); o.createDimension("lat_inj", len(lat_inj)); o.createDimension("lat", len(lat))
    v = o.createVariable("season", str, ("season",)); v[:] = np.array(seasons, dtype=object)
    o.createVariable("lev_inj", "f8", ("lev_inj",))[:] = lev_inj; o.createVariable("lat_inj", "f8", ("lat_inj",))[:] = lat_inj; o.createVariable("lat", "f8", ("lat",))[:] = lat
    for k, a in fields.items():
        o.createVariable(k, "f8", ("season", "lev_inj", "lat_inj", "lat"), fill_value=np.nan)[:] = a
    o.createVariable("forcing_W_m2", "f8", ("season", "lev_inj", "lat_inj"), fill_value=np.nan)[:] = np.nansum((fields["ASR"] - fields["OLR"]) * w, axis=-1) + 0 * fields["ASR"][..., 0]
    o.reference_convention = note; o.source_campaign = "seasonal_sarf_campaign_20261120"; o.close()
def empty(): return {k: np.full((4, len(lev_inj), len(lat_inj), len(lat)), np.nan) for k in ("ASR", "ASRclr", "OLR", "OLRclr")}
def put(F, s, p, la, sw, swc, lw, lwc):
    i = (seasons.index(s), int(np.argmin(np.abs(lev_inj - p))), int(np.argmin(np.abs(lat_inj - la))))
    assert abs(lev_inj[i[1]] - p) < 0.5 and abs(lat_inj[i[2]] - la) < 0.5 and not np.isfinite(F["ASR"][i][0]), (s, p, la)
    F["ASR"][i], F["ASRclr"][i], F["OLR"][i], F["OLRclr"][i] = sw, swc, -lw, -lwc
a = nc.Dataset(f"{D}/products/sarf_latitude.nc"); assert np.allclose(a["lat"][:], lat); R = empty()
for r in range(a.dimensions["record"].size):
    put(R, str(a["season"][r]), int(a["injection_pressure"][r]), int(a["injection_latitude"][r]), a["SW_all"][r], a["SW_clear"][r], a["LW_all"][r], a["LW_clear"][r])
os.makedirs(f"{D}/aggregated", exist_ok=True)
write(f"{D}/aggregated/{CFG}.nc", R, "raw: perturbed - season-matched reference (A-R); no matched-zero subtraction (products/sarf_latitude.nc)")
z = nc.Dataset(f"{D}/manuscript_ready_results_20261122/fields_silica_d500_coag_single/paired_seasonal_fields.nc"); assert np.allclose(z["lat"][:], lat); Z = empty(); zs = [s for s in z["season"][:]]
for c in range(z.dimensions["case"].size):
    for s in range(4):
        put(Z, zs[s], int(z["pressure_hPa"][c]), int(z["latitude_deg"][c]), z["SW_all"][c, s], z["SW_clear"][c, s], z["LW_all"][c, s], z["LW_clear"][c, s])
write(f"{D}/aggregated/{CFG}_az.nc", Z, "matched zero control subtracted pointwise: (A-R) - (Z-R) = A-Z (manuscript_ready_results_20261122 paired_seasonal_fields.nc)")
ok = np.isfinite(R["ASR"][..., 0]); print("cases on the grid:", int(ok.sum()), "(July:", int(july_ok.sum()), "; same cells:", bool((ok == july_ok).all()), ")")
# cross-check: the per-case output files store the anomalies themselves (perturbed - reference); they must equal the raw target
mx = 0.0
for f in sorted(glob.glob(f"{D}/output/sarf_seasonal_n50/{CFG}/*.nc")):
    d = nc.Dataset(f); s = os.path.basename(f)[:-3].rsplit("_", 1)[1]
    i = (seasons.index(s), int(np.argmin(np.abs(lev_inj - int(d.inj_plev_hPa)))), int(np.argmin(np.abs(lat_inj - int(d.inj_lat_deg)))))
    for k in ("ASR", "OLR", "ASRclr", "OLRclr"):
        mx = max(mx, float(np.abs(d[k][:].squeeze() - R[k][i]).max()))
    d.close()
print("max |per-case output field - raw target| over 452 cases (ASR, OLR, ASRclr, OLRclr): %.2e W m-2" % mx)
dz = R["ASR"] - Z["ASR"]; print("zero-control offset Z-R, global all-sky SW by season:", {s: round(float(np.nanmean(np.nansum(dz[i] * w, axis=-1)[ok[i]])), 4) for i, s in enumerate(seasons)},
      "; clear SW max |Z-R| %.1e" % float(np.nanmax(np.abs(R["ASRclr"] - Z["ASRclr"]))))
