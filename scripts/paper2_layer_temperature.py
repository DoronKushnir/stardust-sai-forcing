#!/usr/bin/env python3
"""paper2_layer_temperature.py -- round 60: the temperature of the aerosol layer from a reanalysis climatology.

The layer temperature of the chain was a nine-point table of round values.  This script replaces it by the
1991-2020 zonal-mean monthly climatology of the NCEP/NCAR reanalysis (Kalnay et al., 1996; file and source in
external_data/layer_temperature, fetched by fetch/fetch_layer_temperature.py, see data/PROVENANCE.md;
env LAYER_T_DIR overrides), interpolated in log pressure to 55 hPa, the pressure of the 20-km layer.
analyze_srf_lw.t_layer() reads the annual mean from the record written here (T_LAYER=table restores the old table).

Output: outputs/paper2/layer_temperature.json
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import xarray as xr

_PARENT = Path(__file__).resolve().parent.parent
SRC = Path(os.environ.get("LAYER_T_DIR", str(_PARENT / "external_data" / "layer_temperature"))) / "iri_cdas1_temp_clim_1991_2020.nc"
OUT = _PARENT / "outputs" / "paper2" / "layer_temperature.json"
P_LAYER_HPA = 55.0
OLD_LAT = [-90, -60, -45, -30, 0, 30, 45, 60, 90]
OLD_T = [215, 216, 214, 211, 207, 211, 214, 216, 215]


def main() -> None:
    d = xr.open_dataset(SRC, decode_times=False)
    P = d["P"].values.astype(float); Y = d["Y"].values.astype(float)
    a = d["temp"].transpose("T", "Y", "P").values.astype(float)
    iy = np.argsort(Y); ip = np.argsort(P)
    Y = Y[iy]; P = P[ip]; a = a[:, iy][:, :, ip]

    def at(p):
        return np.array([[np.interp(np.log(p), np.log(P), a[t, y]) for y in range(len(Y))] for t in range(12)])

    T = at(P_LAYER_HPA)
    w = np.cos(np.deg2rad(Y))
    gm = lambda x, m=None: float(np.sum(x[m] * w[m]) / np.sum(w[m])) if m is not None else float(np.sum(x * w) / np.sum(w))
    ann = T.mean(axis=0)
    old = np.interp(Y, OLD_LAT, OLD_T)
    bands = {"0-20": (0, 20), "20-40": (20, 40), "40-60": (40, 60), "60-90": (60, 90.01)}
    R = dict(note="zonal-mean temperature at the layer pressure, NCEP/NCAR reanalysis 1991-2020 climatology (IRI Data Library); "
                  "log-pressure interpolation between 70 and 50 hPa",
             source=str(SRC.name), pressure_hPa=P_LAYER_HPA, lat=Y.tolist(), T_annual_K=ann.tolist(), T_monthly_K=T.tolist(),
             T_annual_K_at_hPa={f"{p:g}": at(p).mean(axis=0).tolist() for p in (70.0, 50.0, 40.0, 30.0)},
             global_mean_K=gm(ann), band_mean_K={k: gm(ann, (np.abs(Y) >= lo) & (np.abs(Y) < hi)) for k, (lo, hi) in bands.items()},
             seasonal_half_range_K={k: float(0.5 * np.mean((T.max(axis=0) - T.min(axis=0))[(np.abs(Y) >= lo) & (np.abs(Y) < hi)]))
                                    for k, (lo, hi) in bands.items()},
             old_table=dict(lat=OLD_LAT, T_K=OLD_T, global_mean_K=gm(old),
                            band_mean_K={k: gm(old, (np.abs(Y) >= lo) & (np.abs(Y) < hi)) for k, (lo, hi) in bands.items()}),
             new_minus_old_K=dict(global_mean=gm(ann - old), equator=float(np.interp(0.0, Y, ann - old)),
                                  band_mean={k: gm(ann - old, (np.abs(Y) >= lo) & (np.abs(Y) < hi)) for k, (lo, hi) in bands.items()}))
    OUT.write_text(json.dumps(R, indent=1))
    print("global", R["global_mean_K"], "old", R["old_table"]["global_mean_K"])
    print("bands", R["band_mean_K"], "\nold  ", R["old_table"]["band_mean_K"], "\nseasonal half range", R["seasonal_half_range_K"])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
