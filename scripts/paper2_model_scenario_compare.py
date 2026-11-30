"""paper2_model_scenario_compare.py -- join the VM run of the model group's code
on one sweep case (outputs/paper2/model_scenario_test.json, written by
scripts/paper2_model_scenario_test.py on the VM) with the sweep's stored
anomaly of that case, the chain on the model's own state (the per-case
record of validate_srf_model_seasons.py) and the chain's clear-sky column.

Prints and writes outputs/paper2/model_scenario_compare.json: global
(cosine-weighted) shortwave forcings of the four schemes (bypass / two-stream
x daily / hourly), all-sky and clear-sky, the sweep's stored dASR of the case,
the chain's values, and the ratios that separate the daily-call part from the
two-stream-column part of the model's excess.

Usage: python scripts/paper2_model_scenario_compare.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
OUT = _PARENT / "outputs" / "paper2"
MODELS = _PARENT / "Models" / "transport_paper"


def cos_mean(x, lat):
    w = np.cos(np.deg2rad(lat)); w = w / w.sum()
    return float(np.sum(np.asarray(x) * w))


def main() -> None:
    vm = json.load(open(OUT / "model_scenario_test.json"))
    lat = np.array(vm["lat"])
    case = vm["case"].replace(".nc", "")
    res = {"case": case, "season": vm["season"], "mass_Tg": vm["mass_Tg"], "note": vm["note"], "schemes": {}}
    for k, v in vm["schemes"].items():
        res["schemes"][k] = dict(global_mean=v["global_mean"], global_mean_clr=v["global_mean_clr"])
    # the sweep's stored anomaly (after the 24-cycle SARF integration; the shortwave part is instantaneous)
    import netCDF4 as nc
    f = MODELS / "output" / "sarf_seasonal_n50" / "silica_d500_coag_single" / f"{case}.nc"
    d = nc.Dataset(f)
    lat_m = d.variables["lat"][:]
    dasr = d.variables["ASR"][:].filled(np.nan).squeeze(); dasrc = d.variables["ASRclr"][:].filled(np.nan).squeeze()
    res["sweep_stored"] = dict(forcing_W_m2=float(d.getncattr("forcing_W_m2")), dASR_global=cos_mean(dasr, lat_m),
                               dASRclr_global=cos_mean(dasrc, lat_m), n_cycle=int(d.getncattr("n_cycle")))
    # the chain on the model's own state: per-case record of the seasonal diagnosis
    import csv
    chain = None
    for tag in ("", "_eq3"):
        p = _PARENT / "outputs" / "validate_srf_model" / f"seasonal_diagnosis_per_case{tag}.csv"
        if not p.exists():
            continue
        with open(p) as fh:
            rows = [r for r in csv.DictReader(fh)]
        for r in rows:
            if r.get("case", "") == case or r.get("name", "") == case:
                chain = {}
                for kk, vv in r.items():
                    try:
                        chain[kk] = float(vv)
                    except ValueError:
                        chain[kk] = vv
                chain["record"] = p.name
                break
        if chain:
            break
    res["chain_on_model_state"] = chain
    # cosine-weighted band means of each scheme (|lat| bands) and the band ratios
    bands = {"0-15": (0, 15), "15-35": (15, 35), "35-55": (35, 55), "55-90": (55, 90)}
    res["by_band"] = {}
    for k, v in vm["schemes"].items():
        d_ = np.array(v["dASR"]); dc_ = np.array(v["dASRclr"])
        res["by_band"][k] = {}
        for bname, (lo, hi) in bands.items():
            sel = (np.abs(lat) >= lo) & (np.abs(lat) < hi)
            res["by_band"][k][bname] = dict(dASR=cos_mean(d_[sel], lat[sel]), dASRclr=cos_mean(dc_[sel], lat[sel]))
    res["by_band_ratios"] = {bname: dict(
        bypass_hourly_over_twostream_hourly=res["by_band"]["bypass_hourly"][bname]["dASR"] / res["by_band"]["twostream_hourly"][bname]["dASR"],
        bypass_hourly_over_twostream_hourly_clr=res["by_band"]["bypass_hourly"][bname]["dASRclr"] / res["by_band"]["twostream_hourly"][bname]["dASRclr"],
        bypass_daily_over_hourly=res["by_band"]["bypass_daily"][bname]["dASR"] / res["by_band"]["bypass_hourly"][bname]["dASR"],
        twostream_daily_over_hourly=res["by_band"]["twostream_daily"][bname]["dASR"] / res["by_band"]["twostream_hourly"][bname]["dASR"])
        for bname in bands}
    b_d, b_h = res["schemes"]["bypass_daily"], res["schemes"]["bypass_hourly"]
    t_d, t_h = res["schemes"]["twostream_daily"], res["schemes"]["twostream_hourly"]
    res["ratios"] = dict(
        bypass_daily_over_hourly=b_d["global_mean"] / b_h["global_mean"],
        bypass_daily_over_hourly_clr=b_d["global_mean_clr"] / b_h["global_mean_clr"],
        twostream_daily_over_hourly=t_d["global_mean"] / t_h["global_mean"],
        twostream_daily_over_hourly_clr=t_d["global_mean_clr"] / t_h["global_mean_clr"],
        bypass_hourly_over_twostream_hourly=b_h["global_mean"] / t_h["global_mean"],
        bypass_hourly_over_twostream_hourly_clr=b_h["global_mean_clr"] / t_h["global_mean_clr"],
        bypass_daily_over_sweep_stored=b_d["global_mean"] / res["sweep_stored"]["dASR_global"],
    )
    if chain and "cur" in chain:
        # per-case columns: cur = the chain (kernel, cloud-state average), clr = its clear sky,
        # model / model_clr = the sweep's stored dASR of the case
        res["ratios"]["chain_over_bypass_daily"] = chain["cur"] / b_d["global_mean"]
        res["ratios"]["chain_over_bypass_hourly"] = chain["cur"] / b_h["global_mean"]
        res["ratios"]["chain_clr_over_bypass_daily_clr"] = chain["clr"] / b_d["global_mean_clr"]
        res["ratios"]["chain_clr_over_bypass_hourly_clr"] = chain["clr"] / b_h["global_mean_clr"]
        res["ratios"]["chain_over_twostream_hourly"] = chain["cur"] / t_h["global_mean"]
        res["ratios"]["chain_clr_over_twostream_hourly_clr"] = chain["clr"] / t_h["global_mean_clr"]
    # round 39: the chain on the model's own surface and clouds (validate_srf_model.py with SWEEP_CLOUD=model_state,
    # the paper's sweep comparison); 'chain_on_model_state' above is the scene solved to the model's reported albedo
    # pair and keeps its historical key
    ps = _PARENT / "outputs" / "validate_srf_model" / "seasonal_diagnosis_per_case_modelstate.csv"
    if ps.exists():
        with open(ps) as fh:
            row = next((r for r in csv.DictReader(fh) if r.get("case", "") == case), None)
        if row:
            cs, cs_clr = float(row["cur"]), float(row["clr"])
            res["chain_state"] = dict(cur=cs, clr=cs_clr, record=ps.name,
                                      note="the chain on the model's own surface albedo and clouds (no solve)")
            res["ratios"].update(
                chain_state_over_bypass_daily=cs / b_d["global_mean"], chain_state_over_bypass_hourly=cs / b_h["global_mean"],
                chain_state_clr_over_bypass_daily_clr=cs_clr / b_d["global_mean_clr"],
                chain_state_clr_over_bypass_hourly_clr=cs_clr / b_h["global_mean_clr"],
                chain_state_over_twostream_hourly=cs / t_h["global_mean"],
                chain_state_clr_over_twostream_hourly_clr=cs_clr / t_h["global_mean_clr"])
    print(json.dumps(res, indent=1, default=str)[:4000])
    with open(OUT / "model_scenario_compare.json", "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    print("wrote", OUT / "model_scenario_compare.json")


if __name__ == "__main__":
    main()
