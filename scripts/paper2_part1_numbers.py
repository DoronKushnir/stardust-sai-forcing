"""paper2_part1_numbers.py -- the Part-1 numbers that Paper 2 quotes, at Paper 1's adopted measurement model
(Paper 2 round 37; the author: "use the most updated Part 1 numbers").

Reads the adopted single-sounding thresholds of Paper 1 (outputs/paper1/restored_results_adopted_round81.json,
'materials'[m]['base']: 3 sigma per 0.5-km shell at 20 km, band with the heritage triplet; Paper 1 Table
"Four-material comparison") and joins them with Paper 2's own records:
  - the net forcing per teragram (outputs/paper2/srf_geometry.json 'per_tg') -> the forcing at the threshold, its
    ratio to the global broadband detection limit quoted in the introduction (Seidel et al. 2014, 0.7 W m-2), and
    the threshold as a fraction of the burden that offsets 1 W m-2;
  - the heating-rate profile (outputs/paper2/q_profile.json) -> the transient heating of a plume core at the local
    enhancement of Paper 1's sustained-injection field (f_spatial = 3.80 at +-41 deg, 20.5 km; Paper 1 Sect. 6);
  - the particle number density (outputs/particle_number_density.csv) and the lofting rate per particle
    (q_profile.json 'lofting_silica') -> the density and the lofting at the threshold.

Writes outputs/paper2/part1_numbers.json.
Usage: python scripts/paper2_part1_numbers.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

_PARENT = Path(__file__).resolve().parent.parent
OUT = _PARENT / "outputs" / "paper2"
SEIDEL_GLOBAL_LIMIT_W_M2 = 0.7      # Seidel et al. (2014): global albedo step of 0.002 detected within a year
F_SPATIAL_CORE = 3.80               # Paper 1 Sect. 6: enhancement over the injection latitude on the 20.5-km level
CORE_LAT_DEG = 41.0                 # the +-41 deg sustained-injection field of Lederer et al. (2026)
RHO_20KM, CP = 0.0889, 1004.0       # as in analyze_q_profile.py
MATS = ("silica", "calcite", "dolomite", "alumina")


def main() -> None:
    src = next((p for p in (_PARENT.parent / "stardust-sai-monitor" / "outputs" / "restored_results_adopted.json",
                            _PARENT / "outputs" / "paper1" / "restored_results_adopted_round81.json") if p.exists()))
    p1 = json.load(open(src))["materials"]       # Paper 1's current adopted thresholds (public pipeline since its round 127)
    geo = json.load(open(OUT / "srf_geometry.json"))["per_tg"]
    q = json.load(open(OUT / "q_profile.json"))
    thr = {m: float(p1[m]["base"]) for m in MATS}
    rec = dict(note="Part-1 numbers quoted in Paper 2 at Paper 1's adopted measurement model", threshold_3sigma_tg=thr, materials={})
    for m in MATS:
        net = geo[m]["net_per_tg_spectral"]
        f_thr = thr[m] * net
        rec["materials"][m] = dict(
            net_per_tg=net, forcing_at_threshold_W_m2=f_thr,
            seidel_limit_over_forcing_at_threshold=SEIDEL_GLOBAL_LIMIT_W_M2 / abs(f_thr),
            burden_for_1_W_m2_tg=1.0 / abs(net), threshold_over_burden_for_1_W_m2=thr[m] * abs(net),
            forcing_of_0p1_tg_W_m2=0.1 * net)
    rec["threshold_over_smallest_1W_burden"] = thr["silica"] / min(v["burden_for_1_W_m2_tg"] for v in rec["materials"].values())
    # plume core heating of fresh silica: per-teragram heating rate at +-41 deg times the Paper-1 enhancement
    lat = np.array(q["lat"]); s = q["silica fresh"]
    k_m = q["per_tg"]["silica"]["peak_k449_per_tg"]
    dTdt = (np.array(s["q_lw_zonal"]) + np.array(s["q_sw_zonal"])) * k_m / (RHO_20KM * CP) * 86400.0
    i_eq = int(np.argmin(np.abs(lat)))
    core = float(np.mean([np.interp(x, lat, dTdt) for x in (-CORE_LAT_DEG, CORE_LAT_DEG)]))
    rec["plume"] = dict(f_spatial_core=F_SPATIAL_CORE, core_lat_deg=CORE_LAT_DEG,
                        dTdt_K_day_per_tg_at_core_lat=core, plume_dTdt_K_day_core=core * F_SPATIAL_CORE,
                        check_dTdt_eq_rebuilt=float(dTdt[i_eq]), check_dTdt_eq_record=q["per_tg"]["silica"]["dTdt_K_day_eq"],
                        previous_f_9p2_equator=q["per_tg"]["silica"]["plume_dTdt_K_day_eq"])
    # number density and lofting at the threshold
    n0 = None
    for r in csv.reader(open(_PARENT / "outputs" / "particle_number_density.csv")):
        if r and r[0] == "N0(20 km) per Tg" and r[2] == "cm^-3":
            n0 = float(r[1])
    w1 = q["lofting_silica"]["w_m_day_per_particle_cm3_45S_90hPa"]
    n_thr = n0 * thr["silica"]
    rec["threshold_density"] = dict(n0_cm3_per_tg_20km=n0, n_cm3_at_threshold=n_thr, n_cm3_at_0p1_tg=n0 * 0.1,
                                    lofting_m_day_per_cm3=w1, lofting_cm_day_at_threshold=w1 * n_thr * 100.0)
    with open(OUT / "part1_numbers.json", "w") as fh:
        rec["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
        json.dump(rec, fh, indent=1)
    print(json.dumps(rec, indent=1))
    print("wrote outputs/paper2/part1_numbers.json")


if __name__ == "__main__":
    main()
