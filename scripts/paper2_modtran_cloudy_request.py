"""paper2_modtran_cloudy_request.py -- the MODTRAN input set for the cloudy
fixed-angle column test (Paper 2 round 31; the author: "OK, let's do it").

MODTRAN is licensed on the model group's local machine (the runs behind their
Fig. 3 used the MODTRAN 6 Python API, pymodtran, with the aerosol layer built
by aertk; the model group's MODTRAN run archive).  This script writes the
input JSON of the cloudy test in the same format as their base_input_sw.json
so that the licensed machine runs it unchanged:

  the equatorial column of rad_ref.nc (T, q, O3 profiles, the model's surface
  temperature), a gray surface of albedo 0.1 or 0.3, a water cloud (MODTRAN
  stratus model, base 2 km, thickness 1 km) of optical depth 0, 1, 2, 5 and
  20 at 550 nm, solar zenith cosines 0.1, 0.3, 0.5, 0.7 and 1.0, with the
  silica layer (the same SAP file as Fig. 3: 10 Tg, r = 250 nm, 18-22 km)
  and without; thermal off, ozone kept (the chain carries the same ozone
  column); output TAPE6 only.  2 x 5 x 5 = 50 cases per aerosol state, 100
  runs.  The forcing per case is TOA (FLUX DOWN - FLUX UP) with the layer
  minus without, from the 'INTEGRATED COOLING RATES AND VERTICAL FLUXES'
  table of TAPE6, as read_tape6.parse_tape6 does for Fig. 3.

Writes outputs/paper2/modtran_cloudy_request/{input_sw_cloudy.json,
input_sw_cloudy_LAYER.json, cases.csv, README.md}.
"""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np

_PARENT = Path(__file__).resolve().parent.parent
MOD_DIR = _PARENT / "CSVFiles" / "modtran_python_runs"
OUT = _PARENT / "outputs" / "paper2" / "modtran_cloudy_request"
MU0 = [0.1, 0.3, 0.5, 0.7, 1.0]
TAU_C = [0.0, 1.0, 2.0, 5.0, 20.0]
ALB = [0.1, 0.3]
CLOUD = dict(ICLD="CLOUD_STRATUS", CALT=2.0, CTHIK=1.0)      # base altitude and thickness [km]; CEXT = tau_c / CTHIK [km-1]
AIR_MOLAR, H2O_MOLAR = 28.96, 18.0


def interp_prof(lev, prof, p_mbar):
    ind = np.argsort(lev)
    return [float(x) for x in np.interp(p_mbar, lev[ind], prof[ind])]


def main() -> None:
    import netCDF4 as nc
    base = json.load(open(MOD_DIR / "base_input_sw.json"))
    case0 = base["MODTRAN"][0]["MODTRANINPUT"]
    ds = nc.Dataset(MOD_DIR / "rad_ref.nc")
    lat = ds.variables["lat"][:].filled(np.nan); lev = ds.variables["lev"][:].filled(np.nan)
    i0 = int(np.argmin(np.abs(lat)))
    T = ds.variables["T"][i0, :].filled(np.nan); q = ds.variables["q"][i0, :].filled(0.0); o3 = ds.variables["O3"][i0, :].filled(0.0)
    Ts = float(ds.variables["Ts"][i0]); ghg = {k: float(ds.variables[k][:]) for k in ("CO2", "CH4", "N2O")}
    ds.close()
    profiles = case0["ATMOSPHERE"]["PROFILES"]
    idx = {p["TYPE"]: k for k, p in enumerate(profiles)}
    p_mbar = np.array(profiles[idx["PROF_PRESSURE"]]["PROFILE"]); nz = len(p_mbar)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for with_layer in (False, True):
        cases = []
        n = 0
        for a in ALB:
            for tc in TAU_C:
                for mu0 in MU0:
                    n += 1
                    c = deepcopy(case0)
                    zen = float(np.degrees(np.arccos(mu0)))
                    c["NAME"] = f"cloudy_CASE{n}_ALB{int(round(100 * a)):03d}_TAUC{tc:g}_ZNTH{int(round(zen))}" + ("_LAYER" if with_layer else "")
                    c["DESCRIPTION"] = f"Paper 2 cloudy column test: albedo {a}, cloud tau {tc}, mu0 {mu0}, layer {with_layer}"
                    c["RTOPTIONS"]["IEMSCT"] = "RT_SOLAR_ONLY"
                    c["SURFACE"]["SURREF"] = a; c["SURFACE"]["TPTEMP"] = Ts
                    c["GEOMETRY"]["PARM2"] = zen
                    if "PARM1" in c["GEOMETRY"]:
                        c["GEOMETRY"]["PARM1"] = 0.0
                    aer = c["AEROSOLS"]
                    if tc > 0:
                        aer["ICLD"] = CLOUD["ICLD"]; aer["CALT"] = CLOUD["CALT"]; aer["CTHIK"] = CLOUD["CTHIK"]; aer["CEXT"] = tc / CLOUD["CTHIK"]
                    else:
                        aer["ICLD"] = "CLOUD_NONE"
                    if with_layer:
                        aer["ARUSS"] = "SAP"; aer["SAPFILE"] = "stardust_manual.sap"
                    pr = c["ATMOSPHERE"]["PROFILES"]
                    pr[idx["PROF_TEMPERATURE"]]["PROFILE"] = interp_prof(lev, T, p_mbar)
                    pr[idx["PROF_O3"]]["PROFILE"] = interp_prof(lev, 1e6 * o3, p_mbar)
                    pr[idx["PROF_H2O"]]["PROFILE"] = interp_prof(lev, 1e6 * AIR_MOLAR / H2O_MOLAR * q, p_mbar)
                    for key, name in (("PROF_N2O", "N2O"), ("PROF_CO2", "CO2"), ("PROF_CH4", "CH4")):
                        pr[idx[key]]["PROFILE"] = [ghg[name] * 1e6] * nz
                    pr[idx["PROF_CO"]]["PROFILE"] = [0.0] * nz
                    cases.append({"MODTRANINPUT": c})
                    if not with_layer:
                        rows.append((n, a, tc, mu0, zen, c["NAME"]))
        with open(OUT / ("input_sw_cloudy_LAYER.json" if with_layer else "input_sw_cloudy.json"), "w") as fh:
            json.dump({"MODTRAN": cases}, fh)
    with open(OUT / "cases.csv", "w") as fh:
        fh.write("case_num,albedo,tau_c,coszen,zenith_deg,name\n")
        for r in rows:
            fh.write(",".join(str(x) for x in r) + "\n")
    (OUT / "README.md").write_text(f"""# MODTRAN cloudy column test (Paper 2, round 31)

Two input files in the format of `modtran_python_runs/base_input_sw.json`
(MODTRAN 6 JSON, one case per entry), to be run on the licensed machine with
the same wrapper as the Fig.-3 runs (`pymodtran`, `ModLib.inputJsonFile`,
`pathLocal`, `execute`):

- `input_sw_cloudy.json`: {len(rows)} cases without the aerosol layer
- `input_sw_cloudy_LAYER.json`: the same {len(rows)} cases with the layer
  (`ARUSS = SAP`, `SAPFILE = stardust_manual.sap`: the Fig.-3 layer, 10 Tg of
  silica, r = 250 nm, 18-22 km, built by aertk; copy that file next to the
  inputs or edit the path)

Column: the equatorial column of `rad_ref.nc` (T, H2O, O3 of the model's
reference state; CO2/CH4/N2O as there; surface temperature {Ts:.1f} K); gray
surface albedo {ALB}; cloud: MODTRAN stratus model (`ICLD = CLOUD_STRATUS`),
base {CLOUD['CALT']} km, thickness {CLOUD['CTHIK']} km, extinction `CEXT` set to
tau_c / {CLOUD['CTHIK']} km^-1 so the 550-nm optical depth is tau_c in
{TAU_C} (tau_c = 0: `CLOUD_NONE`); solar zenith cosines {MU0}; solar only
(`IEMSCT = RT_SOLAR_ONLY`), DISORT 8 streams as in the base file, 300-2500 nm.

Please check the cloud keywords against your MODTRAN 6 version (CALT/CTHIK/
CEXT are the card-2A names; if the JSON API uses different keys, the three
values are the ones to carry over) and that `CEXT` is interpreted at 550 nm.

Output wanted per case: the TOA (FLUX DOWN - FLUX UP) from the
'INTEGRATED COOLING RATES AND VERTICAL FLUXES' table of TAPE6 (the last
level), for the run with and without the layer, i.e. the `asr` column of a
`param_df.csv` as for Fig. 3 (`read_tape6.parse_tape6`), plus the TOA FLUX UP
of the run without the layer (the scene albedo).  `cases.csv` lists the
cases.  Thirty of the fifty columns (tau_c 1, 2, 5, 20 x five cosines x
albedo 0.1 and 0.3 minus the tau_c = 0 rows) are the cloudy test; the ten
tau_c = 0 rows repeat the clear-sky column of Fig. 9a on this atmosphere.
""")
    print(f"wrote {OUT}: {len(rows)} cases x 2 (layer on/off)")


if __name__ == "__main__":
    main()
