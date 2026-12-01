"""paper2_pinatubo_export_range.py -- round 48 (referee comment 7): what the Pinatubo calculation of Sect. 7.5 ingests, and the
conditional range of the 'exported fraction' it implies.

validate_q_pinatubo.py ingests (i) the GloSSAC v2.23 tropical extinction at 525 and 1020 nm (a measured record), (ii) the
observed peak 30-hPa tropical warming as an INTERVAL, 2.5-3 K, with a peak-time interval (Labitzke and McCormick 1992; no
observed temperature time series is read), and (iii) a published radiative-MODEL estimate of the peak heating, 0.2-0.3 K/day
(Stenchikov et al. 1998; not an observed heating rate).  Its effective damping time is the observed peak warming divided by
the calculated peak heating, tau_eff = dT_obs / Q_peak, and its exported fraction is 1 - tau_eff / tau_r.  The curve drawn in
panel (d) of the figure passes through the observed peak by construction, so the figure does not test the decay.

This script evaluates 1 - (dT_obs / Q) / tau_r over the stated intervals of dT_obs (2.5-3 K) and of the radiative relaxation
time tau_r (30-100 d), for the calculated heating (30-hPa mean and layer peak, observed and piecewise scenes) and for the
published model heating (0.2-0.3 K/day).  The ranges are sensitivity ranges over the assumptions, not confidence intervals:
heat storage, vertical advection and adiabatic cooling, the QBO and the ozone perturbation are not separated by one peak.
It also recomputes the peak of the tropical 525-nm optical-depth anomaly and its month from the GloSSAC file when present.

Output: outputs/paper2/pinatubo_export_range.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_PARENT = Path(__file__).resolve().parent.parent
OUT = _PARENT / "outputs" / "paper2"
DT_OBS = (2.5, 3.0)            # K, validate_q_pinatubo.OBS_PEAK_K
TAU_R = (30.0, 100.0)          # d, analyze_q_profile.TAU_RELAX_RANGE_D
Q_LIT = (0.2, 0.3)             # K/day, validate_q_pinatubo.OBS_HEATING (a model estimate)


def frac_range(q_lo: float, q_hi: float) -> dict:
    f = lambda dT, q, tr: 1.0 - (dT / q) / tr
    lo = f(DT_OBS[1], q_lo, TAU_R[0]); hi = f(DT_OBS[0], q_hi, TAU_R[1])
    return dict(heating_K_day=[q_lo, q_hi], tau_eff_d=[DT_OBS[0] / q_hi, DT_OBS[1] / q_lo], exported_fraction=[lo, hi],
                at_tau_r_50d=[f(DT_OBS[1], q_lo, 50.0), f(DT_OBS[0], q_hi, 50.0)])


def glossac_peak() -> dict | None:
    fn = _PARENT / "GloSSAC" / "GloSSAC_V2.23_subset.nc"      # the shipped subset (525 and 1020 nm below 40 km), as validate_q_pinatubo.py
    if not fn.exists():
        return None
    import netCDF4 as nc
    d = nc.Dataset(fn)
    t = d.variables["time"][:].astype(int); lat = d.variables["lat"][:].filled(np.nan); alt = d.variables["alt"][:].filled(np.nan)
    wl = d.variables["wavelengths_glossac"][:].astype(float); i525 = int(np.argmin(np.abs(wl - 525)))
    iz = (alt >= 16.0) & (alt <= 32.0); w = np.where(np.abs(lat) <= 20.0, np.cos(np.deg2rad(lat)), 0.0)
    m = (t >= 198901) & (t <= 199512)
    e = d.variables["Glossac_Aerosol_Extinction_Coefficient"][m][:, :, iz, i525].filled(np.nan); d.close()
    k = np.nansum(e * w[None, :, None], axis=1) / w.sum()                       # (t, z) 1/km
    tt = t[m]; bg = np.nanmean(k[(tt >= 198901) & (tt <= 199012)], axis=0)
    dz = float(np.median(np.diff(alt[iz])))
    tau = np.nansum(np.clip(k - bg[None, :], 0.0, None), axis=1) * dz
    run = tt >= 199101; j = int(np.argmax(np.where(run, tau, -1)))
    return dict(tau525_anomaly_peak=float(tau[j]), peak_yyyymm=int(tt[j]), rule="tropics |lat| <= 20 deg cos-weighted, 16-32 km, 1989-1990 mean subtracted and clipped at zero, as validate_q_pinatubo.py")


def main() -> None:
    R = dict(note=__doc__.split("Output:")[0].strip(), dT_obs_K=list(DT_OBS), tau_r_d=list(TAU_R))
    for tag, fn in (("observed_scene", "validate_q_pinatubo.json"), ("piecewise_scene", "validate_q_pinatubo_piecewise.json")):
        r = json.load(open(OUT / fn))
        q30, qpk = r["peak_heating_30hPa_mean_K_day"], r["peak_heating_K_day"]
        R[tag] = dict(calculated=frac_range(min(q30, qpk), max(q30, qpk)), record_exported_fraction=r["exported_fraction"], record_tau_eff_d=r["tau_eff_d"],
                      calculated_over_published_model_heating=[qpk / Q_LIT[1], qpk / Q_LIT[0]],
                      radiative_only_overshoot=r["overshoot_radiative_over_observed"], tau525_anomaly_peak_record=r["tau525_anomaly_peak"])
    R["published_model_heating"] = frac_range(*Q_LIT)
    g = glossac_peak()
    if g is not None:
        R["glossac"] = g
    json.dump(R, open(OUT / "pinatubo_export_range.json", "w"), indent=1)
    for k in ("observed_scene", "piecewise_scene"):
        c = R[k]["calculated"]
        print(f"{k}: Q {c['heating_K_day'][0]:.3f}-{c['heating_K_day'][1]:.3f} K/day, tau_eff {c['tau_eff_d'][0]:.1f}-{c['tau_eff_d'][1]:.1f} d, exported {c['exported_fraction'][0]*100:.1f}-{c['exported_fraction'][1]*100:.1f} %; calculated/published {R[k]['calculated_over_published_model_heating'][0]:.2f}-{R[k]['calculated_over_published_model_heating'][1]:.2f}")
    c = R["published_model_heating"]; print(f"published model heating 0.2-0.3: tau_eff {c['tau_eff_d'][0]:.1f}-{c['tau_eff_d'][1]:.1f} d, exported {c['exported_fraction'][0]*100:.1f}-{c['exported_fraction'][1]*100:.1f} %")
    print("glossac:", g)


if __name__ == "__main__":
    main()
