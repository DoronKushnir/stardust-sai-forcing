"""paper2_cloud_tau_stats.py -- statistics of the solved cloud optical depth of
the operational scene (Paper 2 round 27: the scattering cloud of solved
optical depth replaces the Lambertian cloud of solved reflectance).  Runs the
monthly zonal scene of analyze_spectral_scene_correction.srf_month for silica
with the diagnostic dict and records, per month and over the year, the zonal
range and median (within 60 deg, lit cells with cloud fraction > 1e-3) of the
solved optical depth tau_c, of the cloud's spherical albedo, of the cloud
fraction, and the clear/cloudy-state forcings and their ratio, for both cloud
forms.  Writes outputs/paper2/cloud_tau_stats.json.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
sys.path.insert(0, str(_PARENT))
_ss = importlib.util.spec_from_file_location("ss", _THIS.parent / "analyze_spectral_scene_correction.py")
ss = importlib.util.module_from_spec(_ss); _ss.loader.exec_module(ss)
srfgeo = ss.srfgeo


def main() -> None:
    c = ss.load_ceres_albedos(); lat, A_all, A_clr = c["lat"], c["A_all"], c["A_clr"]
    aux = ss.load_scene_aux(); geom = ss.month_geometry(lat)
    tab = ss.material_tables("silica", srfgeo.NOMINAL_RMED_NM, srfgeo.NOMINAL_SIGMA)
    ok60 = np.abs(lat) <= 60.0
    out = dict(note="operational scene, silica, monthly zonal; tau_c = solved optical depth of the Henyey-Greenstein cloud "
                    "(g = 0.85), r_c = its spherical albedo (scattering form) or the solved Lambertian reflectance; "
                    "ranges/medians within 60 deg over lit cells with cloud fraction > 1e-3; srf per unit tau449, W/m2",
               months={}, forms={})
    acc = {f: dict(tau=[], rc=[], f=[], clr=[], cld=[], srf=[], sig=[], nfb=0) for f in ("lognormal", "scattering", "lambertian", "modis_tau")}
    t_obs = []
    for m, tag in enumerate(ss.MONTHS):
        mu_c, W = geom[tag]; aux_m = ss.aux_month(aux, m)
        rec = {}
        for form in ("lognormal", "scattering", "lambertian", "modis_tau"):
            d: dict = {}
            if form == "modis_tau":      # the bracket: MODIS daytime cloud optical depth held, the fraction solved
                s = ss.srf_month(tab, mu_c, W, A_all[m], "spectral_obs", A_clr[m], aux=aux_m, diag=d, cloud_mode="obs_tau")
            elif form == "lognormal":    # round 28 central: lognormal depths with the MODIS mean, spread solved
                s = ss.srf_month(tab, mu_c, W, A_all[m], "spectral_obs", A_clr[m], aux=aux_m, diag=d, cloud_spread="lognormal")
            else:                        # "scattering" = the single solved depth of round 27
                s = ss.srf_month(tab, mu_c, W, A_all[m], "spectral_obs", A_clr[m], aux=aux_m, diag=d, cloud_form=form, cloud_spread="single")
            sel = ok60 & (d["f_cloud"] > 1e-3) & (d["mean_mu"] > 1e-4)
            rec[form] = dict(srf_global=ss.gmean(lat, s),
                             srf_clear_global=ss.gmean(lat, d["srf_clear_state"]), srf_cloudy_global=ss.gmean(lat, d["srf_cloudy_state"]),
                             r_cloud_range=[float(d["r_cloud"][sel].min()), float(d["r_cloud"][sel].max())],
                             r_cloud_median=float(np.median(d["r_cloud"][sel])))
            if d.get("tau_cloud") is not None:
                rec[form].update(tau_cloud_range=[float(d["tau_cloud"][sel].min()), float(d["tau_cloud"][sel].max())],
                                 tau_cloud_median=float(np.median(d["tau_cloud"][sel])))
                acc[form]["tau"] += list(d["tau_cloud"][sel])
            acc[form]["rc"] += list(d["r_cloud"][sel]); acc[form]["f"] += list(d["f_cloud"][sel])
            if form == "lognormal":
                rec[form]["sigma_median"] = float(np.median(d["sigma_cloud"][sel])); rec[form]["sigma_range"] = [float(d["sigma_cloud"][sel].min()), float(d["sigma_cloud"][sel].max())]
                rec[form]["n_fallback"] = int(d["n_fallback"]); acc[form]["sig"] += list(d["sigma_cloud"][sel]); acc[form]["nfb"] += int(d["n_fallback"])
            if form == "modis_tau":
                rec[form]["f_solved_median"] = float(np.median(d["f_cloud"][sel])); rec[form]["f_solved_range"] = [float(d["f_cloud"][sel].min()), float(d["f_cloud"][sel].max())]
                t_obs += list(np.asarray(aux_m["t_cld"], float)[sel])
            acc[form]["clr"].append(d["srf_clear_state"]); acc[form]["cld"].append(d["srf_cloudy_state"]); acc[form]["srf"].append(s)
        out["months"][tag] = rec
    for form, a in acc.items():
        clr = ss.gmean(lat, np.mean(a["clr"], axis=0)); cld = ss.gmean(lat, np.mean(a["cld"], axis=0)); srf = ss.gmean(lat, np.mean(a["srf"], axis=0))
        out["forms"][form] = dict(srf_global_annual=srf, srf_clear_state_global_annual=clr, srf_cloudy_state_global_annual=cld,
                                  cloudy_over_clear=cld / clr, r_cloud_range=[float(np.min(a["rc"])), float(np.max(a["rc"]))],
                                  r_cloud_median=float(np.median(a["rc"])), cloud_fraction_median=float(np.median(a["f"])))
        if a["sig"]:
            out["forms"][form].update(sigma_median=float(np.median(a["sig"])), sigma_p10_p90=[float(np.percentile(a["sig"], 10)), float(np.percentile(a["sig"], 90))],
                                      sigma_range=[float(np.min(a["sig"])), float(np.max(a["sig"]))], n_fallback_single_tau=a["nfb"])
        if a["tau"]:
            out["forms"][form].update(tau_cloud_range=[float(np.min(a["tau"])), float(np.max(a["tau"]))],
                                      tau_cloud_median=float(np.median(a["tau"])),
                                      tau_cloud_p10_p90=[float(np.percentile(a["tau"], 10)), float(np.percentile(a["tau"], 90))])
    out["scattering_over_lambertian"] = out["forms"]["scattering"]["srf_global_annual"] / out["forms"]["lambertian"]["srf_global_annual"]
    out["modis_tau_over_scattering"] = out["forms"]["modis_tau"]["srf_global_annual"] / out["forms"]["scattering"]["srf_global_annual"]
    out["lognormal_over_single"] = out["forms"]["lognormal"]["srf_global_annual"] / out["forms"]["scattering"]["srf_global_annual"]
    out["lognormal_over_lambertian"] = out["forms"]["lognormal"]["srf_global_annual"] / out["forms"]["lambertian"]["srf_global_annual"]
    out["modis_cloud_tau_climatology"] = dict(zonal_range_le60=[float(np.min(t_obs)), float(np.max(t_obs))], median=float(np.median(t_obs)),
                                              p10_p90=[float(np.percentile(t_obs, 10)), float(np.percentile(t_obs, 90))])
    with open(_PARENT / "outputs" / "paper2" / "cloud_tau_stats.json", "w") as fh:
        out["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
        json.dump(out, fh, indent=1)
    print(json.dumps(out["forms"], indent=1)); print("ratio", out["scattering_over_lambertian"])


if __name__ == "__main__":
    main()
