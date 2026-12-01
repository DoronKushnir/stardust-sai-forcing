"""paper2_model_cases_compare.py -- the model group's code on 28 sweep cases against the chain
(Paper 2 round 34; the attribution of the all-sky gap of the sweep comparison).

The one-scenario test of round 27 (paper2_model_scenario_test.py on the VM) repeated on seven
injection latitudes (61 S to 61 N, 68 hPa) in the four seasons: per case the shortwave forcing of
the published scheme (the bypass, one daily call), of the bypass called hourly, and of RRTMG-SW's
own two-stream aerosol called hourly and daily, all on the model's own clouds, all-sky and
clear-sky.  Joined here with the chain on the model's state of the same cases
(outputs/validate_srf_model/seasonal_diagnosis_per_case.csv, the sweep comparison's per-case
record) and with the sweep's stored forcing.  Also from the same runs: the shortwave cloud
radiative effect of the reference state under the daily call and under hourly calls.

Writes outputs/paper2/model_cases_compare.json.
Usage: python scripts/paper2_model_cases_compare.py
"""
from __future__ import annotations

import csv
import glob
import json
from pathlib import Path

import numpy as np

_PARENT = Path(__file__).resolve().parent.parent
OUT = _PARENT / "outputs" / "paper2"
_THIS_DIR = Path(__file__).resolve().parent

# round 43: the sweep whose aerosol fields the VM runs used follows paper2_config.SWEEP_TAG (the paper's sweep).  Env
# MODEL_FIELDS_TAG overrides it together with MODEL_RECORDS_TAG (e.g. MODEL_FIELDS_TAG="" MODEL_RECORDS_TAG=_julyfields joins the
# July-field records model_scenario_test_julyfields.json / model_cases_julyfields/ with the July sweep).
import os as _os, sys as _sys
_sys.path.insert(0, str(_THIS_DIR))
import paper2_config as _cfg
TAG = _os.environ.get("MODEL_FIELDS_TAG", _cfg.SWEEP_TAG)          # the chain's per-case records of this sweep, and its model target
RTAG = _os.environ.get("MODEL_RECORDS_TAG", "")                    # suffix of the VM records and of the join written here
RAW_TAG = TAG.replace("_az", "")                                   # the same sweep against the raw (perturbed - reference) target
MODELS = _PARENT / "Models" / ("transport_paper_rerun2611" if "rerun2611" in TAG else "transport_paper")
ZERO_DIR = _PARENT / "Models" / "transport_paper_rerun2611" / "manuscript_ready_results_20261122" / "zero_controls"


def stored_forcing(case: str) -> dict:
    """The sweep's stored shortwave anomaly of a case, global cosine-weighted [W m-2]: raw (perturbed - reference, after the
    stratospheric adjustment) and with the zero-aerosol control of the same protocol subtracted pointwise (matched zero)."""
    import netCDF4 as nc
    d = nc.Dataset(MODELS / "output" / "sarf_seasonal_n50" / "silica_d500_coag_single" / f"{case}.nc")
    lat = d.variables["lat"][:]; w = np.cos(np.deg2rad(lat)); w = w / w.sum(); s = case.rsplit("_", 1)[1]
    z = nc.Dataset(ZERO_DIR / s / f"p1deg_51hpa_{s}.nc")
    out = dict(forcing_W_m2=float(d.getncattr("forcing_W_m2")), n_cycle=int(d.getncattr("n_cycle")), mass_Tg=float(d.getncattr("total_mass_Tg")))
    for k, name in (("ASR", "dASR_global"), ("ASRclr", "dASRclr_global")):
        a = d.variables[k][:].filled(np.nan).squeeze(); zz = z.variables[k][:].filled(np.nan).squeeze()
        out[name] = float(np.sum(a * w)); out[name + "_matched_zero"] = float(np.sum((a - zz) * w))
    d.close(); z.close()
    return out


def main() -> None:
    chain = {r["case"]: r for r in csv.DictReader(open(_PARENT / "outputs" / "validate_srf_model" / f"seasonal_diagnosis_per_case{TAG}.csv"))}
    # round 34: the chain with its sweep scene on the model's own cloud field at the model's optical depths
    # (validate_srf_model.py with SWEEP_CLOUD=model_noscale): the like-for-like scene for the hourly two-stream reference
    nos_fn = _PARENT / "outputs" / "validate_srf_model" / f"per_case_spectral_lwabove_lwbands_modelcloud_noscale{TAG}.csv"
    nos = {r["case"]: float(r["pred_sw"]) for r in csv.DictReader(open(nos_fn))} if nos_fn.exists() else {}
    # the chain on the model's own state (its surface albedo and its clouds, no solve; SWEEP_CLOUD=model_state)
    st_fn = _PARENT / "outputs" / "validate_srf_model" / f"seasonal_diagnosis_per_case_modelstate{TAG}.csv"
    st = {r["case"]: r for r in csv.DictReader(open(st_fn))} if st_fn.exists() else {}
    rows = []; cre = {}
    for fn in sorted(glob.glob(str(OUT / f"model_cases{RTAG}" / "*.json"))):
        d = json.load(open(fn)); case = d["case"].replace(".nc", "")
        if case not in chain:
            print("no chain record for", case); continue
        c = chain[case]; s = d["schemes"]
        lat = np.array(d["lat"]); w = np.cos(np.deg2rad(lat)); w /= w.sum()
        g = lambda k: float(np.sum(np.array(d[k]) * w))
        cre.setdefault(d["season"], dict(daily=g("ref_ASRclr") - g("ref_ASR"), hourly=g("hourly_ref_ASRclr") - g("hourly_ref_ASR"),
                                        asr_daily=g("ref_ASR"), asr_hourly=g("hourly_ref_ASR")))
        if "albedo_daily" not in cre[d["season"]]:
            # top-of-atmosphere albedo of the reference state under the daily call and under hourly calls: 1 - ASR / insolation,
            # the daily insolation S0 x coszen_daily, the hourly one S0 x the sampled days' distance factor x the 24-h mean cosine
            S0 = 1365.2
            ins_d = S0 * g("coszen_daily")
            hg = d["hourly_geometry"]; phi = np.deg2rad(lat); nh = hg["n_hours"]
            hm = (np.arange(nh) + 0.5) / nh * 2 * np.pi - np.pi
            ins_h = 0.0
            for dd in hg["per_day"]:
                de = np.deg2rad(dd["declination_deg"])
                mu = np.maximum(np.sin(phi)[None, :] * np.sin(de) + np.cos(phi)[None, :] * np.cos(de) * np.cos(hm)[:, None], 0.0).mean(axis=0)
                ins_h += S0 * dd["distance_factor"] * float(np.sum(mu * w)) / len(hg["per_day"])
            cre[d["season"]].update(insolation_daily=ins_d, insolation_hourly=ins_h,
                                    albedo_daily=1 - g("ref_ASR") / ins_d, albedo_clr_daily=1 - g("ref_ASRclr") / ins_d,
                                    albedo_hourly=1 - g("hourly_ref_ASR") / ins_h, albedo_clr_hourly=1 - g("hourly_ref_ASRclr") / ins_h,
                                    coszen_daily_range_le60=[float(np.min(np.array(d["coszen_daily"])[np.abs(lat) <= 60])), float(np.max(np.array(d["coszen_daily"])[np.abs(lat) <= 60]))])
        ch, ch_clr = float(c["cur"]), float(c["clr"])
        sf = stored_forcing(case)
        r = dict(case=case, season=d["season"], inj_lat=float(c["inj_lat"]), mass_Tg=d["mass_Tg"],
                 chain=ch, chain_clr=ch_clr, sweep_model=float(c["model"]), sweep_model_clr=float(c["model_clr"]))
        for k, v in s.items():
            r[k] = v["global_mean"]; r[k + "_clr"] = v["global_mean_clr"]
        r.update(chain_over_published=ch / r["bypass_daily"], chain_over_published_clr=ch_clr / r["bypass_daily_clr"],
                 chain_over_twostream_hourly=ch / r["twostream_hourly"], chain_over_twostream_hourly_clr=ch_clr / r["twostream_hourly_clr"],
                 chain_over_bypass_hourly=ch / r["bypass_hourly"],
                 published_over_twostream_hourly=r["bypass_daily"] / r["twostream_hourly"],
                 published_over_twostream_hourly_clr=r["bypass_daily_clr"] / r["twostream_hourly_clr"],
                 bypass_hourly_over_twostream_hourly=r["bypass_hourly"] / r["twostream_hourly"],
                 bypass_daily_over_hourly=r["bypass_daily"] / r["bypass_hourly"],
                 published_over_sweep_stored=r["bypass_daily"] / r["sweep_model"],   # the target of the sweep record (TAG's convention)
                 published_over_sweep_stored_clr=r["bypass_daily_clr"] / r["sweep_model_clr"],
                 sweep_stored_raw=sf["dASR_global"], sweep_stored_matched_zero=sf["dASR_global_matched_zero"],
                 sweep_stored_raw_clr=sf["dASRclr_global"], sweep_stored_matched_zero_clr=sf["dASRclr_global_matched_zero"],
                 published_over_sweep_stored_raw=r["bypass_daily"] / sf["dASR_global"],
                 published_over_sweep_stored_matched_zero=r["bypass_daily"] / sf["dASR_global_matched_zero"],
                 published_over_sweep_stored_matched_zero_clr=r["bypass_daily_clr"] / sf["dASRclr_global_matched_zero"],
                 mass_over_sweep_mass=d["mass_Tg"] / sf["mass_Tg"],
                 cloudy_to_clear_published=r["bypass_daily"] / r["bypass_daily_clr"],
                 cloudy_to_clear_twostream_hourly=r["twostream_hourly"] / r["twostream_hourly_clr"],
                 cloudy_to_clear_chain=ch / ch_clr)
        if case in nos:
            r.update(chain_modelcloud=nos[case], chain_modelcloud_over_twostream_hourly=nos[case] / r["twostream_hourly"],
                     chain_modelcloud_over_published=nos[case] / r["bypass_daily"], chain_modelcloud_over_bypass_hourly=nos[case] / r["bypass_hourly"])
        if case in st:
            cs, cs_clr = float(st[case]["cur"]), float(st[case]["clr"])
            r.update(chain_state=cs, chain_state_clr=cs_clr,
                     chain_state_over_twostream_hourly=cs / r["twostream_hourly"], chain_state_over_twostream_hourly_clr=cs_clr / r["twostream_hourly_clr"],
                     chain_state_over_published=cs / r["bypass_daily"], chain_state_over_published_clr=cs_clr / r["bypass_daily_clr"],
                     chain_state_over_bypass_hourly=cs / r["bypass_hourly"], chain_state_over_bypass_hourly_clr=cs_clr / r["bypass_hourly_clr"])
        rows.append(r)
    keys = [k for k in rows[0] if k.startswith(("chain_over", "published_over", "bypass_", "cloudy_to")) and not k.endswith("_clr") or k.endswith("hourly_clr") or k.endswith("published_clr")]
    keys = ["chain_over_published", "chain_over_published_clr", "chain_over_twostream_hourly", "chain_over_twostream_hourly_clr",
            "chain_over_bypass_hourly", "published_over_twostream_hourly", "published_over_twostream_hourly_clr",
            "bypass_hourly_over_twostream_hourly", "bypass_daily_over_hourly", "published_over_sweep_stored",
            "published_over_sweep_stored_clr", "published_over_sweep_stored_raw", "published_over_sweep_stored_matched_zero",
            "published_over_sweep_stored_matched_zero_clr", "mass_over_sweep_mass",
            "cloudy_to_clear_published", "cloudy_to_clear_twostream_hourly", "cloudy_to_clear_chain"]
    if rows and "chain_modelcloud" in rows[0]:
        keys += ["chain_modelcloud_over_twostream_hourly", "chain_modelcloud_over_published", "chain_modelcloud_over_bypass_hourly"]
    if rows and "chain_state" in rows[0]:
        keys += ["chain_state_over_twostream_hourly", "chain_state_over_twostream_hourly_clr", "chain_state_over_published",
                 "chain_state_over_published_clr", "chain_state_over_bypass_hourly", "chain_state_over_bypass_hourly_clr"]
    med = lambda sel, k: float(np.median([r[k] for r in rows if sel(r)]))
    groups = {"all": lambda r: True, "0-15": lambda r: abs(r["inj_lat"]) < 15, "15-35": lambda r: 15 <= abs(r["inj_lat"]) < 35,
              "35-55": lambda r: 35 <= abs(r["inj_lat"]) < 55, "55-90": lambda r: abs(r["inj_lat"]) >= 55}
    for s_ in ("DJF", "MAM", "JJA", "SON"):
        groups[s_] = (lambda r, s_=s_: r["season"] == s_)
    summary = {gname: dict(n=sum(1 for r in rows if sel(r)), **{k: med(sel, k) for k in keys}) for gname, sel in groups.items()}
    print(f"{len(rows)} cases")
    print(f"{'group':>6} {'n':>3} | " + " ".join(f"{k[:22]:>22}" for k in keys[:8]))
    for gname, v in summary.items():
        print(f"{gname:>6} {v['n']:3d} | " + " ".join(f"{v[k]:22.3f}" for k in keys[:8]))
    print(f"{'group':>6} {'n':>3} | " + " ".join(f"{k[-26:]:>26}" for k in keys[8:]))
    for gname, v in summary.items():
        print(f"{gname:>6} {v['n']:3d} | " + " ".join(f"{v[k]:26.3f}" for k in keys[8:]))
    print("shortwave cloud radiative effect of the reference state [W m-2], daily call vs hourly calls:",
          {s_: (round(v["daily"], 1), round(v["hourly"], 1)) for s_, v in cre.items()})
    print("TOA albedo of the reference state, all-sky daily/hourly, clear daily/hourly, insolation daily/hourly:",
          {s_: tuple(round(v[k], 3) for k in ("albedo_daily", "albedo_hourly", "albedo_clr_daily", "albedo_clr_hourly")) + (round(v["insolation_daily"], 1), round(v["insolation_hourly"], 1), [round(x, 3) for x in v["coszen_daily_range_le60"]]) for s_, v in cre.items()})
    rec = dict(note="the model group's code on 28 sweep cases (7 injection latitudes at 68 hPa x 4 seasons; radiation-only calls on the "
                    "season's reference state, McICA clouds, 20 repeats daily / 10 hourly, 6 days x 24 hour angles): 'published' = the "
                    "bypass with one daily call, 'twostream_hourly' = RRTMG-SW's own aerosol at instantaneous cosines; 'chain' = the chain "
                    "on the model's state of the case (the sweep comparison's per-case record); global cosine-weighted shortwave forcings "
                    "[W m-2] and their ratios, medians by |injection latitude| and by season; cloud_effect = ASRclr - ASR of the reference state",
               sweep=dict(tag=TAG, fields=str(MODELS.relative_to(_PARENT)), records_tag=RTAG),
               summary=summary, cloud_effect_reference_state=cre, cases=rows)
    with open(OUT / f"model_cases_compare{RTAG}.json", "w") as fh:
        json.dump(rec, fh, indent=1)
    print(f"wrote outputs/paper2/model_cases_compare{RTAG}.json")


if __name__ == "__main__":
    main()
