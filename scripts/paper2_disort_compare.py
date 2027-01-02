#!/usr/bin/env python3
"""Compare the instantaneous longwave terms of the full-column factor on the observed scene
(outputs/paper2/lw_full_column.json: I at the top, H the heating, I - H below the layer) with the DISORT values
of a coauthor's discrete-ordinate runs (data/disort/disort_lw_by_band.csv, set-up in data/disort/README.txt), silica,
mW m^-2 per Tg.  The DISORT all-sky bracket is the two cases with reduced high cloud, which bracket the observed
window reduction.  Nothing here enters the paper's product.

Output: outputs/paper2/disort_compare.json
"""
import csv
import json
from pathlib import Path

_PARENT = Path(__file__).resolve().parent.parent
CSV = _PARENT / "data/disort/disort_lw_by_band.csv"
OUT = _PARENT / "outputs/paper2/disort_compare.json"
BRACKET = ("high_cloud_x0.7", "high_cloud_x0.5")


def main() -> None:
    S = json.load(open(_PARENT / "outputs/paper2/lw_full_column.json"))["states"]["silica"]
    k = 1e3 * S["per_tg"]["tau448_per_tg"]
    rows = list(csv.DictReader(open(CSV)))
    R = {"units": "mW m^-2 per Tg, silica", "bands": {}}
    for band in ("global", "0-20", "20-40", "40-60", "60-90"):
        o = S["global_mean"] if band == "global" else S["band_mean"][band]
        ours = dict(top=k * o["I"], particle_heating=k * o["H"], below=k * o["below"], heating=k * o["column_heating"])
        d = {r["cloud_case"]: r for r in rows if r["region"] == band}
        dis = {q: [float(d[c][col]) for c in BRACKET] for q, col in
               (("top", "layer_top_mW_m2_per_Tg"), ("below", "layer_at_175hPa_mW_m2_per_Tg"), ("heating", "heating_above_175hPa_mW_m2_per_Tg"),
                ("window", "window_800_1250_W_m2"), ("olr", "olr_W_m2"))}
        dis_clear = {q: float(d["clear"][col]) for q, col in (("top", "layer_top_mW_m2_per_Tg"), ("below", "layer_at_175hPa_mW_m2_per_Tg"),
                                                             ("heating", "heating_above_175hPa_mW_m2_per_Tg"), ("window", "window_800_1250_W_m2"))}
        R["bands"][band] = dict(ours_all_sky=ours, disort_all_sky_bracket=dis, disort_clear=dis_clear,
                                ours_over_disort={q: [ours[q] / x for x in dis[q]] for q in ("top", "below", "heating")})
        print(f"{band:7s} ours top {ours['top']:6.1f} below {ours['below']:5.1f} column H {ours['heating']:5.1f} (particles {ours['particle_heating']:5.1f}) | DISORT top {dis['top']} below {dis['below']} H {dis['heating']} window {dis['window']}")
    if "clear_sky_global" in S:
        c = S["clear_sky_global"]
        R["clear_global"] = dict(ours=dict(top=k * c["I"], particle_heating=k * c["H"], below=k * c["below"], heating=k * c["column_heating"]), disort=R["bands"]["global"]["disort_clear"])
        print("clear global ours", {a: round(b, 1) for a, b in R["clear_global"]["ours"].items()}, "DISORT", R["clear_global"]["disort"])
    R["calibrated_at_airs_window"] = calibrated(rows, S, k)
    OUT.write_text(json.dumps(R, indent=1))


def calibrated(rows, S, k):
    """The calibration by latitude band, reproduced from the file of the runs: in each band
    the DISORT layer effect at the top, at 175 hPa and the heating are fitted as straight lines in the no-aerosol
    window flux over the seven cloud cases (all-sky) and read at the AIRS all-sky window flux of the band; the clear
    value is scaled from the DISORT clear case by the same slope to the AIRS clear-sky window flux.  Bands are
    combined with their area weights.  The optical-depth factor is our 448-nm optical depth per Tg over that of the runs
    (0.00737)."""
    import numpy as np
    W = json.load(open(_PARENT / "outputs/paper2/heating_terms.json"))["materials"]["silica"]
    w_all, w_clr = (W[c]["toa_flux_W_m2"]["window_800_1250"] for c in ("all_dT+0", "clr_dT+0"))
    bands = ("0-20", "20-40", "40-60", "60-90")
    area = {b: np.sin(np.radians(float(b.split("-")[1]))) - np.sin(np.radians(float(b.split("-")[0]))) for b in bands}
    cols = dict(top="layer_top_mW_m2_per_Tg", below="layer_at_175hPa_mW_m2_per_Tg", heating="heating_above_175hPa_mW_m2_per_Tg")
    out = {"airs_window_all_sky": {b: w_all[b] for b in bands}, "airs_window_clear": {b: w_clr[b] for b in bands}, "bands": {}}
    for b in bands:
        d = {r["cloud_case"]: r for r in rows if r["region"] == b}
        cloudy = [c for c in d if c != "clear"]
        x = np.array([float(d[c]["window_800_1250_W_m2"]) for c in cloudy])
        o = S["band_mean"][b]
        ours = dict(top=k * o["I"], below=k * o["below"], heating=k * o["column_heating"])
        rec = {"n_cloud_cases": len(cloudy), "disort_window_range": [float(x.min()), float(x.max())], "ours_all_sky": ours}
        for q, col in cols.items():
            y = np.array([float(d[c][col]) for c in cloudy])
            a, c0 = np.polyfit(x, y, 1)
            xc = float(d["clear"]["window_800_1250_W_m2"])
            rec[q] = dict(slope=float(a), fit_rms=float(np.sqrt(np.mean((a * x + c0 - y) ** 2))),
                          all_sky=float(a * w_all[b] + c0), clear=float(float(d["clear"][col]) + a * (w_clr[b] - xc)))
        out["bands"][b] = rec
    tot = sum(area.values())
    tau_factor = 1e-3 * k / 0.00737
    c = S["clear_sky_global"]
    ours_g = dict(all_sky=dict(top=k * S["global_mean"]["I"], below=k * S["global_mean"]["below"], heating=k * S["global_mean"]["column_heating"]),
                  clear=dict(top=k * c["I"], below=k * c["below"], heating=k * c["column_heating"]))
    g = {"tau448_per_tg_ours_over_disort": tau_factor}
    for sky in ("all_sky", "clear"):
        g[sky] = {}
        for q in cols:
            v = sum(area[b] * out["bands"][b][q][sky] for b in bands) / tot
            g[sky][q] = dict(disort=float(v), disort_scaled_to_our_tau=float(v * tau_factor), ours=ours_g[sky][q],
                             ours_over_disort=ours_g[sky][q] / v, ours_over_disort_scaled=ours_g[sky][q] / (v * tau_factor))
    out["global"] = g
    net = 1e3 * S["per_tg"]["net_full"]
    dtop = g["all_sky"]["top"]["ours"] - g["all_sky"]["top"]["disort"]
    out["top_difference_mW_m2_per_tg"] = float(dtop)
    out["top_difference_over_net_full"] = float(dtop / abs(net))
    out["top_difference_scaled_over_net_full"] = float((g["all_sky"]["top"]["ours"] - g["all_sky"]["top"]["disort_scaled_to_our_tau"]) / abs(net))
    print("top difference", round(dtop, 2), "mW, over net", round(dtop / abs(net), 4), "scaled", round(out["top_difference_scaled_over_net_full"], 4))
    out["values_stated_with_the_runs"] = dict(source="stated with the runs (DISORT at the AIRS window)",
                                    top_clear=121, heating_clear=82, top_all_sky=91.5, heating_all_sky=55)
    for sky in ("all_sky", "clear"):
        print("calibrated", sky, {q: (round(v["disort"], 1), round(v["ours"], 1), round(v["ours_over_disort"], 3), round(v["ours_over_disort_scaled"], 3)) for q, v in g[sky].items() if isinstance(v, dict)})
    for b in bands:
        print("  band", b, {q: (round(out["bands"][b][q]["all_sky"], 1), round(out["bands"][b]["ours_all_sky"][q], 1)) for q in cols}, "rms", {q: round(out["bands"][b][q]["fit_rms"], 2) for q in cols})
    return out


if __name__ == "__main__":
    main()
