"""validate_srf_model_seasons.py — why the DJF/JJA cases of the model sweep
sit off the 1:1 line of validate_srf_model.py (Paper 2 round 20; round 21:
on the Sect. 3 scene construction of the sweep, scene_form 'sect3').

Decomposes the shortwave closure of the 452-case sweep by season, hemisphere
of injection, latitude, and sun elevation, and evaluates comparison-side
variants of the chain:
  cur        the chain as run by validate_srf_model.py (the Sect. 3 scene on
             the model's albedo pair: gray surface and solved cloud
             reflectance with the MODIS cloud fraction and pressure, albedo
             and ozone per solar-zenith bin; since round 22 the cloud-state
             average, so cur == two; single-exponent saturation at the 24-h
             mean mu with a 0.05 floor, constant S0);
  mean       the same chain evaluated at the cloud-fraction-mean albedo (the
             chain of rounds 11-21);
  clr        clear-sky chain (the clear state of the same scene) against the
             model's clear-sky dASR;
  two        cloud-state average: (1-f) SRF(clear state) + f SRF(cloudy
             state), f the MODIS fraction and the cloudy state the solved
             cloud layer of the scene (the model averages its forcing over
             McICA sub-columns; the chain evaluates the quadratic forcing at
             the mean albedo);
  two_nofloor  as 'two' with the mu floor at 0.002 (terminator latitudes);
  *_fac      scaled per latitude by the model's own TOA insolation over
             S0 <mu>_24h (the model carries the Earth-Sun distance factor,
             the chain's constant S0 does not).

Writes outputs/validate_srf_model/seasonal_diagnosis.json (+ per-case csv)
and figures/validate_srf_model_seasons.png.
Usage: python3 scripts/validate_srf_model_seasons.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
import pandas as pd

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))
_spec = importlib.util.spec_from_file_location("vsm", _THIS.parent / "validate_srf_model.py")
vsm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vsm)
srfgeo, ext2alb, specscene, S0 = vsm.srfgeo, vsm.ext2alb, vsm.specscene, vsm.S0

SCENE_FORM = "sect3"  # the sweep's scene (validate_srf_model.SCENE_FORMS)
MU_FLOOR = vsm.MU_FLOOR
MU_FLOOR_LOW = 0.002
OUT_DIR = vsm.OUT_DIR
FIG = _PARENT / "figures" / "validate_srf_model_seasons.png"
SEASONS = ["DJF", "MAM", "JJA", "SON"]
KEYS = ["cur", "mean", "clr", "two", "two_nofloor", "two_nofloor_fac", "cur_fac"]


def _eq3_mean(vsm, N_col, scene, opt, terms_all):
    """Eq. 3 at the cloud-fraction-mean albedo (the rounds 11-21 evaluation),
    for the record, while the chain runs the adding kernel."""
    saved = vsm.KERNEL
    vsm.KERNEL = "eq3"
    try:
        return vsm.sw_forcing(N_col, scene, opt, terms=terms_all, mu_floor=MU_FLOOR)
    finally:
        vsm.KERNEL = saved


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sw-bands", action="store_true", help="RRTMG-SW band emulation (validate_srf_model --sw-bands)")
    ap.add_argument("--no-gas", action="store_true", help="round 32: without the gas absorption below the layer (validate_srf_model --no-gas)")
    args = ap.parse_args()
    tag = ""
    if args.sw_bands:
        vsm.SW_BAND_AVERAGE = True
        tag = "_swbands"
    if args.no_gas:
        vsm.GAS_ABSORPTION = False
        tag += "_nogas"
    # round 34: the scene variants of validate_srf_model (env SWEEP_CLOUD) write their own records
    mtag = ("_modelstate" if getattr(vsm, "MODEL_STATE", False) else
            ("_modelcloud" + ("_noscale" if getattr(vsm, "MODEL_CLOUD_NOSCALE", False) else "")) if getattr(vsm, "MODEL_CLOUD", False) else "")
    mtag += getattr(vsm, "SET_TAG", "")                                         # round 42: the sweep set (env SWEEP_SET, SWEEP_TARGET)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rmap = np.load(vsm.PREP_DIR / "radius_mapping.npz")
    bin_names = sorted(rmap.files)
    radii_m = np.array([float(rmap[n]) for n in bin_names])
    print("per-bin optics ...")
    opt = vsm.bin_optics(radii_m)
    agg = vsm.load_aggregated()
    d = nc.Dataset(vsm.AGG_NC)
    dasr_clr_all = d.variables["ASRclr"][:].filled(np.nan)
    d.close()
    lam_sw = opt["lam_sw"]
    sig_ext = np.array([b["ens"]["k_ext"] for b in opt["bins"]])
    m_b = vsm.RHO_KG_M3 * (4.0 / 3.0) * np.pi * radii_m ** 3

    rows, zonal, insol = [], [], {}
    for season in SEASONS:
        print(f"  {season} ...")
        scene = vsm.season_scene(season, opt, spectral=True, with_o3=True, lw_nodes=None,
                                 scene_form=SCENE_FORM)
        lat = scene["lat"]
        dd = nc.Dataset(vsm.REF_TPL.with_name(vsm.REF_TPL.name.format(s=season)))
        sw_dn = dd.variables["SW_flux_down"][:].filled(np.nan)[:, 0]
        dd.close()
        W, mu_c = scene["W"], scene["mu_c"]
        Wa = None
        for m in range(1, 13):
            _, Wm = srfgeo.mu_weights(lat, f"M{m:02d}")
            Wa = Wm if Wa is None else Wa + Wm
        Wa /= 12.0
        # the three states of the scene on the per-bin evaluation
        terms_all = (scene["WB1"], scene["G2"], scene["A_mean"])                  # Eq. 3 at the mean albedo ('mean')
        if vsm.KERNEL == "adding":
            terms_clr = ("kernel", scene["dR_clr"], scene["A_clr_fit"])
            terms_cld = ("kernel", scene["dR_cld"], scene["A_cld_fit"])
        else:
            WB1c, G2c = vsm.sw_scene_terms(W, mu_c, scene["A_clr_mu"], scene["t_o3_mu"], scene["B_tabs"])
            terms_clr = (WB1c, G2c, scene["A_clr_fit"])
            WB1d, G2d = vsm.sw_scene_terms(W, mu_c, scene["A_cld_mu"], scene["t_o3_mu"], scene["B_tabs"])
            terms_cld = (WB1d, G2d, scene["A_cld_fit"])
        f = scene["f_cld"]
        A_all_bb, A_clr_bb, A_cld_bb = scene["A_all_fit"], scene["A_clr_fit"], scene["A_cld_fit"]
        mean_mu = scene["mean_mu"]
        daylight = W.sum(axis=1)
        ins_chain = S0 * mean_mu
        ins_annual = S0 * (Wa @ mu_c)
        fac = np.where(ins_chain > 1.0, sw_dn / np.where(ins_chain > 1.0, ins_chain, 1.0), 1.0)
        w = np.cos(np.deg2rad(lat))
        insol[season] = dict(model_global=float(np.sum(sw_dn * w) / w.sum()),
                             chain_season_global=float(np.sum(ins_chain * w) / w.sum()),
                             chain_annual_global=float(np.sum(ins_annual * w) / w.sum()))
        insol[season]["model_over_chain"] = insol[season]["model_global"] / insol[season]["chain_season_global"]
        i_s = agg["season"].index(season)
        cases = sorted(vsm.PREP_DIR.glob(f"[mp]*deg_*hpa_{season}.nc"))
        zs = {k: np.zeros(len(lat)) for k in KEYS + ["model", "model_clr", "tau"]}
        for prep in cases:
            sarf_nc = vsm.SARF_DIR / prep.name
            if not sarf_nc.exists():
                continue
            dd = nc.Dataset(prep)
            mmr = np.array([dd.variables[n][:].filled(0.0) for n in bin_names])
            dd.close()
            N_col = (mmr * scene["dp_pa"][None, None, :]).sum(axis=2) / vsm.G_ACC / m_b[:, None]

            def two(floor):
                s_clr = vsm.sw_forcing(N_col, scene, opt, terms=terms_clr, mu_floor=floor)
                s_cld = vsm.sw_forcing(N_col, scene, opt, terms=terms_cld, mu_floor=floor)
                return (1.0 - f) * s_clr + f * s_cld

            v = dict(cur=vsm.sw_forcing(N_col, scene, opt, mu_floor=MU_FLOOR),
                     mean=vsm.sw_forcing(N_col, dict(scene, form="sect3"), opt, terms=terms_all, mu_floor=MU_FLOOR)
                     if vsm.KERNEL != "adding" else _eq3_mean(vsm, N_col, scene, opt, terms_all),
                     clr=vsm.sw_forcing(N_col, scene, opt, terms=terms_clr, mu_floor=MU_FLOOR),
                     two=two(MU_FLOOR), two_nofloor=two(MU_FLOOR_LOW))
            v["two_nofloor_fac"] = v["two_nofloor"] * fac
            v["cur_fac"] = v["cur"] * fac
            tgt = vsm.model_target(sarf_nc, agg)
            i_v = int(np.argmin(np.abs(agg["lev_inj"] - int(prep.stem.split("_")[1][:-3]))))
            i_l = int(np.argmin(np.abs(agg["lat_inj"] - tgt["inj_lat"])))
            v["model"] = tgt["dasr"]
            v["model_clr"] = dasr_clr_all[i_s, i_v, i_l]
            v["tau"] = np.array([np.interp(vsm.ANCHOR_NM * 1e-9, lam_sw, t) for t in (N_col.T @ sig_ext)])
            g = lambda y: vsm.gmean(lat, y)
            rows.append(dict(case=prep.stem, season=season, inj_lat=tgt["inj_lat"],
                             **{k: g(v[k]) for k in KEYS + ["model", "model_clr"]}))
            for k in zs:
                zs[k] += v[k]
        for i in range(len(lat)):
            rec = dict(season=season, lat=float(lat[i]), f=float(f[i]), A=float(A_all_bb[i]),
                       A_clr=float(A_clr_bb[i]), A_cld=float(A_cld_bb[i]), r_cloud=float(scene["r_cloud"][i]),
                       p_cld=float(scene["p_cld"][i]), A_surface=float(scene["A_surface"][i]),
                       mu24=float(mean_mu[i]), daylight=float(daylight[i]),
                       fac=float(fac[i]), model_dasr_sum=float(zs["model"][i]))
            for k in KEYS:
                ref = zs["model_clr"][i] if k == "clr" else zs["model"][i]
                rec["r_" + k] = float(zs[k][i] / ref) if abs(ref) > 1e-6 else None
            zonal.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / f"seasonal_diagnosis_per_case{tag}{mtag}.csv", index=False)
    for k in KEYS:
        df["r_" + k] = df[k] / (df.model_clr if k == "clr" else df.model)
    df["hemi"] = np.where(df.inj_lat > 0, "N", np.where(df.inj_lat < 0, "S", "Eq"))
    df["two_over_cur"] = df.two / df["mean"]
    z = pd.DataFrame(zonal)
    out = dict(
        note="SW closure of the 452-case sweep by season on the Sect. 3 scene construction (scene_form "
             f"'{SCENE_FORM}'); variants as in the module docstring; ratios are predicted/model global means "
             "per case (medians) or sum(pred)/sum(model) per latitude; two_over_cur = cloud-state average / "
             "the same chain at the cloud-fraction-mean albedo ('mean')",
        scene_form=SCENE_FORM, cloud_state_average=bool(vsm.CLOUD_STATE_AVERAGE), sw_bands=bool(args.sw_bands), kernel=vsm.KERNEL,
        insolation=insol,
        by_season={s: {("r_" + k): float(df[df.season == s]["r_" + k].median()) for k in KEYS} for s in SEASONS},
        by_season_hemisphere={f"{s}_{h}": {("r_" + k): float(df[(df.season == s) & (df.hemi == h)]["r_" + k].median())
                                           for k in ["cur", "clr", "two", "two_nofloor_fac"]}
                              for s in SEASONS for h in ["N", "S"]},
        all_cases={("r_" + k): dict(median=float(df["r_" + k].median()), p10=float(df["r_" + k].quantile(0.1)),
                                    p90=float(df["r_" + k].quantile(0.9))) for k in KEYS},
        cloud_state_over_mean=dict(median=float(df.two_over_cur.median()), p10=float(df.two_over_cur.quantile(0.1)),
                                   p90=float(df.two_over_cur.quantile(0.9)),
                                   by_season={s: float(df[df.season == s].two_over_cur.median()) for s in SEASONS}),
        clear_sky_by_mu24={},
        zonal={s: {c: z[z.season == s][c].tolist() for c in z.columns if c != "season"} for s in SEASONS},
    )
    zz = z[(z.lat.abs() <= 70) & (z.daylight > 0.1)]
    for lo, hi in [(0, 0.05), (0.05, 0.1), (0.1, 0.15), (0.15, 0.2), (0.2, 0.25), (0.25, 0.3), (0.3, 0.35)]:
        sel = zz[(zz.mu24 >= lo) & (zz.mu24 < hi)]
        if len(sel):
            out["clear_sky_by_mu24"][f"{lo:.2f}-{hi:.2f}"] = dict(
                n=int(len(sel)), r_clr=float(sel.r_clr.median()), r_cur=float(sel.r_cur.median()),
                r_two=float(sel.r_two.median()))
    # round 33b: the clear-sky closure by mu24 split by the hemisphere of the solstice seasons
    # (winter = N in DJF, S in JJA; summer the opposite), for the "flat in Sun elevation" statement
    out["clear_sky_by_mu24_hemisphere"] = {}
    for name, sel_h in [("winter", ((zz.season == "DJF") & (zz.lat > 0)) | ((zz.season == "JJA") & (zz.lat < 0))),
                        ("summer", ((zz.season == "DJF") & (zz.lat < 0)) | ((zz.season == "JJA") & (zz.lat > 0))),
                        ("equinox", zz.season.isin(["MAM", "SON"]))]:
        zh = zz[sel_h]
        bins = {}
        for lo, hi in [(0.05, 0.1), (0.1, 0.15), (0.15, 0.2), (0.2, 0.25), (0.25, 0.3), (0.3, 0.35)]:
            sel = zh[(zh.mu24 >= lo) & (zh.mu24 < hi)]
            if len(sel):
                bins[f"{lo:.2f}-{hi:.2f}"] = dict(n=int(len(sel)), r_clr=float(sel.r_clr.median()))
        vals = [b["r_clr"] for b in bins.values()]
        out["clear_sky_by_mu24_hemisphere"][name] = dict(bins=bins, r_clr_range=[min(vals), max(vals)] if vals else None)
    print("clear-sky closure by mu24, by hemisphere of the solstice seasons:",
          {k: [round(x, 3) for x in v["r_clr_range"]] for k, v in out["clear_sky_by_mu24_hemisphere"].items()})
    # zonal cloud-state term where the clouds are: ratio of summed forcings per latitude
    zq = z[(z.lat.abs() <= 60) & (z.daylight > 0.1)].copy()
    zq["two_over_cur"] = zq.r_two / zq.r_mean
    out["cloud_state_over_mean"]["zonal_range_le60"] = [float(zq.two_over_cur.min()), float(zq.two_over_cur.max())]
    # the validation run itself (net / SW / LW global ratios by season)
    run_csv = OUT_DIR / f"per_case_spectral{tag}_lwabove_lwbands{mtag}.csv"
    if run_csv.exists():
        r = pd.read_csv(run_csv)
        r["r_net"], r["r_sw"], r["r_lw"] = (r.pred_net / r.model_dnet_g, r.pred_sw / r.model_sw_g,
                                          r.pred_lw / r.model_lw_g)
        out["validation_run_by_season"] = {s: {k: float(r[r.season == s][k].median()) for k in ["r_net", "r_sw", "r_lw"]}
                                           for s in SEASONS}
        out["validation_run_by_season"]["source"] = run_csv.name
    with open(OUT_DIR / f"seasonal_diagnosis{tag}{mtag}.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print("\nglobal SW ratio medians by season:")
    print(pd.DataFrame(out["by_season"]).T.round(3))
    print("by season x hemisphere:")
    print(pd.DataFrame(out["by_season_hemisphere"]).T.round(3))
    print("all cases:", {k: round(v["median"], 3) for k, v in out["all_cases"].items()})
    print("cloud-state average / mean-albedo chain:", {k: (round(v, 4) if isinstance(v, float) else v)
                                                       for k, v in out["cloud_state_over_mean"].items()})
    print("insolation (model / chain, global):", {s: round(v["model_over_chain"], 3) for s, v in insol.items()})
    print("clear-sky closure by mu24:", {k: round(v["r_clr"], 3) for k, v in out["clear_sky_by_mu24"].items()})

    # ---- figure ----
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    col = {"DJF": "tab:blue", "MAM": "tab:green", "JJA": "tab:red", "SON": "tab:orange"}
    for ax, key, title in [(axes[0, 0], "r_cur", "(a) zonal SW closure, chain as run (sum pred / sum model)"),
                           (axes[0, 1], "r_two", "(b) same, cloud-state average (solved cloud layer, MODIS fraction)"),
                           (axes[1, 0], "r_clr", "(c) clear-sky chain vs model clear-sky dASR")]:
        for s in SEASONS:
            zq = z[(z.season == s) & (z.daylight > 0.05)]
            ax.plot(zq.lat, zq[key], color=col[s], lw=1.5, label=s)
        ax.axhline(1.0, color="k", ls="--", lw=1)
        ax.set_ylim(0.6, 2.0)
        ax.set_xlabel("latitude [deg]")
        ax.set_ylabel("predicted / model")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    ax = axes[1, 1]
    for s in SEASONS:
        zq = z[(z.season == s) & (z.daylight > 0.1) & (z.lat.abs() <= 70)]
        ax.scatter(zq.mu24, zq.r_clr, s=12, color=col[s], alpha=0.7, label=s)
    mids = [(float(k.split("-")[0]) + float(k.split("-")[1])) / 2 for k in out["clear_sky_by_mu24"]]
    ax.plot(mids, [v["r_clr"] for v in out["clear_sky_by_mu24"].values()], "k-o", lw=1.5, label="bin median")
    ax.axhline(1.0, color="k", ls="--", lw=1)
    ax.set_xlabel("24-h mean cosine of the solar zenith angle")
    ax.set_ylabel("clear-sky predicted / model")
    ax.set_ylim(0.6, 2.0)
    ax.set_title("(d) clear-sky closure against sun elevation (|lat| <= 70)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.suptitle(f"Seasonal structure of the sweep closure (silica_d500_coag_single, 452 cases; scene '{SCENE_FORM}')",
                 fontsize=12)
    fig.tight_layout()
    fig_path = FIG.with_name(FIG.stem + tag + mtag + FIG.suffix)
    fig.savefig(fig_path, dpi=150)
    print(f"saved -> {fig_path}\nsaved -> {OUT_DIR / f'seasonal_diagnosis{tag}{mtag}.json'}")


if __name__ == "__main__":
    main()
