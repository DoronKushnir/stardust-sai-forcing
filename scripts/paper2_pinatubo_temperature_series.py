"""paper2_pinatubo_temperature_series.py -- round 49 (referee comment 7): the calculated
Pinatubo heating against OBSERVED tropical lower-stratosphere temperature series.

Data (public, no account; external_data/pinatubo_temperature, fetched by fetch/fetch_pinatubo_temperature.py, see data/PROVENANCE.md; env PINATUBO_T_DIR overrides):
  NCEP/NCAR Reanalysis 1 and NCEP-DOE Reanalysis 2 monthly air temperature on pressure levels, 20S-20N, 1979-1999 (NOAA PSL)
  NCEP/NCAR Reanalysis 1 monthly zonal wind, 5S-5N (a QBO index from the same reanalysis)
  the FU Berlin QBO series (Singapore monthly zonal wind at 50 and 30 hPa)
  MSU/AMSU lower-stratosphere (TLS) tropical monthly anomalies: RSS v4.0 (25S-25N) and UAH v6.0 (20S-20N)

Modes
  heating   run validate_q_pinatubo.py in-process (its figure discarded, its record regenerated identically) and store the
            calculated heating rate Q(z, t) [K/day] -> outputs/paper2/pinatubo_heating_series.json
  (default) anomaly series, fits and tests -> outputs/paper2/pinatubo_temperature_test.json, figures/pinatubo_temperature_series.png

Anomalies.  Each series is regressed, over the months 1986-01..1991-05 and 1995-01..1999-12 (after El Chichon, outside the
Pinatubo years), on twelve monthly means, a linear trend and the 30- and 50-hPa equatorial zonal winds (the two levels are
in approximate quadrature, so the pair carries the QBO phase).  The anomaly is the residual of that fit, referred to the
mean of 1989-01..1991-05.  Its uncertainty is the standard deviation of the fit residual over the regression months.
Variants (QBO index from the reanalysis winds; no trend term; pre-eruption months only) give a method spread.

Response.  dT/dt = Q(t) - T / tau, integrated monthly with the exact exponential step of validate_q_pinatubo.py and averaged exactly over each month, with Q the
calculated heating at the level of the observation: the mean over 23.5-25.5 km for 30 hPa (as in validate_q_pinatubo.py),
over 20-22 km for 50 hPa, and an approximate weighting for the TLS channel (a Gaussian in altitude, centre 17.5 km, FWHM
7 km; the calculated heating is zero below 16 km).  With monthly data and tau of days, T(t) ~ s x tau x Q(t): the series
constrains the product of the heating amplitude and the damping time, and the shape, not the two separately.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

_PARENT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = _PARENT / "outputs" / "paper2"
DATA = Path(os.environ.get("PINATUBO_T_DIR", str(Path(__file__).resolve().parent.parent / "external_data" / "pinatubo_temperature")))
HEAT = OUT / "pinatubo_heating_series.json"
DT_D = 365.25 / 12.0
TAU_R = (30.0, 100.0)
YM = lambda y, m: y * 100 + m


# ----------------------------------------------------------------------------- heating capture
def capture_heating() -> None:
    import importlib.util
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.axes as maxes
    import matplotlib.figure as mfig
    got = {}
    orig_pc = maxes.Axes.pcolormesh

    def pc(self, *a, **k):
        if len(a) >= 3 and k.get("cmap") == "inferno_r":                # the heating panel of validate_q_pinatubo.py
            got["t"], got["z"], got["q"] = np.array(a[0], float), np.array(a[1], float), np.array(a[2], float).T
        return orig_pc(self, *a, **k)
    maxes.Axes.pcolormesh = pc
    mfig.Figure.savefig = lambda self, *a, **k: None                      # the figure of the paper is not rewritten
    spec = importlib.util.spec_from_file_location("vqp", _PARENT / "scripts" / "validate_q_pinatubo.py")
    vqp = importlib.util.module_from_spec(spec); spec.loader.exec_module(vqp)
    vqp.main()
    assert 0.3 < np.nanmax(got["q"]) < 1.0, "not the heating panel"
    json.dump(dict(note="calculated heating rate of validate_q_pinatubo.py (sigma 1.6, observed scene), dT/dt = q_hat k525 / (rho c_p) [K/day], "
                        "tropics 20S-20N, months 1991-01..1995-12, altitudes 16-32 km",
                   t_yr=got["t"].tolist(), z_km=got["z"].tolist(), q_K_day=np.nan_to_num(got["q"]).tolist(),
                   config=__import__("paper2_config").record_meta()), open(HEAT, "w"))
    print(f"wrote {HEAT}: Q {got['q'].shape}, peak {np.nanmax(got['q']):.3f} K/day")


# ----------------------------------------------------------------------------- data
def ym_axis(y0, y1):
    return np.array([YM(y, m) for y in range(y0, y1 + 1) for m in range(1, 13)])


def read_reanalysis(pattern, var, levels, lat_max):
    """area-weighted mean over |lat| <= lat_max per level; the files matching the pattern are concatenated in time"""
    import netCDF4 as nc
    yms, outs = [], {L: [] for L in levels}
    for fn in sorted(DATA.glob(pattern)):
        d = nc.Dataset(fn)
        t = nc.num2date(d.variables["time"][:], d.variables["time"].units, only_use_cftime_datetimes=True)
        yms.append(np.array([YM(x.year, x.month) for x in t]))
        lev = d.variables["level"][:].astype(float); lat = d.variables["lat"][:].astype(float)
        w = np.where(np.abs(lat) <= lat_max + 1e-6, np.cos(np.deg2rad(lat)), 0.0)
        for L in levels:
            k = int(np.argmin(np.abs(lev - L))); assert abs(lev[k] - L) < 0.5
            a = np.ma.filled(d.variables[var][:, k, :, :].astype(float), np.nan).mean(axis=2)
            outs[L].append((a * w[None, :]).sum(axis=1) / w.sum())
        d.close()
    ym = np.concatenate(yms); full = ym_axis(1979, 1999); idx = {int(k): i for i, k in enumerate(ym)}
    missing = [int(k) for k in full if int(k) not in idx]
    if missing:
        print(f"  {pattern}: months missing from the files (left as NaN, outside or inside the fit as it falls): {missing}")
    return full, {L: np.array([np.concatenate(v)[idx[int(k)]] if int(k) in idx else np.nan for k in full]) for L, v in outs.items()}


def read_fub_qbo():
    rows = {}
    for line in open(DATA / "qbo.dat", errors="ignore"):
        p = line.split()
        if len(p) < 9 or not p[0][:4] in ("4869", "4896", "9170", "4359", "0869") or not p[1].isdigit():
            continue
        yy, mm = int(p[1][:2]), int(p[1][2:]); y = 1900 + yy if yy >= 50 else 2000 + yy
        v = p[2:]
        vals = [float(x) for x in (v[0::2] if len(v) >= 14 else v)][:7]            # 70 50 40 30 20 15 10 hPa, 0.1 m/s
        if len(vals) >= 4:
            rows[YM(y, mm)] = (vals[1] * 0.1, vals[3] * 0.1)                       # 50 and 30 hPa
    return rows


def read_sat():
    rss = {}
    for line in open(DATA / "RSS_TS_channel_TLS_Tropics_Land_and_Sea_v04_0.txt"):
        p = line.split()
        if len(p) == 3 and p[0].isdigit() and float(p[2]) > -90:
            rss[YM(int(p[0]), int(p[1]))] = float(p[2])
    uah = {}
    lines = open(DATA / "uahncdc_ls_6.0.txt").read().split("\n"); col = lines[0].split().index("Trpcs")
    for line in lines[1:]:
        p = line.split()
        if len(p) > col and p[0].isdigit() and len(p[0]) == 4 and p[1].isdigit():
            uah[YM(int(p[0]), int(p[1]))] = float(p[col])
    return rss, uah


# ----------------------------------------------------------------------------- anomalies
def anomaly(ym, y, q50, q30, trend=True, pre_only=False):
    """residual of the regression (monthly means, trend, two QBO winds) fitted outside the volcanic years; (anomaly, sigma, lag-1 r)"""
    mon = ym % 100; t = (ym // 100) + (mon - 0.5) / 12.0
    fit = ((ym >= 198601) & (ym <= 199105)) | ((ym >= 199501) & (ym <= 199912) & (not pre_only))
    fit &= np.isfinite(y) & np.isfinite(q50) & np.isfinite(q30)
    X = [(mon == m).astype(float) for m in range(1, 13)] + [q50, q30] + ([t - 1991.0] if trend else [])
    X = np.array(X).T
    c, *_ = np.linalg.lstsq(X[fit], y[fit], rcond=None)
    r = y - X @ c
    r = r - np.nanmean(r[(ym >= 198901) & (ym <= 199105)])
    rf = r[fit] - r[fit].mean()
    return r, float(np.std(rf, ddof=X.shape[1])), float(np.corrcoef(rf[:-1], rf[1:])[0, 1]), dict(qbo50_K_per_ms=float(c[12]), qbo30_K_per_ms=float(c[13]))


# ----------------------------------------------------------------------------- response
def response(q, tau):
    """Monthly MEAN of the Newtonian response to a heating that is constant within each month (round 51, referee report 2,
    comment 5): with T0 the value at the start of the month, the exact mean over the month of length D is
    Q tau + (T0 - Q tau) (tau / D) (1 - exp(-D / tau)).  (Until round 50 the average of the two end values was returned,
    which is inaccurate when tau is much shorter than a month.)"""
    T = 0.0; f = np.exp(-DT_D / tau); g = (tau / DT_D) * (1.0 - f); out = np.zeros(len(q))
    for n in range(len(q)):
        eq = q[n] * tau
        out[n] = eq + (T - eq) * g
        T = T * f + eq * (1.0 - f)
    return out


def fit_tau(q, obs, sel, sig, r1):
    taus = np.geomspace(0.3, 300.0, 600)
    chi = np.array([np.sum((response(q, t)[sel] - obs[sel]) ** 2) for t in taus])
    k = int(np.argmin(chi)); n_eff = max(2.0, sel.sum() * (1 - r1) / (1 + r1))
    s2 = sig ** 2 * sel.sum() / n_eff                                     # inflate for the serial correlation of the residual
    ok = chi <= chi[k] + s2
    return float(taus[k]), float(taus[ok].min()), float(taus[ok].max()), float(np.sqrt(chi[k] / sel.sum()))


def main() -> None:
    H = json.load(open(HEAT)); tq = np.array(H["t_yr"]); z = np.array(H["z_km"]); Q = np.array(H["q_K_day"])
    ymq = np.array([YM(int(x), int(round((x - int(x)) * 12 + 0.5))) for x in tq])
    wt_tls = np.exp(-0.5 * ((np.arange(0.0, 40.01, 0.5) - 17.5) / (7.0 / 2.3548)) ** 2)
    zg = np.arange(0.0, 40.01, 0.5); Qg = np.array([np.interp(zg, z, Q[n], left=0.0, right=0.0) for n in range(len(tq))])
    q_lev = {"30 hPa": Q[:, (z >= 23.5) & (z <= 25.5)].mean(axis=1), "50 hPa": Q[:, (z >= 20.0) & (z <= 22.0)].mean(axis=1),
             "TLS": (Qg * wt_tls[None, :]).sum(axis=1) / wt_tls.sum()}
    ym = ym_axis(1979, 1999)
    ym1, r1T = read_reanalysis("ncep_r1_air_20S20N_*.nc", "air", (30.0, 50.0), 20.0)
    ym2, r2T = read_reanalysis("ncep_r2_air_20S20N_*.nc", "air", (30.0, 50.0), 20.0)
    ymu, r1U = read_reanalysis("ncep_r1_uwnd_5S5N_*.nc", "uwnd", (30.0, 50.0), 5.0)
    assert (ym1 == ym).all() and (ym2 == ym).all() and (ymu == ym).all()
    fub = read_fub_qbo(); q50 = np.array([fub.get(k, (np.nan, np.nan))[0] for k in ym]); q30 = np.array([fub.get(k, (np.nan, np.nan))[1] for k in ym])
    rss, uah = read_sat()
    series = {"NCEP/NCAR R1, 30 hPa": ("30 hPa", r1T[30.0]), "NCEP-DOE R2, 30 hPa": ("30 hPa", r2T[30.0]),
              "NCEP/NCAR R1, 50 hPa": ("50 hPa", r1T[50.0]), "NCEP-DOE R2, 50 hPa": ("50 hPa", r2T[50.0]),
              "RSS TLS (25S-25N)": ("TLS", np.array([rss.get(k, np.nan) for k in ym])), "UAH TLS (20S-20N)": ("TLS", np.array([uah.get(k, np.nan) for k in ym]))}
    win = (ym >= 199101) & (ym <= 199512); assert (ym[win] == ymq).all()
    rise = (ymq >= 199106) & (ymq <= 199203); decay = (ymq >= 199204) & (ymq <= 199412); full = rise | decay
    R = dict(note=__doc__.split("Modes")[0].strip() + " | " + __doc__.split("Anomalies.")[1].strip(), windows=dict(rise="1991-06..1992-03", decay="1992-04..1994-12"),
             heating_peak_K_day={k: float(v.max()) for k, v in q_lev.items()}, series={}, qbo_fub_vs_r1_corr=dict(
                 u50=float(np.corrcoef(q50[np.isfinite(q50)], r1U[50.0][np.isfinite(q50)])[0, 1]), u30=float(np.corrcoef(q30[np.isfinite(q30)], r1U[30.0][np.isfinite(q30)])[0, 1])))
    keep = {}
    for name, (lev, y) in series.items():
        a, sig, r1, coef = anomaly(ym, y, q50, q30)
        variants = {"QBO from the reanalysis winds": anomaly(ym, y, r1U[50.0], r1U[30.0])[0], "no trend term": anomaly(ym, y, q50, q30, trend=False)[0],
                    "pre-eruption months only": anomaly(ym, y, q50, q30, trend=False, pre_only=True)[0],
                    "no QBO term": anomaly(ym, y, 0 * q50, 0 * q30 + (ym % 2 - 0.5) * 1e-9)[0]}
        obs = a[win]; q = q_lev[lev]
        jp = int(np.nanargmax(np.where(full, obs, -9)))
        pk3 = float(np.max([obs[j:j + 3].mean() for j in np.where(full)[0][:-2]]))
        tf, tf_lo, tf_hi, rms_f = fit_tau(q, obs, full, sig, r1)
        tr, tr_lo, tr_hi, rms_r = fit_tau(q, obs, rise, sig, r1)
        td, td_lo, td_hi, rms_d = fit_tau(q, obs, decay, sig, r1)
        test = lambda tau, sel: dict(rms_K=float(np.sqrt(np.mean((response(q, tau)[sel] - obs[sel]) ** 2))), mean_residual_K=float(np.mean(obs[sel] - response(q, tau)[sel])))
        # two-parameter fit: amplitude scale s on the heating and tau (is the pair separable?)
        best = None
        for tau in np.geomspace(1.0, 300.0, 120):
            m = response(q, tau); s = float(np.sum(m[full] * obs[full]) / np.sum(m[full] ** 2)); c2 = float(np.sum((s * m[full] - obs[full]) ** 2))
            best = (c2, tau, s) if best is None or c2 < best[0] else best
        n_eff = max(2.0, full.sum() * (1 - r1) / (1 + r1)); s2 = sig ** 2 * full.sum() / n_eff
        ok_tau = [tau for tau in np.geomspace(1.0, 300.0, 120) if min(np.sum((s_ * response(q, tau)[full] - obs[full]) ** 2) for s_ in [np.sum(response(q, tau)[full] * obs[full]) / np.sum(response(q, tau)[full] ** 2)]) <= best[0] + s2]
        pk_var = {k: float(np.nanmax(np.where(full, v[win], -9))) for k, v in variants.items()}
        tau_var = {k: fit_tau(q, v[win], full, sig, r1)[0] for k, v in variants.items()}
        R["series"][name] = dict(
            level=lev, sigma_K=sig, lag1_autocorrelation=r1, regression=coef,
            peak_K=float(obs[jp]), peak_yyyymm=int(ymq[jp]), peak_3month_mean_K=pk3, mean_1991_09_to_1992_02_K=float(obs[(ymq >= 199109) & (ymq <= 199202)].mean()),
            peak_by_method=pk_var, tau_eff_by_method_d=tau_var,
            tau_eff_full_d=dict(best=tf, lo=tf_lo, hi=tf_hi, rms_K=rms_f),
            tau_eff_rise_d=dict(best=tr, lo=tr_lo, hi=tr_hi, rms_K=rms_r, predicts_decay=test(tr, decay)),
            tau_eff_decay_d=dict(best=td, lo=td_lo, hi=td_hi, rms_K=rms_d, predicts_rise=test(td, rise)),
            rise_decay_consistent=bool(max(tr_lo, td_lo) <= min(tr_hi, td_hi)),
            no_response_rms_K=dict(rise=float(np.sqrt(np.mean(obs[rise] ** 2))), decay=float(np.sqrt(np.mean(obs[decay] ** 2)))),
            amplitude_and_tau=dict(best_tau_d=best[1], best_scale=best[2], tau_range_within_1sigma_d=[float(min(ok_tau)), float(max(ok_tau))],
                                   note="scale s on the calculated heating fitted with tau; a wide tau range means the two are not separable"),
            exported_fraction=dict(rule="1 - tau_eff / tau_r for tau_r = 30-100 d, tau_eff over its full-window 1-sigma interval",
                                   range=[1 - tf_hi / TAU_R[0], 1 - tf_lo / TAU_R[1]], at_best=[1 - tf / TAU_R[0], 1 - tf / TAU_R[1]]),
            anomaly_K=[float(x) for x in obs], model_full_K=[float(x) for x in response(q, tf)], model_rise_K=[float(x) for x in response(q, tr)])
        keep[name] = (obs, sig, q, tf, tr, lev)
    R["yyyymm"] = [int(x) for x in ymq]
    lv = {}
    for lev in ("30 hPa", "50 hPa", "TLS"):
        ks = [k for k in keep if keep[k][5] == lev]; S = R["series"]
        allt = [S[k]["tau_eff_full_d"][x] for k in ks for x in ("lo", "hi")] + [t for k in ks for t in S[k]["tau_eff_by_method_d"].values()]
        lv[lev] = dict(datasets=ks, peak_K=[min(S[k]["peak_K"] for k in ks), max(S[k]["peak_K"] for k in ks)],
                       peak_3month_mean_K=[min(S[k]["peak_3month_mean_K"] for k in ks), max(S[k]["peak_3month_mean_K"] for k in ks)],
                       peak_incl_methods_K=[min(min(S[k]["peak_by_method"].values()) for k in ks), max(max(S[k]["peak_by_method"].values()) for k in ks)],
                       tau_eff_best_d=[min(S[k]["tau_eff_full_d"]["best"] for k in ks), max(S[k]["tau_eff_full_d"]["best"] for k in ks)],
                       tau_eff_incl_fit_and_method_d=[float(min(allt)), float(max(allt))],
                       exported_fraction_range=[1 - max(allt) / TAU_R[0], 1 - min(allt) / TAU_R[1]],
                       dataset_difference_rms_K=float(np.sqrt(np.mean((keep[ks[0]][0][full] - keep[ks[1]][0][full]) ** 2))))
    R["by_level"] = lv
    R["config"] = __import__("paper2_config").record_meta()
    json.dump(R, open(OUT / "pinatubo_temperature_test.json", "w"), indent=1)
    for name, s in R["series"].items():
        print(f"{name:22s} sig {s['sigma_K']:.2f} K  peak {s['peak_K']:.2f} K ({s['peak_yyyymm']}), 3-mo {s['peak_3month_mean_K']:.2f}  tau full {s['tau_eff_full_d']['best']:.1f} ({s['tau_eff_full_d']['lo']:.1f}-{s['tau_eff_full_d']['hi']:.1f}) rms {s['tau_eff_full_d']['rms_K']:.2f}"
              f" | rise {s['tau_eff_rise_d']['best']:.1f} ({s['tau_eff_rise_d']['lo']:.1f}-{s['tau_eff_rise_d']['hi']:.1f}) -> decay rms {s['tau_eff_rise_d']['predicts_decay']['rms_K']:.2f} bias {s['tau_eff_rise_d']['predicts_decay']['mean_residual_K']:+.2f}"
              f" | decay {s['tau_eff_decay_d']['best']:.1f} ({s['tau_eff_decay_d']['lo']:.1f}-{s['tau_eff_decay_d']['hi']:.1f}) -> rise rms {s['tau_eff_decay_d']['predicts_rise']['rms_K']:.2f} bias {s['tau_eff_decay_d']['predicts_rise']['mean_residual_K']:+.2f}"
              f" | consistent {s['rise_decay_consistent']} | (s,tau) {s['amplitude_and_tau']['best_scale']:.2f},{s['amplitude_and_tau']['best_tau_d']:.0f} tau range {s['amplitude_and_tau']['tau_range_within_1sigma_d'][0]:.0f}-{s['amplitude_and_tau']['tau_range_within_1sigma_d'][1]:.0f}")
        print(f"{'':22s} peak by method {({k: round(v, 2) for k, v in s['peak_by_method'].items()})}  tau by method {({k: round(v, 1) for k, v in s['tau_eff_by_method_d'].items()})}  no-response rms {s['no_response_rms_K']}")
    for k, v in lv.items():
        print(k, {a: ([round(x, 3) for x in b] if isinstance(b, list) and not isinstance(b[0], str) else b) for a, b in v.items() if a != "datasets"})

    # ---- figure ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from paper2_style import DOUBLE_IN, apply, letter, legend_below
    apply()
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_IN, 0.36 * DOUBLE_IN + 0.75), sharey=False)
    cols = ["tab:red", "tab:orange"]
    for ax, lev, lab in zip(axes, ("30 hPa", "50 hPa", "TLS"), ("(a) 30 hPa", "(b) 50 hPa", "(c) TLS")):
        ks = [k for k in keep if keep[k][5] == lev]
        for k, c in zip(ks, cols):
            obs, sig, q, tf, tr, _ = keep[k]
            ax.fill_between(tq, obs - sig, obs + sig, color=c, alpha=0.22, lw=0); ax.plot(tq, obs, color=c, lw=0.9)
        obs, sig, q, tf, tr, _ = keep[ks[0]]
        ax.plot(tq, response(q, tf), color="tab:green", lw=1.5)
        ax.plot(tq, response(q, tr), color="tab:green", lw=1.0, ls="--")
        ax.axhline(0, color="0.5", lw=0.5); ax.axvspan(1991.42, 1992.25, color="0.9", lw=0, zorder=0)
        ax.set_xlim(1991.0, 1995.0); ax.set_xticks([1991, 1992, 1993, 1994, 1995]); ax.set_xticklabels(["91", "92", "93", "94", "95"])
        ax.set_xlabel("year"); letter(ax, lab, x=0.36)
    axes[0].set_ylabel(r"$\Delta T$ [K]")
    hh = [plt.Line2D([], [], color="tab:red", lw=0.9, label="observed, first data set"), plt.Line2D([], [], color="tab:orange", lw=0.9, label="observed, second data set"),
          plt.Line2D([], [], color="tab:green", lw=1.5, label=r"response, $\tau_\mathrm{eff}$ fitted to all months"),
          plt.Line2D([], [], color="tab:green", lw=1.0, ls="--", label=r"response, $\tau_\mathrm{eff}$ fitted to the rise")]
    frac = legend_below(fig, hh, [h.get_label() for h in hh], ncol=2)
    fig.tight_layout(rect=(0, frac, 1, 1))
    (_PARENT / "figures").mkdir(exist_ok=True)
    fig.savefig(_PARENT / "figures" / "pinatubo_temperature_series.png")
    print("wrote outputs/paper2/pinatubo_temperature_test.json")


if __name__ == "__main__":
    capture_heating() if (len(sys.argv) > 1 and sys.argv[1] == "heating") else main()
