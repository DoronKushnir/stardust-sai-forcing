"""
paper2_heating_scene_uncertainty.py -- round 48 (referee comment 5): the uncertainty of the heating observable
from the observed longwave scene, the layer temperature and the absorption secant, in absolute and relative
units.  The broadband closure of the AIRS/CERES scene does NOT bound it: the observable is an absorption-weighted
spectral integral,

  q_hat = int r_abs [ D_phys (U + W) - 4 pi B(T_lay) ] dl ,   U = (U_TOA - W) / tbar

(analyze_q_profile.observed_scene / q_lw_hat), and flux moved between bands at fixed broadband changes it.

What is computed
  1. the exact linear response of q_hat to the flux of each 10-cm^-1 band of the AIRS product, g_b = dq_hat/dF_b;
  2. a family of spectral perturbations of the scene at FIXED broadband flux:
       - random relative band errors of amplitude a (1, 2, 5 %), spectrally correlated over L (10, 100, 300 cm^-1),
         projected onto zero broadband change (Monte Carlo);
       - the worst case with |error| <= a in every band at zero broadband change (the linear-programming bound);
       - the transfer of 1 % of the broadband flux between pairs of coarse bands;
     and a broadband offset of the size of the AIRS-CERES difference placed in one coarse band;
  3. what the record itself shows (240 monthly files, 2003-2022): the interannual standard deviation of the
     annual zonal q_hat, the difference of the two orbital passes (01:30 and 13:30 local), clear sky against all sky;
  4. the layer temperature: dq_hat/dT_lay (the emission term), for 1-3 K;
  5. the absorption secant: dq_hat/dD, over the range found on the line-by-line columns (lw_fdh_column.json);
  6. for every material: the absorbed and emitted terms separately, and each error in W m^-2 per unit extinction
     and in mK/day per Tg (the carbonates and the cold scenes, where the two terms nearly cancel).

Nothing here is a statement about the accuracy of the AIRS spectral-flux product: its per-band uncertainty is an
input (a), and the script gives the response to it.  The product derives its spectral fluxes from AIRS radiances
with angular models built on the CERES scene types and is validated against collocated CERES broadband flux
(Huang et al., 2008, 2010, 2014), so the broadband agreement with CERES is not an independent test.

Usage:  python scripts/paper2_heating_scene_uncertainty.py [--rebuild-cache]
Output: outputs/paper2/heating_scene_uncertainty.json  (yearly zonal cache: CSVFiles/cache/airs_zonal_yearly_2003-2022.npz)
"""
from __future__ import annotations

import glob
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
sys.path.insert(0, str(_PARENT)); sys.path.insert(0, str(_THIS.parent))
_sp = importlib.util.spec_from_file_location("qprof", _THIS.parent / "analyze_q_profile.py")
qp = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(qp)
srflw, ext2alb = qp.srflw, qp.ext2alb
lw = qp.lwab_module(); airs = lw.airs

OUT = _PARENT / "outputs" / "paper2" / "heating_scene_uncertainty.json"
CACHE = _PARENT / "CSVFiles" / "cache" / "airs_zonal_yearly_2003-2022.npz"
D_PHYS = qp.D_PHYS
RHO, CP = qp.RHO_20KM, qp.CP_J_KG_K
BANDS = [(10, 500, "far infrared, < 500"), (500, 600, "500-600"), (600, 800, "CO2 band, 600-800"), (800, 980, "window, 800-980"),
         (980, 1100, "ozone band, 980-1100"), (1100, 1250, "window, 1100-1250"), (1250, 2000, "> 1250")]


def yearly_zonal(rebuild: bool = False) -> dict:
    """Annual zonal-mean band fluxes per year, orbital pass and sky state from the monthly files."""
    if CACHE.exists() and not rebuild:
        z = np.load(CACHE); return {k: z[k] for k in z.files}
    import netCDF4 as nc
    files = sorted(glob.glob(str(airs.DATA / "AIRS.AQUA.AIRS.*.L3_SpecOLR.*.nc")))
    years = sorted({int(Path(f).name.split(".")[3][:4]) for f in files}); years = [y for y in years if 2003 <= y <= 2022]
    d0 = nc.Dataset(files[0]); lat = d0["lat"][:].filled(np.nan); wnum = d0["wnum"][:].filled(np.nan); d0.close()
    S = np.zeros((len(years), 2, 2, len(lat), len(wnum))); N = np.zeros((len(years), 2, 2, len(lat)))
    for k, f in enumerate(files):
        y = int(Path(f).name.split(".")[3][:4])
        if y not in years:
            continue
        d = nc.Dataset(f)
        for s, name in enumerate(("olr_spectral", "olr_clr_spectral")):
            a = d[name][:]                                        # (pass, band, lat, lon) masked
            zm = np.ma.mean(a, axis=3)                            # zonal mean over valid cells
            ok = ~np.ma.getmaskarray(zm).any(axis=1)              # (pass, lat)
            S[years.index(y), :, s] += np.where(ok[:, :, None], np.moveaxis(np.ma.filled(zm, 0.0), 1, 2), 0.0)
            N[years.index(y), :, s] += ok
        d.close()
        if k % 24 == 0:
            print(f"  {Path(f).name.split('.')[3]}", flush=True)
    F = S / np.where(N > 0, N, np.nan)[..., None]                 # annual mean of the monthly zonal means
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, F=F.astype("f4"), years=np.array(years), lat=lat, wnum=wnum, n_months=N)
    z = np.load(CACHE); return {k: z[k] for k in z.files}


def main() -> None:
    Y = yearly_zonal("--rebuild-cache" in sys.argv)
    z = np.load(airs.NPZ); lat, wnum = z["lat"], z["wnum"]
    Fclim = np.nanmean(z["F_all"], axis=0)                        # (lat, band) annual mean, as scene_U_toa takes it
    okrow = np.isfinite(Fclim).all(axis=1)
    for i in np.where(~okrow)[0]:
        Fclim[i] = Fclim[np.where(okrow)[0][np.argmin(np.abs(lat[okrow] - lat[i]))]]
    lam, tbar, W = qp.above_slab(20.0)
    nu = 1.0e-2 / lam
    ok = tbar >= lw.TBAR_MIN
    T_lay = srflw.t_layer(lat)
    wgt = np.cos(np.deg2rad(lat)); gm = lambda x: float(np.nansum(x * wgt) / np.sum(wgt[np.isfinite(x)]))
    at = lambda x, la: float(np.interp(la, lat, x))

    def U_toa_of(F):                                              # scene_U_toa for one row of band fluxes
        return np.interp(nu, wnum, F / airs.DNU_CM, left=0.0, right=0.0) * 1.0e-2 / lam**2

    lam_c = np.geomspace(qp.LAM_LW_UM[0] * 1e-6, qp.LAM_LW_UM[1] * 1e-6, qp.N_LAM_LW)
    fresh = [(qp.NOMINAL_RMED_NM, qp.NOMINAL_SIGMA, 1.0)]
    eq8 = [(qp.NOMINAL_RMED_NM * n ** (1 / 3), qp.NOMINAL_SIGMA, f / n) for n, f in ext2alb.COAG_EQUILIBRIUM_FN["8 Tg/yr"].items()]
    states = {m: fresh for m in qp.SAI}; states["silica eq 8 Tg/yr"] = eq8
    ref = json.load(open(_PARENT / "outputs" / "paper2" / "q_profile.json"))
    fdh_fn = _PARENT / "outputs" / "paper2" / "lw_fdh_column.json"
    D_cols = [c["D_window_20km"] for k, c in json.load(open(fdh_fn))["columns"].items() if "overcast" not in k] if fdh_fn.exists() else []
    rng = np.random.default_rng(48)
    R = dict(note=__doc__.split("Usage:")[0].strip(), D_phys=D_PHYS, lat=lat.tolist(), materials={},
             window_secant_on_lbl_columns=dict(values=D_cols, min=min(D_cols) if D_cols else None, max=max(D_cols) if D_cols else None),
             per_band_uncertainty_of_the_product="input, not verified here: the amplitudes a = 1, 2, 5 % are assumptions; the published validation "
             "quotes the broadband difference from collocated CERES (2.15 +- 5.51 W m^-2 per footprint over cloudy tropical ocean, Huang et al., 2010)")

    for name, psd in states.items():
        mat = name.split()[0]
        r = qp.on_grid(lam, lam_c, qp.lw_abs_ratio_anchored(mat, psd, lam_c, qp.ANCHOR_NM))
        piB = np.array([np.pi * ext2alb.planck_B(lam, float(t)) for t in T_lay])
        dpiB = np.array([np.pi * (ext2alb.planck_B(lam, float(t) + 0.5) - ext2alb.planck_B(lam, float(t) - 0.5)) for t in T_lay])

        def q_of(Frow, i, dT=0.0, D=D_PHYS):
            B = piB[i] + dT * dpiB[i]
            U = np.where(ok, (U_toa_of(Frow) - W) / np.where(ok, tbar, 1.0), B)
            return float(np.trapezoid(r * (D * (U + W) - 4.0 * B), lam))

        q0 = np.array([q_of(Fclim[i], i) for i in range(len(lat))])
        absorbed = np.array([float(np.trapezoid(r * D_PHYS * (np.where(ok, (U_toa_of(Fclim[i]) - W) / np.where(ok, tbar, 1.0), piB[i]) + W), lam)) for i in range(len(lat))])
        emitted = absorbed - q0
        # exact linear response to each band flux (independent of latitude)
        g = np.array([float(np.trapezoid(r * D_PHYS * np.where(ok, U_toa_of(np.eye(len(wnum))[b]) / np.where(ok, tbar, 1.0), 0.0), lam)) for b in range(len(wnum))])
        lin = Fclim @ g
        # per-Tg conversion: K/day per Tg per (W m^-2 per unit k_ext)
        kpk = ref["per_tg"][mat]["peak_k449_per_tg"]; conv = kpk / (RHO * CP) * 86400.0 * 1e3          # mK/day per Tg per unit q_hat
        M = dict(q_hat=dict(glob=gm(q0), eq=at(q0, 0.0), n30=at(q0, 30.0), n60=at(q0, 60.0), s60=at(q0, -60.0)),
                 record_q_hat=dict(glob=ref[f"{name}" if name in ref else f"{mat} fresh"]["q_hat_glob"], eq=ref[f"{name}" if name in ref else f"{mat} fresh"]["q_hat_eq"]),
                 absorbed=dict(glob=gm(absorbed), eq=at(absorbed, 0.0), n60=at(absorbed, 60.0)),
                 emitted=dict(glob=gm(emitted), eq=at(emitted, 0.0), n60=at(emitted, 60.0)),
                 mK_day_per_Tg_per_unit_q_hat=conv,
                 heating_mK_day_per_Tg=dict(glob=gm(q0) * conv, eq=at(q0, 0.0) * conv, n60=at(q0, 60.0) * conv))
        # ---- 2. perturbation family at fixed broadband ----
        fam = {}
        for a in (0.01, 0.02, 0.05):
            for L in (10.0, 100.0, 300.0):
                C = np.exp(-np.abs(wnum[:, None] - wnum[None, :]) / L) if L > 10.0 else np.eye(len(wnum))
                Lc = np.linalg.cholesky(C + 1e-10 * np.eye(len(wnum)))
                eps = a * (rng.standard_normal((4000, len(wnum))) @ Lc.T)
                out = {}
                for lab, la in (("eq", 0.0), ("n30", 30.0), ("n60", 60.0)):
                    F = np.array([np.interp(la, lat, Fclim[:, b]) for b in range(len(wnum))])
                    e = eps - (eps @ F)[:, None] / F.sum()                       # zero broadband change
                    dq = (e * F) @ g
                    out[lab] = dict(std=float(dq.std()), p95_abs=float(np.percentile(np.abs(dq), 95)), std_rel=float(dq.std() / abs(at(q0, la))),
                                    std_rel_absorbed=float(dq.std() / at(absorbed, la)))
                fam[f"a{a:g}_L{L:g}"] = out
            # worst case: |eps_b| <= a, sum eps_b F_b = 0
            wc = {}
            for lab, la in (("eq", 0.0), ("n30", 30.0), ("n60", 60.0)):
                F = np.array([np.interp(la, lat, Fclim[:, b]) for b in range(len(wnum))])
                o = np.argsort(-g); cum = np.cumsum(F[o]); half = int(np.searchsorted(cum, 0.5 * cum[-1]))
                e = np.full(len(wnum), -a); e[o[:half]] = a                      # +a where the response is largest, -a elsewhere
                s_plus = cum[half - 1] if half > 0 else 0.0; s_minus = cum[-1] - cum[half]
                e[o[half]] = a * (s_minus - s_plus) / F[o[half]]                 # the boundary band closes the broadband flux exactly
                assert abs(e[o[half]]) <= a * (1 + 1e-9) and abs(e @ F) < 1e-9 * F.sum()
                dq = float((e * F) @ g)
                wc[lab] = dict(dq=dq, rel=dq / abs(at(q0, la)), rel_absorbed=dq / at(absorbed, la))
            fam[f"worst_case_a{a:g}"] = wc
        M["fixed_broadband_family"] = fam
        # coarse-band responses and pair transfers of 1 % of the broadband flux
        cb = {}
        for lab, la in (("eq", 0.0), ("n60", 60.0)):
            F = np.array([np.interp(la, lat, Fclim[:, b]) for b in range(len(wnum))]); tot = F.sum()
            gB = {nm: float((F * g)[(wnum >= lo) & (wnum < hi)].sum() / F[(wnum >= lo) & (wnum < hi)].sum()) for lo, hi, nm in BANDS}
            share = {nm: float(F[(wnum >= lo) & (wnum < hi)].sum() / tot) for lo, hi, nm in BANDS}
            tr = {f"{n1} -> {n2}": dict(dq=0.01 * tot * (gB[n2] - gB[n1]), rel=0.01 * tot * (gB[n2] - gB[n1]) / abs(at(q0, la)))
                  for n1 in gB for n2 in gB if n1 != n2 and gB[n2] > gB[n1]}
            best = max(tr.items(), key=lambda kv: kv[1]["dq"])
            cb[lab] = dict(response_per_W_m2=gB, flux_share=share, broadband_W_m2=float(tot),
                           one_percent_of_each_band=dict({nm: 0.01 * share[nm] * tot * gB[nm] for nm in gB}),
                           transfer_of_1pct_broadband_largest=dict(pair=best[0], **best[1]),
                           broadband_offset_0p4pct_all_in_one_band={nm: dict(dq=0.004 * tot * gB[nm], rel=0.004 * tot * gB[nm] / abs(at(q0, la))) for nm in gB},
                           broadband_offset_0p4pct_uniform=dict(dq=0.004 * float((F * g).sum()), rel=0.004 * float((F * g).sum()) / abs(at(q0, la))))
        M["coarse_bands"] = cb
        # ---- 3. the record: interannual, the two passes, clear against all sky ----
        Fy = Y["F"].astype(float)                                   # (year, pass, sky, lat, band)
        qy = np.full(Fy.shape[:4], np.nan)
        for iy in range(Fy.shape[0]):
            for ip in range(2):
                for isk in range(2):
                    qy[iy, ip, isk] = (np.nan_to_num(Fy[iy, ip, isk]) - Fclim) @ g + q0     # linear in the band fluxes
        qy = np.where(np.isfinite(Fy).all(axis=4), qy, np.nan)
        q_all = np.nanmean(qy[:, :, 0], axis=1)                       # pass mean, (year, lat)
        ia = np.nanstd(q_all, axis=0, ddof=1)
        dp = np.nanmean(qy[:, 0, 0] - qy[:, 1, 0], axis=0)            # pass 0 minus pass 1
        dc = np.nanmean(np.nanmean(qy[:, :, 1], axis=1) - q_all, axis=0)   # clear minus all sky
        gl = np.array([gm(q_all[iy]) for iy in range(q_all.shape[0])])
        M["record"] = dict(interannual_std=dict(glob_of_global_mean=float(np.std(gl, ddof=1)), eq=at(ia, 0.0), n30=at(ia, 30.0), n60=at(ia, 60.0),
                                                rel_eq=at(ia, 0.0) / abs(at(q0, 0.0)), max_le60=float(np.nanmax(ia[np.abs(lat) <= 60]))),
                           pass_difference=dict(glob=gm(dp), eq=at(dp, 0.0), n30=at(dp, 30.0), n60=at(dp, 60.0), half_rel_eq=0.5 * at(dp, 0.0) / abs(at(q0, 0.0)),
                                                max_abs_le60=float(np.nanmax(np.abs(dp[np.abs(lat) <= 60])))),
                           clear_minus_all=dict(glob=gm(dc), eq=at(dc, 0.0), n60=at(dc, 60.0), rel_eq=at(dc, 0.0) / abs(at(q0, 0.0))),
                           mean_of_years_minus_climatology_glob=float(np.mean(gl) - gm(q0)))
        # ---- 4./5. layer temperature and absorption secant ----
        dqdT = np.array([q_of(Fclim[i], i, dT=1.0) - q_of(Fclim[i], i, dT=-1.0) for i in range(len(lat))]) / 2.0
        dqdD = absorbed / D_PHYS
        M["layer_temperature"] = dict(dq_dT_per_K=dict(glob=gm(dqdT), eq=at(dqdT, 0.0), n60=at(dqdT, 60.0)),
                                      rel_per_K_eq=at(dqdT, 0.0) / abs(at(q0, 0.0)), rel_per_K_glob=gm(dqdT) / abs(gm(q0)),
                                      rel_of_absorbed_per_K_glob=gm(dqdT) / gm(absorbed))
        M["secant"] = dict(dq_dD=dict(glob=gm(dqdD), eq=at(dqdD, 0.0)), dq_for_range_of_columns=dict(
            glob=[gm(dqdD) * (d - D_PHYS) for d in (min(D_cols), max(D_cols))] if D_cols else None,
            eq=[at(dqdD, 0.0) * (d - D_PHYS) for d in (min(D_cols), max(D_cols))] if D_cols else None))
        # ---- 6. the proposed systematics, absolute, global mean and equator ----
        sysm = {}
        for lab, la, q_, ab_ in (("glob", None, gm(q0), gm(absorbed)), ("eq", 0.0, at(q0, 0.0), at(absorbed, 0.0))):
            key = "eq" if lab == "eq" else "n30"                                 # the family is evaluated at 0, 30, 60 N; 30 N stands in for the global mean
            terms = dict(scene_spectral_a2pct_L100=fam["a0.02_L100"][key]["std"],
                         scene_spectral_worst_case_a2pct=fam["worst_case_a0.02"][key]["dq"],
                         record_interannual=M["record"]["interannual_std"]["eq" if lab == "eq" else "glob_of_global_mean"],
                         record_half_pass_difference=0.5 * abs(M["record"]["pass_difference"][lab]),
                         layer_temperature_2K=2.0 * abs(M["layer_temperature"]["dq_dT_per_K"][lab]),
                         secant_range=(max(abs(x) for x in M["secant"]["dq_for_range_of_columns"][lab]) if D_cols else None))
            # the form against the exact actinic heating on the six clear line-by-line columns (lw_fdh_column.json q_hat_20km):
            # the largest |form - exact| relative to the absorbed term, applied to this scene's absorbed term
            if fdh_fn.exists():
                cols_ = [c["q_hat_20km"][name if name in c["q_hat_20km"] else ("silica eq8" if "eq" in name else mat)]
                         for k, c in json.load(open(fdh_fn))["columns"].items() if "overcast" not in k]
                fr = [c_["form_190_error_over_absorbed"] for c_ in cols_]
                terms["form_against_exact_six_columns"] = max(abs(x) for x in fr) * ab_
                terms["form_against_exact_range_rel_absorbed_min"] = min(fr) ; terms["form_against_exact_range_rel_absorbed_max"] = max(fr)
            # quadrature of the three brackets that are independent in origin (scene spectrum at 2 % correlated, layer temperature 2 K,
            # form against exact).  A sum of sensitivity brackets, not a confidence interval; the two-pass sampling is listed apart.
            if "form_against_exact_six_columns" in terms:
                terms["quadrature_scene_temperature_form"] = float(np.sqrt(terms["scene_spectral_a2pct_L100"] ** 2 + terms["layer_temperature_2K"] ** 2
                                                                           + terms["form_against_exact_six_columns"] ** 2))
            rel_skip = ("form_against_exact_range_rel_absorbed_min", "form_against_exact_range_rel_absorbed_max")
            sysm[lab] = dict(q_hat=q_, absorbed=ab_, terms_W_m2_per_unit_k=terms,
                             terms_mK_day_per_Tg={k: (v * conv if v is not None else None) for k, v in terms.items() if k not in rel_skip},
                             terms_relative_to_q_hat={k: (v / abs(q_) if v is not None else None) for k, v in terms.items() if k not in rel_skip},
                             terms_relative_to_absorbed={k: (v / ab_ if v is not None else None) for k, v in terms.items() if k not in rel_skip})
        M["systematics"] = sysm
        M["check_linear_response_vs_direct_max_abs"] = float(np.max(np.abs((lin - Fclim @ g))))
        R["materials"][name] = M
        print(f"{name:18s} q_hat glob {gm(q0):7.3f} (record {M['record_q_hat']['glob']:7.3f}) eq {at(q0, 0.0):7.3f}; absorbed {gm(absorbed):6.2f} emitted {gm(emitted):6.2f}; "
              f"dq/dT {gm(dqdT):+.3f}/K; a=2% L=100: {fam['a0.02_L100']['eq']['std']:.3f} (worst {fam['worst_case_a0.02']['eq']['dq']:.3f}); "
              f"interannual eq {at(ia, 0.0):.3f}; pass diff eq {at(dp, 0.0):+.3f}; clear-all eq {at(dc, 0.0):+.3f}; {conv:.3f} mK/day/Tg per unit")
    try:
        R["config"] = __import__("paper2_config").record_meta()
    except Exception:
        pass
    OUT.write_text(json.dumps(R, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
