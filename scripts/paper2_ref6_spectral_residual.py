#!/usr/bin/env python3
"""paper2_ref6_spectral_residual.py -- referee report 6, comment 4 (last paragraph): broadband agreement of the AIRS
scene with CERES does not bound the absorption-weighted spectral error of the adjusted longwave factor.

The adopted factor L(phi) = I(phi) - e(phi) H(phi) of paper2_lw_full_column.py is linear in the band fluxes F_b of the
AIRS product (199 bands of 10 cm^-1):  L(phi) = sum_b g_b(phi) F_b(phi) + c(phi),  g_b = gI_b - e(phi) gH_b.
The responses are computed once with the forms of that script (copied: secant 1.90, carried to the layer through the
slab above 20 km, layer Planck function where the slab is opaque); the annual global mean is reproduced as a check.

1. The referee's counterexample: the flux of 750-850 cm^-1 raised by a and compensated in 400-700 cm^-1 at every
   latitude so that the broadband flux of each latitude is unchanged; a = 2 % (the compensation is then below 2 %).
   Direct evaluation (not the linear response), all four materials; also the opposite transfer and the pair of
   coarse bands that moves each material most.
2. What the AIRS record allows:
   (a) sensitivity to an ASSUMED relative band error of amplitude a (1, 2, 5 %), random, spectrally correlated over
       10, 100 or 300 cm^-1, the same at every latitude, projected to zero change of the global broadband flux:
       standard deviation of the global annual L;
   (b) the bound for |error| <= a in every band at zero global broadband change;
   (c) the AIRS-minus-CERES broadband difference (0.4 %) placed uniformly, or wholly in one coarse band;
   (d) from the 20 yearly zonal means of the record (cache of paper2_heating_scene_uncertainty.py): the interannual
       standard deviation of the global annual L, with the broadband flux of each year regressed out, and half the
       difference of the two orbital passes.
   None of these is a measurement of the per-band accuracy of the AIRS spectral flux product: (a)-(c) are responses
   to assumed errors, (d) is variability and sampling of the record itself.  The repository holds no independent
   spectral flux reference against which a weighted residual of the product could be measured.

Output: outputs/paper2/ref6_spectral_residual.json
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
_sp = importlib.util.spec_from_file_location("lwfull", _THIS.parent / "paper2_lw_full_column.py")
lwfull = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(lwfull)
qp, srflw, ext2alb = lwfull.qp, lwfull.srflw, lwfull.ext2alb

REC = _PARENT / "outputs" / "paper2"
OUT = REC / "ref6_spectral_residual.json"
YEARLY = _PARENT / "CSVFiles" / "cache" / "airs_zonal_yearly_2003-2022.npz"
MATS = ("silica", "calcite", "dolomite", "alumina")
D_A = lwfull.D_A
COARSE = [(10, 400, "far infrared, < 400"), (400, 700, "400-700"), (700, 750, "700-750"), (750, 850, "750-850"), (850, 980, "window, 850-980"),
          (980, 1100, "ozone band, 980-1100"), (1100, 1250, "window, 1100-1250"), (1250, 2000, "> 1250")]


def fill_rows(Fm: np.ndarray, lat2: np.ndarray) -> np.ndarray:
    """Polar rows without data take the nearest valid row (as paper2_airs_lw_scene.scene_U_toa)."""
    Fm = Fm.copy()
    ok = np.isfinite(Fm).all(axis=1)
    for i in np.where(~ok)[0]:
        Fm[i] = Fm[np.where(ok)[0][np.argmin(np.abs(lat2[ok] - lat2[i]))]]
    return Fm


def main() -> None:
    lw = qp.lwab_module(); airs = lw.airs
    z = np.load(airs.NPZ)
    lat2, wnum = z["lat"].astype(float), z["wnum"].astype(float)
    F2 = fill_rows(np.nanmean(z["F_all"], axis=0), lat2)                       # (lat2, band) annual all-sky
    lat = np.arange(-89.5, 90.0, 1.0)
    wgt = np.cos(np.deg2rad(lat))
    gm = lambda x: float(np.sum(x * wgt) / np.sum(wgt))                        # noqa: E731
    to1 = lambda F: np.array([np.interp(lat, lat2, F[:, b]) for b in range(F.shape[1])]).T   # noqa: E731  (lat, band)
    F1 = to1(F2)
    lam, tbar, W = qp.above_slab(20.0)
    nu = 1.0e-2 / lam
    ok = tbar >= lw.TBAR_MIN
    T0 = srflw.t_layer(lat)
    B = np.array([np.pi * ext2alb.planck_B(lam, float(t)) for t in T0])

    def U_toa_of(F):                                                           # (lat, band) -> (lat, lam), as scene_U_toa
        return np.array([np.interp(nu, wnum, row / airs.DNU_CM, left=0.0, right=0.0) for row in F]) * 1.0e-2 / lam[None, :] ** 2

    full = json.load(open(REC / "lw_full_column.json"))
    lam_c = np.geomspace(4.0e-6, 50.0e-6, srflw.N_LAM_LW)
    fresh = [(srflw.NOMINAL_RMED_NM, srflw.NOMINAL_SIGMA, 1.0)]
    band = lambda lo, hi: (wnum >= lo) & (wnum < hi)                           # noqa: E731  band centres 15, 25, ... 1995 cm^-1
    R: dict = dict(note=__doc__.split("Output:")[0].strip(), band_centres_cm=[float(wnum[0]), float(wnum[-1])],
                   band_selection="a band belongs to [lo, hi) when its centre does (750-850: centres 755..845; 400-700: centres 405..695)",
                   materials={})
    basis = U_toa_of(np.eye(len(wnum)))                                        # (band, lam)
    Y = np.load(YEARLY) if YEARLY.exists() else None
    rng = np.random.default_rng(6)

    for mat in MATS:
        r = qp.on_grid(lam, lam_c, srflw.lw_abs_ratio(mat, fresh, lam_c))
        e_i = np.array(full["states"][mat]["by_lat"]["e"], float)

        def L_of(F):                                                           # direct evaluation on the 1-degree grid
            U_toa = U_toa_of(F)
            U = np.where(ok[None, :], (U_toa - W[None, :]) / np.where(ok, tbar, 1.0)[None, :], B)
            I = np.trapezoid(tbar[None, :] * r[None, :] * (D_A * U - 2.0 * B), lam, axis=1)
            H = np.trapezoid(r[None, :] * (D_A * (U + W[None, :]) - 4.0 * B), lam, axis=1)
            return I - e_i * H, I, H

        L0, I0, H0 = L_of(F1)
        rec_glob = full["states"][mat]["global_mean"]["full"]
        gI = np.array([np.trapezoid(np.where(ok, r * D_A * basis[b], 0.0), lam) for b in range(len(wnum))])
        gH = np.array([np.trapezoid(np.where(ok, r * D_A * basis[b] / np.where(ok, tbar, 1.0), 0.0), lam) for b in range(len(wnum))])
        g = gI[None, :] - e_i[:, None] * gH[None, :]                           # (lat, band)
        M: dict = dict(L_global=gm(L0), L_global_record=rec_glob, check_reproduces_record_rel=gm(L0) / rec_glob - 1.0,
                       I_global=gm(I0), H_global=gm(H0))
        # ---- 1. the counterexample ----
        def transfer(up, dn, a, F=F1):
            mu, md = band(*up), band(*dn)
            c = a * F[:, mu].sum(axis=1) / F[:, md].sum(axis=1)                # compensation per latitude
            Fp = F.copy(); Fp[:, mu] *= (1.0 + a); Fp[:, md] *= (1.0 - c[:, None])
            assert np.allclose(Fp.sum(axis=1), F.sum(axis=1), rtol=1e-12)
            Lp, Ip, Hp = L_of(Fp)
            return dict(raised_band_cm=list(up), lowered_band_cm=list(dn), raise_fraction=a,
                        compensation_fraction_min=float(c.min()), compensation_fraction_max=float(c.max()),
                        broadband_change_max_abs_W_m2=float(np.max(np.abs(Fp.sum(axis=1) - F.sum(axis=1)))),
                        L_global_change_rel=gm(Lp) / gm(L0) - 1.0, I_global_change_rel=gm(Ip) / gm(I0) - 1.0,
                        H_global_change_rel=gm(Hp) / gm(H0) - 1.0,
                        L_change_rel_equator=float(np.interp(0.0, lat, Lp) / np.interp(0.0, lat, L0) - 1.0),
                        L_change_rel_60N=float(np.interp(60.0, lat, Lp) / np.interp(60.0, lat, L0) - 1.0),
                        linear_response_check_rel=gm(((Fp - F) * g).sum(axis=1)) / gm(L0))
        M["counterexample_750-850_up_400-700_down_2pct"] = transfer((750, 850), (400, 700), 0.02)
        M["counterexample_reversed"] = transfer((750, 850), (400, 700), -0.02)
        # the pair of coarse bands (each perturbation within 2 %) that moves this material most
        best = None
        for lo1, hi1, n1 in COARSE:
            for lo2, hi2, n2 in COARSE:
                if n1 == n2:
                    continue
                s1, s2 = F1[:, band(lo1, hi1)].sum(axis=1), F1[:, band(lo2, hi2)].sum(axis=1)
                a = 0.02 * float(min(1.0, np.min(s2 / s1)))                    # keep the compensation within 2 % at every latitude
                t = transfer((lo1, hi1), (lo2, hi2), a)
                if best is None or t["L_global_change_rel"] > best["L_global_change_rel"]:
                    best = dict(t, raised=n1, lowered=n2)
        M["largest_coarse_pair_within_2pct"] = best
        # ---- 2a/b. assumed band errors at fixed global broadband ----
        Sb = np.array([gm(F1[:, b] * g[:, b]) for b in range(len(wnum))])      # dL_global per unit relative error of band b
        Fb = np.array([gm(F1[:, b]) for b in range(len(wnum))])
        fam = {}
        for a in (0.01, 0.02, 0.05):
            for Lc in (10.0, 100.0, 300.0):
                C = np.exp(-np.abs(wnum[:, None] - wnum[None, :]) / Lc) if Lc > 10.0 else np.eye(len(wnum))
                ch = np.linalg.cholesky(C + 1e-10 * np.eye(len(wnum)))
                eps = a * (rng.standard_normal((4000, len(wnum))) @ ch.T)
                eps = eps - (eps @ Fb)[:, None] / Fb.sum()
                dL = eps @ Sb
                fam[f"a{a:g}_L{Lc:g}"] = dict(std_rel=float(dL.std() / gm(L0)), p95_abs_rel=float(np.percentile(np.abs(dL), 95) / gm(L0)))
            o = np.argsort(-(Sb / Fb)); cum = np.cumsum(Fb[o]); half = int(np.searchsorted(cum, 0.5 * cum[-1]))
            e = np.full(len(wnum), -a); e[o[:half]] = a
            s_plus = cum[half - 1] if half > 0 else 0.0; s_minus = cum[-1] - cum[half]
            e[o[half]] = a * (s_minus - s_plus) / Fb[o[half]]
            assert abs(e[o[half]]) <= a * (1 + 1e-9) and abs(e @ Fb) < 1e-9 * Fb.sum()
            fam[f"bound_a{a:g}"] = dict(rel=float(e @ Sb / gm(L0)))
        M["assumed_band_errors_fixed_global_broadband"] = fam
        # ---- 2c. the AIRS-CERES broadband difference placed in the spectrum ----
        off = 0.004 * Fb.sum()
        M["broadband_offset_0p4pct"] = dict(
            uniform_rel=float(0.004 * Sb.sum() / gm(L0)),
            all_in_one_coarse_band_rel={n: float(off * Sb[band(lo, hi)].sum() / Fb[band(lo, hi)].sum() / gm(L0)) for lo, hi, n in COARSE})
        # ---- 2d. the record ----
        if Y is not None:
            Fy = Y["F"].astype(float)                                          # (year, pass, sky, lat2, band)
            Lg = np.zeros((Fy.shape[0], 2)); Og = np.zeros((Fy.shape[0], 2))
            for iy in range(Fy.shape[0]):
                for ip in range(2):
                    Fp = to1(fill_rows(Fy[iy, ip, 0], lat2))
                    Lg[iy, ip] = gm(((Fp - F1) * g).sum(axis=1)) + gm(L0)
                    Og[iy, ip] = gm(Fp.sum(axis=1))
            Lm, Om = Lg.mean(axis=1), Og.mean(axis=1)
            # the part of the year-to-year change of L not explained by a uniform scaling of the spectrum with the broadband flux
            uni = gm(L0) + (Om / gm(F1.sum(axis=1)) - 1.0) * Sb.sum()
            resid = Lm - uni
            slope = np.polyfit(np.arange(len(Lm)), Lm, 1)[0]
            M["record_2003_2022"] = dict(
                n_years=int(len(Lm)), mean_of_years_over_climatology=float(Lm.mean() / gm(L0)),
                interannual_std_rel=float(Lm.std(ddof=1) / gm(L0)),
                broadband_interannual_std_rel=float(Om.std(ddof=1) / Om.mean()),
                interannual_std_rel_after_uniform_broadband_scaling=float(resid.std(ddof=1) / gm(L0)),
                linear_trend_rel_per_decade=float(10.0 * slope / gm(L0)),
                pass_difference_rel=float((Lg[:, 0] - Lg[:, 1]).mean() / gm(L0)),
                half_pass_difference_abs_rel=float(0.5 * abs((Lg[:, 0] - Lg[:, 1]).mean()) / gm(L0)),
                broadband_pass_difference_rel=float((Og[:, 0] - Og[:, 1]).mean() / Om.mean()))
        R["materials"][mat] = M
        c = M["counterexample_750-850_up_400-700_down_2pct"]
        print(f"\n{mat}: L global {gm(L0):.4f} (record {rec_glob:.4f})")
        print(f"  counterexample +2 % in 750-850, -{100 * c['compensation_fraction_min']:.2f}..{100 * c['compensation_fraction_max']:.2f} % in 400-700: "
              f"L {100 * c['L_global_change_rel']:+.2f} % (I {100 * c['I_global_change_rel']:+.2f} %, H {100 * c['H_global_change_rel']:+.2f} %; "
              f"equator {100 * c['L_change_rel_equator']:+.2f} %, 60N {100 * c['L_change_rel_60N']:+.2f} %; linear check {100 * c['linear_response_check_rel']:+.2f} %)")
        b = M["largest_coarse_pair_within_2pct"]
        print(f"  largest coarse pair within 2 %: {b['raised']} up {100 * b['raise_fraction']:.2f} %, {b['lowered']} down: L {100 * b['L_global_change_rel']:+.2f} %")
        print("  assumed band errors, std of L:", {k: f"{100 * v['std_rel']:.2f} %" for k, v in fam.items() if "std_rel" in v},
              "| bounds:", {k: f"{100 * v['rel']:.2f} %" for k, v in fam.items() if "rel" in v})
        print(f"  0.4 % broadband offset: uniform {100 * M['broadband_offset_0p4pct']['uniform_rel']:+.2f} %; in one band:",
              {k: f"{100 * v:+.2f} %" for k, v in M["broadband_offset_0p4pct"]["all_in_one_coarse_band_rel"].items()})
        if Y is not None:
            q = M["record_2003_2022"]
            print(f"  record: interannual std {100 * q['interannual_std_rel']:.2f} % (broadband {100 * q['broadband_interannual_std_rel']:.2f} %; "
                  f"after uniform broadband scaling {100 * q['interannual_std_rel_after_uniform_broadband_scaling']:.2f} %), trend "
                  f"{100 * q['linear_trend_rel_per_decade']:+.2f} %/decade, pass difference {100 * q['pass_difference_rel']:+.2f} % "
                  f"(broadband {100 * q['broadband_pass_difference_rel']:+.2f} %), mean of years / climatology {q['mean_of_years_over_climatology']:.4f}")
    OUT.write_text(json.dumps(R, indent=1))
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
