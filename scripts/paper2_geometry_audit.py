"""paper2_geometry_audit.py -- small records behind three statements of Sect. 3 / Appendix B that had no
JSON record (Paper 2 round 39 number audit).

(1) The direct-beam upscatter fraction beta(mu_0) of the fresh silica ensemble at 449 nm and 1.02 um
    relative to an overhead Sun (the curves of Fig. srf_geometry b).
(2) The zonal change of the broadband silica conversion between the CERES monthly albedo climatology
    (srf_geometry.json zonal/srf_broadband/silica) and the North et al. (1981) analytic baseline
    (analyze_srf_geometry.srf_per_tau), within 60 deg.
(3) The top-of-atmosphere albedo imprint of the background sulfate, Phi_sulf SAOD (1 - A_b)^2, from the
    recorded Phi and SAOD of the calibrated quiet background (block_a_calibrated.json) and the recorded
    global albedo (srf_geometry.json).

(4) The straight-line steps of the CERES clear-sky albedo in the Atlantic (annual mean of the monthly
    climatology, TOA values): the median relative step between the two 1-deg columns on either side of 45 W
    over 0-45 N and between the two rows on either side of the equator over 45 W-20 E, with the steps between
    the neighbouring columns/rows for comparison.
(5) The reflectance excess of EPIC over the clear-ocean scene per band, measured minus model medians of the
    nine image sets (epic_band_test.json per_set).

Writes outputs/paper2/geometry_audit.json.
Usage: python scripts/paper2_geometry_audit.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_PARENT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PARENT / "scripts"))
import analyze_srf_geometry as geo  # noqa: E402

OUT = _PARENT / "outputs" / "paper2"


def main() -> None:
    ss = geo._load_specscene()
    tab = ss.material_tables("silica", geo.NOMINAL_RMED_NM, geo.NOMINAL_SIGMA)
    ens, beta_mu = tab["ens"], tab["beta_mu"]
    lam = ens["lam_m"]
    rec: dict = {"note": __doc__.split("\n\n")[0]}

    # (1) beta(mu_0) relative to the overhead Sun
    b = {}
    for name, L in ((f"{geo.ext2alb.ANCHOR_NM:.0f}nm", geo.ext2alb.ANCHOR_NM * 1e-9), (f"{geo.ext2alb.RATIO_PAIR[1]:.0f}nm", geo.ext2alb.RATIO_PAIR[1] * 1e-9)):
        j = int(np.argmin(np.abs(lam - L)))
        f = lambda x, j=j: float(np.interp(x, geo.MU0_GRID, beta_mu[:, j]))
        b[name] = dict(lam_nm=float(lam[j] * 1e9), beta={f"mu0={m}": f(m) for m in (1.0, 0.5, 0.3, 0.2, 0.1, 0.05)},
                       ratio_to_overhead={f"mu0={m}": f(m) / f(1.0) for m in (0.5, 0.3, 0.2, 0.1, 0.05)},
                       beta_bar=float(ens["beta_bar"][j]))
    rec["beta_low_sun_silica"] = b

    # (2) North baseline against the CERES broadband zonal conversion
    g = json.load(open(OUT / "srf_geometry.json"))
    lat = np.array(g["zonal"]["lat"]); bb = np.array(g["zonal"]["srf_broadband"]["silica"])
    north = geo.srf_per_tau(ens, beta_mu, lat, "annual")
    sel = np.abs(lat) <= 60
    rel = bb / north - 1.0
    i = int(np.argmax(np.abs(np.where(sel, rel, 0.0))))
    rec["north_baseline_silica_broadband"] = dict(
        global_ceres=g["global_sw_per_tau_broadband"]["silica"], global_north=float(geo.global_mean(lat, north)),
        global_north_recorded=g["global_sw_per_tau_north_baseline_silica"],
        zonal_rel_change_max_abs_le60=float(np.abs(rel[sel]).max()), lat_of_max=float(lat[i]), rel_at_max=float(rel[i]),
        zonal_rel_change_median_abs_le60=float(np.median(np.abs(rel[sel]))))

    # (3) albedo imprint of the background sulfate
    a1 = json.load(open(OUT / "block_a_calibrated.json"))["A1"]["calibrated quiet (2-comp)"]
    A = g["finite_tau_closure_silica"]["A_glob_insolation_weighted"]
    saod525 = 0.0045
    saod449 = saod525 * a1["k449_over_k525"]
    rec["sulfate_albedo_imprint"] = dict(phi_449=a1["phi_449"], saod_525=saod525, saod_449=saod449, A_global=A,
                                         delta_A=a1["phi_449"] * saod449 * (1 - A) ** 2,
                                         delta_A_pristine_saod525_0p003=a1["phi_449"] * 0.003 * a1["k449_over_k525"] * (1 - A) ** 2,
                                         delta_A_layer_per_wm2=g["finite_tau_scalings_silica"]["dA_layer_per_wm2"])
    # (4) CERES clear-sky steps in the Atlantic
    import warnings
    import analyze_srf_maps as maps
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = maps.load_ceres()
        A = np.nanmean(c["A_clr_clim_toa"], axis=0)
    la, lo = c["lat"], np.where(c["lon"] > 180, c["lon"] - 360, c["lon"])
    col = lambda x: int(np.argmin(np.abs(lo - x)))
    row = lambda x: int(np.argmin(np.abs(la - x)))
    s = (la > 0) & (la < 45)
    st = lambda a, b_: float(np.nanmedian(A[s][:, col(b_)] / A[s][:, col(a)] - 1.0))
    e = (lo > -45) & (lo < 20)
    se = lambda a, b_: float(np.nanmedian(A[row(b_)][e] / A[row(a)][e] - 1.0))
    rec["ceres_clear_sky_steps"] = dict(
        across_45W_0_45N=st(-45.5, -44.5), neighbours_45W=[st(-47.5, -46.5), st(-46.5, -45.5), st(-44.5, -43.5), st(-43.5, -42.5)],
        across_equator_45W_20E=se(-0.5, 0.5), neighbours_equator=[se(-2.5, -1.5), se(-1.5, -0.5), se(0.5, 1.5), se(1.5, 2.5)])

    # (5) EPIC minus model over clear ocean, per band
    ep = json.load(open(OUT / "epic_band_test.json"))
    ex = {}
    for band in ep["bands"]:
        d = [ps["bands"][band]["ocean"]["R_median"] - ps["bands"][band]["ocean"]["model_median"] for ps in ep["per_set"]
             if band in ps["bands"] and "ocean" in ps["bands"][band]]
        ex[band] = dict(median=float(np.median(d)), min=float(np.min(d)), max=float(np.max(d)))
    rec["epic_clear_ocean_excess_reflectance"] = ex

    with open(OUT / "geometry_audit.json", "w") as fh:
        rec["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
        json.dump(rec, fh, indent=1)
    print(json.dumps({k: rec[k] for k in ("ceres_clear_sky_steps", "epic_clear_ocean_excess_reflectance", "north_baseline_silica_broadband", "sulfate_albedo_imprint")}, indent=1))


if __name__ == "__main__":
    main()
