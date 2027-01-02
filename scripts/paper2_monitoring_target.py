"""paper2_monitoring_target.py -- the conversion against the monitoring requirement on the locally averaged instantaneous
forcing: "determination of the (locally averaged) IRF to about 10 % accuracy, for particle column densities exceeding those
leading to a global IRF of 0.03 W m-2", local averages being one month and about 1000 km.

The experiment is the joint retrieval-to-product experiment of paper2_ref6_lw_monthly.py, configuration 'irf/irf'
(instantaneous forcing: shortwave plus the instantaneous longwave term I, monthly spectra on both sides, no adjustment),
with the same particle states (63 per material), reference family, estimator, sounding counts and random numbers, extended
along four axes.

Burden.  A uniform layer whose burden gives a stated GLOBAL instantaneous forcing (0.03, 0.1, 0.3, 1, 3.7 W m-2) with the
  global annual instantaneous forcing per Tg of ref6_global_benchmark.json, and 1 Tg.  In the experiment the burden enters
  ONLY through the partition error: the Part-1 single-sounding mass error (one third of the 3-sigma threshold, an absolute
  error in Tg, fixed) over the burden, over sqrt(N).  The channel errors (4, 3, 9 % per sounding over sqrt(N)) are relative
  and do not depend on the burden, and the conversion per unit optical depth is the thin-layer one at every burden.  The
  Part-1 error is tabulated at the threshold mass only; its use at larger burdens is the convention of the published
  experiment.  Bracket: the largest threshold of the Part-1 envelope (optical constants and band position) in place of the
  base one ('partition_envelope').  Rungs at and above 1 W m-2 are thin-layer coefficients under the noise of that burden.
Time.  January, April, July, October (the months of the cached zonal shortwave conversions of the 63 states).
Space.  (a) the zonal 10-degree band, as published.  (b) boxes of about 1000 km along longitude inside the band
  (paper2_monitoring_target_scene.py): the layer amplitude and particle state are taken as zonally uniform within the month,
  so the retrieval of the band (all its soundings) applies to every box, and the scene of the box enters the conversion of
  the truth and of the estimator alike: shortwave = zonal conversion of the state x R_box (per-cell map of the injected
  silica size distribution), longwave I = zonal value + r . (KUP_box - KUP_band) from the per-cell AIRS climatology.
  (c) sensitivity 'no_zonal_uniformity': only the soundings expected inside one box-month are used, N -> N / n_box.
Random numbers.  The generator of paper2_ref6_lw_monthly.py (seed 51) is replayed in its order (per material, band and month:
  deployment, 1 Tg, 1 % convention, noise-free); the standard normal draws of its 1-Tg run are used for EVERY burden and
  variant of that cell (common random numbers), so that the 1-Tg zonal case reproduces ref6_lw_monthly_seed51.json.

Statistics per cell, in per cent of |nominal instantaneous forcing of the cell| (the injected size distribution on the scene
of the cell): bias = mean of the absolute error over the 63 states and the draws; std = its standard deviation (over the
assumed states and the noise); rms; then a scene term is added in quadrature to the standard deviation (std_total) and
rms_total^2 = std_total^2 + bias^2.  Scene records:
  zonal band  'climatology_published'   global albedo term and the interannual albedo term of the record (published convention)
              'radiometry_published'    global albedo term and the unmixing residual (published convention: the scene is measured)
              'climatology_band'        global albedo term, interannual albedo of the whole band, interannual longwave of the band
              'radiometry_assumed_accuracy'   'radiometry_published' plus an assumed accuracy of the measured fluxes
  box         'climatology_box'         global albedo term, interannual albedo of the box, interannual longwave of the box
              'radiometry_published'    as for the band, on the box
              'radiometry_assumed_accuracy'   plus the assumed accuracy of the measured monthly box-mean fluxes
Variants of the retrieval (zonal band): see VARIANTS.

Outputs: outputs/paper2/monitoring_target_part_<material>.json and .npz (per material), outputs/paper2/monitoring_target.json
         (merged, with the summary tables and the terms outside the experiment), outputs/paper2/monitoring_target_boxes.npz
Usage:   python scripts/paper2_monitoring_target.py --material silica      (one process per material)
         python scripts/paper2_monitoring_target.py --merge
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
sys.path.insert(0, str(_THIS.parent.parent)); sys.path.insert(0, str(_THIS.parent))
import paper2_ref6_common as C

OUT = C.OUT
MATS = C.MATS
SEED, N_MC = 51, 200
MONTHS = [0, 3, 6, 9]; MONTH_NAMES = ["January", "April", "July", "October"]
BANDS = [(lo, lo + 10) for lo in range(-60, 60, 10)]
BAND_NAMES = [f"{lo:+d}..{hi:+d}" for lo, hi in BANDS]
TARGET_PCT = 10.0
RUNGS = [("irf_0p03", 0.03), ("irf_0p1", 0.1), ("irf_0p3", 0.3), ("irf_1", 1.0), ("irf_3p7", 3.7), ("at_1tg", None)]
THIN_LAYER_FLAG_W_M2 = 1.0
# assumed one-sigma accuracy of a measured monthly box-mean flux (nominal regional monthly values of a broadband radiometer
# record; an ASSUMPTION of this study, not a number of the paper's records; the terms per W m-2 are stored so that another
# value can be substituted)
SIGMA_F_SW_W_M2 = 2.5
SIGMA_F_LW_W_M2 = 2.0
VARIANTS = {
    "full": "channel noise and partition noise, published estimator (kernel = channel errors of the cell)",
    "no_partition_noise": "channel noise only (independent of the burden)",
    "no_channel_noise": "partition noise only",
    "noise_free": "no noise: the estimator on the exact colours of each state (particle-state ambiguity alone)",
    "partition_envelope": "partition error scaled by the largest over the base Part-1 threshold of the material (optical-constant and band-position envelope)",
    "kernel_incl_partition": "as 'full', the estimator's covariance of the two colours includes the partition error of the cell (an estimator that knows the partition noise)",
    "narrow_prior": "as 'full', reference family restricted to the median radii of the coagulation sequence and widths 1.31-1.60; statistics over the 36 coagulation states",
    "no_zonal_uniformity": "as 'full' with the soundings expected inside ONE 1000-km box-month, N -> N / n_box (channel and partition errors and kernel)",
}
SUBSETS = ["all", "coagulation", "envelope", "coagulation_N_le_2", "coagulation_injected_width", "injected_state"]
# --prior coagulation (round 71): every material is assumed to lie on its coagulation sequence.  The simulated states are the
# 36 coagulation states (12 coagulation stages at each of the widths 1.31, 1.45, 1.60) and the reference family of EVERY
# variant is restricted to the median radii of the sequence and the widths 1.31-1.60 (the 'narrow_prior' family).  The
# composition is known from Part 1, so the two colours only place the layer along the sequence.  Written to its own record
# (monitoring_target_coag.json); the default (--prior wide) is the record of round 70 and is unchanged.
PRIOR = "wide"
# --part1 v1 (round 73, referee report 7, comment 3): a sensitivity in which ONLY the four single-sounding three-sigma mass
# thresholds are replaced by those of the first preprint of Part 1 (arXiv 2612.08761v1, Table L1: the two-component
# background); spectra, orbit and noise model are unchanged.  Written to its own record (suffix _p1v1).
PART1 = "adopted"
PART1_V1_THRESHOLDS_TG = {"silica": 0.116, "calcite": 0.40, "dolomite": 0.77, "alumina": 0.18}
SFX = lambda: ("_coag" if PRIOR == "coagulation" else "") + ("_p1v1" if PART1 == "v1" else "")


def orbit_counts() -> np.ndarray:
    """Soundings of the ISS-like orbit of Part 1 per band and calendar month (copy of paper2_product_uncertainty_local.orbit_counts)."""
    from sage3.sai_2d import simulate_occultation_latitudes
    ev = simulate_occultation_latitudes(mission_days=365.0)
    lat = np.asarray(ev.lat_deg); mon = np.minimum((np.asarray(ev.day) / (365.0 / 12)).astype(int), 11)
    return np.array([[np.sum((lat >= lo) & (lat < hi) & (mon == k)) for k in range(12)] for lo, hi in BANDS])


def replay(counts: np.ndarray, n_states: int = 63) -> dict:
    """The standard normal draws of the 1-Tg run of every occupied cell, in the order of paper2_ref6_lw_monthly.main."""
    rng = np.random.default_rng(SEED); Z = {}
    for m in MATS:
        for ib in range(len(BANDS)):
            for im in range(4):
                if counts[ib, MONTHS[im]] == 0:
                    continue
                for k, n_d in enumerate((N_MC, N_MC, N_MC, 1)):
                    ze, zb = [], []
                    for _ in range(n_states):
                        ze.append(rng.normal(size=(n_d, 3))); zb.append(rng.normal(size=n_d))
                    if k == 1:
                        Z[(m, ib, im)] = (np.array(ze), np.array(zb))
    return Z


def burdens() -> dict:
    G = C.J("ref6_global_benchmark.json")["global_instantaneous_forcing"]
    A4 = C.J("block_a_calibrated.json")["A4"]
    import paper2_part1_record as p1
    P1 = p1.materials(); o = {}
    for m in MATS:
        irf = abs(G[m]["irf_net_per_tg"]); sM = A4["sigma_M_per_sounding_tg"][m]
        o[m] = dict(irf_per_tg_global_W_m2=G[m]["irf_net_per_tg"], sw_per_tg=G[m]["sw_per_tg"], I_per_tg=G[m]["I_top_per_tg"],
                    sw_over_irf_global=abs(G[m]["sw_per_tg"]) / irf, lw_over_irf_global=abs(G[m]["I_top_per_tg"]) / irf,
                    tau448_per_tg=A4["tau449_per_tg"][m], sigma_M_per_sounding_tg=sM, threshold_3sigma_tg=3 * sM,
                    part1_envelope_over_base=float(max(P1[m]["envelope"]) / P1[m]["base"]), part1_source=p1.source(),
                    rungs={})
        for name, f in RUNGS:
            bur = 1.0 if f is None else f / irf
            o[m]["rungs"][name] = dict(global_irf_W_m2=bur * irf, burden_tg=bur, tau448=bur * A4["tau449_per_tg"][m],
                                       partition_error_per_sounding_pct=sM / bur * 100, burden_over_3sigma_threshold=bur / (3 * sM),
                                       thin_layer_coefficients_under_noise_of_this_burden=bool(bur * irf >= THIN_LAYER_FLAG_W_M2 - 1e-9))
    return o


def pct(v, n_total=None):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return dict(n=int(v.size), median=float(np.median(v)), p90=float(np.percentile(v, 90)), max=float(v.max()), min=float(v.min()),
                n_within_10pct=int(np.sum(v <= TARGET_PCT)), fraction_within_10pct=float(np.mean(v <= TARGET_PCT)))


def run_material(m: str) -> None:
    from scipy.interpolate import RegularGridInterpolator
    pu = C.load("pu", "paper2_product_uncertainty.py"); mb = pu.mb; ea = pu.ea
    CH = pu.CH; ERRS = mb.ERR_LEVELS["sounding"]
    J = C.J
    M = J("srf_master_full.json"); A4 = J("block_a_calibrated.json")["A4"]; Bud = J("error_budget.json"); maps = J("srf_maps.json")
    blockA = C.load("blocka", "paper2_block_a_calibrated.py")
    P = np.load(OUT / "product_uncertainty_local_points.npz"); lat = P["lat"]; wl = np.cos(np.deg2rad(lat))
    bsel = [(lat >= lo) & (lat < hi) for lo, hi in BANDS]
    bmean = lambda y: np.array([np.sum(y[..., b] * wl[b], axis=-1) / wl[b].sum() for b in bsel])
    counts = orbit_counts(); Z = replay(counts)
    tab_s = ea.build_tables("sulfate"); tab_c = blockA.build_tables_range("sulfate", blockA.COARSE_RAD_RANGE_M, blockA.COARSE_N_RAD, "coarse")
    cal = blockA.two_component_spectrum(tab_s, tab_c, blockA.CAL_QUIET)
    s_b = np.array([ea.k_ext_at(cal, c) / ea.k_ext_at(cal, ea.ANCHOR_NM) for c in CH])
    ia_lat = np.array(maps["interannual_albedo_term"]["lat"]); ia = np.array(maps["interannual_albedo_term"]["srf_error_spectral"]) * 100
    ia_band = np.array([np.sum(np.interp(lat[b], ia_lat, ia) * wl[b]) / wl[b].sum() for b in bsel])
    alb_glob = Bud["combined"]["albedo_global"]["value"]; unmix = Bud["combined"]["unmix_residual_per_wm2"]["value"]
    T = np.load(OUT / "ref6_lw_monthly_terms.npz"); SC = np.load(OUT / "monitoring_target_scene.npz"); rc = C.r_cache()
    nbx = SC["n_box"]; km = list(SC["materials"]).index(m)
    BUR = burdens()[m]; tau_tg = BUR["tau448_per_tg"]; dtau_b = A4["dtau449_per_sounding"][m]; env_ratio = BUR["part1_envelope_over_base"]
    if PART1 == "v1":
        dtau_b = dtau_b * PART1_V1_THRESHOLDS_TG[m] / BUR["threshold_3sigma_tg"]

    tab = ea.build_tables(m)
    pts = [p for p in M["points"] if p["material"] == m]
    env_i = [i for i, p in enumerate(pts) if p["family"] == "envelope"]
    i_nom = next(i for i, p in enumerate(pts) if p["family"] == "coag" and p["N"] == 1.0 and abs(p["sigma"] - ea.NOMINAL_SIGMA) < 1e-9)
    Ksw = np.array([bmean(P[f"{m}|{p['rmed_nm']:.3f}|{p['sigma']:.3f}"]) for p in pts])                  # (state, band, month)
    phi = np.array([p["phi"] for p in pts]); S0 = -pts[i_nom]["srf_sw_glob"] / (pts[i_nom]["scene_part"] * pts[i_nom]["phi"])
    fam = mb._family(tab, C.FAM_RMED, C.FAM_SIGMA)
    rr = np.array(sorted({pts[i]["rmed_nm"] for i in env_i})); sg = np.array(sorted({pts[i]["sigma"] for i in env_i}))
    eidx = {(pts[i]["rmed_nm"], pts[i]["sigma"]): i for i in env_i}
    xy_f = np.stack([np.log(np.clip(fam["rmed"], rr[0], rr[-1])), np.clip(fam["sigma"], sg[0], sg[-1])], axis=1)
    S_fam = np.stack([fam["s"][c] for c in CH[1:]], axis=1)                                               # (member, 2)
    ka = np.array([p["k_ext_channels"]["448"] for p in pts])
    a_true = np.stack([np.array([p["k_ext_channels"][f"{c:.0f}"] for p in pts]) / ka for c in CH], axis=1)   # (state, 3)
    mo = lambda x: np.moveaxis(x[:, 1:], 1, 2)                                                            # (state, t, band) -> (state, band, month)
    I_t = mo(T[f"{m}|truth|I"]); I_f = mo(T[f"{m}|fam|I"])
    r_t = rc[f"{m}|truth"]; r_f = rc[f"{m}|fam"]
    is_coag = np.array([p["family"] == "coag" for p in pts]); Ncoag = np.array([p["N"] if p["N"] is not None else np.nan for p in pts])
    sig_st = np.array([p["sigma"] for p in pts]); rmed_st = np.array([p["rmed_nm"] for p in pts])
    sub = {"all": np.ones(len(pts), bool), "coagulation": is_coag, "envelope": ~is_coag,
           "coagulation_N_le_2": is_coag & (Ncoag <= 2.0), "coagulation_injected_width": is_coag & (np.abs(sig_st - ea.NOMINAL_SIGMA) < 1e-9),
           "injected_state": np.arange(len(pts)) == i_nom}
    narrow = (fam["rmed"] >= rmed_st[is_coag].min() - 1e-6) & (fam["rmed"] <= rmed_st[is_coag].max() + 1e-6) & (fam["sigma"] >= ea.NOMINAL_SIGMA - 0.03)
    sig1 = np.array([ERRS[c] for c in CH])
    # 448-nm extinction per unit mass of every state over that of the injected size distribution (for the forcing of a state at a fixed mass)
    _sp = [ea.psd_spectra(tab, p["rmed_nm"], p["sigma"]) for p in pts]
    kmass = np.array([ea.k_ext_at(sp_, ea.ANCHOR_NM) / sp_["v_per_n"] for sp_ in _sp]); kmass = kmass / kmass[i_nom]
    COAG = PRIOR == "coagulation"
    PM = narrow if COAG else None; PS = is_coag if COAG else None
    subsets = [sn for sn in SUBSETS if not (COAG and sn == "envelope")]

    def retrieve(ze, zb, N, sb, eps_on=1.0, part_on=1.0, kernel_partition=False, fam_mask=None):
        """Posterior weights (state, draw, member) and amplitude (state, draw) of the published estimator."""
        errs = {ch: e / np.sqrt(N) for ch, e in ERRS.items()}
        Cm = mb._cov(CH, errs); sig = sig1 / np.sqrt(N)
        a_obs = np.clip(a_true[:, None, :] * (1 + ze * sig[None, None, :] * eps_on) + (zb * sb * part_on)[..., None] * s_b[None, None, :], 1e-6, None)
        amp = a_obs[..., 0] / a_true[:, None, 0]; s_obs = np.log(a_obs[..., 1:] / a_obs[..., :1])
        d0 = S_fam[None, None, :, 0] - s_obs[..., 0:1]; d1 = S_fam[None, None, :, 1] - s_obs[..., 1:2]
        if kernel_partition:
            g = s_b[None, None, 1:] / a_obs[..., 1:] - s_b[0] / a_obs[..., :1]                            # d(colour)/d(partition error), (state, draw, 2)
            c00 = Cm[0, 0] + sb ** 2 * g[..., 0] ** 2; c11 = Cm[1, 1] + sb ** 2 * g[..., 1] ** 2; c01 = Cm[0, 1] + sb ** 2 * g[..., 0] * g[..., 1]
            det = c00 * c11 - c01 ** 2
            chi2 = (c11 / det)[..., None] * d0 ** 2 - 2 * (c01 / det)[..., None] * d0 * d1 + (c00 / det)[..., None] * d1 ** 2
        else:
            Ci = np.linalg.inv(Cm)
            chi2 = Ci[0, 0] * d0 ** 2 + 2 * Ci[0, 1] * d0 * d1 + Ci[1, 1] * d1 ** 2
        if fam_mask is None:
            fam_mask = PM
        if fam_mask is not None:
            chi2 = np.where(fam_mask[None, None, :], chi2, np.inf)
        w = np.exp(-0.5 * (chi2 - chi2.min(axis=2, keepdims=True))); w /= w.sum(axis=2, keepdims=True)
        return w, amp

    def cellstats(mu, q, den, sel=None):
        """mu, q: per-state mean and mean square of the absolute error (state, ...); statistics in per cent of den."""
        if PS is not None:
            sel = PS if sel is None else (sel & PS)
        if sel is not None:
            mu, q = mu[sel], q[sel]
        bias = mu.mean(axis=0); rms2 = q.mean(axis=0); var = np.clip(rms2 - bias ** 2, 0.0, None)
        return dict(bias=bias / den * 100, std=np.sqrt(var) / den * 100, rms=np.sqrt(rms2) / den * 100,
                    std_between_states=mu.std(axis=0) / den * 100, std_noise_within_state=np.sqrt(np.clip((q - mu ** 2).mean(axis=0), 0.0, None)) / den * 100)

    def with_scene(st, sc_abs, den):
        std_t = np.hypot(st["std"], sc_abs / den * 100)
        return dict(scene_term=sc_abs / den * 100, std_total=std_t, rms_total=np.hypot(std_t, st["bias"]))

    fl = lambda d: {k: (float(v) if np.ndim(v) == 0 else np.asarray(v).tolist()) for k, v in d.items()}
    cells = {}; box_arrays = {}
    box_keys = [f"{rn}|{rec}|{k}" for rn, _ in RUNGS for rec in ("climatology_box", "radiometry_published", "radiometry_assumed_accuracy") for k in ("rms_total", "std_total")]
    nmax = int(nbx.max())
    for k in box_keys + [f"{rn}|{k}" for rn, _ in RUNGS for k in ("bias", "std")] + ["den_per_tau", "sw_nominal_per_tau", "noise_free|bias", "noise_free|std"]:
        box_arrays[k] = np.full((4, len(BANDS), nmax), np.nan)

    for ib, bn in enumerate(BAND_NAMES):
        for im, mn in enumerate(MONTH_NAMES):
            N = int(counts[ib, MONTHS[im]]); nb = int(nbx[ib])
            t_sw = Ksw[:, ib, im]
            sc_t = t_sw / (-S0 * phi)
            grid = np.array([[sc_t[eidx[(a, b)]] for b in sg] for a in rr])
            itp = RegularGridInterpolator((np.log(rr), sg), grid, bounds_error=False, fill_value=None)
            f_sw = -S0 * fam["q"] * itp(xy_f)
            t_I = I_t[:, ib, im]; f_I = I_f[:, ib, im]
            dK = (SC["KUP_box"][im, ib, :nb] - SC["KUP_band"][im, ib][None, :]).astype(float)               # (box, lam_c)
            dI_t = r_t @ dK.T; dI_f = r_f @ dK.T                                                             # (state, box), (member, box)
            Rb = SC["R_box"][im, ib, :nb]
            den_band = abs(t_sw[i_nom] + t_I[i_nom]); sw_nom = abs(t_sw[i_nom])
            den_box = np.abs(t_sw[i_nom] * Rb + t_I[i_nom] + dI_t[i_nom])
            # scene terms, absolute per unit optical depth
            S_alb = float(SC["S_band"][im, ib]); sol_b = SC["sol_box"][im, ib, :nb]; olr_b = SC["olr_box"][im, ib, :nb]
            sc_band = dict(
                climatology_published=np.hypot(alb_glob, ia_band[ib]) / 100 * sw_nom,
                radiometry_published=np.hypot(alb_glob, unmix) / 100 * sw_nom,
                climatology_band=np.sqrt((alb_glob / 100 * sw_nom) ** 2 + (S_alb * SC["sigA_band"][im, ib] * sw_nom) ** 2 + SC["sigI_band"][im, km, ib] ** 2),
                radiometry_assumed_accuracy=np.sqrt((np.hypot(alb_glob, unmix) / 100 * sw_nom) ** 2 + (S_alb * SIGMA_F_SW_W_M2 / np.nanmean(sol_b) * sw_nom) ** 2
                                                    + (SIGMA_F_LW_W_M2 / SC["olr_band"][im, ib] * SC["Iup_band"][im, km, ib]) ** 2))
            swb = sw_nom * np.abs(Rb)
            sc_box = dict(
                climatology_box=np.sqrt((alb_glob / 100 * swb) ** 2 + (S_alb * SC["sigA_box"][im, ib, :nb] * swb) ** 2 + SC["sigI_box"][im, km, ib, :nb] ** 2),
                radiometry_published=np.hypot(alb_glob, unmix) / 100 * swb,
                radiometry_assumed_accuracy=np.sqrt((np.hypot(alb_glob, unmix) / 100 * swb) ** 2 + (S_alb * SIGMA_F_SW_W_M2 / sol_b * swb) ** 2
                                                    + (SIGMA_F_LW_W_M2 / olr_b * SC["Iup_box"][im, km, ib, :nb]) ** 2))
            _ps = PS if PS is not None else np.ones(len(pts), bool)
            c = dict(n_soundings=N, n_boxes=nb, soundings_expected_per_box=N / nb, probability_box_without_sounding=float(np.exp(-N / nb)),
                     K_irf_states=(t_sw + t_I)[_ps].tolist(),
                     K_sw_nominal=float(t_sw[i_nom]), K_I_nominal=float(t_I[i_nom]), K_irf_nominal=float(t_sw[i_nom] + t_I[i_nom]),
                     sw_over_irf_nominal=float(sw_nom / den_band), n_states_net_warming=int(np.sum((t_sw + t_I >= 0) if PS is None else (t_sw + t_I >= 0)[PS])),
                     scene_terms_pct_of_irf={k: float(v / den_band * 100) for k, v in sc_band.items()},
                     scene_term_components_pct_of_irf=dict(
                         albedo_global=float(alb_glob / 100 * sw_nom / den_band * 100), interannual_albedo_record=float(ia_band[ib] / 100 * sw_nom / den_band * 100),
                         interannual_albedo_band=float(S_alb * SC["sigA_band"][im, ib] * sw_nom / den_band * 100),
                         interannual_longwave_band=float(SC["sigI_band"][im, km, ib] / den_band * 100),
                         radiometric_sw_per_W_m2=float(S_alb / np.nanmean(sol_b) * sw_nom / den_band * 100),
                         radiometric_lw_per_W_m2=float(SC["Iup_band"][im, km, ib] / SC["olr_band"][im, ib] / den_band * 100)),
                     box=dict(nominal_irf_over_band=pct(den_box / den_band) | dict(rule="|nominal IRF of the box| over that of the band (not a percentage; the 10 % counts are void)"),
                              n_boxes_nominal_irf_below_quarter_of_band=int(np.sum(den_box < 0.25 * den_band)),
                              n_boxes_nominal_warming=int(np.sum(t_sw[i_nom] * Rb + t_I[i_nom] + dI_t[i_nom] >= 0)),
                              scene_terms_pct_of_irf={k: pct(v / den_box * 100) for k, v in sc_box.items()}))
            box_arrays["den_per_tau"][im, ib, :nb] = den_box; box_arrays["sw_nominal_per_tau"][im, ib, :nb] = swb
            if N == 0:
                c["no_product"] = True; cells[f"{bn} {mn}"] = c; continue
            ze, zb = Z[(m, ib, im)]
            G = np.concatenate([f_sw[:, None], f_I[:, None], dI_f], axis=1)                                   # (member, 2 + box)
            Tm = np.concatenate([t_sw[:, None], t_I[:, None], dI_t], axis=1)                                   # (state, 2 + box)

            def errors(w, amp):
                return np.einsum("snf,fq->snq", w, G) * amp[..., None] - Tm[:, None, :]                       # (state, draw, 2 + box)

            def band_record(E, amp=None, sel_states=None):
                e = E[..., 0] + E[..., 1]
                st = cellstats(e.mean(axis=1), (e ** 2).mean(axis=1), den_band, sel_states)
                o = fl(st)
                for rec, sc in sc_band.items():
                    o[rec] = fl(with_scene(st, sc, den_band))
                return o, e

            def box_record(E):
                e = E[..., 0:1] * Rb[None, None, :] + E[..., 1:2] + E[..., 2:]                                # (state, draw, box)
                st = cellstats(e.mean(axis=1), (e ** 2).mean(axis=1), den_box)
                return st, {rec: with_scene(st, sc, den_box) for rec, sc in sc_box.items()}

            c["rungs"] = {}
            # ---- runs independent of the burden
            w, amp = retrieve(ze, zb, N, 0.0)
            c["no_partition_noise"], _ = band_record(errors(w, amp))
            w, amp = retrieve(ze[:, :1] * 0.0, zb[:, :1] * 0.0, N, 0.0)
            E = errors(w, amp); c["noise_free"], _ = band_record(E)
            st_b, _ = box_record(E)
            box_arrays["noise_free|bias"][im, ib, :nb] = st_b["bias"]; box_arrays["noise_free|std"][im, ib, :nb] = st_b["std"]
            for rn, _f in RUNGS:
                bur = BUR["rungs"][rn]["burden_tg"]; sb = (dtau_b / np.sqrt(N)) / (bur * tau_tg)
                q = dict(partition_amplitude_sigma_pct=float(sb * 100))
                w, amp = retrieve(ze, zb, N, sb); E = errors(w, amp)
                q["full"], e = band_record(E)
                # per state (referee report 7, comment 1): the root-mean-square error of each state over the noise, absolute per unit
                # 448-nm optical depth; the scene term of the cell with radiometry (absolute, the nominal state's)
                q["per_state"] = dict(rms_abs=np.sqrt((e ** 2).mean(axis=1))[_ps].tolist(), bias_abs=e.mean(axis=1)[_ps].tolist(),
                                      scene_radiometry_abs=float(sc_band["radiometry_published"]), den_band=float(den_band))
                # subsets of the assumed particle states (the estimator is unchanged)
                mu, ms = e.mean(axis=1), (e ** 2).mean(axis=1)
                q["full"]["by_state_subset"] = {}
                for sn in subsets:
                    st = cellstats(mu, ms, den_band, sub[sn])
                    q["full"]["by_state_subset"][sn] = fl(st) | {rec: fl(with_scene(st, sc_band[rec], den_band)) for rec in ("climatology_published", "radiometry_published")}
                # shortwave and longwave parts of the error, and the amplitude alone (state known)
                es, el = E[..., 0], E[..., 1]; ea_ = (amp - 1) * (t_sw + t_I)[:, None]; amp_d = amp
                if PS is not None:
                    es, el, ea_, amp_d = es[PS], el[PS], ea_[PS], amp[PS]
                q["full"]["decomposition"] = dict(
                    sw_error_rms_pct_of_irf=float(np.sqrt(np.mean(es ** 2)) / den_band * 100), lw_error_rms_pct_of_irf=float(np.sqrt(np.mean(el ** 2)) / den_band * 100),
                    sw_error_rms_pct_of_sw=float(np.sqrt(np.mean(es ** 2)) / sw_nom * 100), sw_error_bias_pct_of_sw=float(np.mean(es) / sw_nom * 100),
                    correlation_sw_lw_errors=float(np.corrcoef(es.ravel(), el.ravel())[0, 1]),
                    amplitude_alone_rms_pct_of_irf=float(np.sqrt(np.mean(ea_ ** 2)) / den_band * 100),
                    amplitude_sigma_pct=float((amp_d - 1).std() * 100))
                st_b, tot_b = box_record(E)
                box_arrays[f"{rn}|bias"][im, ib, :nb] = st_b["bias"]; box_arrays[f"{rn}|std"][im, ib, :nb] = st_b["std"]
                for rec, t in tot_b.items():
                    for k in ("rms_total", "std_total"):
                        box_arrays[f"{rn}|{rec}|{k}"][im, ib, :nb] = t[k]
                q["box"] = dict(bias=pct(np.abs(st_b["bias"])), std=pct(st_b["std"]), rms=pct(st_b["rms"]),
                                **{rec: dict(rms_total=pct(t["rms_total"]), std_total=pct(t["std_total"])) for rec, t in tot_b.items()})
                w, amp = retrieve(ze, zb, N, sb, eps_on=0.0); q["no_channel_noise"], _ = band_record(errors(w, amp))
                w, amp = retrieve(ze, zb, N, sb * env_ratio); q["partition_envelope"], _ = band_record(errors(w, amp))
                w, amp = retrieve(ze, zb, N, sb, kernel_partition=True); q["kernel_incl_partition"], _ = band_record(errors(w, amp))
                w, amp = retrieve(ze, zb, N, sb, fam_mask=narrow)
                e = errors(w, amp); e = e[..., 0] + e[..., 1]
                st = cellstats(e.mean(axis=1), (e ** 2).mean(axis=1), den_band, is_coag)
                q["narrow_prior"] = fl(st) | {rec: fl(with_scene(st, sc, den_band)) for rec, sc in sc_band.items()}
                Nb = N / nb
                w, amp = retrieve(ze, zb, Nb, (dtau_b / np.sqrt(Nb)) / (bur * tau_tg)); q["no_zonal_uniformity"], _ = band_record(errors(w, amp))
                q["no_zonal_uniformity"]["partition_amplitude_sigma_pct"] = float((dtau_b / np.sqrt(Nb)) / (bur * tau_tg) * 100)
                c["rungs"][rn] = q
            cells[f"{bn} {mn}"] = c
        print(f"{m} band {bn} done", flush=True)

    _ps = PS if PS is not None else np.ones(len(pts), bool)
    rec = dict(burden=BUR, mass_extinction_448_over_injected=kmass[_ps].tolist(), states=[dict(N=p["N"], sigma=p["sigma"], rmed_nm=p["rmed_nm"], family=p["family"]) for p, k in zip(pts, _ps) if k],
               part1=PART1, n_family_members_narrow_prior=int(narrow.sum()), n_states_by_subset={k: int((v & is_coag).sum() if COAG else v.sum()) for k, v in sub.items() if k in subsets},
               prior=PRIOR, cells=cells)
    json.dump(rec, open(OUT / f"monitoring_target{SFX()}_part_{m}.json", "w"), default=float)
    np.savez_compressed(OUT / f"monitoring_target{SFX()}_part_{m}.npz", **box_arrays)
    print("wrote part", m)


# ----------------------------------------------------------------------------------------------------------------------
def merge() -> None:
    SC = np.load(OUT / "monitoring_target_scene.npz"); nbx = SC["n_box"]
    counts = orbit_counts()
    R = dict(note=__doc__.split("Outputs:")[0].strip(), seed=SEED, n_mc=N_MC, months=MONTH_NAMES, bands=BAND_NAMES, target_pct=TARGET_PCT,
             variants=VARIANTS, state_subsets=SUBSETS,
             assumed_radiometric_accuracy_W_m2=dict(shortwave=SIGMA_F_SW_W_M2, longwave=SIGMA_F_LW_W_M2,
                                                     status="ASSUMED in this study (nominal regional monthly accuracy of a broadband radiometer record); not from the paper's records"),
             statistics="per cell, per cent of |nominal instantaneous forcing of the cell|: bias, std (over the 63 states and the noise), rms, "
                        "std_total = hypot(std, scene term), rms_total = hypot(std_total, bias); over cells: median, 90th percentile, maximum, and the "
                        "number and fraction of cells with rms_total <= 10",
             scene=C.J("monitoring_target_scene.json"), materials={})
    # sounding counts
    occ4 = counts[:, MONTHS]
    per_box = counts / nbx[:, None]
    R["soundings"] = dict(
        rule="ISS-like orbit of Part 1, one year; per 10-degree band and calendar month; per box = the band count over the number of 1000-km boxes "
             "of the band (the longitude of the soundings is not in the orbit record; uniform in longitude over a month is assumed)",
        per_band_month_four_months=occ4.tolist(), per_band_month_all_twelve=counts.tolist(), n_boxes_per_band=nbx.tolist(),
        band_month_four_months=dict(median=float(np.median(occ4)), min=int(occ4.min()), max=int(occ4.max()), empty=int(np.sum(occ4 == 0)), n=int(occ4.size)),
        band_month_twelve_months=dict(median=float(np.median(counts)), min=int(counts.min()), max=int(counts.max()), empty=int(np.sum(counts == 0)), n=int(counts.size)),
        per_box_month_four_months=dict(median=float(np.median(per_box[:, MONTHS])), min=float(per_box[:, MONTHS].min()), max=float(per_box[:, MONTHS].max()),
                                       fraction_of_band_months_below_one=float(np.mean(per_box[:, MONTHS] < 1.0))),
        per_box_month_twelve_months=dict(median=float(np.median(per_box)), p10=float(np.percentile(per_box, 10)), p90=float(np.percentile(per_box, 90)),
                                         fraction_of_band_months_below_one=float(np.mean(per_box < 1.0)),
                                         expected_fraction_of_box_months_without_sounding=float(np.sum(np.exp(-per_box) * nbx[:, None]) / (nbx.sum() * 12))),
        expected_fraction_of_box_months_without_sounding_four_months=float(np.sum(np.exp(-per_box[:, MONTHS]) * nbx[:, None]) / (nbx.sum() * 4)))
    boxes_out = {}
    REF = C.J("ref6_lw_monthly_seed51.json") if (OUT / "ref6_lw_monthly_seed51.json").exists() and PRIOR == "wide" else None
    subsets = [sn for sn in SUBSETS if not (PRIOR == "coagulation" and sn == "envelope")]
    R["state_subsets"] = subsets
    R["part1_thresholds"] = dict(name=PART1, v1_three_sigma_tg=PART1_V1_THRESHOLDS_TG, rule="adopted: the bundled Part-1 record; v1: only the single-sounding three-sigma mass thresholds replaced by those of arXiv 2612.08761v1, Table L1")
    ideal = lambda cnt: float(np.sum(np.clip(nbx[:, None] - cnt, 0, None)) / (nbx.sum() * cnt.shape[1]))
    R["soundings"]["least_fraction_of_box_months_without_sounding"] = dict(rule="one sounding per box at most until every box of the band-month has one (ideal allocation): sum of max(n_box - N, 0) over the band-months, over the box-months",
                                                                            four_months=ideal(counts[:, MONTHS]), twelve_months=ideal(counts))
    R["prior"] = dict(name=PRIOR, rule="wide: the 63 states (36 coagulation, 27 envelope) and the full reference family; coagulation: the 36 coagulation "
                                       "states and, in every variant, the reference family restricted to the median radii of the sequence and the widths 1.31-1.60")
    table = []
    for m in MATS:
        part = json.load(open(OUT / f"monitoring_target{SFX()}_part_{m}.json")); BA = np.load(OUT / f"monitoring_target{SFX()}_part_{m}.npz")
        cells = part["cells"]; live = {k: c for k, c in cells.items() if not c.get("no_product")}
        live_mask = np.array([[not cells[f"{bn} {mn}"].get("no_product", False) for bn in BAND_NAMES] for mn in MONTH_NAMES])   # (month, band)
        for k in BA.files:
            boxes_out[f"{m}|{k}"] = BA[k]
        Rm = dict(burden=part["burden"], n_cells_with_product=len(live), n_cells=len(cells),
                  n_boxes_with_product=int(np.sum(live_mask * nbx[None, :])), n_box_months=int(nbx.sum() * 4),
                  n_states_by_subset=part["n_states_by_subset"], n_family_members_narrow_prior=part["n_family_members_narrow_prior"])
        # ---- reproduction of the published 1-Tg record
        if REF is not None:
            dif = {k: 0.0 for k in ("bias", "std", "rms", "climatology_std_total", "climatology_rms_total", "radiometry_std_total", "radiometry_rms_total")}
            for k, c in live.items():
                a = c["rungs"]["at_1tg"]["full"]; b = REF["materials"][m]["cells"][k]["at_1tg"]["irf/irf"]["pct_own"]
                for s in ("bias", "std", "rms"):
                    dif[s] = max(dif[s], abs(a[s] - b[s]))
                for s in ("std_total", "rms_total"):
                    dif["climatology_" + s] = max(dif["climatology_" + s], abs(a["climatology_published"][s] - b["climatology_only"][s]))
                    dif["radiometry_" + s] = max(dif["radiometry_" + s], abs(a["radiometry_published"][s] - b["with_concurrent_radiometry"][s]))
            d0 = REF["materials"][m]["domain"]["at_1tg"]["irf/irf"]["pct_own"]
            med = lambda rec, s: float(np.median([c["rungs"]["at_1tg"]["full"][rec][s] for c in live.values()]))
            Rm["reproduction_of_ref6_lw_monthly_seed51"] = dict(
                rule="zonal band, 1 Tg, 'full' of this run against 'irf/irf' pct_own of ref6_lw_monthly_seed51.json over the occupied cells: largest "
                     "absolute difference in percentage points; and the medians over cells of std_total of both",
                max_abs_difference_pct_points=dif,
                median_std_total=dict(climatology=dict(here=med("climatology_published", "std_total"), record=d0["climatology_only"]["std_total"]["median"]),
                                      radiometry=dict(here=med("radiometry_published", "std_total"), record=d0["with_concurrent_radiometry"]["std_total"]["median"])),
                median_rms_total=dict(climatology=dict(here=med("climatology_published", "rms_total"), record=d0["climatology_only"]["rms_total"]["median"]),
                                      radiometry=dict(here=med("radiometry_published", "rms_total"), record=d0["with_concurrent_radiometry"]["rms_total"]["median"])))
        # ---- zonal bands
        zon = {}
        band_recs = ("climatology_published", "climatology_band", "radiometry_published", "radiometry_assumed_accuracy")
        for rn, _ in RUNGS:
            zr = {}
            for var in ("full", "no_channel_noise", "partition_envelope", "kernel_incl_partition", "narrow_prior", "no_zonal_uniformity"):
                g = lambda f: np.array([f(c["rungs"][rn][var]) for c in live.values()])
                o = dict(bias=pct(np.abs(g(lambda r: r["bias"]))) | dict(signed_median=float(np.median(g(lambda r: r["bias"])))),
                         std=pct(g(lambda r: r["std"])), rms=pct(g(lambda r: r["rms"])),
                         std_between_states=pct(g(lambda r: r["std_between_states"])), std_noise_within_state=pct(g(lambda r: r["std_noise_within_state"])))
                for rec in band_recs:
                    v = g(lambda r: r[rec]["rms_total"])
                    o[rec] = dict(rms_total=pct(v), std_total=pct(g(lambda r: r[rec]["std_total"])),
                                  cells_exceeding_10pct={k: round(float(x), 2) for k, x in zip(live, v) if x > TARGET_PCT})
                zr[var] = o
            zr["full"]["by_state_subset"] = {
                sn: {rec: pct([c["rungs"][rn]["full"]["by_state_subset"][sn][rec]["rms_total"] for c in live.values()]) for rec in ("climatology_published", "radiometry_published")}
                    | dict(rms=pct([c["rungs"][rn]["full"]["by_state_subset"][sn]["rms"] for c in live.values()]),
                           bias_signed_median=float(np.median([c["rungs"][rn]["full"]["by_state_subset"][sn]["bias"] for c in live.values()])))
                for sn in subsets}
            zr["full"]["decomposition_median_over_cells"] = {k: float(np.median([c["rungs"][rn]["full"]["decomposition"][k] for c in live.values()]))
                                                             for k in next(iter(live.values()))["rungs"][rn]["full"]["decomposition"]}
            zr["partition_amplitude_sigma_pct"] = pct([c["rungs"][rn]["partition_amplitude_sigma_pct"] for c in live.values()])
            # by band: the four months
            zr["by_band"] = {bn: {mn: (None if cells[f"{bn} {mn}"].get("no_product") else
                                       dict(n_soundings=cells[f"{bn} {mn}"]["n_soundings"],
                                            bias=cells[f"{bn} {mn}"]["rungs"][rn]["full"]["bias"], std=cells[f"{bn} {mn}"]["rungs"][rn]["full"]["std"],
                                            **{rec: cells[f"{bn} {mn}"]["rungs"][rn]["full"][rec]["rms_total"] for rec in band_recs}))
                                  for mn in MONTH_NAMES} for bn in BAND_NAMES}
            zon[rn] = zr
        for var in ("no_partition_noise", "noise_free"):
            g = lambda f: np.array([f(c[var]) for c in live.values()])
            zon[var] = dict(bias=pct(np.abs(g(lambda r: r["bias"]))) | dict(signed_median=float(np.median(g(lambda r: r["bias"])))),
                            std=pct(g(lambda r: r["std"])), rms=pct(g(lambda r: r["rms"])),
                            **{rec: dict(rms_total=pct(g(lambda r: r[rec]["rms_total"]))) for rec in band_recs})
        zon["sw_over_irf_nominal"] = pct([c["sw_over_irf_nominal"] for c in live.values()]) | dict(rule="|SW| / |IRF| of the injected size distribution in the cell (not a percentage; the 10 % counts are void)")
        zon["scene_terms_pct_of_irf"] = {rec: pct([c["scene_terms_pct_of_irf"][rec] for c in live.values()]) for rec in band_recs}
        zon["scene_term_components_pct_of_irf"] = {k: pct([c["scene_term_components_pct_of_irf"][k] for c in live.values()])
                                                   for k in next(iter(live.values()))["scene_term_components_pct_of_irf"]}
        zon["cells_with_a_state_of_net_warming"] = [k for k, c in live.items() if c["n_states_net_warming"] > 0]
        # ---- state-resolved statistics (referee report 7, comments 1 and 2)
        km = np.array(part["mass_extinction_448_over_injected"]); tau_tg = part["burden"]["tau448_per_tg"]
        wc = {k: np.cos(np.deg2rad(BANDS[BAND_NAMES.index(k.split()[0])][0] + 5.0)) for k in cells}
        Kg = sum(wc[k] * np.array(c["K_irf_states"]) for k, c in cells.items()) / sum(wc.values())        # (state,) mean over the 48 cells, W m-2 per unit optical depth
        sr = {}
        for rn, _ in RUNGS:
            bur = part["burden"]["rungs"][rn]["burden_tg"]; o = {}
            any10 = []; rel = []; rel25 = []; p90 = []; mx = []; abs_med = []; abs_max = []; n_excl = 0; worst = None
            for k, c in live.items():
                ps = c["rungs"][rn]["per_state"]; r = np.hypot(np.array(ps["rms_abs"]), ps["scene_radiometry_abs"]); den = ps["den_band"]
                mag = np.abs(np.array(c["K_irf_states"])); nom_pct = r / den * 100
                any10.append(bool(np.any(nom_pct > TARGET_PCT))); p90.append(np.percentile(nom_pct, 90)); mx.append(nom_pct.max())
                rel.append(np.sqrt(np.mean((r / mag) ** 2)) * 100)
                keep = mag >= 0.25 * den; n_excl += int(np.sum(~keep)); rel25.append(np.sqrt(np.mean((r[keep] / mag[keep]) ** 2)) * 100)
                a = r * bur * tau_tg * 1e3; abs_med.append(np.median(a)); abs_max.append(a.max())         # mW m-2 at the burden of the row, fixed optical depth
                j = int(np.argmax(nom_pct))
                if worst is None or nom_pct[j] > worst["rms_pct_of_nominal"]:
                    worst = dict(cell=k, state=part["states"][j], rms_pct_of_nominal=float(nom_pct[j]), rms_mW_m2=float(a[j]),
                                 forcing_of_state_mW_m2=float(c["K_irf_states"][j] * bur * tau_tg * 1e3), forcing_nominal_mW_m2=float(-den * bur * tau_tg * 1e3))
            o = dict(rule="per state: hypot(rms over the noise, scene term with radiometry); nominal = over |nominal IRF of the cell| (the denominator of the table); "
                          "state-relative = each state over its own |IRF| before pooling; absolute = mW m-2 at the burden of the row and the optical depth of the injected size distribution",
                     n_cells_with_a_state_above_10pct_nominal=int(np.sum(any10)), n_cells=len(any10),
                     state_p90_pct_of_nominal=pct(p90), state_max_pct_of_nominal=pct(mx),
                     pooled_state_relative=pct(rel), pooled_state_relative_excluding_states_below_quarter_of_nominal=pct(rel25) | dict(n_state_cell_pairs_excluded=n_excl, n_state_cell_pairs=int(len(any10) * len(km))),
                     abs_rms_mW_m2_state_median=pct(abs_med), abs_rms_mW_m2_state_max=pct(abs_max), worst_state_cell=worst,
                     global_forcing_of_states_W_m2=dict(
                         rule="mean over the 48 cells (cosine of latitude) of SW + I of each state times the optical depth: at the optical depth of the row (fixed 448-nm optical depth, as the experiment) and at the mass of the row (optical depth scaled by the mass extinction of the state)",
                         fixed_optical_depth=[float(np.min(-Kg) * bur * tau_tg), float(np.max(-Kg) * bur * tau_tg)],
                         fixed_mass=[float(np.min(-Kg * km) * bur * tau_tg), float(np.max(-Kg * km) * bur * tau_tg)],
                         nominal=float(-Kg[[i for i, s_ in enumerate(part["states"]) if s_["family"] == "coag" and s_["N"] == 1.0 and abs(s_["sigma"] - 1.31) < 1e-9][0]] * bur * tau_tg)))
            sr[rn] = o
        zon["state_resolved"] = sr
        Rm["zonal_band"] = zon
        # ---- boxes
        box = {}; box_recs = ("climatology_box", "radiometry_published", "radiometry_assumed_accuracy")
        G = C.J("ref6_global_benchmark.json")["global_instantaneous_forcing"][m]
        den_glob = abs(G["irf_net_per_tg"]) / part["burden"]["tau448_per_tg"]                                  # |global IRF| per unit optical depth
        den = BA["den_per_tau"]; lm = live_mask[:, :, None] & np.isfinite(den)
        for rn, _ in RUNGS:
            br = {}
            for rec in box_recs:
                v = BA[f"{rn}|{rec}|rms_total"]
                o = dict(rms_total=pct(v[lm]), std_total=pct(BA[f"{rn}|{rec}|std_total"][lm]),
                         rms_total_pct_of_global_mean_irf=pct((v * den / den_glob)[lm]),
                         by_band={bn: pct(v[:, ib][lm[:, ib]]) for ib, bn in enumerate(BAND_NAMES)},
                         by_month={mn: pct(v[im][lm[im]]) for im, mn in enumerate(MONTH_NAMES)},
                         by_band_month={f"{bn} {mn}": (pct(v[im, ib][lm[im, ib]]) if lm[im, ib].any() else None) for ib, bn in enumerate(BAND_NAMES) for im, mn in enumerate(MONTH_NAMES)})
                br[rec] = o
            br["bias"] = pct(np.abs(BA[f"{rn}|bias"][lm])); br["std"] = pct(BA[f"{rn}|std"][lm])
            box[rn] = br
        box["noise_free"] = dict(bias=pct(np.abs(BA["noise_free|bias"][lm])), std=pct(BA["noise_free|std"][lm]),
                                 rms=pct(np.hypot(BA["noise_free|bias"], BA["noise_free|std"])[lm]))
        box["nominal_irf_over_global_mean"] = pct((den / den_glob)[lm]) | dict(
            rule="|nominal IRF of the box| per unit optical depth over the global annual value of the record (not a percentage; the 10 % counts are void)",
            n_boxes_below_half=int(np.sum((den / den_glob)[lm] < 0.5)), n_boxes_below_quarter=int(np.sum((den / den_glob)[lm] < 0.25)))
        box["scene_terms_pct_of_irf"] = {rec: {s: float(np.median([c["box"]["scene_terms_pct_of_irf"][rec][s] for c in live.values()])) for s in ("median", "p90", "max")}
                                         | dict(rule="median over the band-months of the median, 90th percentile and maximum over the boxes of a band-month") for rec in box_recs}
        Rm["boxes_1000km"] = box
        R["materials"][m] = Rm
        for rn, _ in RUNGS:
            z = zon[rn]["full"]; b = box[rn]; bu = part["burden"]["rungs"][rn]
            row = dict(material=m, rung=rn, global_irf_W_m2=bu["global_irf_W_m2"], burden_tg=bu["burden_tg"], thin_layer_flag=bu["thin_layer_coefficients_under_noise_of_this_burden"])
            for lab, src in (("zonal_climatology_published", z["climatology_published"]["rms_total"]), ("zonal_climatology_band", z["climatology_band"]["rms_total"]),
                             ("zonal_radiometry", z["radiometry_published"]["rms_total"]), ("zonal_radiometry_assumed_accuracy", z["radiometry_assumed_accuracy"]["rms_total"]),
                             ("box_climatology", b["climatology_box"]["rms_total"]), ("box_radiometry", b["radiometry_published"]["rms_total"]),
                             ("box_radiometry_assumed_accuracy", b["radiometry_assumed_accuracy"]["rms_total"])):
                row[lab] = dict(median=src["median"], p90=src["p90"], max=src["max"], n_within_10pct=src["n_within_10pct"], n=src["n"])
            table.append(row)
    # Monte-Carlo error of the cell statistics: the two seeds of the published experiment (records), same configuration
    try:
        A, B2 = C.J("ref6_lw_monthly_seed51.json"), C.J("ref6_lw_monthly_seed113.json"); mc = {}
        for m in MATS:
            d = [abs(ca["at_1tg"]["irf/irf"]["pct_own"]["with_concurrent_radiometry"]["rms_total"] - B2["materials"][m]["cells"][k]["at_1tg"]["irf/irf"]["pct_own"]["with_concurrent_radiometry"]["rms_total"])
                 for k, ca in A["materials"][m]["cells"].items() if not ca.get("no_product")]
            mc[m] = dict(median_abs_difference_pct_points=float(np.median(d)), max_abs_difference_pct_points=float(np.max(d)))
        R["monte_carlo_error"] = dict(rule="difference between seeds 51 and 113 of ref6_lw_monthly (200 draws per state, 'irf/irf', 1 Tg, radiometry rms_total per cell, "
                                           "per cent of the nominal IRF): the Monte-Carlo error of one cell of this record", **mc)
    except Exception as e:                                    # the second seed is optional
        R["monte_carlo_error"] = dict(not_available=repr(e))
    if (OUT / "monitoring_target_boxcheck.json").exists():
        bc = C.J("monitoring_target_boxcheck.json")
        R["box_separability_check"] = dict(rule=bc["note"], sample_bands=bc["sample_bands"], sample_months=bc["sample_months"],
                                           states={k: dict(rmed_nm=v["rmed_nm"], sigma=v["sigma"], **v["box_ratio_against_injected_silica_pct"],
                                                           against_cached_map=v["box_ratio_against_cached_map_pct"]) for k, v in bc["states"].items()})
    R["summary_table"] = dict(rule="rms_total in per cent of the nominal IRF of the cell; median, 90th percentile and maximum over the occupied cells "
                                   "(zonal: band-months; box: box-months) and the number within 10 %", rows=table)
    R["terms_outside_the_experiment"] = outside(R)
    R["config"] = __import__("paper2_config").record_meta()
    json.dump(R, open(OUT / f"monitoring_target{SFX()}.json", "w"), indent=1, default=float)
    np.savez_compressed(OUT / f"monitoring_target{SFX()}_boxes.npz", n_box=nbx, **boxes_out)
    print("wrote", OUT / f"monitoring_target{SFX()}.json")
    f = lambda d: f"{d['median']:5.1f}/{d['p90']:5.1f}/{d['max']:6.1f} {d['n_within_10pct']:4d}/{d['n']:<4d}"
    for m in MATS:
        rp = R["materials"][m].get("reproduction_of_ref6_lw_monthly_seed51")
        if rp:
            print(m, "reproduction: max abs difference", {k: f"{v:.1e}" for k, v in rp["max_abs_difference_pct_points"].items()}, "| medians std_total", json.dumps(rp["median_std_total"]))
    print(f"{'material':9s} {'rung':9s} {'Tg':>6s} | zonal clim(pub)          | zonal clim(band)         | zonal radiometry         | box clim                 | box radiometry           | box radiometry+accuracy")
    for r in table:
        print(f"{r['material']:9s} {r['rung']:9s} {r['burden_tg']:6.2f} | " + " | ".join(f(r[k]) for k in ("zonal_climatology_published", "zonal_climatology_band", "zonal_radiometry",
                                                                                                    "box_climatology", "box_radiometry", "box_radiometry_assumed_accuracy")))


def outside(R) -> dict:
    """Terms that the experiment does not contain, from the stored records, in per cent of the instantaneous forcing."""
    J = C.J
    G = J("product_uncertainty.json"); Bud = J("error_budget.json"); V = J("validation_domain.json"); FB = J("ref6_finite_burden.json"); FL = J("ref6_finite_burden_lw.json")
    T = G["budget"]; o = dict(rule="none of these is in any total of this record.  A term given in the records in per cent of the shortwave forcing is "
                                   "multiplied by |SW|/|IRF| of the material: the global annual ratio of ref6_global_benchmark.json ('global') and the median "
                                   "and the largest value over the occupied band-months of this run ('cells'); a term in per cent of the longwave term by |I|/|IRF|",
                              materials={})
    ce = V["cloud_error_domain"]
    for m in MATS:
        B = R["materials"][m]["burden"]; z = R["materials"][m]["zonal_band"]["sw_over_irf_nominal"]
        fs = dict(**{"global": B["sw_over_irf_global"]}, cells_median=z["median"], cells_max=z["max"]); fl_ = B["lw_over_irf_global"]
        conv = lambda x: {k: x * v for k, v in fs.items()}
        q = dict(sw_over_irf=fs, lw_over_irf_global=fl_)
        env = T["totals"]["scene_bracket_envelope"][m]["of_sw"]
        q["scene_brackets_envelope"] = dict(source="product_uncertainty.json budget.totals.scene_bracket_envelope (root sum of squares of the one-sided scene brackets: cloud "
                                                   "form, cloud pressure, cloud fraction, surface spectral shape, ozone column)",
                                            pct_of_sw=env, pct_of_irf_low=conv(env[0]), pct_of_irf_high=conv(env[1]))
        for key in ("kernel against MODTRAN, clear sky, global", "kernel against MODTRAN, overcast tau_c = 5, global", "above-layer column in the TOA albedo", "geometry-PSD coupling"):
            t = T[key]; v = (t.get("value") or t.get("central"))[m]["of_sw"]
            q[key] = dict(source="product_uncertainty.json budget", cls=t["cls"], pct_of_sw=v, pct_of_irf=conv(v))
        q["local_kernel_over_cloud"] = dict(
            source="validation_domain.json cloud_error_domain: kernel over exact column at the monitoring burden, latitude-band means, day 91, four materials "
                   "(range over materials and bands; not per material)",
            **{tc: dict(band_ratio_range=ce[tc]["band_ratio_range"], largest_band_departure_pct_of_overcast_sw=ce[tc]["largest_band_departure_pct"],
                        largest_band_at=ce[tc]["largest_band_at"], global_ratio_range=ce[tc]["global_ratio_range"],
                        abs_band_error_pct_of_clear_sky_sw=ce[tc]["abs_band_over_clear_sky_forcing_pct"],
                        abs_band_error_pct_of_irf_global_ratio=[x * fs["global"] for x in ce[tc]["abs_band_over_clear_sky_forcing_pct"]],
                        overcast_over_clear_exact_forcing=ce[tc]["overcast_over_clear_exact_forcing"]) for tc in ("tau_c=0", "tau_c=5", "tau_c=20")},
            note="the band error is given over the CLEAR-sky shortwave forcing of the band; over the all-sky IRF of a cloudy cell it is larger by the "
                 "clear-sky over all-sky forcing of the cell, which the records do not give per cell")
        for key in ("longwave: difference from the model sweep", "longwave: broadband closure of the observed scene"):
            v = T[key]["value"][m]["of_lw"]
            q[key] = dict(source="product_uncertainty.json budget (a bracket of the adjusted longwave term, applied here to the instantaneous term)", cls=T[key]["cls"],
                          pct_of_lw=v, pct_of_irf_global=v * fl_)
        so = T["structural optics"]
        q["structural_optics"] = dict(source="product_uncertainty.json budget 'structural optics'", uniaxial_convention_pct=so["uniaxial_convention"].get(m), not_computed=so["not_computed"])
        # finite depth at the rungs
        cur = FB["materials"][m]["curve"]; ksw = FB["materials"][m]["thin"]["K_sw_per_tau"]; I0 = FL["materials"][m]["thin_global_per_tau"]["I"]
        fd = {}
        for rn, b in B["rungs"].items():
            tau = b["tau448"]; inside = bool(tau <= cur["tau_448"][-1]); below_first = bool(tau < cur["tau_448"][1])
            fsw = float(np.interp(tau, cur["tau_448"], cur["sw_exact_factor"])); fch = float(np.interp(tau, cur["tau_448"], cur["sw_chain_factor"]))
            flw = float(np.interp(tau, cur["tau_448"], cur["lw_instantaneous_factor"]))
            irf = lambda a, b_: (ksw * a + I0 * b_) / (ksw + I0)
            fd[rn] = dict(tau448=tau, within_computed_range=inside, interpolated_below_first_node=below_first,
                          sw_exact_factor=fsw, sw_chain_factor=fch, lw_instantaneous_slab_factor=flw,
                          irf_exact_over_thin_pct=(irf(fsw, flw) - 1) * 100, irf_chain_sw_factor_over_thin_pct=(irf(fch, flw) - 1) * 100,
                          irf_exact_over_chain_pct=(irf(fsw, flw) / irf(fch, flw) - 1) * 100)
        q["finite_depth"] = dict(
            source="ref6_finite_burden.json curve (global factors of the fresh injected size distribution: exact doubling-adding shortwave column over its thin "
                   "limit at tau0 = 0.001, the chain's own two factors, the instantaneous longwave of an absorbing slab), interpolated linearly in optical depth; "
                   "IRF = K_SW x factor + I x factor with the thin global K_SW of that record and I of ref6_finite_burden_lw.json",
            note="the thin-layer coefficients of this experiment carry none of these factors; 'irf_exact_over_thin_pct' is the bias of the thin-layer IRF at the "
                 "burden (positive: the exact forcing is larger in magnitude).  The exact factor over cloudy scenes rises by 1-2 % between tau = 0.001 and "
                 "0.0075 (record note), so the values of the lowest rungs are inside that feature",
            rungs=fd)
        q["unmixing_residual_at_deployment_pct_of_sw"] = FB["materials"][m]["unmixing_residual"].get("linear_scaling_to_3p7_pct_of_sw")
        o["materials"][m] = q
    o["in_the_experiment_as_a_sensitivity"] = dict(
        particle_state_distribution="zonal_band.<rung>.full.by_state_subset (truth restricted to subsets of the 63 states, estimator unchanged) and the variant "
                                    "'narrow_prior' (estimator restricted as well)",
        part1_threshold_envelope="variant 'partition_envelope'", zonal_uniformity="variant 'no_zonal_uniformity'",
        estimator_kernel="variant 'kernel_incl_partition'")
    o["not_quantified"] = [
        "composition taken as known (the blind low-index estimator is a separate row of the paper's budget)",
        "a component of the Part-1 mass error shared between the soundings of a month (does not average down as 1/sqrt(N); not quantified in Part 1)",
        "the Part-1 mass error at burdens far above the threshold (tabulated at the threshold only); the relative channel errors are taken independent of the burden",
        "the vertical distribution of the layer (a shell at 20 km) and the altitude dependence of the longwave term",
        "longitude structure of the layer within a band (the boxes assume zonal uniformity of amplitude and particle state)",
        "the spectral outgoing longwave radiation is taken as known in the month (both records); a broadband radiometer measures its integral only",
        "the eight months without cached zonal shortwave conversions of the 63 states",
        "the state and material dependence of R_box beyond the sample of paper2_monitoring_target_boxcheck.py"]
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--material", choices=MATS); ap.add_argument("--merge", action="store_true")
    ap.add_argument("--prior", choices=("wide", "coagulation"), default="wide", help="assumed particle states and reference family (see PRIOR)")
    ap.add_argument("--part1", choices=("adopted", "v1"), default="adopted", help="single-sounding mass thresholds of Part 1 (see PART1)")
    a = ap.parse_args(); PRIOR = a.prior; PART1 = a.part1
    if a.material:
        run_material(a.material)
    if a.merge:
        merge()
