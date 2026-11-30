"""
analyze_multiband_conditioning.py — does a full multi-channel VIS/NIR fit
beat the single colour ratio in conditioning the conversion factor Phi?

Sec. ext2srf of the Notes conditions Phi(449) on the single 449/1020 colour
ratio: within-composition residual half-spread 4-6%, pooled ~10%.  This
script asks (Notes follow-up, issue 3): if instead we condition on the FULL
set of SAGE-heritage channels, how much of that residual is left?

Method.  Each candidate PSD state is a point on the (r_med, sigma_g) x
material family; its observable is the vector of channel extinctions
normalized to the 449-nm anchor, s_c = log[k_ext(c)/k_ext(449)].  Given a
measured vector with per-channel relative error sigma_ch, the posterior
over the family is w ~ exp(-chi^2/2), chi^2 = sum_c (s_c - s_c^obs)^2 /
sigma_ch^2, and we report:

  * the posterior spread of Phi (degeneracy left at that observation),
  * the Monte-Carlo error of the posterior-mean estimator under noise,
  * the estimator error on OUT-OF-FAMILY test states (equilibrium
    agglomerate mixtures, silica+sulfate external mixtures, bimodal
    fresh+coagulated) -- the model-shape floor that no number of channels
    removes, because the estimator's family is single-mode lognormal.

Channel sets: K=2 (the colour-ratio pair) up to K=9 (full SAGE III set).

Usage:  python3 scripts/analyze_multiband_conditioning.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "ext2alb", _THIS.parent / "analyze_extinction_to_albedo.py")
ext2alb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ext2alb)

ANCHOR_NM = ext2alb.ANCHOR_NM

# SAGE III aerosol channel heritage
CHANNEL_SETS = {
    2: list(ext2alb.RATIO_PAIR),                                       # the colour-ratio pair of the product
    3: [448.0, 756.0, 1544.0],                                          # the Paper-1 triplet
    4: [448.0, 756.0, 1021.0, 1544.0],
    6: [384.0, 448.0, 521.0, 756.0, 1021.0, 1544.0],
    9: [384.0, 448.0, 521.0, 602.0, 676.0, 756.0, 869.0, 1021.0, 1544.0],  # the SAGE III/ISS aerosol channels
}
SIGMA_CH = 0.01            # per-channel relative extinction error (zonal
                           # monthly product; see note text)
SIGMA_CH_FLOOR = 0.005     # "noise-free" degeneracy probe
N_MC = 40                  # Monte-Carlo noise draws per truth point
RNG = np.random.default_rng(7)

# family grids (same envelopes as the published sweep, denser)
GRID_RMED = {"silica": np.geomspace(80.0, 800.0, 41),
             "calcite": np.geomspace(80.0, 800.0, 41),
             "sulfate": np.geomspace(60.0, 300.0, 25)}
GRID_SIGMA = {"silica": np.linspace(1.05, 1.60, 9),
              "calcite": np.linspace(1.05, 1.60, 9),
              "sulfate": np.linspace(1.40, 1.80, 7)}


def family_points(tabs) -> dict:
    """All family members: channel spectra s (log, anchored) + Phi."""
    lam_all = sorted(set(sum(CHANNEL_SETS.values(), [])))
    pts = dict(mat=[], rmed=[], sigma=[], phi=[], kx={c: [] for c in lam_all})
    for mat in GRID_RMED:
        tab = tabs[mat]
        for rm in GRID_RMED[mat]:
            for sg in GRID_SIGMA[mat]:
                sp = ext2alb.psd_spectra(tab, rm, sg)
                pts["mat"].append(mat)
                pts["rmed"].append(rm)
                pts["sigma"].append(sg)
                pts["phi"].append(
                    ext2alb.solar_upscatter_per_tau(sp, ANCHOR_NM))
                for c in lam_all:
                    pts["kx"][c].append(ext2alb.k_ext_at(sp, c)
                                        / ext2alb.k_ext_at(sp, ANCHOR_NM))
    pts["mat"] = np.array(pts["mat"])
    pts["phi"] = np.array(pts["phi"])
    for c in lam_all:
        pts["kx"][c] = np.array(pts["kx"][c])
    return pts


def obs_matrix(pts, channels) -> np.ndarray:
    """(n_pts, K-1) log normalized extinctions (anchor channel dropped)."""
    cols = [np.log(pts["kx"][c]) for c in channels if c != ANCHOR_NM]
    return np.stack(cols, axis=1)


def posterior_stats(S, phi, s_obs, sig):
    """Posterior weights on the family given the observed vector."""
    chi2 = np.sum((S - s_obs[None, :]) ** 2, axis=1) / sig ** 2
    w = np.exp(-0.5 * (chi2 - chi2.min()))
    w /= w.sum()
    mean = float(np.sum(w * phi))
    var = float(np.sum(w * (phi - mean) ** 2))
    return mean, np.sqrt(var)


def spectrum_of(sp, channels):
    return np.array([np.log(ext2alb.k_ext_at(sp, c)
                            / ext2alb.k_ext_at(sp, ANCHOR_NM))
                     for c in channels if c != ANCHOR_NM])


def main() -> None:
    tabs = {m: ext2alb.build_tables(m) for m in GRID_RMED}
    pts = family_points(tabs)
    n = len(pts["phi"])
    counts = ", ".join(f"{m}:{int((pts['mat'] == m).sum())}"
                       for m in GRID_RMED)
    print(f"family: {n} states ({counts})")

    sil = pts["mat"] == "silica"
    IN_FAMILY = {}

    for K, channels in CHANNEL_SETS.items():
        S = obs_matrix(pts, channels)
        for scope, mask in [("silica-only", sil), ("pooled", np.ones(n, bool))]:
            Ssub, phis = S[mask], pts["phi"][mask]
            # (a) residual degeneracy at low noise
            spread = np.array([posterior_stats(Ssub, phis, Ssub[i],
                                               SIGMA_CH_FLOOR)[1] / phis[i]
                               for i in range(len(phis))])
            # (b) Monte-Carlo estimator error at the nominal noise
            idx = RNG.choice(len(phis), size=min(150, len(phis)),
                             replace=False)
            errs = []
            for i in idx:
                for _ in range(N_MC):
                    s_noisy = Ssub[i] + RNG.normal(0.0, SIGMA_CH,
                                                   size=Ssub.shape[1])
                    m_hat, _ = posterior_stats(Ssub, phis, s_noisy, SIGMA_CH)
                    errs.append(abs(m_hat / phis[i] - 1.0))
            errs = np.array(errs)
            IN_FAMILY[f"K{K} {scope}"] = dict(degeneracy_median=float(np.median(spread)), degeneracy_p90=float(np.percentile(spread, 90)),
                                              mc_median=float(np.median(errs)), mc_p90=float(np.percentile(errs, 90)))
            print(f"K={K} ({scope:11s}): degeneracy "
                  f"{np.median(spread) * 100:5.2f}% med / "
                  f"{np.percentile(spread, 90) * 100:5.2f}% p90;  "
                  f"MC@{SIGMA_CH:.0%}/ch "
                  f"{np.median(errs) * 100:5.2f}% med / "
                  f"{np.percentile(errs, 90) * 100:5.2f}% p90")

    # ---- out-of-family test states (model-shape floor) ----
    print("\n--- out-of-family test states (estimator: pooled family, "
          f"sigma_ch = {SIGMA_CH:.0%}) ---")
    tests = {}
    for mat in ("silica", "calcite"):
        for scen, fn in ext2alb.COAG_EQUILIBRIUM_FN.items():
            tests[f"{mat} equilibrium {scen}"] = \
                ext2alb.coag_equilibrium_spectra(tabs[mat], fn)
    nom_sil = ext2alb.psd_spectra(tabs["silica"], ext2alb.NOMINAL_RMED_NM,
                                  ext2alb.NOMINAL_SIGMA)
    coag8 = ext2alb.psd_spectra(tabs["silica"],
                                ext2alb.NOMINAL_RMED_NM * 8 ** (1 / 3), 1.45)
    sulf = ext2alb.psd_spectra(tabs["sulfate"], ext2alb.SULF_RMED_NM,
                               ext2alb.SULF_SIGMA)
    for f in (0.1, 0.3, 0.5):
        tests[f"fresh silica + {f:.0%} sulfate"] = \
            ext2alb.mix_spectra(sulf, nom_sil, f)
        tests[f"N=8 silica + {f:.0%} sulfate"] = \
            ext2alb.mix_spectra(sulf, coag8, f)
    tests["bimodal fresh+N8 (50/50 ext)"] = \
        ext2alb.mix_spectra(coag8, nom_sil, 0.5)

    hdr = "  ".join(f"K={K}" for K in CHANNEL_SETS)
    print(f"{'state':34s} {'Phi exact':>9s}   err(%): {hdr}")
    REC = dict(note="multi-channel conditioning of Phi(449) (Paper 2 Sect. 2.4, round 39 record): relative error of the "
                    "posterior-mean estimator over single-lognormal families on out-of-family states, per channel set K",
               sigma_ch=SIGMA_CH, channel_sets={str(K): v for K, v in CHANNEL_SETS.items()},
               in_family=IN_FAMILY, out_of_family_pooled={}, out_of_family_silica_only={})
    for name, sp in tests.items():
        phi_true = ext2alb.solar_upscatter_per_tau(sp, ANCHOR_NM)
        row = []
        for K, channels in CHANNEL_SETS.items():
            S = obs_matrix(pts, channels)
            s_obs = spectrum_of(sp, channels)
            m_hat, sd = posterior_stats(S, pts["phi"], s_obs, SIGMA_CH)
            row.append(f"{(m_hat / phi_true - 1) * 100:+5.1f}")
            REC["out_of_family_pooled"].setdefault(name, dict(phi_exact=float(phi_true)))[f"K{K}"] = float(m_hat / phi_true - 1)
        print(f"{name:34s} {phi_true:9.3f}          " + "  ".join(row))

    # same, but composition-known (silica-only family) for the silica tests
    print("\n--- same, silica tests conditioned on the silica-only family ---")
    S_all = {K: obs_matrix(pts, ch)[sil] for K, ch in CHANNEL_SETS.items()}
    phi_sil = pts["phi"][sil]
    for name, sp in tests.items():
        if not name.startswith(("silica", "fresh silica", "N=8", "bimodal")):
            continue
        phi_true = ext2alb.solar_upscatter_per_tau(sp, ANCHOR_NM)
        row = []
        for K, channels in CHANNEL_SETS.items():
            s_obs = spectrum_of(sp, channels)
            m_hat, sd = posterior_stats(S_all[K], phi_sil, s_obs, SIGMA_CH)
            row.append(f"{(m_hat / phi_true - 1) * 100:+5.1f}")
            REC["out_of_family_silica_only"].setdefault(name, dict(phi_exact=float(phi_true)))[f"K{K}"] = float(m_hat / phi_true - 1)
        print(f"{name:34s} {phi_true:9.3f}          " + "  ".join(row))
    for blk in ("out_of_family_pooled", "out_of_family_silica_only"):
        for K in CHANNEL_SETS:
            v = [abs(r[f"K{K}"]) for r in REC[blk].values()]
            REC.setdefault("abs_error_range", {}).setdefault(blk, {})[f"K{K}"] = [float(min(v)), float(max(v))]
    import json
    print("\n--- budget quantities: single ratio (K2) and the 448/756/1544 triplet (K3) ---")
    REC["budget_conditioning"] = B = budget_conditioning()
    for blk in ("a_coagulation", "b_within_composition"):
        for m, v in B[blk].items():
            print(f"  {blk[2:]:20s} {m:9s} " + "  ".join(f"{K} {lev}: spread {v[K][lev]['spread_median'] * 100:4.1f} mc {v[K][lev]['mc_median'] * 100:4.1f}/{v[K][lev]['mc_p90'] * 100:4.1f}"
                                                   for K in BUDGET_SETS for lev in ERR_LEVELS))
    for m, v in B["c_pooled_low_index"].items():
        if "K2" in v:
            print(f"  pooled {m:30s} " + "  ".join(f"{K} {lev}: bias {v[K][lev]['bias_median'] * 100:+5.1f} mc {v[K][lev]['mc_median'] * 100:4.1f}/{v[K][lev]['mc_p90'] * 100:4.1f}"
                                                for K in BUDGET_SETS for lev in ERR_LEVELS))
    out = _PARENT / "outputs" / "paper2" / f"multiband_conditioning{ext2alb.PAIR_TAG}.json"
    with open(out, "w") as fh:
        REC["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
        json.dump(REC, fh, indent=1)
    print(f"wrote {out}")


# ======================================================================================================
# Round 41 (the author): the three-channel conditioning (448, 756, 1544 nm: the Paper-1 triplet) next to the
# single colour ratio of the product, in the quantities of the budget rows.
#
# Estimator.  The measured extinctions at the K channels give K-1 log ratios to the anchor,
# s_c = ln[alpha(c)/alpha(anchor)].  Phi is predicted as the posterior mean over a reference family of
# single-lognormal populations (r_med, sigma_g) of the assumed composition(s):
#     Phi_hat = sum_i w_i Phi_i,   w_i ~ exp(-chi_i^2 / 2),   chi_i^2 = (s_i - s_obs)^T C^-1 (s_i - s_obs),
# with C the covariance of the log ratios from the per-channel relative errors (the anchor error is common
# to all ratios: C = diag(sig_c^2) + sig_anchor^2).  With K = 2 this is the colour-ratio conditioning with a
# smooth kernel in place of the bins of ea.collapse_stats; with K = 3 two ratios determine the two
# parameters of the lognormal, so the residual is set by the measurement error and by the departure of the
# true population from a single lognormal of the assumed composition.
# Reported per truth set: the posterior spread of Phi at a noise-free observation ('spread': what the
# channels leave undetermined at that error level), the noise-free estimator error ('bias', signed, and
# 'abs'), and the Monte-Carlo absolute error with measurement noise drawn from C ('mc'); medians and 90th
# percentiles over the truth set.  Error levels: 'sounding' = the single-profile extinction errors of
# Paper 1 (Table 'combined': 4 %, 3 %, 9 % at 448, 756, 1544 nm) and 'monthly' = 1 % per channel (the zonal
# monthly product).
# ======================================================================================================
BUDGET_SETS = {"K2": [448.0, 1544.0], "K3": [448.0, 756.0, 1544.0]}
ERR_LEVELS = {"sounding": {448.0: 0.04, 756.0: 0.03, 1544.0: 0.09}, "monthly": {448.0: 0.01, 756.0: 0.01, 1544.0: 0.01}}
N_MC_BUDGET = 60
ALL_CH = [448.0, 756.0, 1544.0]


def _logratios(sp) -> dict:
    ka = ext2alb.k_ext_at(sp, ANCHOR_NM)
    return {c: float(np.log(ext2alb.k_ext_at(sp, c) / ka)) for c in ALL_CH if c != ANCHOR_NM}


def _family(tab, rmeds, sigmas) -> dict:
    s = {c: [] for c in ALL_CH if c != ANCHOR_NM}; phi = []; rm_l = []; sg_l = []
    for rm in rmeds:
        for sg in sigmas:
            sp = ext2alb.psd_spectra(tab, rm, sg)
            lr = _logratios(sp)
            for c in s:
                s[c].append(lr[c])
            phi.append(ext2alb.solar_upscatter_per_tau(sp, ANCHOR_NM)); rm_l.append(rm); sg_l.append(sg)
    return dict(s={c: np.array(v) for c, v in s.items()}, q=np.array(phi), rmed=np.array(rm_l), sigma=np.array(sg_l))


def _stack(fams) -> dict:
    return dict(s={c: np.concatenate([f["s"][c] for f in fams]) for c in fams[0]["s"]},
                q=np.concatenate([f["q"] for f in fams]))


def _cov(channels, errs) -> np.ndarray:
    ch = [c for c in channels if c != ANCHOR_NM]
    return np.diag([errs[c] ** 2 for c in ch]) + errs[ANCHOR_NM] ** 2


def _estimate(fam, channels, s_obs, Cinv):
    ch = [c for c in channels if c != ANCHOR_NM]
    d = np.stack([fam["s"][c] for c in ch], axis=1) - s_obs[None, :]
    chi2 = np.einsum("ij,jk,ik->i", d, Cinv, d)
    w = np.exp(-0.5 * (chi2 - chi2.min())); w /= w.sum()
    m = float(np.sum(w * fam["q"]))
    return m, float(np.sqrt(np.sum(w * (fam["q"] - m) ** 2)))


def _evaluate(fam, truths, channels, errs, rng, per_state=False) -> dict:
    """truths: dict(s={c: array}, q=array[, names])."""
    ch = [c for c in channels if c != ANCHOR_NM]
    C = _cov(channels, errs); Cinv = np.linalg.inv(C); L = np.linalg.cholesky(C)
    S = np.stack([truths["s"][c] for c in ch], axis=1)
    spread, bias, mc = [], [], []
    for i in range(len(truths["q"])):
        m0, sd0 = _estimate(fam, channels, S[i], Cinv)
        spread.append(sd0 / truths["q"][i]); bias.append(m0 / truths["q"][i] - 1.0)
        e = [abs(_estimate(fam, channels, S[i] + L @ rng.normal(size=len(ch)), Cinv)[0] / truths["q"][i] - 1.0) for _ in range(N_MC_BUDGET)]
        mc.append(e)
    spread, bias, mc = np.array(spread), np.array(bias), np.array(mc)
    out = dict(n=int(len(bias)), spread_median=float(np.median(spread)), spread_p90=float(np.percentile(spread, 90)),
               bias_median=float(np.median(bias)), abs_median=float(np.median(np.abs(bias))), abs_p90=float(np.percentile(np.abs(bias), 90)),
               mc_median=float(np.median(mc)), mc_p90=float(np.percentile(mc, 90)))
    if per_state:
        out["states"] = {n: dict(noise_free_error=float(b), mc_median=float(np.median(m)), posterior_spread=float(s))
                         for n, b, m, s in zip(truths["names"], bias, mc, spread)}
    return out


def _both(fam, truths, rng, per_state=False) -> dict:
    return {K: {lev: _evaluate(fam, truths, chs, errs, rng, per_state) for lev, errs in ERR_LEVELS.items()} for K, chs in BUDGET_SETS.items()}


def budget_conditioning() -> dict:
    """The budget quantities for the single ratio (K2 = the product's pair when it is 448/1544) and the triplet (K3)."""
    import importlib.util as _ilu
    rng = np.random.default_rng(41)
    sai = list(ext2alb.SAI_MATERIALS); low = ["silica", "calcite", "dolomite", "sulfate"]
    tabs = {m: ext2alb.build_tables(m) for m in sai + ["sulfate"]}
    env = {m: _family(tabs[m], np.geomspace(80.0, 800.0, 41), np.linspace(1.05, 1.60, 12)) for m in sai}
    env["sulfate"] = _family(tabs["sulfate"], np.geomspace(60.0, 300.0, 25), np.linspace(1.40, 1.80, 9))
    R = dict(estimator="posterior mean of Phi over a reference family of single-lognormal populations (r_med, sigma_g), weights "
                       "exp(-chi2/2), chi2 from the log extinction ratios to the anchor with the covariance of the per-channel errors "
                       "(common anchor error included); K2 = one ratio, K3 = two ratios",
             channel_sets={k: v for k, v in BUDGET_SETS.items()}, error_levels={k: {f"{c:.0f}": e for c, e in v.items()} for k, v in ERR_LEVELS.items()},
             n_mc=N_MC_BUDGET,
             metrics="spread = posterior std of Phi / Phi at a noise-free observation; bias/abs = noise-free estimator error (signed median / "
                     "absolute); mc = absolute error with measurement noise; medians and 90th percentiles over the truth set",
             a_coagulation={}, b_within_composition={}, c_pooled_low_index={}, d_mixtures={})
    # (a) coagulation state, PSD known at injection: family = the N-mer sequences of the injected PSD over the width bracket
    for m in sai:
        rm = lambda N: ext2alb.NOMINAL_RMED_NM * N ** (1 / 3)
        fam = _family(tabs[m], rm(np.geomspace(1.0, 12.0, 45)), np.linspace(1.31, 1.60, 12))
        tr = _family(tabs[m], rm(ext2alb.COAG_N), ext2alb.COAG_SIGMA)
        R["a_coagulation"][m] = _both(fam, tr, rng)
    # (b) size distribution, composition known: family = the single-lognormal envelope of the composition
    for m in sai + ["sulfate"]:
        tr = (_family(tabs[m], ext2alb.SWEEP_RMED_NM, ext2alb.SWEEP_SIGMA) if m != "sulfate"
              else _family(tabs[m], ext2alb.SULF_SWEEP_RMED_NM, ext2alb.SULF_SWEEP_SIGMA))
        R["b_within_composition"][m] = _both(env[m], tr, rng)
    # (c) composition-blind among the low-index materials; alumina estimated with the low-index family
    fam_low = _stack([env[m] for m in low])
    tr_low = _stack([_family(tabs[m], ext2alb.SWEEP_RMED_NM, ext2alb.SWEEP_SIGMA) for m in low[:3]]
                    + [_family(tabs["sulfate"], ext2alb.SULF_SWEEP_RMED_NM, ext2alb.SULF_SWEEP_SIGMA)])
    R["c_pooled_low_index"]["low_index"] = _both(fam_low, tr_low, rng)
    R["c_pooled_low_index"]["alumina_with_low_index_family"] = _both(fam_low, _family(tabs["alumina"], ext2alb.SWEEP_RMED_NM, ext2alb.SWEEP_SIGMA), rng)
    nomi = {m: _family(tabs[m], [ext2alb.NOMINAL_RMED_NM], [ext2alb.NOMINAL_SIGMA]) for m in sai}
    R["c_pooled_low_index"]["injected_psd_with_low_index_family"] = {m: _both(fam_low, nomi[m], rng) for m in sai}
    # (d) two-component sulfate backgrounds and equilibrium agglomerate mixtures
    _sp = _ilu.spec_from_file_location("blocka_mb", _THIS.parent / "paper2_block_a_calibrated.py")
    blockA = _ilu.module_from_spec(_sp); _sp.loader.exec_module(blockA)
    tab_coarse = blockA.build_tables_range("sulfate", blockA.COARSE_RAD_RANGE_M, blockA.COARSE_N_RAD, "coarse")

    def truth_of(named):
        return dict(s={c: np.array([_logratios(sp)[c] for _, sp in named]) for c in ALL_CH if c != ANCHOR_NM},
                    q=np.array([ext2alb.solar_upscatter_per_tau(sp, ANCHOR_NM) for _, sp in named]), names=[n for n, _ in named])
    tab_ht = ext2alb.build_tables("sulfate_ht")       # round 42: Paper 1's post-HT member (72 wt %, 213 K)
    tab_coarse_ht = blockA.build_tables_range("sulfate_ht", blockA.COARSE_RAD_RANGE_M, blockA.COARSE_N_RAD, "coarse")
    bg = [("calibrated quiet (2-comp)", blockA.two_component_spectrum(tabs["sulfate"], tab_coarse, blockA.CAL_QUIET)),
          ("post-Hunga Tonga (2-comp)", blockA.two_component_spectrum(tab_ht, tab_coarse_ht, blockA.CAL_POSTHT))]
    R["d_mixtures"]["sulfate_backgrounds_with_sulfate_family"] = _both(env["sulfate"], truth_of(bg), rng, per_state=True)
    R["d_mixtures"]["sulfate_backgrounds_with_low_index_family"] = _both(fam_low, truth_of(bg), rng, per_state=True)
    for m in sai:
        ag = [(f"{m} {scen}", ext2alb.coag_equilibrium_spectra(tabs[m], fn)) for scen, fn in ext2alb.COAG_EQUILIBRIUM_FN.items()]
        R["d_mixtures"][f"agglomerates_{m}_with_own_family"] = _both(env[m], truth_of(ag), rng, per_state=True)
        if m != "alumina":
            R["d_mixtures"][f"agglomerates_{m}_with_low_index_family"] = _both(fam_low, truth_of(ag), rng, per_state=True)
    # blind application to the mixed extinction of the injected aerosol and the calibrated quiet background (the analogue of
    # block A4 'blind_mixture' of paper2_block_a_calibrated.py): sulfate share f of the anchor extinction, low-index family
    cal = bg[0][1]
    R["d_mixtures"]["blind_mixture_with_low_index_family"] = {}
    for lbl, sp_s in ([(f"{m} fresh", ext2alb.psd_spectra(tabs[m], ext2alb.NOMINAL_RMED_NM, ext2alb.NOMINAL_SIGMA)) for m in sai]
                      + [("silica N=8", ext2alb.psd_spectra(tabs["silica"], ext2alb.NOMINAL_RMED_NM * 8 ** (1 / 3), 1.45))]):
        tr = truth_of([(f"f={f:.2f}", ext2alb.mix_spectra(cal, sp_s, f)) for f in np.linspace(0.0, 1.0, 21)])
        v = _both(fam_low, tr, rng, per_state=True)
        for K in v:
            for lev in v[K]:
                e = [s["noise_free_error"] for s in v[K][lev]["states"].values()]
                v[K][lev]["max_abs_noise_free_error"] = float(np.max(np.abs(e)))
                v[K][lev]["noise_free_error_at_full_contamination"] = float(e[-1])
                v[K][lev]["states"] = {k: s for i, (k, s) in enumerate(v[K][lev]["states"].items()) if i % 4 == 0}
        R["d_mixtures"]["blind_mixture_with_low_index_family"][lbl] = v
    # the full conversion, from the pair-independent master record (every point stores its channel extinctions): the family
    # quantity is S0 Phi x scene part, the scene part interpolated over the envelope points of the composition
    mf = _PARENT / "outputs" / "paper2" / "srf_master_full.json"
    if mf.exists():
        import json as _json
        from scipy.interpolate import RegularGridInterpolator
        M = _json.load(open(mf))
        if M.get("points") and "k_ext_channels" in M["points"][0]:
            def pts_of(m, family):
                return [p for p in M["points"] if p["material"] == m and p["family"] == family]

            def conv_family(m, fam):
                e = pts_of(m, "envelope")
                rr = np.array(sorted({p["rmed_nm"] for p in e})); sg = np.array(sorted({p["sigma"] for p in e}))
                grid = np.array([[next(p["scene_part"] for p in e if p["rmed_nm"] == a and p["sigma"] == b) for b in sg] for a in rr])
                itp = RegularGridInterpolator((np.log(rr), sg), grid, bounds_error=False, fill_value=None)
                scene = itp(np.stack([np.log(np.clip(fam["rmed"], rr[0], rr[-1])), np.clip(fam["sigma"], sg[0], sg[-1])], axis=1))
                return dict(s=fam["s"], q=fam["q"] * scene)

            def truth_pts(pl):
                ka = lambda p: p["k_ext_channels"][f"{ANCHOR_NM:.0f}"]
                return dict(s={c: np.array([np.log(p["k_ext_channels"][f"{c:.0f}"] / ka(p)) for p in pl]) for c in ALL_CH if c != ANCHOR_NM},
                            q=np.array([p["scene_part"] * p["phi"] for p in pl]))
            F = dict(note="the same quantities for the full conversion K_SW (global annual, spectral scene) per unit tau(anchor): family "
                          "quantity Phi x scene part, the scene part interpolated in (ln r_med, sigma_g) over the envelope points of "
                          "srf_master_full.json; truths are the exactly computed points of that record",
                     a_coagulation={}, b_within_composition={}, c_pooled_low_index={})
            cf = {m: conv_family(m, env[m]) for m in sai + ["sulfate"]}
            for m in sai:
                fam = _family(tabs[m], ext2alb.NOMINAL_RMED_NM * np.geomspace(1.0, 12.0, 45) ** (1 / 3), np.linspace(1.31, 1.60, 12))
                F["a_coagulation"][m] = _both(conv_family(m, fam), truth_pts(pts_of(m, "coag")), rng)
            for m in sai + ["sulfate"]:
                F["b_within_composition"][m] = _both(cf[m], truth_pts(pts_of(m, "envelope") + pts_of(m, "coag")), rng)
            cf_low = _stack([cf[m] for m in low])
            F["c_pooled_low_index"]["low_index"] = _both(cf_low, truth_pts([p for m in low for p in pts_of(m, "envelope") + pts_of(m, "coag")]), rng)
            F["c_pooled_low_index"]["alumina_with_low_index_family"] = _both(cf_low, truth_pts(pts_of("alumina", "envelope") + pts_of("alumina", "coag")), rng)
            R["full_conversion"] = F
    return R


if __name__ == "__main__":
    main()
