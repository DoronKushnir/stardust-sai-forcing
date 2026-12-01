"""
paper2_srf_master_full.py — the master curve of the FULL conversion.

Paper 2 defines the shortwave conversion as one explicit integral over the
solar spectrum and the solar day (Eq. srf_sw_explicit: Mie optics times the
CERES spectral scene).  The colour-ratio conditioning of Sect. 2 is
demonstrated on Phi, the isotropic-illumination particle factor.  This
script demonstrates it on the full conversion itself: the global annual
<SRF_SW>_yr / tau_meas(449) of Eq. (srf_sw_explicit), evaluated with the
CERES monthly albedo pair and the central (Rayleigh-over-cloud) spectral
scene, against the measured 449/1020 colour ratio, over

  (i)  the coagulation family of Sect. 2.3 (volume-equivalent N-mers,
       N = 1..12 geometric, sigma_psd in {1.31, 1.45, 1.60}) for the four
       solids, with the same binned conditioned-spread statistic as Phi
       (ea.collapse_stats), and
  (ii) a sub-sample of the single-lognormal PSD envelope of the Phi master
       curve (Sect. 2.4) for the four solids and sulfate, with the same
       quartic log-log fit (ea.master_curve) over the low-index materials.

Every point costs one PSD-ensemble phase function + beta(mu_0, lambda)
table (~30 s uncached; cached under CSVFiles/cache/ by the spectral-scene
machinery), so the envelope is sub-sampled (9 r_med x 3 sigma per solid,
6 x 3 for sulfate).  The colour ratio and Phi of every point are computed on
the Block-A grid (ea.psd_spectra), exactly as for the Phi master curve, so
the two curves share their abscissa.

Outputs
  outputs/paper2/srf_master_full.json     all points + statistics + fit
  outputs/paper2/srf_master_full.csv      the points
  figures/srf_master_full.png (through paper2_make_figures.py)

Usage:  python scripts/paper2_srf_master_full.py [--quick]
        (--quick: a few points per family, smoke test of the code paths)
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))
sys.path.insert(0, str(_THIS.parent))


def _load(name: str, fname: str):
    spec = importlib.util.spec_from_file_location(name, _THIS.parent / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ea = _load("ext2alb", "analyze_extinction_to_albedo.py")
ss = _load("specscene", "analyze_spectral_scene_correction.py")
srfgeo = ss.srfgeo

from paper2_style import DOUBLE_IN, apply as _apply_style, letter  # noqa: E402

S0 = srfgeo.S0_W_M2
SAI = ea.SAI_MATERIALS
LOW = ["silica", "calcite", "dolomite", "sulfate"]
COL = dict(ea.MATERIAL_COLORS)
COL.setdefault("sulfate", "tab:gray")
SCENE = ss.SCENE_CENTRAL   # round 11: observed scene
OUT_DIR = _PARENT / "outputs" / "paper2"
FIG_DIR = _PARENT / "figures"

QUICK = "--quick" in sys.argv            # smoke test of the code paths (~8 min)
# Round 41: the heavy part of every point (the PSD-ensemble phase tables and the scene integral) does not depend
# on the colour-ratio pair.  It is cached per (material, r_med, sigma) in outputs/paper2/srf_master_full_points.json,
# keyed by the anchor and the optics conventions, so that RATIO_PAIR=a,b reruns only the cheap post-processing
# (ratios, conditioned spreads, fits) and writes pair-tagged outputs.  --recompute ignores the cache.
import paper2_config as cfg  # noqa: E402
RECOMPUTE = "--recompute" in sys.argv
POINTS_CACHE = OUT_DIR / ("srf_master_full_points_quick.json" if QUICK else "srf_master_full_points.json")
_CACHE_CFG = dict(anchor_nm=cfg.ANCHOR_NM, uniaxial_convention=cfg.UNIAXIAL_CONVENTION, sulfate_optics=cfg.SULFATE_OPTICS,
                  scene=str(SCENE))


def _load_points_cache() -> dict:
    if RECOMPUTE or not POINTS_CACHE.exists():
        return {}
    with POINTS_CACHE.open() as fh:
        d = json.load(fh)
    if d.get("config") != _CACHE_CFG:
        print(f"points cache {POINTS_CACHE.name} is for another configuration; recomputing")
        return {}
    pts_c = d["points"]
    for sh in sorted(OUT_DIR.glob(POINTS_CACHE.stem + ".shard*.json")):      # shards of --points-worker runs
        with sh.open() as fh:
            s = json.load(fh)
        if s.get("config") == _CACHE_CFG:
            pts_c.update(s["points"])
    return pts_c


def all_keys() -> list[tuple]:
    """every sub-population (material, r_med, sigma) whose heavy part main() needs, in main()'s order, without repeats."""
    blockA = _load("blocka_keys", "paper2_block_a_calibrated.py")
    keys = [(m, ea.NOMINAL_RMED_NM * N ** (1 / 3), sg) for m in SAI for sg in COAG_SIGMA for N in COAG_N]
    keys += [(m, rm, sg) for m in SAI for rm in ENV_RMED for sg in ENV_SIGMA]
    keys += [("sulfate", rm, sg) for rm in SULF_RMED for sg in SULF_SIGMA]
    keys += [(m, ea.NOMINAL_RMED_NM * N ** (1 / 3), ea.NOMINAL_SIGMA) for m in (["silica"] if QUICK else SAI)
             for fn in ea.COAG_EQUILIBRIUM_FN.values() for N in fn]
    keys += [("sulfate", rm, sg) for comps in (blockA.CAL_QUIET, [(60.0, 1.6, 0.5), (1500.0, 1.8, 0.5)]) for rm, sg, _ in comps]
    keys += [("sulfate_ht", rm, sg) for rm, sg, _ in blockA.CAL_POSTHT]      # round 42: Paper 1's post-HT member
    seen, out = set(), []
    for m, rm, sg in keys:
        k = f"{m}|{rm:.3f}|{sg:.3f}"
        if k not in seen:
            seen.add(k); out.append((k, m, float(rm), float(sg)))
    return out


def points_worker(i: int, n: int) -> None:
    """--points-worker i/n: compute the heavy part of every n-th missing sub-population into a shard file (round 41: the
    points are independent, ~100 s each, so the 6-7 h of the sequential run divide by the number of workers).  Run main()
    afterwards; it merges the shards."""
    have = _load_points_cache()
    todo = [k for k in all_keys() if k[0] not in have][i::n]
    shard = OUT_DIR / f"{POINTS_CACHE.stem}.shard{i}.json"
    c = ss.load_ceres_albedos(); lat = c["lat"]; geom = ss.month_geometry(lat); aux = ss.load_scene_aux()
    out = {}
    if shard.exists():
        with shard.open() as fh:
            s = json.load(fh)
        out = s["points"] if s.get("config") == _CACHE_CFG else {}
    print(f"worker {i}/{n}: {len(todo)} sub-populations", flush=True)
    for j, (k, m, rm, sg) in enumerate(todo):
        if k in out:
            continue
        t0 = time.time()
        tab = ss.material_tables(m, rm, sg)
        out[k] = dict(srf=float(ss.gmean(lat, ss.annual_srf(tab, geom, c["A_all"], SCENE, c["A_clr"], aux=aux))),
                      srf_bb=float(ss.gmean(lat, ss.annual_srf(tab, geom, c["A_all"], "broadband"))))
        with shard.open("w") as fh:
            json.dump(dict(config=_CACHE_CFG, points=out), fh, indent=0)
        print(f"  [{j + 1}/{len(todo)}] {k}: {out[k]['srf']:.2f}  [{time.time() - t0:.0f} s]", flush=True)


def _save_points_cache(c: dict) -> None:
    with POINTS_CACHE.open("w") as fh:
        json.dump(dict(config=_CACHE_CFG, note="pair-independent heavy part of paper2_srf_master_full.py: global annual "
                       "K_SW per unit tau(anchor) on the spectral scene (srf) and with the broadband albedo (srf_bb), "
                       "per sub-population 'material|r_med_nm|sigma'", points=c), fh, indent=0)


def _channels(sp) -> dict:
    """extinction at every occultation channel, so that any colour ratio can be formed from the record."""
    return {f"{ch:.0f}": float(ea.k_ext_at(sp, ch)) for ch in cfg.CHANNELS_NM}
COAG_N = np.array([1.0, 12.0]) if QUICK else ea.COAG_N
COAG_SIGMA = np.array([1.31]) if QUICK else ea.COAG_SIGMA
ENV_RMED = np.array([100.0, 500.0]) if QUICK else np.geomspace(80.0, 800.0, 9)
ENV_SIGMA = np.array([1.31]) if QUICK else np.array([1.05, 1.31, 1.60])
SULF_RMED = np.array([80.0, 200.0]) if QUICK else np.geomspace(60.0, 300.0, 6)
SULF_SIGMA = np.array([1.6]) if QUICK else np.array([1.4, 1.6, 1.8])


def main() -> None:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)

    # round 48 (referee report 1, comment 10): the scene data (the CERES albedo record and the spectral-scene auxiliary
    # fields) enter only the heavy per-sub-population conversion.  They are loaded on the first cache miss, so a run in which
    # every sub-population is in the points cache needs no external scene file (the 'particle' tier of the public repository).
    _scene: dict = {}

    def scene() -> dict:
        if not _scene:
            print("CERES zonal monthly albedos (a sub-population is missing from the points cache) ...")
            c = ss.load_ceres_albedos()
            _scene.update(lat=c["lat"], A_all=c["A_all"], A_clr=c["A_clr"], geom=ss.month_geometry(c["lat"]), aux=ss.load_scene_aux())
        return _scene
    print("Block-A (r, lambda) tables ...")
    tabs_a = {m: ea.build_tables(m) for m in SAI + ["sulfate", "sulfate_ht"]}
    n_heavy_computed = 0

    pts: list[dict] = []
    done = 0
    pcache = _load_points_cache()
    print(f"points cache: {len(pcache)} sub-populations")

    def heavy(mat: str, rmed: float, sigma: float) -> dict:
        key = f"{mat}|{rmed:.3f}|{sigma:.3f}"
        if key not in pcache:
            nonlocal n_heavy_computed
            sc = scene(); n_heavy_computed += 1
            tab = ss.material_tables(mat, rmed, sigma)
            pcache[key] = dict(srf=float(ss.gmean(sc["lat"], ss.annual_srf(tab, sc["geom"], sc["A_all"], SCENE, sc["A_clr"], aux=sc["aux"]))),
                               srf_bb=float(ss.gmean(sc["lat"], ss.annual_srf(tab, sc["geom"], sc["A_all"], "broadband"))))
            _save_points_cache(pcache)
        return pcache[key]

    def point(mat: str, rmed: float, sigma: float, family: str, N: float | None = None) -> dict:
        nonlocal done
        t0 = time.time()
        sp = ea.psd_spectra(tabs_a[mat], rmed, sigma)
        colour = ea.colour_ratio(sp)
        phi = ea.solar_upscatter_per_tau(sp, ea.ANCHOR_NM)
        h = heavy(mat, rmed, sigma)
        srf_sp, srf_bb = h["srf"], h["srf_bb"]
        p = dict(material=mat, family=family, rmed_nm=float(rmed), sigma=float(sigma),
                 N=(None if N is None else float(N)), colour=float(colour), phi=float(phi), k_ext_channels=_channels(sp),
                 srf_sw_glob=float(srf_sp), srf_sw_glob_broadband=float(srf_bb),
                 scene_part=float(srf_sp / (-S0 * phi)))      # = G*C_spec (global)
        done += 1
        print(f"  [{done:3d}] {mat:8s} {family:8s} r={rmed:6.1f} s={sigma:.2f}"
              f"{'' if N is None else f' N={N:5.2f}'}: ratio {colour:6.2f}  Phi {phi:.3f}"
              f"  SRF/tau {srf_sp:7.2f} (bb {srf_bb:7.2f})  scene {p['scene_part']:.4f}"
              f"  [{time.time() - t0:.0f} s, total {(time.time() - t_start) / 60:.1f} min]",
              flush=True)
        pts.append(p)
        return p

    # ---- (i) coagulation family, four solids --------------------------------
    print("\n--- coagulation family (Sect. 2.3) on the full conversion ---")
    R: dict = {"scene": SCENE, "quick": QUICK,
               "coag_N": COAG_N.tolist(), "coag_sigma": COAG_SIGMA.tolist(),
               "envelope": dict(solids=dict(rmed_nm=ENV_RMED.tolist(), sigma=ENV_SIGMA.tolist()),
                                sulfate=dict(rmed_nm=SULF_RMED.tolist(), sigma=SULF_SIGMA.tolist())),
               "coagulation": {}, "nominal": {}}
    nominal = {}
    for mat in SAI:
        fam_pts = []
        for sg in COAG_SIGMA:
            for N in COAG_N:
                fam_pts.append(point(mat, ea.NOMINAL_RMED_NM * N ** (1 / 3), sg, "coag", N))
        ref = next(p for p in fam_pts if p["N"] == 1.0 and abs(p["sigma"] - ea.NOMINAL_SIGMA) < 1e-9)
        nominal[mat] = ref
        rat = np.array([p["colour"] for p in fam_pts])
        srf = -np.array([p["srf_sw_glob"] for p in fam_pts])      # positive, for the spread statistic
        phi = np.array([p["phi"] for p in fam_pts])
        scn = np.array([p["scene_part"] for p in fam_pts])
        med_s, p90_s, nb_s = ea.collapse_stats(rat, srf)
        med_p, p90_p, nb_p = ea.collapse_stats(rat, phi)
        R["coagulation"][mat] = dict(
            raw_drift_srf=float(srf.max() / srf.min()),
            raw_drift_phi=float(phi.max() / phi.min()),
            raw_drift_scene_part=float(scn.max() / scn.min()),
            conditioned_median_srf=med_s, conditioned_p90_srf=p90_s, n_bins_srf=nb_s,
            conditioned_median_phi=med_p, conditioned_p90_phi=p90_p, n_bins_phi=nb_p,
            scene_part_fresh=float(ref["scene_part"]),
            scene_part_range=[float(scn.min()), float(scn.max())])
        print(f"  {mat}: raw drift x{R['coagulation'][mat]['raw_drift_srf']:.2f} (Phi x{phi.max() / phi.min():.2f}, "
              f"scene part x{scn.max() / scn.min():.2f}); conditioned {med_s * 100:.1f}% / {p90_s * 100:.1f}% "
              f"(Phi alone on this grid {med_p * 100:.1f}% / {p90_p * 100:.1f}%)")
        R["nominal"][mat] = dict(colour=ref["colour"], phi=ref["phi"], srf_sw_glob=ref["srf_sw_glob"],
                                 srf_sw_glob_broadband=ref["srf_sw_glob_broadband"], scene_part=ref["scene_part"])

    # ---- (ii) single-lognormal envelope, master curve --------------------------
    print("\n--- single-lognormal envelope (Sect. 2.4) on the full conversion ---")
    env: dict[str, list[dict]] = {}
    for mat in SAI:
        env[mat] = [point(mat, rm, sg, "envelope") for rm in ENV_RMED for sg in ENV_SIGMA]
    env["sulfate"] = [point("sulfate", rm, sg, "envelope") for rm in SULF_RMED for sg in SULF_SIGMA]

    def arr(mats, key, families=("envelope",)):
        return np.array([p[key] for m in mats for p in pts
                         if p["material"] == m and p["family"] in families])

    R["master"] = {}
    # conditioned half-spreads of the full conversion AND of Phi on the same
    # (sub-sampled) points, so the two are comparable bin for bin
    for mat in SAI + ["sulfate"]:
        rat, srf, phi = arr([mat], "colour"), -arr([mat], "srf_sw_glob"), arr([mat], "phi")
        med, p90, nb = ea.collapse_stats(rat, srf)
        mp, p90p, _ = ea.collapse_stats(rat, phi)
        R["master"][f"{mat} alone"] = dict(median=med, p90=p90, n_bins=nb, n_points=int(rat.size),
                                           phi_median=mp, phi_p90=p90p,
                                           colour_range=[float(rat.min()), float(rat.max())])
        print(f"  {mat} alone: conditioned {med * 100:.1f}% / {p90 * 100:.1f}% (Phi on same points {mp * 100:.1f}% / {p90p * 100:.1f}%)")
    for label, mats in [("pooled low-index", LOW), ("pooled all five", SAI + ["sulfate"])]:
        rat, srf, phi = arr(mats, "colour"), -arr(mats, "srf_sw_glob"), arr(mats, "phi")
        med, p90, nb = ea.collapse_stats(rat, srf)
        mp, p90p, _ = ea.collapse_stats(rat, phi)
        R["master"][label] = dict(median=med, p90=p90, n_bins=nb, n_points=int(rat.size), phi_median=mp, phi_p90=p90p)
        print(f"  {label}: conditioned half-spread {med * 100:.1f}% (median) / {p90 * 100:.1f}% (p90), {nb} bins"
              f" (Phi on same points {mp * 100:.1f}% / {p90p * 100:.1f}%)")
    # the quartic fit (same construction as the Phi master curve; fit to -SRF)
    rat_low, srf_low = arr(LOW, "colour"), -arr(LOW, "srf_sw_glob")
    print("  low-index fit of -<SRF_SW>_yr/tau(449):")
    mc_low = ea.master_curve(rat_low, srf_low)
    rat_all, srf_all = arr(SAI + ["sulfate"], "colour"), -arr(SAI + ["sulfate"], "srf_sw_glob")
    print("  all-five fit:")
    mc_all = ea.master_curve(rat_all, srf_all)

    def fit_record(mc, rat, srf, comps):
        resid = mc(rat) / srf - 1.0
        return dict(degree=4, compositions=comps, coeff_increasing=mc.coeff_increasing,
                    log10_ratio_range=list(mc.log10_ratio_range),
                    ratio_range=[float(10 ** mc.log10_ratio_range[0]), float(10 ** mc.log10_ratio_range[1])],
                    rms_resid=float(np.sqrt(np.mean(resid ** 2))), max_abs_resid=float(np.max(np.abs(resid))),
                    quantity="-<SRF_SW>_yr / tau_meas(449) [W m^-2], global mean, CERES spectral scene")
    R["master"]["fit_low_index"] = fit_record(mc_low, rat_low, srf_low, LOW)
    R["master"]["fit_all_compositions"] = fit_record(mc_all, rat_all, srf_all, SAI + ["sulfate"])
    # residual of each family against the low-index fit; alumina offset
    R["master"]["resid_by_composition_vs_low_fit"] = {}
    for mat in SAI + ["sulfate"]:
        rat, srf = arr([mat], "colour"), -arr([mat], "srf_sw_glob")
        d = srf / mc_low(rat) - 1.0
        R["master"]["resid_by_composition_vs_low_fit"][mat] = dict(
            median=float(np.median(d)), rms=float(np.sqrt(np.mean(d ** 2))), max_abs=float(np.max(np.abs(d))))
    al = R["master"]["resid_by_composition_vs_low_fit"]["alumina"]
    print(f"  alumina family vs low-index curve: median {al['median'] * 100:+.1f}%")
    # nominal (injected PSD) points against the low-index fit
    R["master"]["nominal_vs_fit"] = {}
    for mat in SAI:
        p = nominal[mat]
        R["master"]["nominal_vs_fit"][mat] = dict(colour=p["colour"], srf_exact=-p["srf_sw_glob"],
                                                  srf_fit=float(mc_low(p["colour"])),
                                                  error=float(mc_low(p["colour"]) / (-p["srf_sw_glob"]) - 1.0))
        print(f"  nominal {mat:8s}: ratio {p['colour']:.2f}, -SRF/tau {-p['srf_sw_glob']:.2f}, "
              f"fit {float(mc_low(p['colour'])):.2f} ({R['master']['nominal_vs_fit'][mat]['error'] * 100:+.1f}%)")
    # how much of the spread is the scene part (G*C_spec) rather than Phi
    scn_env = arr(SAI + ["sulfate"], "scene_part")
    R["master"]["scene_part_envelope"] = dict(min=float(scn_env.min()), max=float(scn_env.max()),
                                              median=float(np.median(scn_env)))
    for mat in SAI + ["sulfate"]:
        s = arr([mat], "scene_part")
        R["master"][f"{mat} alone"]["scene_part_range"] = [float(s.min()), float(s.max())]
    print(f"  scene part SRF/(-S0 Phi) over the envelope: {scn_env.min():.3f}-{scn_env.max():.3f}")

    # ---- (iii) agglomerate mixtures and two-component sulfate backgrounds ------
    # The conversion is exactly linear in the extinction partition at the
    # anchor channel (k_ext and k_sca*P are additive over sub-populations, so
    # the integrand of Eq. srf_sw_explicit is), hence a mixture's K_SW is the
    # anchor-extinction-weighted mean of its components' K_SW.  The colour
    # ratio is that of the mixed spectrum, built exactly as in Block A
    # (ea.coag_equilibrium_spectra; blockA.two_component_spectrum with the
    # dedicated coarse-mode table), so the abscissae match Fig. ext2alb.
    print("\n--- agglomerate mixtures and two-component sulfate backgrounds ---")
    blockA = _load("blocka", "paper2_block_a_calibrated.py")
    tab_coarse = blockA.build_tables_range("sulfate", blockA.COARSE_RAD_RANGE_M, blockA.COARSE_N_RAD, "coarse")
    comp_cache: dict[tuple, dict] = {}

    def component(mat: str, rmed: float, sigma: float, tab_a: dict) -> dict:
        """K_SW (global annual, spectral scene) and Block-A k_ext(449) of one sub-population."""
        key = (mat, round(rmed, 3), round(sigma, 3))
        if key not in comp_cache:
            t0 = time.time()
            sp = ea.psd_spectra(tab_a, rmed, sigma)
            srf = heavy(mat, rmed, sigma)["srf"]
            comp_cache[key] = dict(k449=ea.k_ext_at(sp, ea.ANCHOR_NM), k525=ea.k_ext_at(sp, blockA.SPLIT_ANCHOR_NM),
                                   srf=float(srf), colour=float(ea.colour_ratio(sp)))
            print(f"  component {mat:8s} r={rmed:7.1f} s={sigma:.2f}: ratio {comp_cache[key]['colour']:6.2f}"
                  f"  SRF/tau {srf:7.2f}  [{time.time() - t0:.0f} s]", flush=True)
        return comp_cache[key]

    def mixture_srf(parts) -> float:
        """parts: list of (component record, number weight)."""
        num = sum(w * c["k449"] * c["srf"] for c, w in parts)
        den = sum(w * c["k449"] for c, w in parts)
        return float(num / den)

    R["mixtures"] = {"agglomerate": {}, "two_component_sulfate": {}, "bimodal_family": []}
    for mat in (["silica"] if QUICK else SAI):
        for scen, fn in ea.COAG_EQUILIBRIUM_FN.items():
            spx = ea.coag_equilibrium_spectra(tabs_a[mat], fn)
            parts = [(component(mat, ea.NOMINAL_RMED_NM * N ** (1 / 3), ea.NOMINAL_SIGMA, tabs_a[mat]), f / N)
                     for N, f in fn.items()]
            srf = mixture_srf(parts)
            rec = dict(colour=float(ea.colour_ratio(spx)), k_ext_channels=_channels(spx), srf_sw_glob=srf,       # negative, like every point
                       phi=float(ea.solar_upscatter_per_tau(spx, ea.ANCHOR_NM)),
                       ratio_to_fresh=srf / nominal[mat]["srf_sw_glob"],
                       fit_error=float(mc_low(ea.colour_ratio(spx)) / (-srf) - 1.0))
            R["mixtures"]["agglomerate"][f"{mat} {scen}"] = rec
            print(f"  agglomerate {mat:8s} {scen}: ratio {rec['colour']:.2f}  SRF/tau {srf:7.2f}"
                  f"  (x{rec['ratio_to_fresh']:.3f} fresh; fit {rec['fit_error'] * 100:+.1f}%)")
    tab_coarse_ht = blockA.build_tables_range("sulfate_ht", blockA.COARSE_RAD_RANGE_M, blockA.COARSE_N_RAD, "coarse")
    for name, comps, smat, tco in (("calibrated quiet (2-comp)", blockA.CAL_QUIET, "sulfate", tab_coarse),
                                   ("post-Hunga Tonga (2-comp)", blockA.CAL_POSTHT, "sulfate_ht", tab_coarse_ht)):   # round 42
        spx = blockA.two_component_spectrum(tabs_a[smat], tco, comps)
        parts = []
        for (rmed, sg, frac), tab_a in zip(comps, (tabs_a[smat], tco)):
            c = component(smat, rmed, sg, tab_a)
            parts.append((c, frac / c["k525"]))          # number weight per unit total k(525)
        srf = mixture_srf(parts)
        rec = dict(colour=float(ea.colour_ratio(spx)), k_ext_channels=_channels(spx), srf_sw_glob=srf,
                   phi=float(ea.solar_upscatter_per_tau(spx, ea.ANCHOR_NM)),
                   fit_error=float(mc_low(ea.colour_ratio(spx)) / (-srf) - 1.0))
        R["mixtures"]["two_component_sulfate"][name] = rec
        print(f"  {name}: ratio {rec['colour']:.2f}  SRF/tau {srf:7.2f}  (fit {rec['fit_error'] * 100:+.1f}%)")
    for fc in (np.array([0.0, 0.40]) if QUICK else np.linspace(0.0, 0.40, 9)):   # bimodal family: coarse share 0..40 % at 525 nm
        comps = [(60.0, 1.6, 1 - fc), (1500.0, 1.8, fc)]
        spx = blockA.two_component_spectrum(tabs_a["sulfate"], tab_coarse, comps)
        parts = []
        for (rmed, sg, frac), tab_a in zip(comps, (tabs_a["sulfate"], tab_coarse)):
            c = component("sulfate", rmed, sg, tab_a)
            parts.append((c, frac / c["k525"]))
        srf = mixture_srf(parts)
        R["mixtures"]["bimodal_family"].append(dict(coarse_share_525=float(fc), colour=float(ea.colour_ratio(spx)),
                                                    k_ext_channels=_channels(spx), srf_sw_glob=srf))
    R["mixtures"]["components"] = {f"{k[0]} r{k[1]:.0f} s{k[2]:.2f}": v for k, v in comp_cache.items()}

    # Phi master curve of Block A, for the comparison in the text
    ba = OUT_DIR / "block_a_calibrated.json"
    if ba.exists():
        with ba.open() as fh:
            A = json.load(fh)
        R["phi_master_reference"] = dict(
            coag_conditioned={m: A["A2"][m]["conditioned_median"] for m in SAI},
            master_resid={k: A["A3"][k] for k in ("pooled low-index", "pooled") if k in A["A3"]},
            fit_rms_low=A["A3"]["master_fit"].get("rms_resid"))

    R["points"] = pts
    R["runtime_min"] = (time.time() - t_start) / 60.0
    print(f"heavy scene conversions: {n_heavy_computed} computed in this run, {len(pcache) - n_heavy_computed} read from the points cache"
          + ("" if n_heavy_computed else " (no scene data was loaded)"))
    out_json = OUT_DIR / (f"srf_master_full_quick{cfg.PAIR_TAG}.json" if QUICK else f"srf_master_full{cfg.PAIR_TAG}.json")
    with out_json.open("w") as fh:
        R["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
        json.dump(R, fh, indent=1)
    np.savetxt(OUT_DIR / (f"srf_master_full_quick{cfg.PAIR_TAG}.csv" if QUICK else f"srf_master_full{cfg.PAIR_TAG}.csv"),
               np.array([[SAI.index(p["material"]) if p["material"] in SAI else 4,
                          p["family"] == "coag", p["rmed_nm"], p["sigma"], p["N"] or 0.0,
                          p["colour"], p["phi"], p["srf_sw_glob"], p["srf_sw_glob_broadband"]] for p in pts]),
               delimiter=",", header="material_index(silica,calcite,dolomite,alumina,sulfate),is_coag,"
               f"rmed_nm,sigma,N,colour_{ea.RATIO_PAIR[0]:.0f}_{ea.RATIO_PAIR[1]:.0f},phi_{ea.ANCHOR_NM:.0f},srf_sw_glob_W_m2_per_tau,srf_sw_glob_broadband")
    print(f"\nwrote {out_json}")

    # ---- figure: the master curve of the full conversion -----------------------
    # Symbol set shared with the Phi master curve (Fig. ext2alb,
    # scripts/paper2_block_a_calibrated.py), in the same legend order.
    _apply_style()
    fig, ax = plt.subplots(figsize=(12.0 / 2.54, 0.62 * 12.0 / 2.54))
    handles = []
    for mat in SAI + ["sulfate"]:
        rat, srf = arr([mat], "colour"), -arr([mat], "srf_sw_glob")
        ax.plot(rat, srf, ".", color=COL[mat], alpha=0.45, ms=3.5)
        handles.append(plt.Line2D([], [], ls="none", marker="o", ms=5, color=COL[mat], label=mat))
    rr = np.geomspace(rat_all.min(), rat_all.max(), 200)
    handles.append(ax.plot(rr, mc_low(rr), "k-", lw=1.8, label="master curve (low index)")[0])
    handles.append(ax.plot(rr, mc_all(rr), "k:", lw=1.1, label="fit incl. alumina")[0])
    for mat in SAI:
        p = nominal[mat]
        ax.plot(p["colour"], -p["srf_sw_glob"], "*", ms=11, mfc="none", mec="k", mew=1.0, zorder=5)   # black hollow (round 10)
    handles.append(ax.plot([], [], "*", ms=10, mfc="none", mec="k", mew=1.0, label="injected PSD")[0])
    for mat in SAI:
        for sg in COAG_SIGMA:
            seq = sorted([p for p in pts if p["material"] == mat and p["family"] == "coag"
                          and abs(p["sigma"] - sg) < 1e-9], key=lambda p: p["N"])
            ax.plot([p["colour"] for p in seq], [-p["srf_sw_glob"] for p in seq], "-", lw=0.9,
                    color=COL[mat], alpha=0.9)
    handles.append(ax.plot([], [], "-", color="0.3", lw=0.9, label="coagulation, $N=1$–$12$")[0])
    for key, rec in R["mixtures"]["agglomerate"].items():
        ax.plot(rec["colour"], -rec["srf_sw_glob"], "x", color="k", ms=6, mew=1.3, zorder=4)   # black crosses (round 10)
    handles.append(plt.Line2D([], [], ls="none", marker="x", ms=6, mew=1.3, color="k", label="agglomerate mixtures"))
    for name, mk, lbl in (("calibrated quiet (2-comp)", "s", "quiet background"),
                          ("post-Hunga Tonga (2-comp)", "D", "post-Hunga Tonga")):
        rec = R["mixtures"]["two_component_sulfate"][name]
        handles.append(ax.plot(rec["colour"], -rec["srf_sw_glob"], mk, color="darkgreen", ms=7, mfc="none",
                               mew=1.4, label=lbl)[0])
    bim = R["mixtures"]["bimodal_family"]
    handles.append(ax.plot([b["colour"] for b in bim], [-b["srf_sw_glob"] for b in bim], "-", color="darkgreen",
                           lw=1, alpha=0.7, label="coarse share 0–40 %")[0])
    ax.set_xscale("log")
    ax.set_xlabel(f"measured color ratio ${ea.RATIO_LABEL}$")
    ax.set_ylabel(f"$-\\langle\\mathrm{{SRF_{{SW}}}}\\rangle_\\mathrm{{yr}}/\\tau_\\mathrm{{meas}}({ea.ANCHOR_LABEL})$  (W m$^{{-2}}$)")
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / (f"srf_master_full_quick{cfg.PAIR_TAG}.png" if QUICK else f"srf_master_full{cfg.PAIR_TAG}.png"))
    plt.close(fig)
    print(f"runtime: {R['runtime_min']:.1f} min")


if __name__ == "__main__":
    if "--points-worker" in sys.argv:
        _i, _n = sys.argv[sys.argv.index("--points-worker") + 1].split("/")
        points_worker(int(_i), int(_n))
    else:
        main()
