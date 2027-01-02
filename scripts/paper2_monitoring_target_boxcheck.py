"""paper2_monitoring_target_boxcheck.py -- test of the separable box conversion of paper2_monitoring_target.py.

The study takes the shortwave conversion of a particle state in a 1000-km box as its conversion on the zonal scene of the
band times R_box, the box-to-band ratio of the per-cell map of the injected silica size distribution.  Here the per-cell
spectral conversion (the call of analyze_srf_maps.spectral_map) is computed for other states and materials on a sample of
band-months, on every second longitude, and the box-to-band ratio of each state is compared with that of the injected
silica size distribution computed on the same cells.

Reported per sampled state: over the boxes of the sampled band-months, the root mean square and the largest absolute value
of R_box(state) / R_box(injected silica) - 1, in per cent of the shortwave conversion; and for the injected silica state the
same against R_box of the cached map (all longitudes), which measures the longitude subsampling.

Output: outputs/paper2/monitoring_target_boxcheck.json
Usage:  python scripts/paper2_monitoring_target_boxcheck.py [--jobs 5]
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
SAMPLE_BANDS = [(-50, -40), (0, 10), (20, 30), (40, 50)]
SAMPLE_MONTHS = [0, 6]; MONTH_NAMES = {0: "January", 6: "July"}
LON_STEP = 2
STATES = [("silica", "injected"), ("silica", "coag_largest"), ("silica", "envelope_smallest"), ("silica", "envelope_largest_narrow"),
          ("calcite", "injected"), ("alumina", "injected"), ("alumina", "coag_largest")]
_G = {}


def state_of(mat: str, tag: str):
    pts = C.truth_points(mat)
    coag = [p for p in pts if p["family"] == "coag"]; env = [p for p in pts if p["family"] == "envelope"]
    sig0 = min(p["sigma"] for p in coag)
    if tag == "injected":
        p = next(p for p in coag if p["N"] == 1.0 and p["sigma"] == sig0)
    elif tag == "coag_largest":
        p = max((p for p in coag if p["sigma"] == sig0), key=lambda p: p["N"])
    elif tag == "envelope_smallest":
        p = min(env, key=lambda p: (p["rmed_nm"], p["sigma"]))
    else:
        p = min((p for p in env if p["rmed_nm"] == max(q["rmed_nm"] for q in env)), key=lambda p: p["sigma"])
    return p["rmed_nm"], p["sigma"]


def _one(task):
    import warnings; warnings.simplefilter("ignore")
    if not _G:
        mp = C.load("srfmaps", "analyze_srf_maps.py"); ss = mp.specscene
        c = mp.load_ceres()
        _G.update(mp=mp, ss=ss, c=c, geom=ss.month_geometry(c["lat"]), aux=ss.load_scene_aux(per_cell=True))
    mp, ss, c, aux = _G["mp"], _G["ss"], _G["c"], _G["aux"]
    mat, tag, (lo, hi), mth = task
    rmed, sigma = state_of(mat, tag)
    tab = ss.material_tables(mat, rmed, sigma)
    lat = c["lat"]; rows = np.where((lat >= lo) & (lat < hi))[0]; lons = np.arange(0, len(c["lon"]), LON_STEP)
    mu_c, W = _G["geom"][mp.MONTHS[mth]]
    nl, nx = len(rows), len(lons); ix = np.ix_(rows, lons)
    aux_row = dict(f_cld=aux["f_cld"][mth][ix].reshape(-1), p_cld=aux["p_cld"][mth][ix].reshape(-1), t_cld=aux["t_cld"][mth][ix].reshape(-1),
                   ler=aux["ler"][mth][ix].reshape(nl * nx, -1), lat=np.repeat(np.asarray(aux["lat"], float)[rows], nx), month=mth + 1)
    srf = ss.srf_month(tab, mu_c, np.repeat(W[rows], nx, axis=0), c["A_clim"][mth][ix].reshape(-1), mp.SCENE,
                       np.nan_to_num(c["A_clr_clim"][mth][ix].reshape(-1), nan=0.0), aux=aux_row)
    return task, srf.reshape(nl, nx), rmed, sigma


def main(jobs: int) -> None:
    import multiprocessing as mpc
    sc = C.load("mtscene", "paper2_monitoring_target_scene.py")
    nbx = sc.n_boxes(); z = np.load(OUT / "srf_maps_cache.npz"); lat = z["lat"]; lon = z["lon"]; wl = np.cos(np.deg2rad(lat))
    tasks = [(mat, tag, b, mth) for mat, tag in STATES for b in SAMPLE_BANDS for mth in SAMPLE_MONTHS]
    res = {}
    with mpc.get_context("spawn").Pool(jobs) as pool:
        for i, (task, srf, rmed, sigma) in enumerate(pool.imap_unordered(_one, tasks)):
            res[task] = (srf, rmed, sigma); print(f"  {i + 1}/{len(tasks)} {task}", flush=True)
    lons = np.arange(0, len(lon), LON_STEP)

    def rbox(srf, b):
        ib = sc.BANDS.index(b); rows = (lat >= b[0]) & (lat < b[1])
        kb = np.nansum(srf * wl[rows, None], axis=0) / wl[rows].sum()
        ov = sc.overlap(lon[lons] + 0.5 * (LON_STEP - 1), int(nbx[ib]))
        return (ov @ kb) / ov.sum(axis=1) / kb.mean()

    R = dict(note=__doc__.split("Output:")[0].strip(), longitude_step=LON_STEP, sample_bands=[f"{lo:+d}..{hi:+d}" for lo, hi in SAMPLE_BANDS],
             sample_months=[MONTH_NAMES[k] for k in SAMPLE_MONTHS], states={})
    SCN = np.load(OUT / "monitoring_target_scene.npz")
    for mat, tag in STATES:
        d, dm = [], []; per = {}
        for b in SAMPLE_BANDS:
            for mth in SAMPLE_MONTHS:
                r = rbox(res[(mat, tag, b, mth)][0], b); r0 = rbox(res[("silica", "injected", b, mth)][0], b)
                x = (r / r0 - 1) * 100; d.append(x)
                ib = sc.BANDS.index(b); rm = SCN["R_box"][sc.MONTHS.index(mth) if mth in sc.MONTHS else 0, ib, :int(nbx[ib])]
                dm.append((r / rm - 1) * 100)
                per[f"{b[0]:+d}..{b[1]:+d} {MONTH_NAMES[mth]}"] = dict(rms=float(np.sqrt(np.mean(x ** 2))), max_abs=float(np.abs(x).max()))
        d = np.concatenate(d); dm = np.concatenate(dm)
        R["states"][f"{mat} {tag}"] = dict(
            rmed_nm=res[(mat, tag, SAMPLE_BANDS[0], SAMPLE_MONTHS[0])][1], sigma=res[(mat, tag, SAMPLE_BANDS[0], SAMPLE_MONTHS[0])][2],
            box_ratio_against_injected_silica_pct=dict(rms=float(np.sqrt(np.mean(d ** 2))), max_abs=float(np.abs(d).max()), n_boxes=int(d.size)),
            by_band_month=per,
            box_ratio_against_cached_map_pct=dict(rms=float(np.sqrt(np.mean(dm ** 2))), max_abs=float(np.abs(dm).max())))
        print(f"{mat:8s} {tag:24s} R_box(state)/R_box(injected silica) - 1: rms {np.sqrt(np.mean(d ** 2)):.2f} %, max {np.abs(d).max():.2f} % | against the cached map: rms "
              f"{np.sqrt(np.mean(dm ** 2)):.2f} %", flush=True)
    R["config"] = __import__("paper2_config").record_meta()
    json.dump(R, open(OUT / "monitoring_target_boxcheck.json", "w"), indent=1, default=float)
    print("wrote", OUT / "monitoring_target_boxcheck.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=5)
    main(ap.parse_args().jobs)
