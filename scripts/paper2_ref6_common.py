"""paper2_ref6_common.py -- referee report 6 (comments 1, 2, 7, T5): shared pieces of the paper2_ref6_* scripts.

  * the particle states of the joint experiment (63 per material, srf_master_full.json) and the single-lognormal
    reference family of the estimator (41 x 12 = 492 members), exactly as paper2_product_uncertainty_local.py builds them;
  * the longwave absorption per unit anchor extinction r(lambda) of every state and family member on the 300-point
    4-50 um grid of analyze_srf_lw.py (analyze_srf_lw.lw_abs_ratio), cached in outputs/paper2/ref6_lw_abs_ratio.npz.

Usage:  python scripts/paper2_ref6_common.py [--jobs 3]        (builds the cache, ~15 min on 3 cores)
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
sys.path.insert(0, str(_PARENT)); sys.path.insert(0, str(_THIS.parent))
OUT = _PARENT / "outputs" / "paper2"
RCACHE = OUT / "ref6_lw_abs_ratio.npz"
MATS = ["silica", "calcite", "dolomite", "alumina"]
FAM_RMED = np.geomspace(80.0, 800.0, 41)
FAM_SIGMA = np.linspace(1.05, 1.60, 12)
J = lambda n: json.load(open(OUT / n))


def load(name, fn):
    sp = importlib.util.spec_from_file_location(name, _THIS.parent / fn)
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m


def truth_points(m: str) -> list:
    return [p for p in J("srf_master_full.json")["points"] if p["material"] == m]


def family_states() -> list:
    """(rmed, sigma) of the family members in the order of analyze_multiband_conditioning._family."""
    return [(float(a), float(b)) for a in FAM_RMED for b in FAM_SIGMA]


def lam_grid(lw) -> np.ndarray:
    return np.geomspace(lw.LAM_LW_UM[0] * 1e-6, lw.LAM_LW_UM[1] * 1e-6, lw.N_LAM_LW)


_G = {}


def _chunk(task):
    import warnings; warnings.simplefilter("ignore")
    if "lw" not in _G:
        _G["lw"] = load("srflw", "analyze_srf_lw.py")
    lw = _G["lw"]; lam = lam_grid(lw)
    m, kind, i0, sts = task
    return m, kind, i0, np.array([lw.lw_abs_ratio(m, [(a, b, 1.0)], lam) for a, b in sts])


def build(jobs: int = 3) -> None:
    import multiprocessing as mp
    tasks = []
    for m in MATS:
        t = [(p["rmed_nm"], p["sigma"]) for p in truth_points(m)]; f = family_states()
        for kind, sts in (("truth", t), ("fam", f)):
            for i0 in range(0, len(sts), 41):
                tasks.append((m, kind, i0, sts[i0:i0 + 41]))
    res = {}
    with mp.get_context("spawn").Pool(jobs) as pool:
        for k, (m, kind, i0, r) in enumerate(pool.imap_unordered(_chunk, tasks)):
            res[(m, kind, i0)] = r; print(f"  {k + 1}/{len(tasks)}", flush=True)
    out = {}
    for m in MATS:
        for kind in ("truth", "fam"):
            keys = sorted(k for k in res if k[0] == m and k[1] == kind)
            out[f"{m}|{kind}"] = np.concatenate([res[k] for k in keys])
        out[f"{m}|truth_rs"] = np.array([(p["rmed_nm"], p["sigma"]) for p in truth_points(m)])
    out["fam_rs"] = np.array(family_states())
    np.savez_compressed(RCACHE, **out); print("wrote", RCACHE)


def r_cache() -> dict:
    z = np.load(RCACHE)
    return {k: z[k] for k in z.files}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=3); a = ap.parse_args()
    build(min(a.jobs, 3))
