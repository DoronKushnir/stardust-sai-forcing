"""Upgrade check of the line-by-line gas caches (Paper 2, round 54, referee report 3, comment 3).

The round-51 fix integrates each gas column on its own interval.  The default cache names of
validate_q_lbl.layer_spectra (lbl_layer_z*) and analyze_lw_above_layer.gas_spectra_above (lw_above_z*)
did not change, so an installation holding pre-fix caches would have read them under the corrected
default.  Both functions now accept a cache only if its stored columns equal the columns of the current
quadrature, and rebuild it otherwise.

This script demonstrates that, without any line-by-line calculation:
  1. (report only) which default caches present in CSVFiles/cache are current and which are pre-fix
     and would be rebuilt; in the paper's working tree all are current (rebuilt in round 51);
  2. a pre-fix cache, i.e. the cache of the earlier construction (the *_overlap_* files, which are
     the old algorithm), placed under the default name in a scratch cache directory, is rejected:
     the function reports it stale and goes on to rebuild (stopped here at the first HITRAN call).
     The pre-fix caches store no columns and are rejected for that reason;
  2b. a cache that stores columns differing from the current ones (the current cache with its columns
     scaled by 1.10, the size of the pre-fix excess) is rejected by the column comparison;
  3. the overlap path (COLUMN_QUADRATURE=overlap, the record of the old construction) still reads
     its own column-less caches.

Output: outputs/paper2/lbl_cache_upgrade_check.json
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

_THIS = Path(__file__).resolve()
ROOT = _THIS.parents[1]
sys.path.insert(0, str(_THIS.parent))
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "paper2" / "lbl_cache_upgrade_check.json"


class RebuildStarted(Exception):
    pass


def _load(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), _THIS.parent / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _stop_rebuild():
    raise RebuildStarted


def probe(fn, *args):
    """'accepted' if fn returns from the cache, 'rejected' if it starts a rebuild."""
    try:
        fn(*args)
        return "accepted"
    except RebuildStarted:
        return "rejected"


def prefix_copy(prefix_file: Path, current_file: Path, dst: Path, sources: set):
    """Place a pre-fix cache at dst: the stored pre-fix file of the earlier construction if present,
    otherwise the current cache in the pre-fix format (the same arrays without the stored columns,
    which the pre-fix code did not write)."""
    import numpy as np
    if prefix_file.exists():
        shutil.copy(prefix_file, dst)
        sources.add("stored pre-fix files (*_overlap_*)")
    else:
        d = {k: v for k, v in np.load(current_file).items() if not k.startswith("col_")}
        np.savez(dst, **d)
        sources.add("current caches in the pre-fix format (no stored columns)")


def main():
    vq = _load("validate_q_lbl.py")
    lwab = vq.lwab
    real_cache = Path(lwab.CACHE_DIR)
    lwab.hapi_local = _stop_rebuild          # any rebuild stops before the first HITRAN call
    rec = {"rule": "a cache is read only if its stored col_<gas> equal the columns of the current "
                   "quadrature to 1e-6 relative; otherwise it is rebuilt",
           "layer_spectra": {}, "gas_spectra_above": {}}

    # 1. current default caches, real directory
    # only the caches present are tested (a fresh clone builds them on demand)
    layers = [(lo, hi) for lo, hi in zip(vq.EDGES_KM[:-1], vq.EDGES_KM[1:])
              if (real_cache / f"lbl_layer_z{lo:g}-{hi:g}_s{vq.NU_STEP}.npz").exists()]
    nodes = [zk for zk in lwab.ALT_NODES_KM if (real_cache / f"lw_above_z{zk:.0f}_s{lwab.NU_STEP}.npz").exists()]
    if not layers and not nodes:
        print("no line-by-line caches present; run validate_q_lbl.py or analyze_lw_above_layer.py first")
        return 1
    rec["layer_spectra"]["current_default_caches"] = {
        f"{lo:g}-{hi:g}": probe(vq.layer_spectra, lo, hi) for lo, hi in layers}
    rec["gas_spectra_above"]["current_default_caches"] = {
        f"{zk:g}": probe(lwab.gas_spectra_above, zk) for zk in nodes}

    # 2. pre-fix caches under the default names, scratch directory
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        vq.CACHE_DIR = tmp
        lwab.CACHE_DIR = tmp
        res_l, res_a, sources = {}, {}, set()
        for lo, hi in layers:
            src = real_cache / f"lbl_layer_overlap_z{lo:g}-{hi:g}_s{vq.NU_STEP}.npz"
            dst = tmp / f"lbl_layer_z{lo:g}-{hi:g}_s{vq.NU_STEP}.npz"
            prefix_copy(src, real_cache / dst.name, dst, sources)
            res_l[f"{lo:g}-{hi:g}"] = probe(vq.layer_spectra, lo, hi)
        for zk in nodes:
            src = real_cache / f"lw_above_overlap_z{zk:.0f}_s{lwab.NU_STEP}.npz"
            dst = tmp / f"lw_above_z{zk:.0f}_s{lwab.NU_STEP}.npz"
            prefix_copy(src, real_cache / dst.name, dst, sources)
            res_a[f"{zk:g}"] = probe(lwab.gas_spectra_above, zk)
        rec["prefix_cache_source"] = sorted(sources)
        rec["layer_spectra"]["prefix_cache_under_default_name"] = res_l
        rec["gas_spectra_above"]["prefix_cache_under_default_name"] = res_a
        # 2b. a cache that stores columns, but those of the other construction: the current interval cache
        #     with its columns scaled to the pre-fix excess (x1.10) must be rejected by the column comparison
        import numpy as np
        res_l, res_a = {}, {}
        for lo, hi in layers:
            name = f"lbl_layer_z{lo:g}-{hi:g}_s{vq.NU_STEP}.npz"
            d = dict(np.load(real_cache / name))
            if not any(k.startswith("col_") for k in d):
                continue                       # a pre-fix cache: nothing to scale (step 1 lists it)
            for k in [k for k in d if k.startswith("col_")]:
                d[k] = d[k] * 1.10
            np.savez(tmp / name, **d)
            res_l[f"{lo:g}-{hi:g}"] = probe(vq.layer_spectra, lo, hi)
        for zk in nodes:
            name = f"lw_above_z{zk:.0f}_s{lwab.NU_STEP}.npz"
            d = dict(np.load(real_cache / name))
            if not any(k.startswith("col_") for k in d):
                continue                       # a pre-fix cache: nothing to scale (step 1 lists it)
            for k in [k for k in d if k.startswith("col_")]:
                d[k] = d[k] * 1.10
            np.savez(tmp / name, **d)
            res_a[f"{zk:g}"] = probe(lwab.gas_spectra_above, zk)
        rec["layer_spectra"]["columns_of_other_construction"] = res_l
        rec["gas_spectra_above"]["columns_of_other_construction"] = res_a
        vq.CACHE_DIR = real_cache
        lwab.CACHE_DIR = real_cache

    # 3. the overlap construction accepts its own caches (only those present; a fresh clone has none)
    vq.LBL_COLUMNS, vq.COL_TAG = "masked", "_overlap"
    lwab.ABOVE_COLUMNS = "masked"
    rec["layer_spectra"]["overlap_path_own_caches"] = {
        f"{lo:g}-{hi:g}": probe(vq.layer_spectra, lo, hi) for lo, hi in layers
        if (real_cache / f"lbl_layer_overlap_z{lo:g}-{hi:g}_s{vq.NU_STEP}.npz").exists()}
    rec["gas_spectra_above"]["overlap_path_own_caches"] = {
        f"{zk:g}": probe(lwab.gas_spectra_above, zk) for zk in nodes
        if (real_cache / f"lw_above_overlap_z{zk:.0f}_s{lwab.NU_STEP}.npz").exists()}

    def allv(d, v):
        return all(x == v for x in d.values())
    ok = (allv(rec["layer_spectra"]["prefix_cache_under_default_name"], "rejected")
          and allv(rec["gas_spectra_above"]["prefix_cache_under_default_name"], "rejected")
          and allv(rec["layer_spectra"]["columns_of_other_construction"], "rejected")
          and allv(rec["gas_spectra_above"]["columns_of_other_construction"], "rejected")
          and allv(rec["layer_spectra"]["overlap_path_own_caches"], "accepted")
          and allv(rec["gas_spectra_above"]["overlap_path_own_caches"], "accepted"))
    rec["passed"] = ok
    OUT.write_text(json.dumps(rec, indent=1))
    for k in ("layer_spectra", "gas_spectra_above"):
        for case, d in rec[k].items():
            vals = sorted(set(d.values()))
            print(f"{k:18s} {case:34s} {len(d):2d} files: {', '.join(vals)}")
    print("PASSED" if ok else "FAILED", "->", OUT)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
