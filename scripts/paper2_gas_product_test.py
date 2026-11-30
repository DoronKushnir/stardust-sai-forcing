"""paper2_gas_product_test.py -- the gas-absorption term in the operational
chain (Paper 2 round 32).

Runs the central scene ('spectral_obs': CERES albedo pair, MODIS cloud layer,
TEMIS spectral surface) with analyze_spectral_scene_correction.srf_month for
each SAI material with (a) no gas absorption (the paper's chain), (b) gas in
the kernel only (scene solved without it), (c) gas in the albedo solves and
the kernel, and reports the annual global conversion per unit tau449 and its
ratios, the zonal profile and the clear/cloudy states.

Writes outputs/paper2/gas_product_test.json.
Usage: python scripts/paper2_gas_product_test.py [--materials silica ...]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
sys.path.insert(0, str(_PARENT))
_ss = importlib.util.spec_from_file_location("ss", _THIS.parent / "analyze_spectral_scene_correction.py")
ss = importlib.util.module_from_spec(_ss); _ss.loader.exec_module(ss)
srfgeo, ext2alb = ss.srfgeo, ss.ext2alb
OUT = _PARENT / "outputs" / "paper2"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--materials", nargs="*", default=None)
    args = ap.parse_args()
    t0 = time.time()
    c = ss.load_ceres_albedos()
    lat = c["lat"]; A_all, A_clr = c["A_all"], c["A_clr"]
    aux = ss.load_scene_aux()
    geom = ss.month_geometry(lat)
    r0, s0 = srfgeo.NOMINAL_RMED_NM, srfgeo.NOMINAL_SIGMA
    mats = args.materials or list(ext2alb.SAI_MATERIALS)
    w = np.cos(np.deg2rad(lat))
    gm = lambda y: float(np.sum(y * w) / np.sum(w))
    rec = dict(note="annual global SRF per unit tau449 of the central scene with gas absorption off / in the kernel only / full "
                    "(scripts/gas_absorption.py); W from the model group's ERA5-based seasonal reference states",
               lat=lat.tolist(), materials={})
    for name in mats:
        tab = ss.material_tables(name, r0, s0)
        out = {}
        for mode, gas in (("no_gas", False), ("kernel_only", "kernel_only"), ("full", True)):
            months, clr, cld, f_m = [], [], [], []
            for m, tag in enumerate(ss.MONTHS):
                mu_c, W = geom[tag]
                diag = {}
                months.append(ss.srf_month(tab, mu_c, W, A_all[m], "spectral_obs", A_clr[m], aux=ss.aux_month(aux, m), diag=diag, gas=gas))
                clr.append(diag["srf_clear_state"]); cld.append(diag["srf_cloudy_state"]); f_m.append(diag["f_cloud"])
            srf = np.mean(months, axis=0)
            out[mode] = dict(global_mean=gm(srf), zonal=srf.tolist(), global_clear_state=gm(np.mean(clr, axis=0)),
                             global_cloudy_state=gm(np.mean(cld, axis=0)), f_cld_mean=gm(np.mean(f_m, axis=0)))
            print(f"  {name:10s} {mode:12s}: global {gm(srf):+.3f} W m-2 per tau449 (clear state {out[mode]['global_clear_state']:+.3f}, cloudy {out[mode]['global_cloudy_state']:+.3f})  [{time.time() - t0:.0f} s]", flush=True)
        for mode in ("kernel_only", "full"):
            out[mode]["ratio_to_no_gas"] = out[mode]["global_mean"] / out["no_gas"]["global_mean"]
            out[mode]["zonal_ratio"] = (np.array(out[mode]["zonal"]) / np.array(out["no_gas"]["zonal"])).tolist()
        print(f"  {name}: kernel-only x{out['kernel_only']['ratio_to_no_gas']:.3f}, full x{out['full']['ratio_to_no_gas']:.3f}")
        rec["materials"][name] = out
    with open(OUT / "gas_product_test.json", "w") as fh:
        rec["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
        json.dump(rec, fh, indent=1)
    print("wrote outputs/paper2/gas_product_test.json")


if __name__ == "__main__":
    main()
