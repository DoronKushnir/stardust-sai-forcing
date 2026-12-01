"""paper2_above_layer_decomposition.py -- the kernel-variant scene records behind the decomposition of the above-layer
terms (Sect. 3; derived_numbers.json 'above_layer': the silica totals ~14 % = measured solar spectrum + four column
terms + ozone in the scene solves, ~3 % = the spectrum alone, ~6 % = the total for N = 8 coagulated silica).

Each variant is analyze_spectral_scene_correction.py run with its environment switches at the present configuration
(paper2_config: anchor, optics conventions); the record is written under its own tag and the adopted record
spectral_scene.json is not touched:

  notop          SPECSCENE_ABOVE_LAYER=0 SPECSCENE_SOLVE_O3=0                        -> spectral_scene_notop.json
  nosolveo3      SPECSCENE_SOLVE_O3=0                                                -> spectral_scene_nosolveo3.json
  planck_notop   the first with SAGE_SOLAR_SPECTRUM=planck (6000-K Planck weight)    -> spectral_scene_planck_notop.json

The scene script also rewrites figures/spectral_scene_correction.png and outputs/spectral_scene_correction.csv; this
wrapper restores both after each variant.  It checks that no cache file is created or modified by a variant run (the caches carry no solar weight).

Usage: .venv/bin/python scripts/paper2_above_layer_decomposition.py [--only notop nosolveo3 planck_notop]
then   .venv/bin/python scripts/paper2_derived_numbers.py
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_PARENT = Path(__file__).resolve().parent.parent
OUT = _PARENT / "outputs" / "paper2"
SIDE = [_PARENT / "figures" / "spectral_scene_correction.png", _PARENT / "outputs" / "spectral_scene_correction.csv"]   # written by every run of the scene script
VARIANTS = {
    "notop": dict(SPECSCENE_ABOVE_LAYER="0", SPECSCENE_SOLVE_O3="0"),
    "nosolveo3": dict(SPECSCENE_SOLVE_O3="0"),
    "planck_notop": dict(SPECSCENE_ABOVE_LAYER="0", SPECSCENE_SOLVE_O3="0", SAGE_SOLAR_SPECTRUM="planck"),
}


def cache_state() -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import analyze_extinction_to_albedo as ea
    return {p.name: p.stat().st_mtime_ns for p in Path(ea.CACHE_DIR).glob("*")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    args = ap.parse_args()
    before = cache_state()
    for name in args.only:
        env = dict(os.environ, SPECSCENE_OUT_TAG="_" + name, **VARIANTS[name])
        tmp = Path(tempfile.mkdtemp())
        keep = [f for f in SIDE if f.exists()]
        for f in keep:
            shutil.copy2(f, tmp / f.name)
        log = OUT / f"log_spectral_scene_{name}.txt"
        print(f"[above-layer] {name}: {VARIANTS[name]} -> spectral_scene_{name}.json", flush=True)
        with open(log, "w") as fh:
            rc = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "analyze_spectral_scene_correction.py")],
                                env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=_PARENT).returncode
        for f in keep:
            shutil.copy2(tmp / f.name, f)
        if rc:
            sys.exit(f"{name}: exit {rc}, see {log}")
    after = cache_state()
    changed = sorted(k for k in after if before.get(k) != after[k])
    print("[above-layer] cache files created or modified by the variant runs:", changed or "none")


if __name__ == "__main__":
    main()
