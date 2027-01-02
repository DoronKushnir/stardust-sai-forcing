#!/usr/bin/env python
"""reproduce.py -- regenerate the records, tables and figures of the paper and compare them with the reference.

    python reproduce.py                 # tier 'joins': no external data (seconds)
    python reproduce.py --tier particle # + the particle calculation and the three-channel conditioning
                                        #   (needs the solar spectrum file, see data/PROVENANCE.md; ~10 min)
    python reproduce.py --tier full     # + every step that needs CERES, the surface LER climatology, AIRS, HITRAN
                                        #   (see data/PROVENANCE.md; about a day of computing)
    python reproduce.py --list          # print the step table
    python reproduce.py --no-seed ...   # do not copy the reference records into outputs/ first

How it works.  The scripts read and write under outputs/ and figures/, exactly as in the working repository of
the paper.  This driver first seeds outputs/ with
  records/shipped/    the records of the steps that cannot be rerun from public material (the two-dimensional
                      model sweep and the runs made with the model group's code, the MODTRAN comparisons, the
                      AIRS and EPIC reductions, the check against the Part-1 code), and
  records/reference/  the records of every other step as used in the paper,
then reruns the steps of the chosen tier, and finally compares every regenerated record with
records/reference/ (tools/compare_records.py) and checks the manuscript tables against the records
(scripts/paper2_tables.py --check).

What the comparison means.  Every compared record is labelled by how the copy under outputs/ was obtained in this run:
  fresh    calculated in this run from the input data (optical constants, solar spectrum, scene data);
  cached   recomputed in this run, but from stored records or cached points (a join of shipped or reference records, or
           the master curves from srf_master_full_points.json): it tests the join, not the calculation behind its inputs;
  seeded   not touched by any step of the tier: the file is the reference copy itself and agrees trivially.
The driver writes the labels to logs/record_kinds.json and the comparison prints the three counts separately.  Only the
'fresh' count is a regeneration test.  In tier 'full' every record of records/reference/ is 'fresh' or 'cached'; in the
lower tiers the records of the slower steps are 'seeded'.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
W = "scripts/paper2_make_figures.py"       # figure wrapper: journal style, figure written to figures/

# (tier, command, environment, what it writes).  A step whose description starts with 'JOIN:' recomputes its record from
# stored records or cached points (records/shipped, records/reference, srf_master_full_points.json); every other step
# calculates its record from the input data.  The distinction is carried into the comparison (see KIND below).
STEPS = [
    ("particle", ["scripts/paper2_block_a_calibrated.py"], {}, "block_a_calibrated.json; Figs. ext2alb_details, ext2alb_master"),
    ("full", ["scripts/paper2_layer_temperature.py"], {}, "layer_temperature.json: the temperature of the layer from a reanalysis climatology (needs fetch/fetch_layer_temperature.py)"),
    ("full", ["scripts/analyze_spectral_scene_correction.py"], {}, "spectral_scene.json (about 50 min)"),
    ("full", [W, "scripts/analyze_srf_lw.py"], {"LW_FORM": "local"}, "srf_lw.json, first pass with the local longwave form (does not read lw_full_column.json)"),
    ("full", [W, "scripts/analyze_lw_above_layer.py"], {}, "lw_above_layer.json; Fig. lw_above_layer"),
    ("full", [W, "scripts/validate_q_lbl.py"], {}, "validate_q_lbl.json; Fig. validate_q_lbl"),
    ("full", [W, "scripts/analyze_srf_geometry.py"], {"LW_FORM": "local"}, "srf_geometry.json, first pass with the local longwave form: the optical depth per teragram and the local-form keys that the full-column steps read (about 20 min)"),
    ("full", [W, "scripts/analyze_q_profile.py"], {}, "q_profile.json; Fig. q_profile"),
    ("full", [W, "scripts/analyze_q_maps.py"], {}, "q_maps.json; Fig. q_maps"),
    ("full", [W, "scripts/validate_q_pinatubo.py"], {}, "validate_q_pinatubo.json; Fig. validate_q_pinatubo"),
    ("full", [W, "scripts/validate_q_pinatubo.py"], {"Q_SCENE": "piecewise"}, "validate_q_pinatubo_piecewise.json"),
    ("full", ["scripts/paper2_pinatubo_temperature_series.py", "heating"], {}, "pinatubo_heating_series.json: the calculated heating Q(z, t)"),
    ("full", [W, "scripts/paper2_pinatubo_temperature_series.py"], {}, "pinatubo_temperature_test.json; Fig. pinatubo_temperature_series (needs fetch/fetch_pinatubo_temperature.py)"),
    ("full", ["scripts/paper2_cloud_state_average.py"], {}, "cloud_state_average.json"),
    ("full", ["scripts/paper2_cloud_tau_stats.py"], {}, "cloud_tau_stats.json"),
    ("full", ["scripts/paper2_gas_product_test.py"], {}, "gas_product_test.json (about 15 min)"),
    ("full", ["scripts/paper2_above_layer_rayleigh.py"], {}, "above_layer_rayleigh.json"),
    ("full", [W, "scripts/analyze_srf_maps.py", "--recompute"], {}, "srf_maps.json, srf_maps_cache.npz; Fig. srf_maps (about 7 h)"),
    ("full", [W, "scripts/paper2_srf_master_full.py", "--recompute"], {}, "srf_master_full.json (about 13 h on one core; --points-worker i/n runs it in parallel)"),
    ("full", [W, "scripts/paper2_column_test_figure.py"], {}, "Fig. column_test"),
    ("full", ["scripts/paper2_geometry_audit.py"], {}, "geometry_audit.json"),
    ("full", ["scripts/paper2_lw_fdh_column.py"], {}, "lw_fdh_column.json: the local longwave adjustment against a line-by-line full-column adjustment (HITRAN; the layer spectra are cached, about 40 s per layer)"),
    ("full", ["scripts/paper2_lw_full_column.py"], {}, "lw_full_column.json: the full-column longwave factor on the observed scene by latitude, the adopted longwave factor of the product"),
    ("full", [W, "scripts/analyze_srf_lw.py"], {}, "srf_lw.json; Fig. srf_lw: second pass, with the full-column factor rebuilt above"),
    ("full", [W, "scripts/analyze_srf_geometry.py"], {}, "srf_geometry.json; Figs. srf_geometry, srf_scene_factors: second pass, with the full-column factor rebuilt above (about 20 min)"),
    ("full", ["scripts/paper2_adjustment_time.py"], {}, "adjustment_time.json: the time scale of the stratospheric temperature adjustment (HITRAN)"),
    ("full", ["scripts/paper2_cloudy_lbl.py"], {}, "cloudy_lbl.json: the heating form against the exact line-by-line heating on cloudy columns (HITRAN)"),
    ("full", ["scripts/paper2_heating_terms.py"], {}, "heating_terms.json: the term-by-term longwave budget of the layer on the observed scene"),
    ("full", ["scripts/paper2_product_uncertainty_local.py", "--points"], {}, "product_uncertainty_local_points.npz: the exact local shortwave conversion of every particle state in every band and month (about 40 min on 6 cores)"),
    ("full", ["scripts/paper2_ref6_lw_monthly.py", "--terms"], {}, "ref6_lw_monthly_terms.npz: the explicit spectral monthly longwave terms of every particle state, band and month (needs the AIRS scene)"),
    ("full", ["scripts/paper2_cloud_depth_share.py"], {}, "cloud_depth_share.json: the share of the operational forcing carried by thick cloud (about 25 min)"),
    ("full", ["scripts/paper2_lbl_column_fix_effect.py"], {}, "lbl_column_fix_effect.json: the effect of the layer-column quadrature correction, both constructions (HITRAN)"),
    ("full", ["scripts/paper2_above_layer_decomposition.py"], {}, "spectral_scene_notop.json, _nosolveo3.json, _planck_notop.json: the scene variants behind the above-layer totals (about 15 min each)"),
    ("particle!", ["scripts/paper2_srf_master_full.py"], {}, "JOIN: srf_master_full.json from the cached points (srf_master_full_points.json)"),
    ("particle", ["scripts/analyze_multiband_conditioning.py"], {}, "multiband_conditioning.json"),
    ("particle", ["scripts/paper2_product_uncertainty.py"], {}, "product_uncertainty.json: the joint retrieval-to-product experiment (about 15 min)"),
    ("particle", ["scripts/paper2_product_uncertainty_local.py"], {}, "JOIN: product_uncertainty_local.json: the joint experiment in local monthly cells, from the cached local conversions (product_uncertainty_local_points.npz; about 30 min). The cache itself is rebuilt by --points in tier full"),
    ("joins", ["scripts/paper2_master_curves_figure.py"], {}, "Fig. master_curves"),
    ("joins", ["scripts/validate_q_rrtmg.py"], {}, "JOIN: validate_q_rrtmg.json"),
    ("joins", [W, "scripts/paper2_modtran_cloudy_figure.py"], {}, "Fig. modtran_cloudy"),
    ("joins", [W, "scripts/paper2_modtran_fixed_angle_figure.py"], {}, "Fig. modtran_fixed_angle"),
    ("joins", ["scripts/paper2_fig3_decomposition.py"], {}, "JOIN: fig3_decomposition.json"),
    ("joins", ["scripts/paper2_part1_numbers.py"], {}, "JOIN: part1_numbers.json"),
    ("joins", ["scripts/paper2_sweep_lw_steps.py"], {}, "JOIN: sweep_lw_steps.json"),
    ("joins", ["scripts/paper2_sweep_lw_steps.py"], {"SWEEP_SET": "rerun2611", "SWEEP_TARGET": "matched_zero"}, "JOIN: sweep_lw_steps_rerun2611_az.json (the sweep of the paper)"),
    ("joins", ["scripts/derive_diffusivity.py"], {}, "diffusivity.json"),
    ("joins", ["scripts/paper2_derived_numbers.py"], {}, "JOIN: derived_numbers.json"),
    ("joins", ["scripts/paper2_expected_model_heldout.py"], {}, "JOIN: expected_model_heldout.json from the shipped per-case components and sweep records"),
    ("joins", ["scripts/paper2_pinatubo_export_range.py"], {}, "JOIN: pinatubo_export_range.json"),
    ("joins", ["scripts/paper2_heating_temperature_scale.py"], {}, "JOIN: heating_temperature_scale.json: the temperature scale of the heating under the damping times fitted to Pinatubo"),
    ("joins", ["scripts/paper2_validation_domain.py"], {}, "JOIN: validation_domain.json and tables/validation_domain.tex"),
    ("joins", ["scripts/paper2_disort_compare.py"], {}, "JOIN: disort_compare.json: the instantaneous longwave terms against the discrete-ordinate runs of data/disort/"),
    ("joins", ["scripts/paper2_error_budget.py"], {}, "JOIN: error_budget.json"),
    ("joins", ["scripts/paper2_tables.py"], {}, "JOIN: outputs/paper2/tables/*.tex and the manuscript-table check"),
    ("joins", ["scripts/paper2_product_uncertainty_table.py"], {}, "JOIN: outputs/paper2/tables/product_uncertainty.tex"),
    ("joins", ["scripts/paper2_product_uncertainty_table.py", "--check"], {}, "the manuscript copy of the product-uncertainty table against the record"),
    ("joins", ["scripts/paper2_monitoring_target_table.py"], {}, "JOIN: outputs/paper2/tables/monitoring_target.tex from monitoring_target_coag.json"),
    ("joins", ["scripts/paper2_monitoring_target_table.py", "--check"], {}, "the manuscript copy of the monitoring-target table against the record"),
]
ORDER = {"joins": 0, "particle": 1, "full": 2}


def seed() -> None:
    for sub in ("shipped", "reference"):
        src = ROOT / "records" / sub / "outputs"
        for p in src.rglob("*"):
            if p.is_file():
                d = ROOT / "outputs" / p.relative_to(src); d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, d)
    cache = ROOT / "records" / "shipped" / "CSVFiles"
    for p in cache.rglob("*"):
        if p.is_file():
            d = ROOT / "CSVFiles" / p.relative_to(cache); d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, d)


def main() -> int:
    args = sys.argv[1:]
    if "--list" in args:
        for tier, cmd, env, what in STEPS:
            print(f"{tier:9s} {' '.join(cmd):62s} {' '.join(f'{k}={v}' for k, v in env.items()):18s} {what}")
        return 0
    tier = args[args.index("--tier") + 1] if "--tier" in args else "joins"
    if tier not in ORDER:
        print("unknown tier", tier); return 2
    (ROOT / "outputs" / "paper2").mkdir(parents=True, exist_ok=True); (ROOT / "figures").mkdir(exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    if "--no-seed" not in args:
        seed()
    failed = []
    kind: dict[str, str] = {}                       # record path under outputs/ -> 'fresh' | 'cached' (absent = seeded)
    for t, cmd, env, what in STEPS:
        if t.endswith("!"):
            if t[:-1] != tier:
                continue
        elif ORDER[t] > ORDER[tier]:
            continue
        name = Path(cmd[-1] if cmd[-1].endswith(".py") else next(c for c in cmd[::-1] if c.endswith(".py"))).stem
        log = ROOT / "logs" / (name + ("_" + "_".join(env.values()) if env else "") + ".txt")
        t0 = time.time()
        before = {p: p.stat().st_mtime_ns for p in (ROOT / "outputs").rglob("*") if p.is_file()}
        with open(log, "w") as fh:
            rc = subprocess.call([PY] + cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                                 env={**os.environ, "MPLBACKEND": "Agg", **env})
        print(f"{'ok  ' if rc == 0 else 'FAIL'} {' '.join(cmd)}  ({time.time() - t0:.0f} s)  -> {what}", flush=True)
        if rc:
            failed.append(name)
        else:                                       # the records this step wrote: every file under outputs/ that it created or changed
            for p in (ROOT / "outputs").rglob("*"):
                if p.is_file() and before.get(p) != p.stat().st_mtime_ns:
                    kind[str(p.relative_to(ROOT / "outputs"))] = "cached" if what.startswith("JOIN:") else "fresh"
    import json as _json
    _json.dump(dict(tier=tier, seeded="--no-seed" not in args, kind=kind), open(ROOT / "logs" / "record_kinds.json", "w"), indent=1)
    rc_cmp = subprocess.call([PY, "tools/compare_records.py"], cwd=ROOT, stdout=open(ROOT / "logs" / "compare_records.txt", "w"))
    print("\n".join((ROOT / "logs" / "compare_records.txt").read_text().splitlines()[-4:]))
    if failed:
        print("failed steps:", ", ".join(failed), "(see logs/)")
    return 1 if (failed or rc_cmp) else 0


if __name__ == "__main__":
    sys.exit(main())
