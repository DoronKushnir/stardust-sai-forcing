"""paper2_expected_model_heldout.py -- round 48 (referee comment 6): a held-out version of the 'expected model' of the sweep
comparison (Sect. 6.4, Fig. 10).

The expected model forcing of a case is, per latitude and solar-zenith bin,
    (1 - f) x chain clear state / c  +  f x chain cloudy state x R(mu0, tau_c) x B
with  c  the clear-sky closure of the sweep (median chain/model in clear sky; taken from the SAME sweep in the paper's record),
      B  the cloudy ratio of the modified scheme to the hourly two-stream aerosol (the 28 cases run with the model's code, on
         seven injection cells of the sweep),
      R  the ratio of the two-stream cloud column to the exact column at fixed angle (single-column tests; independent of the sweep).
Its global mean is therefore  E = A / c + B x C0  per case, with A and C0 independent of c and B.

'components':  runs the sweep twice (c = 1 and c = 2, B = 1) through validate_srf_model.py with a private record tag, captures the
               per-case expected shortwave forcing, and stores A and C0 per case in outputs/paper2/expected_model_components.json.
               Needs the model group's sweep fields (Models/transport_paper_rerun2611); about 2 x the sweep's run time.
'heldout' (default): reads the components and the per-case records of the paper's sweep and evaluates the expected model with c
               calibrated on one part of the cases and applied to the rest -> outputs/paper2/expected_model_heldout.json.

Usage:  SWEEP_SET=rerun2611 SWEEP_TARGET=matched_zero SWEEP_CLOUD=model_state python scripts/paper2_expected_model_heldout.py components
        python scripts/paper2_expected_model_heldout.py
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

_PARENT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = _PARENT / "outputs" / "paper2"
COMP = OUT / "expected_model_components.json"


def components(c_val: float) -> None:
    """One pass of the sweep with clear closure c_val and B = 1; per-case expected SW forcing -> a temporary json."""
    import validate_srf_model as vsm
    assert vsm.SWEEP_SET == "rerun2611" and vsm.SWEEP_TARGET == "matched_zero" and vsm.MODEL_STATE, "set SWEEP_SET, SWEEP_TARGET, SWEEP_CLOUD"
    tag = f"_tmpheldout_c{c_val:g}"
    vsm.SET_TAG = vsm.SET_TAG + tag                      # private tag: nothing of the paper's records is overwritten
    orig_excess, orig_predict = vsm.model_excess_factors, vsm.predict_case
    store = {}

    def excess():
        d = orig_excess(); d["clear_closure"] = float(c_val); d["B_recorded"] = d["B"]; d["B"] = 1.0; d["B_mu"] = None
        store["_B_recorded"] = d["B_recorded"]
        return d

    def predict(prep, scene, opt, radii_m, bin_names):
        pred = orig_predict(prep, scene, opt, radii_m, bin_names)
        store[Path(prep).stem] = float(vsm.gmean(scene["lat"], pred["srf_sw_expected"]))
        return pred

    vsm.model_excess_factors, vsm.predict_case = excess, predict
    sys.argv = ["validate_srf_model.py", "--spectral-scene", "--lw-above", "--lw-bands"]
    vsm.main()
    json.dump(store, open(OUT / f"expected_model{tag}.json", "w"))
    # remove the private-tag by-products of the sweep script
    for p in list(OUT.glob(f"*{tag}*")) + list((_PARENT / "outputs" / "validate_srf_model").glob(f"*{tag}*")) + list((_PARENT / "figures").glob(f"*{tag}*")):
        if p.name != f"expected_model{tag}.json":
            p.unlink()


def join_components() -> None:
    e1 = json.load(open(OUT / "expected_model_tmpheldout_c1.json")); e2 = json.load(open(OUT / "expected_model_tmpheldout_c2.json"))
    B = e1.pop("_B_recorded"); e2.pop("_B_recorded")
    cases = {k: dict(A=2.0 * (e1[k] - e2[k]), C0=e1[k] - 2.0 * (e1[k] - e2[k])) for k in e1}
    json.dump(dict(note="expected shortwave forcing of the model per case = A / c + B x C0 [W m-2, global mean]: A the chain's clear state "
                        "weighted by the clear fraction, C0 its cloudy state weighted by the cloud fraction and scaled by the two-stream "
                        "cloud column's ratio to the exact column R(mu0, tau_c); from two passes of validate_srf_model.py (c = 1, 2; B = 1) "
                        "on the sweep of the paper (rerun, matched zero-aerosol control, the model's surface and clouds)",
                   B_from_28_cases=B, cases=cases, config=__import__("paper2_config").record_meta()), open(COMP, "w"), indent=1)
    (OUT / "expected_model_tmpheldout_c1.json").unlink(); (OUT / "expected_model_tmpheldout_c2.json").unlink()
    print(f"wrote {COMP}  ({len(cases)} cases, B = {B:.4f})")


def heldout() -> None:
    cfg = __import__("paper2_config"); tag = cfg.SWEEP_TAG
    comp = json.load(open(COMP)); B = comp["B_from_28_cases"]
    sd = {r["case"]: r for r in csv.DictReader(open(_PARENT / "outputs" / "validate_srf_model" / f"seasonal_diagnosis_per_case_modelstate{tag}.csv"))}
    pc = {r["case"]: r for r in csv.DictReader(open(_PARENT / "outputs" / "validate_srf_model" / f"per_case_spectral_lwabove_lwbands_modelstate{tag}.csv"))}
    names = sorted(comp["cases"])
    A = np.array([comp["cases"][k]["A"] for k in names]); C0 = np.array([comp["cases"][k]["C0"] for k in names])
    season = np.array([pc[k]["season"] for k in names]); cell = np.array([k.rsplit("_", 1)[0] for k in names])
    inj = np.array([float(pc[k]["inj_lat"]) for k in names])
    m_sw = np.array([float(pc[k]["model_sw_g"]) for k in names]); p_sw = np.array([float(pc[k]["pred_sw"]) for k in names])
    p_lw = np.array([float(pc[k]["pred_lw"]) for k in names]); m_net = np.array([float(pc[k]["model_forcing_attr"]) for k in names])
    m_lw = np.array([float(pc[k]["model_lw_g"]) for k in names])
    r_clr = np.array([float(sd[k]["clr"]) / float(sd[k]["model_clr"]) for k in names])
    rec_sweep = json.load(open(OUT / f"validate_srf_model_spectral_lwabove_lwbands_modelstate{tag}.json"))["expected_model"]
    mc = json.load(open(OUT / "model_cases_compare.json"))
    mc_cells = sorted({k.rsplit("_", 1)[0] for k in (mc["cases"] if isinstance(mc["cases"], dict) else [c["case"] for c in mc["cases"]])})
    in28 = np.isin(cell, mc_cells)
    cells_sorted = sorted(set(cell), key=lambda c: (c.split("_")[1], float(c.split("deg")[0].replace("m", "-").replace("p", ""))))
    alt = np.isin(cell, cells_sorted[::2])

    def ev(cal, test, c=None, Bv=B):
        c = float(np.median(r_clr[cal])) if c is None else c
        E = A[test] / c + Bv * C0[test]
        x = E / m_sw[test]; xn = (E + p_lw[test]) / m_net[test]
        return dict(n_calibration=int(np.sum(cal)) if cal is not None else 0, n_test=int(np.sum(test)), clear_closure_used=c,
                    clear_closure_of_test_cases=float(np.median(r_clr[test])),
                    expected_over_model_sw=dict(median=float(np.median(x)), p10=float(np.percentile(x, 10)), p90=float(np.percentile(x, 90))),
                    unexplained_sw_pct=float((1 - np.median(x)) * 100),
                    expected_net_over_model_net=dict(median=float(np.median(xn)), p10=float(np.percentile(xn, 10)), p90=float(np.percentile(xn, 90)),
                                                     note="expected shortwave plus the chain's longwave, over the model's net forcing"),
                    chain_over_model_sw_median=float(np.median(p_sw[test] / m_sw[test])),
                    chain_over_expected_sw_median=float(np.median(p_sw[test] / E)))
    allc = np.ones(len(names), bool)
    S = lambda *ss: np.isin(season, ss)
    splits = {}
    for a, b in ((("DJF", "MAM"), ("JJA", "SON")), (("JJA", "SON"), ("DJF", "MAM")), (("DJF", "JJA"), ("MAM", "SON")), (("MAM", "SON"), ("DJF", "JJA")),
                 (("DJF", "SON"), ("MAM", "JJA")), (("MAM", "JJA"), ("DJF", "SON"))):
        splits[f"season: calibrate {'+'.join(a)}, predict {'+'.join(b)}"] = ev(S(*a), S(*b))
    splits["cells: calibrate even cells, predict odd"] = ev(alt, ~alt)
    splits["cells: calibrate odd cells, predict even"] = ev(~alt, alt)
    splits["cells: calibrate the 7 cells of the 28 model-code cases, predict the other cells"] = ev(in28, ~in28)
    splits["hemisphere: calibrate southern injections, predict northern"] = ev(inj < 0, inj >= 0)
    splits["hemisphere: calibrate northern injections, predict southern"] = ev(inj >= 0, inj < 0)
    med = np.array([v["expected_over_model_sw"]["median"] for v in splits.values()])
    medn = np.array([v["expected_net_over_model_net"]["median"] for v in splits.values()])
    cb = json.load(open(OUT / "lederer_fig3.json"))["columns"]["bands"]["global_le80"]
    c_ind = cb["kernel_over_run"]["bypass_daily"]
    R = dict(
        note="held-out evaluation of the model forcing expected from its documented errors, E = A / c + B x C0 per case "
             "(expected_model_components.json).  c = clear-sky closure (median chain/model clear-sky shortwave) of the CALIBRATION cases; "
             "the expected forcing is evaluated on the TEST cases only.  Ingredients: c from the sweep (calibrated, held out here); "
             "B from the 28 cases run with the model's code on seven injection cells of the sweep (the split 'calibrate the 7 cells' "
             "keeps those cells out of the test set); R(mu0, tau_c) from single-column tests at fixed angle (independent of the sweep)",
        sweep_tag=tag, n_cases=len(names), B=B, cells_of_the_28_cases=mc_cells,
        in_sample=dict(ev(allc, allc), record_value=rec_sweep["expected_over_model_sw_median"], record_clear_closure=rec_sweep["clear_closure"]),
        splits=splits,
        heldout_summary=dict(n_splits=len(splits), expected_over_model_sw_median_min=float(med.min()), expected_over_model_sw_median_max=float(med.max()),
                             expected_over_model_sw_median_mean=float(med.mean()),
                             unexplained_sw_pct_range=[float((1 - med.max()) * 100), float((1 - med.min()) * 100)],
                             unexplained_sw_abs_max_pct=float(np.max(np.abs(1 - med)) * 100),
                             expected_net_over_model_net_median_min=float(medn.min()), expected_net_over_model_net_median_max=float(medn.max()),
                             unexplained_net_abs_max_pct=float(np.max(np.abs(1 - medn)) * 100)),
        no_sweep_calibration=dict(
            note="no ingredient from the sweep forcing: c replaced by the kernel-to-modified-scheme ratio on the day-91 clear-sky MODTRAN columns "
                 "(lederer_fig3.json columns/bands/global_le80/kernel_over_run/bypass_daily; one day, one monodisperse layer), all 452 cases",
            **ev(None, allc, c=c_ind)),
        column_tests_only=dict(
            note="c = 1 and B = 1: only R(mu0, tau_c), the two-stream cloud column against the exact column at fixed angle (single-column "
                 "tests with stock RRTMG-SW; no ingredient from the sweep or from the model group's code), all 452 cases",
            **ev(None, allc, c=1.0, Bv=1.0)),
        column_tests_and_model_code=dict(note="c = 1, B from the 28 cases: no ingredient from the sweep forcing", **ev(None, allc, c=1.0)),
        no_correction=dict(note="c = 1, B = 1, R = 1: the chain itself (for reference)", chain_over_model_sw_median=float(np.median(p_sw / m_sw)),
                           chain_net_over_model_net_median=float(np.median((p_sw + p_lw) / m_net)),
                           chain_lw_over_model_lw_median=float(np.median(p_lw / m_lw))),
        per_case_spread=dict(note="expected/actual per case, in-sample c", p10=float(np.percentile((A / np.median(r_clr) + B * C0) / m_sw, 10)),
                             p90=float(np.percentile((A / np.median(r_clr) + B * C0) / m_sw, 90))),
        config=cfg.record_meta())
    json.dump(R, open(OUT / "expected_model_heldout.json", "w"), indent=1)
    print(f"in-sample expected/actual SW {R['in_sample']['expected_over_model_sw']['median']:.4f} (record {R['in_sample']['record_value']:.4f})")
    for k, v in splits.items():
        print(f"  {k:82s} c {v['clear_closure_used']:.3f} (test {v['clear_closure_of_test_cases']:.3f})  E/M SW {v['expected_over_model_sw']['median']:.3f}  net {v['expected_net_over_model_net']['median']:.3f}  n {v['n_test']}")
    print("  held-out summary:", {k: (round(x, 4) if isinstance(x, float) else x) for k, x in R["heldout_summary"].items()})
    print(f"  no sweep calibration (c = {c_ind:.3f}): E/M SW {R['no_sweep_calibration']['expected_over_model_sw']['median']:.3f}  net {R['no_sweep_calibration']['expected_net_over_model_net']['median']:.3f}")
    for k in ("column_tests_only", "column_tests_and_model_code"):
        print(f"  {k}: E/M SW {R[k]['expected_over_model_sw']['median']:.3f} ({R[k]['expected_over_model_sw']['p10']:.3f}-{R[k]['expected_over_model_sw']['p90']:.3f})  net {R[k]['expected_net_over_model_net']['median']:.3f}")
    print(f"  chain/model SW {R['no_correction']['chain_over_model_sw_median']:.3f}, net {R['no_correction']['chain_net_over_model_net_median']:.3f}; in-sample per-case E/M {R['in_sample']['expected_over_model_sw']['p10']:.3f}-{R['in_sample']['expected_over_model_sw']['p90']:.3f}; net in-sample {R['in_sample']['expected_net_over_model_net']['median']:.3f}")
    print(f"wrote {OUT / 'expected_model_heldout.json'}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "components":
        c = float(sys.argv[2]) if len(sys.argv) > 2 else None
        sys.argv = sys.argv[:1]
        if c is None:
            import subprocess
            for cv in ("1", "2"):
                subprocess.run([sys.executable, __file__, "components", cv], check=True, env=os.environ)
            join_components()
        else:
            components(c)
    elif len(sys.argv) > 1 and sys.argv[1] == "join":
        join_components()
    else:
        heldout()
