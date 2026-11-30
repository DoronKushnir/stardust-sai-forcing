"""paper2_fig3_decomposition.py -- where the chain/MODTRAN ratio of the Fig.-3
reproduction comes from (Paper 2 round 33; the author: "There still remains a
difference of 1.07 between the chain and MODTRAN for clear sky. What is the
source of it? Can we improve it?").

The published Fig. 3 of Lederer et al. (2026) is the daily integral of the
per-angle MODTRAN columns of CSVFiles/modtran_python_runs (every latitude at
its daytime cosines, day 91).  This script integrates those per-angle values
over the day with the hour-angle quadrature of the chain (declination of
day 91 as in the model group's day_length.py), and the chain's adding kernel
and exact doubling--adding column evaluated on the same columns
(outputs/paper2/modtran_fixed_angle*.json, scripts/paper2_modtran_fixed_angle.py)
the same way, so that the Fig.-3 ratio separates into

  (digitized curve / integrated columns) x (scene of the old reproduction /
  the columns' own surface) x (kernel / exact column) x (exact column / MODTRAN),

and the last factor is tested term by term with the variants of
paper2_modtran_fixed_angle.py: the layer with MODTRAN's wavelength sampling of
the aerosol file (_sap), MODTRAN's solar spectrum in place of the 6000-K
Planck (_sun), the ozone below the layer (_o3b), and all three (_sap_sun_o3b).

Writes outputs/paper2/fig3_decomposition.json.
Usage: python scripts/paper2_fig3_decomposition.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_PARENT = Path(__file__).resolve().parent.parent
OUT = _PARENT / "outputs" / "paper2"
CSV = _PARENT / "CSVFiles"
OBLIQUITY_DEG = 23.446                    # as the model group's day_length.py (climlab)
DAYS_PER_YEAR = 365.2422
BANDS = [(0, 15), (15, 35), (35, 55), (55, 75), (0, 80)]
TAGS = ["", "_r32", "_sap", "_sun", "_o3b", "_sap_sun_o3b", "_rab_o3m", "_o3b_rab_o3m", "_sap_o3b_rab_o3m", "_l144", "_sap_l144", "_sap_sun_notop", "_sap_sun_o3m_kto3m", "_sap_sun_rab_ktrab", "_sap_sun_o3b_kto3b"]
# "" = the operational kernel (round 33b) on the columns, exact column of the round-32 form; "_r32" = the record of rounds 31-32 (kernel of rounds 25-32, Planck weight);
# "_sap_o3b_rab_o3m" = the complete exact column (the reference's layer sampling, measured solar spectrum, ozone below, Rayleigh above, ozone above per direction);
# the other tags are the single-term tests of round 33 on the old base (their exact columns are what the text quotes)


def declination(doy: float) -> float:
    lam = (doy - 80.0) * 2.0 * np.pi / DAYS_PER_YEAR
    return float(np.arcsin(np.sin(np.deg2rad(OBLIQUITY_DEG)) * np.sin(lam)))


def day_integral(lat_deg: float, doy: float, mu_s, F_s, n: int = 2001) -> float:
    """24-h mean of a quantity sampled at daytime cosines mu_s (F_s), by hour-angle quadrature: F(mu0(h)) is
    interpolated linearly between the samples and taken linear in mu0 below the smallest sample (zero at the
    terminator).  Returns (1/2pi) int F dh over daylight."""
    mu_s = np.asarray(mu_s, float); F_s = np.asarray(F_s, float)
    o = np.argsort(mu_s); mu_s, F_s = mu_s[o], F_s[o]
    dec = declination(doy); phi = np.deg2rad(lat_deg)
    c0 = np.clip(-np.tan(phi) * np.tan(dec), -1.0, 1.0); h0 = float(np.arccos(c0))
    if h0 <= 0.0:
        return 0.0
    h = np.linspace(0.0, h0, n)
    m = np.clip(np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(h), 0.0, None)
    F = np.interp(m, mu_s, F_s)
    small = m < mu_s[0]
    F[small] = F_s[0] * m[small] / mu_s[0]
    return float(np.trapezoid(F, h) / np.pi)


def daily_table(cases: list[dict], keys=("modtran", "kernel", "exact", "eq3"), doy: int = 91) -> dict:
    """{lat: {key: 24-h mean forcing per Tg of the 10-Tg layer [W m-2 Tg-1]}} from the per-angle rows of one day."""
    lats = sorted({r["lat"] for r in cases})
    out = {}
    for L in lats:
        rows = [r for r in cases if r["lat"] == L]
        mu = [r["mu0"] for r in rows]
        d = {}
        for k in keys:
            v = [r.get(k) for r in rows]
            if any(x is None for x in v):
                continue
            d[k] = day_integral(L, doy, mu, v) / 10.0
        out[L] = d
    return out


def band_mean(tab: dict, key: str, lo: float, hi: float) -> float:
    L = np.array(sorted(tab)); v = np.array([tab[l].get(key, np.nan) for l in L])
    s = (np.abs(L) >= lo) & (np.abs(L) < hi) & np.isfinite(v)
    w = np.cos(np.deg2rad(L[s]))
    return float(np.sum(w * v[s]) / np.sum(w))


def main() -> None:
    dig = np.loadtxt(CSV / "Lederer2026_Fig3_modtran.csv", delimiter=",", skiprows=1)
    lf = json.load(open(OUT / "lederer_fig3.json"))
    rec = dict(note="daily integrals (hour-angle quadrature, day 91) of the per-angle MODTRAN columns behind Fig. 3 of "
                    "Lederer et al. (2026) and of the chain on the same columns (outputs/paper2/modtran_fixed_angle<tag>.json); "
                    "cos-weighted band means over |latitude| bands; 'dig' = the digitized published MODTRAN curve, "
                    "'fig8_chain' = the chain of the earlier reproduction (scene solved to the model's annual-mean clear-sky "
                    "albedo, outputs/paper2/lederer_fig3.json); forcing per Tg [W m-2 Tg-1]",
               variants={})
    for tag in TAGS:
        fn = OUT / f"modtran_fixed_angle{tag}.json"
        if not fn.exists():
            print(f"(no {fn.name})"); continue
        d = json.load(open(fn))
        cases = [r for r in d["cases"] if r["day"] == 91]
        tab = daily_table(cases)
        for L in tab:
            tab[L]["dig"] = float(np.interp(L, dig[:, 0], dig[:, 1]))
        v = dict(setup=d["setup"], per_lat={str(L): tab[L] for L in tab}, bands={})
        print(f"\n=== variant '{tag or 'base'}': {d['setup']}")
        print(f"{'band':>6} | {'int/dig':>7} | {'kern/MOD':>8} {'exact/MOD':>9} {'kern/exact':>10} | {'fig8/dig':>8} {'fig8/kern':>9}")
        for lo, hi in BANDS:
            key = f"{lo}-{hi}" if (lo, hi) != (0, 80) else "global_le80"
            M, k, e, dg = (band_mean(tab, x, lo, hi) for x in ("modtran", "kernel", "exact", "dig"))
            f8 = lf["bands"][key] if key in lf["bands"] else lf["global_le80"]
            b = dict(modtran_int=M, kernel=k, exact=e, dig=dg, fig8_chain=f8["chain"],
                     int_over_dig=M / dg, kernel_over_modtran=k / M, exact_over_modtran=e / M, kernel_over_exact=k / e,
                     fig8_over_dig=f8["chain"] / dg, fig8_over_kernel=f8["chain"] / k)
            v["bands"][key] = b
            print(f"{key:>6} | {b['int_over_dig']:7.3f} | {b['kernel_over_modtran']:8.3f} {b['exact_over_modtran']:9.3f} {b['kernel_over_exact']:10.3f} "
                  f"| {b['fig8_over_dig']:8.3f} {b['fig8_over_kernel']:9.3f}")
        # the per-angle medians by cosine bin from the record, for the text
        v["by_mu0"] = {k: {m: (x[m]["median"] if x.get(m) else None) for m in ("kernel", "exact")} for k, x in d["by_mu0"].items()}
        rec["variants"][tag or "base"] = v
    with open(OUT / "fig3_decomposition.json", "w") as fh:
        rec["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
        json.dump(rec, fh, indent=1)
    print("\nwrote outputs/paper2/fig3_decomposition.json")


if __name__ == "__main__":
    main()
