#!/usr/bin/env python3
"""Change of the solar heating of the stratosphere caused by the scattering layer (mW m^-2 per Tg of
silica above 175 hPa), read from the MODTRAN 6 columns already run for the cloudy-column test
(outputs/paper2/modtran_cloudy_runs: equatorial column, 300-2500 nm, gray surface 0.1 / 0.3, stratus
cloud of optical depth 0-20 at 2-3 km, five solar zenith angles, with and without the 10-Tg silica
layer at 18-22 km).

For each case the net downward solar flux at every level is read from the TAPE6 flux table,
    N(z) = thermal up - thermal down - (UP-DN-DIR) ,
and the solar absorption between two levels is the difference of N.  The change with the layer is
given for the stratosphere above the tropopause level Z_TROP, split into below the layer, the layer
itself (18-22 km) and above it, per teragram (the layer is 10 Tg; division by 10 assumes linearity),
at each solar angle and as an equinox daily mean at the equator.

Limits: 300-2500 nm (no absorption below 300 nm), one equatorial column, 10 Tg.
Check only.  Output: outputs/paper2/solar_heating.json
"""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import numpy as np

_PARENT = Path(__file__).resolve().parent.parent
RUNS = _PARENT / "outputs" / "paper2" / "modtran_cloudy_runs"
OUT = _PARENT / "outputs" / "paper2" / "solar_heating.json"
HDR = "INTEGRATED COOLING RATES AND VERTICAL FLUXES"
Z_TROP, Z_LO, Z_HI = 17.0, 18.0, 22.0
BURDEN_TG = 10.0


def table(fn: str) -> np.ndarray:
    L = open(fn).read().splitlines()
    k = [i for i, l in enumerate(L) if HDR in l][0]
    rows = []
    for l in L[k + 5:]:
        s = re.findall(r"-?\d+\.\d+(?:[eE][-+]?\d+)?", l)
        if len(s) < 9:
            break
        rows.append([float(x) for x in s][-9:])
    return np.array(rows)       # alt, p, cool, cool_nodir, up-dn-dir, th_up, th_dn, sol_up, sol_dn


def net_down(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    n = t[:, 5] - t[:, 6] - t[:, 4]
    direct_toa = t[-1, 5] + t[-1, 7] - t[-1, 6] - t[-1, 8] - t[-1, 4]
    return t[:, 0], n, float(direct_toa)


def daily_mean(mu0: np.ndarray, per_incident: np.ndarray, s0: float) -> float:
    """Equinox daily mean at the equator of mu0 S f(mu0), f interpolated in mu0."""
    h = np.linspace(-np.pi / 2, np.pi / 2, 2001)
    m = np.cos(h)
    o = np.argsort(mu0)
    f = np.interp(m, mu0[o], per_incident[o])
    return float(np.trapezoid(m * s0 * f, h) / (2.0 * np.pi))


def main() -> None:
    R: dict = {"z_trop_km": Z_TROP, "layer_km": [Z_LO, Z_HI], "units": "mW m^-2 per Tg", "scenes": {}}
    files = sorted(glob.glob(str(RUNS / "nolayer" / "cloudy_CASE*.tp6")))
    by: dict = {}
    for fn in files:
        m = re.search(r"(cloudy_CASE\d+)_ALB(\d+)_TAUC([\d.]+)_ZNTH(\d+)\.tp6", fn)
        fl = str(RUNS / "layer" / (Path(fn).stem + "_LAYER.tp6"))
        if not Path(fl).exists():
            continue
        z0, n0, d0 = net_down(table(fn)); z1, n1, d1 = net_down(table(fl))
        g = lambda z, n, zz: float(np.interp(zz, z, n))                       # noqa: E731
        ab = lambda z, n, a, b: g(z, n, b) - g(z, n, a)                        # noqa: E731  absorbed between a and b
        top0, top1 = z0[-1], z1[-1]
        seg = {"below layer": (Z_TROP, Z_LO), "layer": (Z_LO, Z_HI), "above layer": (Z_HI, min(top0, top1)),
               "stratosphere": (Z_TROP, min(top0, top1))}
        d = {k: 1e3 * (ab(z1, n1, *v) - ab(z0, n0, *v)) / BURDEN_TG for k, v in seg.items()}
        d["base_stratosphere_W_m2"] = ab(z0, n0, Z_TROP, top0)
        d["toa_forcing"] = 1e3 * (n1[-1] - n0[-1]) / BURDEN_TG
        mu0 = float(np.cos(np.deg2rad(int(m.group(4)))))
        by.setdefault((int(m.group(2)) / 100, float(m.group(3))), []).append((mu0, d0 / mu0, d))
    print(f"{'albedo':>6s} {'tau_c':>5s} | daily mean [mW m^-2 per Tg]: below / layer / above / stratosphere | TOA forcing | "
          "stratosphere at mu0 = " + "  ".join("0.10 0.29 0.50 0.69 1.00".split()))
    for (alb, tc), lst in sorted(by.items()):
        lst.sort(key=lambda x: x[0])
        mu = np.array([x[0] for x in lst]); s0 = float(np.mean([x[1] for x in lst]))
        dm = {k: daily_mean(mu, np.array([x[2][k] / (x[0] * s0) for x in lst]), s0)
              for k in ("below layer", "layer", "above layer", "stratosphere", "toa_forcing")}
        R["scenes"][f"albedo {alb:.1f}, cloud tau {tc:g}"] = dict(
            daily_mean=dm, mu0=mu.tolist(), by_angle=[x[2] for x in lst], incident_300_2500_W_m2=s0,
            stratosphere_over_toa_forcing=dm["stratosphere"] / dm["toa_forcing"])
        print(f"{alb:6.1f} {tc:5g} | {dm['below layer']:7.2f} {dm['layer']:7.2f} {dm['above layer']:7.2f} {dm['stratosphere']:7.2f} | "
              f"{dm['toa_forcing']:8.1f} | " + "  ".join(f"{x[2]['stratosphere']:6.2f}" for x in lst))
    OUT.write_text(json.dumps(R, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
