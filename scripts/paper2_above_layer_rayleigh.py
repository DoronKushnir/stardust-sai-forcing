"""
paper2_above_layer_rayleigh.py — the Rayleigh column ABOVE the injected
layer in the CERES top-of-atmosphere albedo (Paper 2, Sect. 3.3).

The chain needs the below-layer albedo A_b; what CERES measures is the TOA
albedo, which also contains the reflectance of the Rayleigh column above
the layer (the fraction exp(-z/H) of the Rayleigh optical depth).  Since
round 10 the pipeline converts the pair with
analyze_spectral_scene_correction.above_layer_rayleigh / below_layer_albedo
(ozone attenuation of the ultraviolet part with the Lacis & Hansen 1974
profile shape).  This script documents that conversion:

  * Delta A = A_TOA - A_b, insolation-weighted global means (all-sky and
    clear-sky), for the central treatment and the two bounds (no ozone
    attenuation; the full above-layer column), and
  * its effect on the silica conversion: Eq. (srf_sw_explicit) with the
    below-layer pair against the TOA pair.

Writes outputs/paper2/above_layer_rayleigh.json.
Usage: python scripts/paper2_above_layer_rayleigh.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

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

OUT = _PARENT / "outputs" / "paper2" / "above_layer_rayleigh.json"
SCENE = ss.SCENE_CENTRAL
VARIANTS = {"central (ozone above the scattering altitude, Lacis-Hansen profile)": None,
            "no_o3_upper_bound": 0.0,
            "full_o3_column_lower_bound": 1.0}


def main() -> None:
    c = ss.load_ceres_albedos(below_layer=False)          # the TOA pair
    lat, A_toa, Ac_toa = c["lat"], c["A_all"], c["A_clr"]
    geom = ss.month_geometry(lat)
    aux = ss.load_scene_aux()
    tab = ss.material_tables("silica", ea.NOMINAL_RMED_NM, ea.NOMINAL_SIGMA)

    lam = np.geomspace(0.25e-6, 4.0e-6, srfgeo.N_LAM_GEO)
    s_l = ea.solar_spectrum(lam)
    s_l /= np.trapezoid(s_l, lam)
    f_above = float(np.exp(-ss.Z_LAYER_KM / ss.H_RAYLEIGH_KM))
    tau_ab = ss.rayleigh_tau(lam) * f_above
    res = dict(z_layer_km=ss.Z_LAYER_KM, H_rayleigh_km=ss.H_RAYLEIGH_KM, f_rayleigh_above=f_above,
               tau_rayleigh_above_solar_weighted=float(np.trapezoid(s_l * tau_ab, lam)),
               tau_rayleigh_above_550nm=float(ss.rayleigh_tau(np.array([0.55e-6]))[0] * f_above),
               o3_above_du=ss.O3_DU * ss.O3_ABOVE_FRAC,
               o3_profile=dict(shape="Lacis & Hansen 1974", b_km=ss.O3_PROFILE_B_KM, c_km=ss.O3_PROFILE_C_KM),
               pipeline_applies=bool(ss.APPLY_ABOVE_LAYER_RAYLEIGH))
    print(f"above-layer Rayleigh fraction exp(-z/H) = {f_above:.4f}; solar-weighted tau_above = "
          f"{res['tau_rayleigh_above_solar_weighted']:.2e} (550 nm: {res['tau_rayleigh_above_550nm']:.2e})")

    w_lat = np.cos(np.deg2rad(lat))
    ins_month = np.array([geom[tag][1] @ geom[tag][0] for tag in ss.MONTHS])   # (12, lat)

    def glob(x):
        ok = np.isfinite(x)
        return float(np.nansum(x * ins_month * w_lat) / np.sum((ins_month * w_lat)[ok]))

    srf_toa = ss.annual_srf(tab, geom, A_toa, SCENE, Ac_toa, aux=aux)
    g_toa = ss.gmean(lat, srf_toa)
    for key, frac in VARIANTS.items():
        A_b, Ac_b = np.full_like(A_toa, np.nan), np.full_like(Ac_toa, np.nan)
        r_above = np.zeros_like(A_toa)
        for m, tag in enumerate(ss.MONTHS):
            mu_c, W = geom[tag]
            r_above[m], rbar = ss.above_layer_rayleigh(mu_c, W, o3_scatter_frac=frac)
            A_b[m] = ss.below_layer_albedo(A_toa[m], r_above[m], rbar)
            Ac_b[m] = ss.below_layer_albedo(Ac_toa[m], r_above[m], rbar)
        dA, dAc = A_toa - A_b, Ac_toa - Ac_b
        band = np.abs(lat) <= 60
        r = dict(delta_A_allsky_global=glob(dA), delta_A_clearsky_global=glob(dAc),
                 delta_A_allsky_range_le60=[float(np.nanmin(dA[:, band])), float(np.nanmax(dA[:, band]))],
                 r_above_global=glob(np.where(np.isfinite(dA), r_above, np.nan)), rbar_above=rbar)
        srf_b = ss.annual_srf(tab, geom, np.nan_to_num(A_b), SCENE, np.nan_to_num(Ac_b), aux=aux)
        g_b = ss.gmean(lat, srf_b)
        rel = srf_b / srf_toa - 1.0
        r["silica_conversion"] = dict(
            glob_with_toa_albedo=g_toa, glob_with_below_layer_albedo=g_b,
            rel_change_global=float(g_b / g_toa - 1.0),
            rel_change_zonal_median_le60=float(np.nanmedian(rel[band])),
            rel_change_zonal_max_abs=float(np.nanmax(np.abs(rel))),
            sign="positive = |K_SW| larger with the (darker) below-layer albedo")
        print(f"[{key}] Delta A: all-sky {r['delta_A_allsky_global']:.2e}, clear-sky {r['delta_A_clearsky_global']:.2e}"
              f" (|lat|<=60 range {r['delta_A_allsky_range_le60'][0]:.2e}..{r['delta_A_allsky_range_le60'][1]:.2e});"
              f" r_above {r['r_above_global']:.2e}")
        print(f"[{key}] silica conversion {g_toa:.3f} -> {g_b:.3f}: "
              f"{r['silica_conversion']['rel_change_global'] * 100:+.2f}% global, "
              f"{r['silica_conversion']['rel_change_zonal_median_le60'] * 100:+.2f}% zonal median, "
              f"{r['silica_conversion']['rel_change_zonal_max_abs'] * 100:.2f}% max")
        res[key] = r

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as fh:
        res["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
        json.dump(res, fh, indent=1)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
