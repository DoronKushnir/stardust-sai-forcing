#!/usr/bin/env python3
"""paper2_lw_full_column.py -- round 60: the full-column longwave factor on the observed scene, by latitude.

The local longwave factor of the chain returns the layer heating H through the extra emission of the warmed
aerosol alone (escape share kappa ~ 0.48, secant 1.66).  The line-by-line columns of paper2_lw_fdh_column.py solve
the full-column fixed-dynamical-heating problem, in which the gas returns H, and give the share of H that leaves
to space: ~0.44 in the tropical column and 0.6-0.8 at higher latitudes.  This script puts that result on the
observed scene:

    L_full(phi) = I(phi) - e(phi) H(phi)

    I = int tbar r [D_a U - 2 pi B(T_lay)] dl          instantaneous effect at the top, physical secant D_a = 1.90
    H = int r [D_a (U + W) - 4 pi B(T_lay)] dl         heating, the same form as the heating observable
    U = observed AIRS all-sky spectrum carried to the layer, W = emission of the column above, tbar its transmission

    e = (I_col - L_col) / H_col                        on each clear line-by-line column, with I_col and H_col the
                                                       SAME two forms on the column and L_col its full-column value

so that the form returns the full-column value exactly on the clear columns.  e is assigned by latitude from the
tropical, midlatitude (summer and winter) and subarctic (summer and winter) columns.  Where the heating of a
material on a column is below a tenth of its instantaneous effect, e is undetermined and the value of silica on
that column is used (the gas returns the heating, so e is a property of the column).

Tests written to the record: the form with the clear-column e on the overcast columns (out of sample), the
assignment of the columns to latitude (interpolated against zonal steps), the season, and the layer temperature.

Output: outputs/paper2/lw_full_column.json
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
_sp = importlib.util.spec_from_file_location("qp", _THIS.parent / "analyze_q_profile.py")
qp = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(qp)
srflw, ext2alb = qp.srflw, qp.ext2alb

OUT = _PARENT / "outputs" / "paper2" / "lw_full_column.json"
REC = _PARENT / "outputs" / "paper2"
D_A = 1.90
D_CODE = 1.66
H_MIN_SHARE = 0.10                      # below this |H| / I on the column, e is taken from silica
ZONES = {"tropical": ("tropical",), "midlatitude": ("midlatitude summer", "midlatitude winter"),
         "subarctic": ("subarctic summer", "subarctic winter")}
NODES_DEG = {"tropical": 15.0, "midlatitude": 45.0, "subarctic": 60.0}      # latitudes of the AFGL atmospheres
STEPS_DEG = (30.0, 60.0)                                                     # zonal-step alternative
OVERCAST = {"tropical, overcast top 6 km": "tropical", "midlatitude winter, overcast top 6 km": "midlatitude winter"}
BANDS = {"0-20": (0, 20), "20-40": (20, 40), "40-60": (40, 60), "60-90": (60, 90.01)}
STATES = ("silica", "calcite", "dolomite", "alumina", "silica eq8")          # states of the line-by-line columns
# round 62: the coagulated states of the other three materials are not in the line-by-line set; they take the e of the fresh
# state of the same material on each column (the gas returns the heating, so e depends on the state only through the bands)
E_FROM = {"calcite eq8": "calcite", "dolomite eq8": "dolomite", "alumina eq8": "alumina"}
ALL_STATES = STATES + tuple(E_FROM)


def column_e(cols: dict) -> tuple[dict, dict]:
    """e of every state on every clear column, and the out-of-sample test on the overcast columns."""
    def parts(col, st):
        c = cols[col]["cases"]["shell20"][st]
        return c["local"]["irf_190"], c["local"]["H_190"], c["full"]["sarf_toa"], c["local"]["code_166"], c["local"]["kappa"]

    e, info = {}, {}
    for col in cols:
        if "overcast" in col:
            continue
        Is, Hs, Ls, _, _ = parts(col, "silica")
        e_sil = (Is - Ls) / Hs
        for st in STATES:
            I, H, L, code, kap = parts(col, st)
            own = abs(H) >= H_MIN_SHARE * abs(I)
            e.setdefault(st, {})[col] = float((I - L) / H) if own else float(e_sil)
            info.setdefault(st, {})[col] = dict(I=I, H=H, full=L, e=e[st][col], own_e=bool(own), H_over_I=H / I,
                                                form_over_full=(I - e[st][col] * H) / L, local_code_over_full=code / L,
                                                local_phys_kappa_over_full=(I - kap * H) / L, kappa=kap)
    test = {}
    for col, base in OVERCAST.items():
        if col not in cols:
            continue
        for st in STATES:
            I, H, L, code, kap = parts(col, st)
            test.setdefault(st, {})[col] = dict(I=I, H=H, full=L, e_clear=e[st][base], form_over_full=(I - e[st][base] * H) / L,
                                                local_code_over_full=code / L, local_phys_kappa_over_full=(I - kap * H) / L,
                                                e_of_this_column=float((I - L) / H) if abs(H) >= H_MIN_SHARE * abs(I) else None)
    for st, src in E_FROM.items():
        e[st] = dict(e[src])
    return e, dict(clear=info, overcast_test=test)


def e_of_lat(lat: np.ndarray, ez: dict, how: str) -> np.ndarray:
    a = np.abs(lat)
    if how == "interp":
        x = [NODES_DEG[z] for z in ZONES]; y = [ez[z] for z in ZONES]
        return np.interp(a, x, y)
    return np.where(a < STEPS_DEG[0], ez["tropical"], np.where(a < STEPS_DEG[1], ez["midlatitude"], ez["subarctic"]))


def scene(lat, which, t_lay):
    lw = qp.lwab_module()
    lam, tbar, wdown = qp.above_slab(20.0)
    U_toa = lw.airs.scene_U_toa(lam, lat, which)
    B = np.array([np.pi * ext2alb.planck_B(lam, float(t)) for t in t_lay])
    dB = np.array([np.pi * (ext2alb.planck_B(lam, float(t) + 1.0) - ext2alb.planck_B(lam, float(t))) for t in t_lay])
    ok = tbar >= lw.TBAR_MIN
    U = np.where(ok[None, :], (U_toa - wdown[None, :]) / np.where(ok, tbar, 1.0)[None, :], B)
    return lam, U, wdown, B, dB, tbar


def main() -> None:
    fdh = json.load(open(REC / "lw_fdh_column.json"))
    e_col, tests = column_e(fdh["columns"])
    geo = json.load(open(REC / "srf_geometry.json"))["per_tg"]
    lat = np.arange(-89.5, 90.0, 1.0)
    w = np.cos(np.deg2rad(lat))
    T0 = srflw.t_layer(lat)

    def mean(x, lo=None, hi=None):
        m = np.ones_like(lat, bool) if lo is None else (np.abs(lat) >= lo) & (np.abs(lat) < hi)
        return float(np.sum(x[m] * w[m]) / np.sum(w[m]))

    lam_c = np.geomspace(4.0e-6, 50.0e-6, srflw.N_LAM_LW)
    fresh = [(srflw.NOMINAL_RMED_NM, srflw.NOMINAL_SIGMA, 1.0)]
    eq8 = [(srflw.NOMINAL_RMED_NM * n ** (1 / 3), srflw.NOMINAL_SIGMA, f / n) for n, f in ext2alb.COAG_EQUILIBRIUM_FN["8 Tg/yr"].items()]

    R: dict = dict(note="full-column longwave factor on the observed scene: L = I - e H per unit tau_448 [W m^-2]; "
                        "I and H with the physical absorption secant, e from the line-by-line full-column columns",
                   D_absorption=D_A, H_min_share=H_MIN_SHARE, zones=ZONES, nodes_deg=NODES_DEG, steps_deg=STEPS_DEG,
                   T_layer_source=srflw.T_LAYER, lat=lat.tolist(), column_tests=tests, states={})

    def forms(r_c, which, T):
        lam, U, W, B, dB, tbar = scene(lat, which, T)
        r = qp.on_grid(lam, lam_c, r_c)
        tr = np.trapezoid
        I = tr(tbar[None, :] * r[None, :] * (D_A * U - 2.0 * B), lam, axis=1)
        H = tr(r[None, :] * (D_A * (U + W[None, :]) - 4.0 * B), lam, axis=1)
        # the local factor of the chain as it stands (secant 1.66, aerosol-only return)
        kap = tr(tbar[None, :] * r[None, :] * dB, lam, axis=1) / (2.0 * tr(r[None, :] * dB, lam, axis=1))
        Ic = D_CODE * tr(tbar[None, :] * r[None, :] * (U - B), lam, axis=1)
        Hc = D_CODE * tr(r[None, :] * (U + W[None, :] - 2.0 * B), lam, axis=1)
        below = tr(r[None, :] * (2.0 * B - D_A * W[None, :]), lam, axis=1)       # effect below the layer (its downward emission less the downwelling it absorbs)
        forms.below = below
        return I, H, Ic - kap * Hc, kap

    for st in ALL_STATES:
        mat = st.split()[0]
        r_c = srflw.lw_abs_ratio(mat, eq8 if st.endswith("eq8") else fresh, lam_c)
        ez = {z: float(np.mean([e_col[st][c] for c in cs])) for z, cs in ZONES.items()}
        ez_s = {z: float(e_col[st][cs[0]]) for z, cs in ZONES.items()}       # summer columns (tropical: the one column)
        ez_w = {z: float(e_col[st][cs[-1]]) for z, cs in ZONES.items()}      # winter columns
        I, H, Lloc, kap = forms(r_c, "all", T0)
        below = forms.below.copy()
        e_i = e_of_lat(lat, ez, "interp")
        L = I - e_i * H
        var = {"zonal_steps": I - e_of_lat(lat, ez, "steps") * H,
               "summer_columns": I - e_of_lat(lat, ez_s, "interp") * H,
               "winter_columns": I - e_of_lat(lat, ez_w, "interp") * H}
        # cloudy-column e where the line-by-line set has one (tropical and midlatitude winter): bracket of the cloud effect on e
        ov = tests["overcast_test"].get(E_FROM.get(st, st), {})
        ez_o = dict(ez)
        if ov.get("tropical, overcast top 6 km", {}).get("e_of_this_column") is not None:
            ez_o["tropical"] = ov["tropical, overcast top 6 km"]["e_of_this_column"]
        if ov.get("midlatitude winter, overcast top 6 km", {}).get("e_of_this_column") is not None:
            de = ov["midlatitude winter, overcast top 6 km"]["e_of_this_column"] - e_col[st]["midlatitude winter"]
            ez_o["midlatitude"] = ez["midlatitude"] + de; ez_o["subarctic"] = ez["subarctic"] + de
        var["overcast_e"] = I - e_of_lat(lat, ez_o, "interp") * H
        for dT in (-2.0, 2.0):
            I2, H2, _, _ = forms(r_c, "all", T0 + dT)
            var[f"T_layer{dT:+.0f}K"] = I2 - e_i * H2
        Ic, Hc, Lloc_c, _ = forms(r_c, "clr", T0)
        below_c = forms.below.copy()
        S: dict = dict(e_zone=ez, e_zone_summer=ez_s, e_zone_winter=ez_w, e_zone_overcast=ez_o, e_columns=e_col[st],
                       by_lat=dict(I=I.tolist(), H=H.tolist(), e=e_i.tolist(), full=L.tolist(), local=Lloc.tolist(), kappa=kap.tolist()),
                       instantaneous_note="I: effect at the top; below: effect below the layer; I - below: flux convergence of the whole column above "
                                          "the layer base (particles and gas); H: heating of the particles; H - (I - below): what the gas above the layer loses",
                       global_mean=dict(I=mean(I), H=mean(H), below=mean(below), column_heating=mean(I - below), full=mean(L), local=mean(Lloc), e_effective=(mean(I) - mean(L)) / mean(H)),
                       band_mean={b: dict(I=mean(I, *v), H=mean(H, *v), below=mean(below, *v), column_heating=mean(I - below, *v), full=mean(L, *v), local=mean(Lloc, *v)) for b, v in BANDS.items()},
                       clear_sky_global=dict(I=mean(Ic), H=mean(Hc), below=mean(below_c), column_heating=mean(Ic - below_c), full=mean(Ic - e_i * Hc), local=mean(Lloc_c)),
                       variants_global={k: mean(v) for k, v in var.items()})
        S["full_over_local_global"] = S["global_mean"]["full"] / S["global_mean"]["local"]
        S["variants_relative"] = {k: v / S["global_mean"]["full"] - 1.0 for k, v in S["variants_global"].items()}
        if mat in geo:
            g = geo[mat]; tpt = g["tau449_per_tg"]
            sw = g["sw_per_tg_spectral"] / tpt
            lw_loc = g.get("lw_per_tau_local", g["lw_per_tau"]); net_loc = sw + lw_loc      # the local form of the model comparison
            if st.endswith("eq8"):
                S["per_tg_note"] = "coagulated state: longwave per unit optical depth only"
            else:
                S["per_tau"] = dict(sw=sw, lw_local_product=lw_loc, lw_local_here=S["global_mean"]["local"],
                                    lw_full=S["global_mean"]["full"], net_local_product=net_loc,
                                    net_full=sw + S["global_mean"]["full"])
                S["per_tg"] = dict(tau448_per_tg=tpt, sw=sw * tpt, lw_local_product=lw_loc * tpt,
                                   lw_full=S["global_mean"]["full"] * tpt, net_local_product=net_loc * tpt,
                                   net_full=(sw + S["global_mean"]["full"]) * tpt,
                                   net_full_over_local=(sw + S["global_mean"]["full"]) / net_loc,
                                   I_top=mean(I) * tpt, H_particles=mean(H) * tpt, below=mean(below) * tpt,
                                   column_heating=mean(I - below) * tpt, adjusted=S["global_mean"]["full"] * tpt,
                                   escape_share_effective=S["global_mean"]["e_effective"],
                                   lw_over_sw_full=-S["global_mean"]["full"] / sw)
                S["net_variants_relative"] = {k: (sw + v) / (sw + S["global_mean"]["full"]) - 1.0 for k, v in S["variants_global"].items()}
        R["states"][st] = S
        print(f"\n=== {st}: e zones {json.dumps({k: round(v, 3) for k, v in ez.items()})}")
        print(f"  global per tau: I {mean(I):.3f}  H {mean(H):.3f}  full {mean(L):.3f}  local {mean(Lloc):.3f}  full/local {S['full_over_local_global']:.3f}")
        print("  bands full/local:", {b: round(v["full"] / v["local"], 3) for b, v in S["band_mean"].items()})
        print("  variants (rel. to full):", {k: round(v, 4) for k, v in S["variants_relative"].items()})
        if "per_tg" in S:
            p = S["per_tg"]
            print(f"  per Tg: sw {p['sw']:.4f} lw_full {p['lw_full']:.4f} (local product {p['lw_local_product']:.4f})  net {p['net_full']:.4f} (was {p['net_local_product']:.4f})")
            print("  net variants:", {k: round(v, 4) for k, v in S["net_variants_relative"].items()})
        print("  overcast test form/full:", {k[:12]: round(v["form_over_full"], 3) for k, v in tests["overcast_test"].get(E_FROM.get(st, st), {}).items()})
    try:
        import sys
        sys.path.insert(0, str(_THIS.parent))
        R["config"] = __import__("paper2_config").record_meta()
    except Exception:
        pass
    OUT.write_text(json.dumps(R, indent=1))
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
