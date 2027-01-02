"""paper2_ref6_e_states.py -- the size dependence of the escape share e.

The adopted longwave factor is L = I - e H with e = (I_col - L_col) / H_col fitted on each clear line-by-line column
(paper2_lw_fdh_column.py, paper2_lw_full_column.py) for the FRESH particles of each material (and the silica 8 Tg/yr
coagulated mixture).  Here the same columns (the cached layer spectra; no new line-by-line gas calculation) are solved for
EVERY particle state of the joint experiment (63 per material): instantaneous effect at the top and heating in the two
forms of paper2_lw_full_column.py (physical secant 1.90: 'irf_190', 'H_190' of paper2_lw_fdh_column.analyse), and the
full-column fixed-dynamical-heating value L_col (operational shell at 20 km, 'shell20').  Per state and column:

    e_state = (I - L) / H                   where |H| >= 0.1 |I| (the rule of paper2_lw_full_column.py), else the adopted
                                            fallback (the e of fresh silica on the column)
    form error of holding e at the fresh value:   (I - e_fresh H) - L    [W m-2 per unit tau_448], defined for every state

The code of the column solve is that of paper2_lw_fdh_column.analyse restricted to 'shell20' and the 1.90 forms; the
fresh state is checked against lw_fdh_column.json.

Output: outputs/paper2/ref6_e_states.json
Usage:  python scripts/paper2_ref6_e_states.py "<atmosphere>"     (one column -> outputs/paper2/ref6_e_states_<atm>.json)
        python scripts/paper2_ref6_e_states.py --merge
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
sys.path.insert(0, str(_THIS.parent.parent)); sys.path.insert(0, str(_THIS.parent))
import paper2_ref6_common as C

OUT = C.OUT
CLEAR = ["tropical", "midlatitude summer", "midlatitude winter", "subarctic summer", "subarctic winter"]
H_MIN_SHARE = 0.10


def column(atm: str) -> dict:
    fc = C.load("fdh", "paper2_lw_fdh_column.py"); lwab = fc.lwab; srflw = fc.srflw
    EDGES = fc.EDGES_KM
    assert all(fc.cache_path(atm, a, b).exists() for a, b in zip(EDGES[:-1], EDGES[1:])), "layer spectra not cached"
    prof = fc.load_atm(atm)
    layers = [fc.layer_spectra(atm, EDGES[i], EDGES[i + 1]) for i in range(len(EDGES) - 1)]
    edges = np.array(EDGES, float); T_s = float(prof["T"][0])
    nu = layers[0]["nu"]; lam = 1.0e-2 / nu; N = len(layers)
    tau = np.array([sum(la[f"tau_{g}"] for g in fc.GASES) for la in layers])
    Tl = np.array([float(la["t_emis"]) for la in layers])
    Bl = np.array([fc.planck_nu(nu, t) for t in Tl]); Bs = fc.planck_nu(nu, T_s)
    dB = np.array([fc.dplanck_nu(nu, t) for t in Tl])
    base = fc.field(tau, Bl, Bs, want_spectral=True)
    G = fc.jacobian(tau, dB); Jm = G[:-1, :] - G[1:, :]
    z_trop = prof["z_trop_km"]; i_trop = int(np.argmax(edges >= z_trop - 1e-6)); S = np.arange(i_trop, N)
    a = fc.weights("shell20", edges, z_trop); jj = np.where(a > 0)[0]
    # the local kernels of the column (linear in r): I = sum_nu r kI, H = sum_nu r kH
    kI = np.zeros_like(nu); kH = np.zeros_like(nu)
    for j in jj:
        tau_ab = tau[j + 1:].sum(axis=0) + 0.5 * tau[j]; tbar = np.exp(-fc.D_LW * tau_ab)
        U = 0.5 * (base["Fu"][j] + base["Fu"][j + 1]); W = 0.5 * (base["Fd"][j] + base["Fd"][j + 1]); piB = np.pi * Bl[j]
        kI += a[j] * tbar * (1.90 * U - 2.0 * piB) * fc.NU_STEP; kH += a[j] * (1.90 * (U + W) - 4.0 * piB) * fc.NU_STEP
    rc = C.r_cache(); lam_c = C.lam_grid(srflw)
    R = dict(atmosphere=atm, z_trop_km=z_trop, states={})
    for m in C.MATS:
        rows = []
        for r_c in rc[f"{m}|truth"]:
            r = np.interp(lam, lam_c, r_c, left=0.0, right=0.0)
            pert = fc.field(tau + fc.TAU_REF * a[:, None] * r[None, :], Bl, Bs)
            dF = pert["Fnet"] - base["Fnet"]; dH = dF[:-1] - dF[1:]
            dT = np.zeros(N); dT[S] = np.linalg.solve(Jm[np.ix_(S, S)], -dH[S])
            L = -(dF[-1] + G[-1] @ dT) / fc.TAU_REF
            rows.append((float(r @ kI), float(r @ kH), float(L), float(-dF[-1] / fc.TAU_REF), float(dH[S].sum() / fc.TAU_REF)))
        R["states"][m] = dict(I=[x[0] for x in rows], H=[x[1] for x in rows], full=[x[2] for x in rows],
                              irf_toa_column=[x[3] for x in rows], H_stratosphere_column=[x[4] for x in rows])
        print(atm, m, "done", flush=True)
    return R


def merge() -> None:
    fdh = C.J("lw_fdh_column.json")["columns"]; full = C.J("lw_full_column.json")
    cols = {atm: json.load(open(OUT / f"ref6_e_states_{atm.replace(' ', '_')}.json")) for atm in CLEAR}
    R = dict(note=__doc__.split("Output:")[0].strip(), columns=CLEAR, H_min_share=H_MIN_SHARE, materials={})
    for m in C.MATS:
        pts = C.truth_points(m)
        i_nom = next(i for i, p in enumerate(pts) if p["family"] == "coag" and p["N"] == 1.0 and abs(p["sigma"] - 1.31) < 1e-9)
        Rm = dict(states=[dict(family=p["family"], N=p.get("N"), rmed_nm=p["rmed_nm"], sigma=p["sigma"]) for p in pts], i_nominal=i_nom, columns={})
        for atm in CLEAR:
            s = cols[atm]["states"][m]; I, H, L = (np.array(s[k]) for k in ("I", "H", "full"))
            rec = fdh[atm]["cases"]["shell20"][m]
            chk = dict(I=I[i_nom] / rec["local"]["irf_190"] - 1, H=H[i_nom] / rec["local"]["H_190"] - 1, full=L[i_nom] / rec["full"]["sarf_toa"] - 1)
            e_ad = full["states"][m]["e_columns"][atm]                       # the adopted (fresh) e of the material on the column
            e_sil = full["states"]["silica"]["e_columns"][atm]
            own = np.abs(H) >= H_MIN_SHARE * np.abs(I)
            with np.errstate(divide="ignore", invalid="ignore"):
                e_raw = (I - L) / H
            e_state = np.where(own, e_raw, e_sil)
            err = (I - e_ad * H) - L                                         # form with the fresh e minus the full-column value
            Rm["columns"][atm] = dict(I=I.tolist(), H=H.tolist(), full=L.tolist(), e_adopted_fresh=e_ad, own_e=own.tolist(), e_state=e_state.tolist(),
                                      e_raw=[float(x) if np.isfinite(x) else None for x in e_raw],
                                      nominal_check_against_lw_fdh_column_json=chk,
                                      e_state_range_where_own=[float(e_state[own].min()), float(e_state[own].max())] if own.any() else None,
                                      n_own=int(own.sum()),
                                      form_error_fixed_e=dict(rule="(I - e_fresh H) - L_full per unit tau_448 [W m-2]; pct_of_full = over L_full of the state",
                                                              value=err.tolist(), pct_of_full=(err / L * 100).tolist(),
                                                              max_abs_pct_of_full=float(np.max(np.abs(err / L)) * 100),
                                                              rms_pct_of_full=float(np.sqrt(np.mean((err / L) ** 2)) * 100),
                                                              mean_pct_of_full=float(np.mean(err / L) * 100)))
        # zone values per state (the construction of paper2_lw_full_column.py: mean of the summer and winter columns)
        Z = dict(tropical=("tropical",), midlatitude=("midlatitude summer", "midlatitude winter"), subarctic=("subarctic summer", "subarctic winter"))
        Rm["e_zone_state"] = {z: np.mean([Rm["columns"][c]["e_state"] for c in cs], axis=0).tolist() for z, cs in Z.items()}
        # the same size dependence without a division by the heating: full-column value over the form with the fresh e, relative
        # to that ratio of the injected size distribution (so that it carries the state dependence only), per zone
        def _ratio(c):
            q = np.array(Rm["columns"][c]["full"]) / (np.array(Rm["columns"][c]["I"]) - Rm["columns"][c]["e_adopted_fresh"] * np.array(Rm["columns"][c]["H"]))
            return q / q[i_nom]
        Rm["full_over_form_zone_state"] = {z: np.mean([_ratio(c) for c in cs], axis=0).tolist() for z, cs in Z.items()}
        Rm["full_over_form_zone_state_range"] = {z: [float(np.min(v)), float(np.max(v))] for z, v in Rm["full_over_form_zone_state"].items()}
        Rm["full_over_form_column_state_range"] = {c: [float(_ratio(c).min()), float(_ratio(c).max())] for c in CLEAR}
        Rm["e_zone_adopted_fresh"] = full["states"][m]["e_zone"]
        Rm["e_zone_state_range"] = {z: [float(np.min(v)), float(np.max(v))] for z, v in Rm["e_zone_state"].items()}
        R["materials"][m] = Rm
        print(m, "e zone ranges", {z: [round(x, 3) for x in v] for z, v in Rm["e_zone_state_range"].items()}, "adopted", {z: round(v, 3) for z, v in Rm["e_zone_adopted_fresh"].items()})
        print("   full/form relative to fresh, zone ranges:", {z: [round(x, 4) for x in v] for z, v in Rm["full_over_form_zone_state_range"].items()})
        print("   form error with fixed e, max |%| of L_full per column:", {c[:14]: round(Rm["columns"][c]["form_error_fixed_e"]["max_abs_pct_of_full"], 2) for c in CLEAR},
              " n_own:", {c[:14]: Rm["columns"][c]["n_own"] for c in CLEAR})
        print("   nominal check:", {c[:14]: {k: f"{v:+.1e}" for k, v in Rm["columns"][c]["nominal_check_against_lw_fdh_column_json"].items()} for c in CLEAR[:2]})
    R["config"] = __import__("paper2_config").record_meta()
    json.dump(R, open(OUT / "ref6_e_states.json", "w"), indent=1, default=float); print("wrote", OUT / "ref6_e_states.json")


if __name__ == "__main__":
    if "--merge" in sys.argv:
        merge()
    else:
        atm = sys.argv[1]
        json.dump(column(atm), open(OUT / f"ref6_e_states_{atm.replace(' ', '_')}.json", "w"), indent=1)
