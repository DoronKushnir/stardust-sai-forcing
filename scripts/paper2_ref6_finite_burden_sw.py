"""paper2_ref6_finite_burden_sw.py -- the shortwave forcing of a finite layer on the
operational zonal monthly scenes, from the thin limit to beyond the deployment burdens.

This is the forward model of paper2_unmix_closure_scenes.py (the exact doubling--adding column on the scene the
operational chain solves from the CERES pair; see that module's docstring for what the column shares with the kernel and
what is independent), copied here because its main() is one function, with
  * optical depths at 448 nm from 0.001 to 0.20 (silica to 0.40) plus the four thin-slope deployment depths,
  * latitudes 80S to 80N every 10 degrees (the closure record stops at 60), months 1, 4, 7, 10,
  * the chain on the same scene: linear, with the in-layer saturation alone, with the multiple-reflection factor alone,
    with both (paper2_layer_imprint.layer_forcing, i.e. srf_month(tau_layer=...) and 1 / (1 - A Phi tau)),
  * the albedo inverses (none, gray, chain) at every depth.
Nothing of the existing scripts or records is changed.

Stage 1 (parallel over the months):  python scripts/paper2_ref6_finite_burden_sw.py --jobs 3
Stage 2 (summary only):              python scripts/paper2_ref6_finite_burden_sw.py --summary-only
Writes outputs/paper2/ref6_finite_burden_sw.json.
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
sys.path.insert(0, str(_THIS.parent)); sys.path.insert(0, str(_PARENT))
OUT = _PARENT / "outputs" / "paper2"
REC = OUT / "ref6_finite_burden_sw.json"

MATERIALS = ["silica", "calcite", "dolomite", "alumina"]
TAU_COMMON = [0.001, 0.0075, 0.02, 0.04, 0.06, 0.08, 0.10, 0.125, 0.15, 0.20]
TAU_EXTRA = {"silica": [0.25, 0.30, 0.35, 0.40], "calcite": [], "dolomite": [], "alumina": []}
TAU0 = 0.001                                   # the thin reference of the exact column
LATS = np.arange(-80.0, 80.1, 10.0)
MONTHS_SEL = [1, 4, 7, 10]
G_CLOUD = 0.85
INV_TAUS_MAX = 1.0                             # inverses at every depth


def _load(name):
    sp = importlib.util.spec_from_file_location(name, _THIS.parent / f"{name}.py")
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


def deployment():
    """thin-slope deployment burden [Tg] and its optical depth at 448 nm, from the records."""
    g = json.load(open(OUT / "srf_geometry.json"))["per_tg"]
    out = {}
    for m in MATERIALS:
        M = 3.7 / abs(g[m]["net_per_tg_spectral"])
        out[m] = dict(burden_tg=M, tau_448=M * g[m]["tau449_per_tg"], tau448_per_tg=g[m]["tau449_per_tg"])
    return out


def taus_of(m, dep):
    return sorted(set(TAU_COMMON + TAU_EXTRA[m] + [round(dep[m]["tau_448"], 6)]))


def month_worker(arg):
    mon, lat_sel, quick = arg[:3]
    states = arg[3] if len(arg) > 3 else None       # optional: [(material, rmed_nm, sigma, [taus])]: exact columns only, for any particle state
    import warnings; warnings.simplefilter("ignore")
    t00 = time.time()
    fa = _load("paper2_modtran_fixed_angle")
    import paper2_layer_imprint as li
    ext2alb, specscene, rx, ca = fa.ext2alb, fa.specscene, fa.rx, fa.ca
    S0 = specscene.S0
    dep = deployment()
    TAUS = {m: (taus_of(m, dep) if not quick else [TAU0, 0.10]) for m in MATERIALS}

    ceres = specscene.load_ceres_albedos()
    aux_all = specscene.load_scene_aux()
    lat_c = ceres["lat"]
    idx = np.array([int(np.argmin(np.abs(lat_c - L))) for L in lat_sel]); lat = lat_c[idx]; nlat = len(idx)
    geom = specscene.month_geometry(lat_c)
    tabs = {m: specscene.material_tables(m, ext2alb.NOMINAL_RMED_NM, ext2alb.NOMINAL_SIGMA) for m in MATERIALS}
    if states is not None:
        st_tabs = {(m_, r_, s_): specscene.material_tables(m_, r_, s_) for m_, r_, s_, _ in states}
    lam = tabs["silica"]["lam"]; nl = len(lam)
    s_l = ext2alb.solar_spectrum(lam)
    G = specscene.gas_table(lam, s_l)
    sig_o3 = np.nan_to_num(specscene.xsec_ozone_serdyuchenko(lam), nan=0.0)
    n_o3 = specscene.O3_DU * specscene.DU_M2
    n_ab, n_below = n_o3 * specscene.O3_ABOVE_FRAC, n_o3 * (1.0 - specscene.O3_ABOVE_FRAC)
    f_below = 1.0 - np.exp(-specscene.Z_LAYER_KM / specscene.H_RAYLEIGH_KM)
    tau_rb = specscene.rayleigh_tau(lam) * f_below; tau_ra = specscene.rayleigh_tau(lam) * (1.0 - f_below)
    z_q, w_q = specscene.lognormal_nodes()

    mu, w = ca.gauss01(ca.N_MU); flux_w = 2.0 * w * mu; Id = np.eye(len(mu)); nm = len(mu)
    path_ij = 1.0 / mu[:, None] + 1.0 / mu[None, :]
    P_ray = rx._phase_m0(mu, mu)
    ray_all = [ca.layer_by_doubling(tau_rb[j], 1.0, P_ray, P_ray, mu, w) for j in range(nl)]
    ray_top = [ca.layer_by_doubling(tau_ra[j], 1.0, P_ray, P_ray, mu, w) for j in range(nl)]
    th_c = np.linspace(0.0, np.pi, 4001)
    P_hg_r = ca.phase_m0(ca.hg_phase(th_c, G_CLOUD), th_c, mu, True); P_hg_t = ca.phase_m0(ca.hg_phase(th_c, G_CLOUD), th_c, mu, False)
    D_ab = [np.exp(-sig_o3[j] * n_ab * path_ij) for j in range(nl)]
    D_be = [np.exp(-sig_o3[j] * n_below * path_ij) for j in range(nl)]
    ones_f = np.ones((nm, 1)) @ flux_w[None, :]

    layers = {}
    for m in (MATERIALS if states is None else []):
        ens = tabs[m]["ens"]; P_ens = ens["P_ens"]; theta = ens["theta"]
        if P_ens.shape[0] != nl:
            P_ens = P_ens.T
        k_ratio = ens["k_ext"] / np.interp(ext2alb.ANCHOR_NM * 1e-9, lam, ens["k_ext"])
        Pr = [ca.phase_m0(P_ens[j], theta, mu, True) for j in range(nl)]; Pt = [ca.phase_m0(P_ens[j], theta, mu, False) for j in range(nl)]
        for tau in TAUS[m]:
            layers[(m, tau)] = [ca.layer_by_doubling(tau * k_ratio[j], ens["omega"][j], Pr[j], Pt[j], mu, w) for j in range(nl)]
    for m_, r_, s_, taus_ in (states or []):
        ens = st_tabs[(m_, r_, s_)]["ens"]; P_ens = ens["P_ens"]; theta = ens["theta"]
        if P_ens.shape[0] != nl:
            P_ens = P_ens.T
        k_ratio = ens["k_ext"] / np.interp(ext2alb.ANCHOR_NM * 1e-9, lam, ens["k_ext"])
        Pr = [ca.phase_m0(P_ens[j], theta, mu, True) for j in range(nl)]; Pt = [ca.phase_m0(P_ens[j], theta, mu, False) for j in range(nl)]
        for tau in taus_:
            layers[((m_, r_, s_), tau)] = [ca.layer_by_doubling(tau * k_ratio[j], ens["omega"][j], Pr[j], Pt[j], mu, w) for j in range(nl)]
    print(f"[month {mon}] layer operators done ({time.time() - t00:.0f} s)", flush=True)

    def toa(r_below, j):
        r = r_below * D_ab[j]; r_t, t_t = ray_top[j]
        r = r_t + t_t @ np.linalg.inv(Id - r @ r_t) @ r @ t_t
        return flux_w @ r / flux_w

    def clear_ops(As_l, W_col):
        Dm = G.darkening_matrix(mu, float(W_col), 1.0); ops = []
        for j in range(nl):
            r_s = As_l[j] * ones_f * Dm[j]; r_R, t_R = ray_all[j]
            ops.append((r_R + t_R @ np.linalg.inv(Id - r_s @ r_R) @ r_s @ t_R) * D_be[j])
        return ops

    def below_cloud(As_l, frac_ab):
        out = []
        for j in range(nl):
            ab = ca.layer_by_doubling(tau_rb[j] * frac_ab, 1.0, P_ray, P_ray, mu, w)
            r_b_, t_b_ = ca.layer_by_doubling(tau_rb[j] * (1.0 - frac_ab), 1.0, P_ray, P_ray, mu, w)
            r_s = As_l[j] * ones_f
            out.append((ab, r_b_ + t_b_ @ np.linalg.inv(Id - r_s @ r_b_) @ r_s @ t_b_))
        return out

    def cloud_ops(bc, tau_c, W_above, p_frac):
        Dm = G.darkening_matrix(mu, float(W_above), float(p_frac)); ops = []
        r_c, t_c = ca.layer_by_doubling(float(tau_c), 1.0, P_hg_r, P_hg_t, mu, w)
        for j in range(nl):
            (r_a_, t_a_), r_bs = bc[j]
            r_cbs = (r_c + t_c @ np.linalg.inv(Id - r_bs @ r_c) @ r_bs @ t_c) * Dm[j]
            ops.append((r_a_ + t_a_ @ np.linalg.inv(Id - r_cbs @ r_a_) @ r_cbs @ t_a_) * D_be[j])
        return ops

    def albedo_nodes(ops, layer=None):
        a = np.empty((nm, nl))
        for j in range(nl):
            if layer is None:
                a[:, j] = toa(ops[j], j)
            else:
                r_a, t_a = layer[j]
                a[:, j] = toa(r_a + t_a @ np.linalg.inv(Id - ops[j] @ r_a) @ ops[j] @ t_a, j)
        return np.trapezoid(s_l[None, :] * a, lam, axis=1)

    tag = specscene.MONTHS[mon - 1]
    mu_c, W_full = geom[tag]; W = W_full[idx]; mean_mu = W @ mu_c; insol = S0 * mean_mu
    lit = mean_mu > 1e-3
    aux_m = specscene.aux_month(aux_all, mon - 1)
    aux = {k: (v[idx] if isinstance(v, np.ndarray) and v.shape[:1] == (len(lat_c),) else v) for k, v in aux_m.items()}
    r_above = ceres["r_above"][mon - 1][idx]; rbar = ceres["rbar_above"]
    below = lambda A: specscene.below_layer_albedo(A, r_above, rbar)

    def K_of(tab, A_all_toa, A_clr_toa):
        d = {}
        k = specscene.srf_month(tab, mu_c, W, below(A_all_toa), "spectral_obs", A_clr_bb=below(A_clr_toa), aux=aux, diag=d)
        return k, d

    _, d0 = K_of(tabs["silica"], ceres["A_all_toa"][mon - 1][idx], ceres["A_clr_toa"][mon - 1][idx])
    L = np.asarray(aux["ler"], float); miss = ~np.all(np.isfinite(L), axis=-1)
    L = np.clip(np.where(miss[:, None], 1.0, np.nan_to_num(L, nan=0.0)), 0.0, specscene.LER_MAX)
    As = np.clip(d0["c_scale"][:, None] * L, 0.0, specscene.LER_MAX)
    f_cld = d0["f_cloud"]; frac_ab = d0["frac_rayleigh_above_cloud"]; t_mean = d0["tau_cloud"]
    sig = d0["sigma_cloud"] if d0.get("sigma_cloud") is not None else np.zeros(nlat)
    nodes = specscene.lognormal_tau_nodes(t_mean, sig, z_q)
    p_c = np.nan_to_num(np.asarray(aux["p_cld"], float), nan=specscene.P_SURF_HPA)
    W_col, W_above = d0["W_h2o"], d0["W_h2o_above_cloud"]

    def month_mean(A_nodes, i):
        return float(np.sum(W[i] * mu_c * np.interp(mu_c, mu, A_nodes)) / mean_mu[i])

    A_free = np.full((2, nlat), np.nan); A_with = {k: np.full((2, nlat), np.nan) for k in layers}
    for i in range(nlat):
        if not lit[i]:
            continue
        ops_clr = clear_ops(As[i], W_col[i])
        states = [(1.0 - f_cld[i], ops_clr)]
        if f_cld[i] > 1e-3:
            uniq = {}
            for q in range(len(w_q)):
                key = round(float(nodes[i, q]), 6); uniq[key] = uniq.get(key, 0.0) + float(w_q[q])
            bc = below_cloud(As[i], float(frac_ab[i]))
            states += [(f_cld[i] * wt, cloud_ops(bc, tc, W_above[i], p_c[i] / specscene.P_SURF_HPA)) for tc, wt in uniq.items()]
        wsum = sum(wt for wt, _ in states)
        a_clr = month_mean(albedo_nodes(ops_clr), i)
        A_free[:, i] = [sum(wt * (a_clr if k == 0 else month_mean(albedo_nodes(ops), i)) for k, (wt, ops) in enumerate(states)) / wsum, a_clr]
        for key, layer in layers.items():
            a_c = month_mean(albedo_nodes(ops_clr, layer), i)
            A_with[key][:, i] = [sum(wt * (a_c if k == 0 else month_mean(albedo_nodes(ops, layer), i)) for k, (wt, ops) in enumerate(states)) / wsum, a_c]
        print(f"[month {mon}] latitude {lat[i]:+.1f}: exact columns done ({time.time() - t00:.0f} s)", flush=True)

    if states is not None:
        return mon, dict(lat=lat.tolist(), insolation_W_m2=insol.tolist(),
                         forcing_exact_W_m2={f"{k[0][0]}|{k[0][1]:.3f}|{k[0][2]:.3f}|{k[1]:g}": (-insol * (v[0] - A_free[0])).tolist() for k, v in A_with.items()},
                         forcing_exact_clear_W_m2={f"{k[0][0]}|{k[0][1]:.3f}|{k[0][2]:.3f}|{k[1]:g}": (-insol * (v[1] - A_free[1])).tolist() for k, v in A_with.items()})
    # the chain on the lit latitudes only
    ok = lit & np.isfinite(A_free[0])
    sub = np.where(ok)[0]
    W_s = W[sub]; aux_s = {k: (v[sub] if isinstance(v, np.ndarray) and v.shape[:1] == (nlat,) else v) for k, v in aux.items()}
    ra_s = r_above[sub]
    below_s = lambda A: specscene.below_layer_albedo(A, ra_s, rbar)

    def K_sub(tab, A_all_toa, A_clr_toa):
        d = {}
        k = specscene.srf_month(tab, mu_c, W_s, below_s(A_all_toa), "spectral_obs", A_clr_bb=below_s(A_clr_toa), aux=aux_s, diag=d)
        return k, d

    def full(x):
        y = np.full(nlat, np.nan); y[sub] = x; return y.tolist()

    M = dict(lat=lat.tolist(), insolation_W_m2=insol.tolist(), lit=ok.tolist(),
             scene=dict(cloud_fraction=np.asarray(f_cld).tolist(), cloud_tau_mean=np.asarray(t_mean).tolist()),
             albedo=dict(ceres_all_toa=ceres["A_all_toa"][mon - 1][idx].tolist(), ceres_clr_toa=ceres["A_clr_toa"][mon - 1][idx].tolist(),
                         exact_all_toa=A_free[0].tolist(), exact_clr_toa=A_free[1].tolist()),
             cases={})
    Af = A_free[:, sub]; ins = insol[sub]
    for m in MATERIALS:
        tab = tabs[m]; phi = li.particle_factor(tab)
        K_true, d_true = K_sub(tab, Af[0], Af[1]); Kc_true = d_true["srf_clear_state"]
        K_op, _ = K_sub(tab, ceres["A_all_toa"][mon - 1][idx][sub], ceres["A_clr_toa"][mon - 1][idx][sub])     # the product's own conversion on the CERES pair
        for tau in TAUS[m]:
            At = A_with[(m, tau)][:, sub]
            F_exact = -ins * (At[0] - Af[0]); Fc_exact = -ins * (At[1] - Af[1])
            F = {}
            for name, (sat, ref) in dict(full=(True, True), saturation_only=(True, False), reflection_only=(False, True)).items():
                f_ = li.layer_forcing(tab, mu_c, W_s, below_s(Af[0]), below_s(Af[1]), tau, aux_s, sat, ref, specscene=specscene)
                F[name] = (f_["all"], f_["clear"])
            res = {}
            if tau <= INV_TAUS_MAX and not quick:
                K_none, _ = K_sub(tab, At[0], At[1]); res["none"] = K_none / K_true - 1.0
                K_gray, _ = K_sub(tab, li.gray_unmix(At[0], phi, tau), li.gray_unmix(At[1], phi, tau)); res["gray"] = K_gray / K_true - 1.0
                u = li.unmix_albedo_pair(tab, mu_c, W_s, At[0], At[1], tau, aux_s, ra_s, rbar, specscene=specscene, saturation=True, reflection=True)
                K_u, _ = K_sub(tab, u["A_all_toa"], u["A_clr_toa"]); res["chain"] = K_u / K_true - 1.0
            M["cases"][f"{m}|{tau:g}"] = dict(
                material=m, tau_448=tau, phi=phi,
                K_true_W_m2_per_tau=full(K_true), K_clear_true_W_m2_per_tau=full(Kc_true), K_operational_W_m2_per_tau=full(K_op),
                forcing_exact_W_m2=full(F_exact), forcing_exact_clear_W_m2=full(Fc_exact),
                chain_forcing_W_m2={k: full(v[0]) for k, v in F.items()}, chain_forcing_clear_W_m2={k: full(v[1]) for k, v in F.items()},
                unmix_residual={k: full(v) for k, v in res.items()})
        print(f"[month {mon}] {m}: chain done ({time.time() - t00:.0f} s)", flush=True)
    return mon, M


def summarize(rec: dict) -> None:
    from scipy.interpolate import PchipInterpolator
    dep = rec["deployment"]
    months = list(rec["months"])
    lat = np.array(rec["months"][months[0]]["lat"]); cw = np.cos(np.radians(lat))
    S = dict(rule="ratios of cosine-latitude-weighted sums of the monthly-mean forcing over the lit latitudes of the four months (the weight "
                  "carries the insolation). exact_factor(tau) = [F_exact(tau)/tau] / [F_exact(tau0)/tau0], tau0 = %g: the finite-depth factor of "
                  "the exact column; chain_factor = the chain's forcing with its factors over its linear kernel on the same scene; "
                  "chain_over_exact = chain forcing / exact forcing (includes the thin-limit offset linear_over_exact at tau0); "
                  "'le60' = latitudes within 60 degrees (the domain of unmix_closure_scenes.json)" % TAU0,
             by_material={})

    def arr(m, tau, key, sub=None):
        out = []
        for mo in months:
            c = rec["months"][mo]["cases"][f"{m}|{tau:g}"]
            out.append(c[key] if sub is None else c[key][sub])
        return np.array(out, float)                     # (month, lat)

    def wsum(x, sel):
        return float(np.nansum(np.where(sel[None, :], cw[None, :] * x, 0.0)))

    for m in rec["setup"]["materials"]:
        taus = rec["setup"]["tau_448"][m]
        B = dict(tau_448=taus)
        for dom, sel in (("global", np.ones_like(lat, bool)), ("le60", np.abs(lat) <= 60.5)):
            F0 = wsum(arr(m, TAU0, "forcing_exact_W_m2"), sel) / TAU0
            F0c = wsum(arr(m, TAU0, "forcing_exact_clear_W_m2"), sel) / TAU0
            D = {k: [] for k in ("exact_factor", "exact_factor_clear", "chain_factor_full", "chain_factor_saturation_only", "chain_factor_reflection_only",
                                 "chain_full_over_exact", "chain_linear_over_exact", "chain_full_over_exact_clear",
                                 "forcing_exact_W_m2_mean", "chain_full_factor_over_exact_factor")}
            cells = {}
            for tau in taus:
                Fx = arr(m, tau, "forcing_exact_W_m2"); Fxc = arr(m, tau, "forcing_exact_clear_W_m2")
                Kt = arr(m, tau, "K_true_W_m2_per_tau"); Ktc = arr(m, tau, "K_clear_true_W_m2_per_tau")
                lin = wsum(Kt, sel) * tau
                D["exact_factor"].append(wsum(Fx, sel) / tau / F0); D["exact_factor_clear"].append(wsum(Fxc, sel) / tau / F0c)
                for k in ("full", "saturation_only", "reflection_only"):
                    D[f"chain_factor_{k}"].append(wsum(arr(m, tau, "chain_forcing_W_m2", k), sel) / lin)
                D["chain_full_over_exact"].append(wsum(arr(m, tau, "chain_forcing_W_m2", "full"), sel) / wsum(Fx, sel))
                D["chain_linear_over_exact"].append(lin / wsum(Fx, sel))
                D["chain_full_over_exact_clear"].append(wsum(arr(m, tau, "chain_forcing_clear_W_m2", "full"), sel) / wsum(Fxc, sel))
                D["forcing_exact_W_m2_mean"].append(wsum(Fx, sel) / (len(months) * float(np.sum(cw[sel]))))
                D["chain_full_factor_over_exact_factor"].append(D["chain_factor_full"][-1] / D["exact_factor"][-1])
                # per-cell statistics of the chain's factor against the exact factor (cells with a forcing above 5 % of the largest)
                x = arr(m, tau, "chain_forcing_W_m2", "full") / Fx; big = np.abs(Fx) > 0.05 * np.nanmax(np.abs(Fx))
                v = x[big & sel[None, :] & np.isfinite(x)]
                cells[f"{tau:g}"] = dict(n=int(v.size), median=float(np.median(v)), min=float(v.min()), max=float(v.max()))
                un = {}
                for k in ("none", "gray", "chain"):
                    c0 = rec["months"][months[0]]["cases"][f"{m}|{tau:g}"]["unmix_residual"]
                    if k not in c0:
                        continue
                    r = arr(m, tau, "unmix_residual", k); Kk = arr(m, tau, "K_true_W_m2_per_tau")
                    vv = r[sel[None, :] & np.isfinite(r)] * 100
                    un[k] = dict(global_pct=wsum(Kk * r, sel) / wsum(Kk, sel) * 100, cell_min_pct=float(vv.min()), cell_max_pct=float(vv.max()),
                                 cell_median_pct=float(np.median(vv)), cell_max_abs_pct=float(np.abs(vv).max()))
                if un:
                    cells[f"{tau:g}"]["unmix_residual"] = un
            D["chain_full_over_exact_cells"] = cells
            # at the deployment depth
            td = round(dep[m]["tau_448"], 6)
            i = taus.index(td)
            D["at_deployment"] = {k: D[k][i] for k in D if isinstance(D[k], list)}
            D["at_deployment"]["tau_448"] = td
            D["at_deployment"]["unmix_residual"] = cells[f"{td:g}"].get("unmix_residual")
            D["at_deployment"]["chain_full_over_exact_cells"] = {k: cells[f"{td:g}"][k] for k in ("n", "median", "min", "max")}
            B[dom] = D
        S["by_material"][m] = B
    rec["summary"] = S
    try:
        rec["config"] = __import__("paper2_config").record_meta()
    except Exception:
        pass


def report(rec):
    for m, B in rec["summary"]["by_material"].items():
        print(f"\n{m}: tau | exact factor | chain full | sat only | refl only | chain/exact | linear/exact   (global)")
        D = B["global"]
        for i, t in enumerate(B["tau_448"]):
            print(f"  {t:7.4f} | {D['exact_factor'][i]:.4f} | {D['chain_factor_full'][i]:.4f} | {D['chain_factor_saturation_only'][i]:.4f} | "
                  f"{D['chain_factor_reflection_only'][i]:.4f} | {D['chain_full_over_exact'][i]:.4f} | {D['chain_linear_over_exact'][i]:.4f}")
        print("  deployment:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in D["at_deployment"].items() if k != "unmix_residual"}))
        print("  unmix residual at deployment:", json.dumps(D["at_deployment"]["unmix_residual"]))


def main(args):
    t0 = time.time()
    dep = deployment()
    if args.quick:
        mon, M = month_worker((4, np.array([0.0, 40.0]), True))
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if "forcing" in kk or "K_" in kk} for k, v in M["cases"].items()}, indent=0)[:3000])
        print(f"{time.time() - t0:.0f} s"); return
    import multiprocessing as mp
    rec = dict(note=__doc__.split("Stage 1")[0].strip(),
               setup=dict(materials=MATERIALS, tau_448={m: taus_of(m, dep) for m in MATERIALS}, tau0=TAU0, latitudes=LATS.tolist(), months=MONTHS_SEL,
                          g_cloud=G_CLOUD, psd="fresh injected size distribution (NOMINAL_RMED_NM, NOMINAL_SIGMA)"),
               deployment=dep, months={})
    with mp.get_context("spawn").Pool(min(args.jobs, len(MONTHS_SEL))) as pool:
        for mon, M in pool.imap_unordered(month_worker, [(mo, LATS, False) for mo in MONTHS_SEL]):
            rec["months"][str(mon)] = M
            print(f"month {mon} collected ({time.time() - t0:.0f} s)", flush=True)
    rec["months"] = {k: rec["months"][k] for k in sorted(rec["months"], key=int)}
    summarize(rec)
    json.dump(rec, open(REC, "w"), indent=1)
    print(f"wrote {REC} ({time.time() - t0:.0f} s)")
    report(rec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=3); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--summary-only", action="store_true"); a = ap.parse_args()
    if a.summary_only:
        _r = json.load(open(REC)); summarize(_r); json.dump(_r, open(REC, "w"), indent=1); report(_r)
    else:
        main(a)
