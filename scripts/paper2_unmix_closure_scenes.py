"""paper2_unmix_closure_scenes.py -- Paper 2 round 49 (the operational scenes): the forward/inverse closure
of the layer imprint on the product's own zonal monthly scenes.

Scene.  For each month and latitude the operational chain (analyze_spectral_scene_correction.srf_month, 'spectral_obs')
is run on the CERES climatological pair.  Its solved scene is the column of the test: the spectral surface (the scaled
LER), the MODIS cloud fraction and cloud pressure, the lognormal distribution of the cloud optical depth (MODIS mean,
solved spread, eight quadrature nodes), the water columns of the month.

Forward model.  The exact doubling--adding column of the validation appendix (32 Gauss cosines, 36 wavelengths) on that
scene, one column per cloud state (clear, and each node of the depth distribution): a Lambertian surface of the scene's
spectral albedo under the gas absorption, the Rayleigh column below the layer split at the cloud pressure, a conservative
Henyey--Greenstein cloud (g = 0.85), the ozone below the layer, the aerosol layer by doubling at its full optical depth,
the ozone and the Rayleigh column above it.  The plane albedo at the top of the atmosphere is integrated over the solar
spectrum and over the month's solar-zenith histogram, and the states are averaged with the cloud fraction and the
distribution weights.  This gives the top-of-atmosphere pair with and without the layer.
What the forward model shares with the kernel: the scene description (surface spectrum, cloud parameters, water and
ozone columns, the same split of the ozone), the Mie optics of the layer, the gas tables, the solar spectrum.  What
is independent: the radiative transfer (multiple scattering to all orders in 32 streams against the first-order
kernel tables; the finite layer by doubling against tau times a per-unit kernel; the per-direction ozone and gas
paths against the kernel's escape weights), and the scene solve of the chain (the chain re-solves its scene to the
albedo pair it is handed; the exact layer-free albedo of the column is not the albedo the chain attributes to it).

Inverse.  The with-layer pair is handed to the chain as concurrent radiometry would hand it:
  none      the with-layer pair taken as the scene
  gray      the inverse of the gray adding relation on each albedo, r = Phi tau
  chain     the chain's own imprint, Delta A = |SRF_SW| / S_bar (paper2_layer_imprint.unmix_albedo_pair; with the
            finite-depth factors, and 'chain_linear' with the linear kernel)
The chain's conversion per unit optical depth on the recovered pair is compared with its conversion on the exact
layer-free pair: residual = K(recovered) / K(true) - 1.  The top-of-atmosphere pairs go through the product's
conversion to the below-layer albedo.

Finite depth (same columns): the exact forcing -S_bar (A_tot - A_free) against the chain's on the true scene,
linear and with the two factors; and the same for the clear state.

Grid: latitudes 60S to 60N every 10 deg, months 1, 4, 7, 10, four materials, tau_448 = 0.0075, 0.01, 0.05, 0.10.
Writes outputs/paper2/unmix_closure_scenes.json.   Usage: .venv/bin/python scripts/paper2_unmix_closure_scenes.py
"""
from __future__ import annotations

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

MATERIALS = ["silica", "calcite", "dolomite", "alumina"]
TAUS = [0.0075, 0.01, 0.05, 0.10]
LATS = np.arange(-60.0, 60.1, 10.0)
MONTHS_SEL = [1, 4, 7, 10]
G_CLOUD = 0.85


def _load(name):
    sp = importlib.util.spec_from_file_location(name, _THIS.parent / f"{name}.py")
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


def main() -> None:
    t00 = time.time()
    fa = _load("paper2_modtran_fixed_angle")
    import paper2_layer_imprint as li
    srfgeo, ext2alb, specscene, rx, ak, ca = fa.srfgeo, fa.ext2alb, fa.specscene, fa.rx, fa.ak, fa.ca
    S0 = specscene.S0

    ceres = specscene.load_ceres_albedos()
    aux_all = specscene.load_scene_aux()
    lat_c = ceres["lat"]
    idx = np.array([int(np.argmin(np.abs(lat_c - L))) for L in LATS]); lat = lat_c[idx]; nlat = len(idx)
    geom = specscene.month_geometry(lat_c)
    tabs = {m: specscene.material_tables(m, ext2alb.NOMINAL_RMED_NM, ext2alb.NOMINAL_SIGMA) for m in MATERIALS}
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

    # the layers by doubling, per material and optical depth
    layers = {}
    for m in MATERIALS:
        ens = tabs[m]["ens"]; P_ens = ens["P_ens"]; theta = ens["theta"]
        if P_ens.shape[0] != nl:
            P_ens = P_ens.T
        k_ratio = ens["k_ext"] / np.interp(ext2alb.ANCHOR_NM * 1e-9, lam, ens["k_ext"])
        Pr = [ca.phase_m0(P_ens[j], theta, mu, True) for j in range(nl)]; Pt = [ca.phase_m0(P_ens[j], theta, mu, False) for j in range(nl)]
        for tau in TAUS:
            layers[(m, tau)] = [ca.layer_by_doubling(tau * k_ratio[j], ens["omega"][j], Pr[j], Pt[j], mu, w) for j in range(nl)]
    print(f"layer operators done ({time.time() - t00:.0f} s)", flush=True)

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
        """per wavelength: the Rayleigh slab above the cloud and the reflector under the cloud (Rayleigh below it over the surface)."""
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
        """broadband top-of-atmosphere plane albedo at the Gauss cosines, without or with the layer."""
        a = np.empty((nm, nl))
        for j in range(nl):
            if layer is None:
                a[:, j] = toa(ops[j], j)
            else:
                r_a, t_a = layer[j]
                a[:, j] = toa(r_a + t_a @ np.linalg.inv(Id - ops[j] @ r_a) @ ops[j] @ t_a, j)
        return np.trapezoid(s_l[None, :] * a, lam, axis=1)

    rec = dict(note="forward/inverse closure of the layer imprint on the operational zonal monthly scenes (round 49); see the module docstring",
               setup=dict(materials=MATERIALS, tau_448=TAUS, latitudes=lat.tolist(), months=MONTHS_SEL, n_lambda=nl, n_mu=nm,
                          o3_du=specscene.O3_DU, o3_above_frac=specscene.O3_ABOVE_FRAC, g_cloud=G_CLOUD, n_cloud_nodes=len(w_q),
                          residual="K(recovered pair) / K(exact layer-free pair) - 1, K = the operational conversion per unit optical depth (linear kernel)",
                          inverses=dict(none="the with-layer pair taken as the scene", gray="A = (A_tot - r)/(1 - 2 r + A_tot r), r = Phi tau, on each albedo of the top-of-atmosphere pair",
                                        chain="A = A_tot - |SRF_SW(A, tau)|/S_bar, the chain with the saturation and multiple-reflection factors",
                                        chain_linear="the same with the linear kernel")),
               months={})
    for mon in MONTHS_SEL:
        tag = specscene.MONTHS[mon - 1]
        mu_c, W_full = geom[tag]; W = W_full[idx]; mean_mu = W @ mu_c; insol = S0 * mean_mu
        aux_m = specscene.aux_month(aux_all, mon - 1)
        aux = {k: (v[idx] if isinstance(v, np.ndarray) and v.shape[:1] == (len(lat_c),) else v) for k, v in aux_m.items()}
        r_above = ceres["r_above"][mon - 1][idx]; rbar = ceres["rbar_above"]
        below = lambda A: specscene.below_layer_albedo(A, r_above, rbar)

        def K_of(tab, A_all_toa, A_clr_toa):
            d = {}
            k = specscene.srf_month(tab, mu_c, W, below(A_all_toa), "spectral_obs", A_clr_bb=below(A_clr_toa), aux=aux, diag=d)
            return k, d

        # the operational scene of the month (material independent)
        _, d0 = K_of(tabs["silica"], ceres["A_all_toa"][mon - 1][idx], ceres["A_clr_toa"][mon - 1][idx])
        L = np.asarray(aux["ler"], float); miss = ~np.all(np.isfinite(L), axis=-1)
        L = np.clip(np.where(miss[:, None], 1.0, np.nan_to_num(L, nan=0.0)), 0.0, specscene.LER_MAX)
        As = np.clip(d0["c_scale"][:, None] * L, 0.0, specscene.LER_MAX)
        f_cld = d0["f_cloud"]; frac_ab = d0["frac_rayleigh_above_cloud"]; t_mean = d0["tau_cloud"]
        sig = d0["sigma_cloud"] if d0.get("sigma_cloud") is not None else np.zeros(nlat)
        nodes = specscene.lognormal_tau_nodes(t_mean, sig, z_q)                                     # (lat, n_nodes)
        p_c = np.nan_to_num(np.asarray(aux["p_cld"], float), nan=specscene.P_SURF_HPA)
        W_col, W_above = d0["W_h2o"], d0["W_h2o_above_cloud"]

        def month_mean(A_nodes, i):
            """insolation-weighted albedo of latitude i over the month's solar-zenith histogram."""
            return float(np.sum(W[i] * mu_c * np.interp(mu_c, mu, A_nodes)) / mean_mu[i])

        A_free = np.zeros((2, nlat)); A_with = {(m, t): np.zeros((2, nlat)) for m in MATERIALS for t in TAUS}
        for i in range(nlat):
            ops_clr = clear_ops(As[i], W_col[i])
            states = [(1.0 - f_cld[i], ops_clr)]
            if f_cld[i] > 1e-3:
                uniq = {}
                for q in range(len(w_q)):                                    # merge nodes clipped to the same depth
                    key = round(float(nodes[i, q]), 6); uniq[key] = uniq.get(key, 0.0) + float(w_q[q])
                bc = below_cloud(As[i], float(frac_ab[i]))
                states += [(f_cld[i] * wt, cloud_ops(bc, tc, W_above[i], p_c[i] / specscene.P_SURF_HPA)) for tc, wt in uniq.items()]
            a_clr = month_mean(albedo_nodes(ops_clr), i)
            A_free[:, i] = [sum(wt * (a_clr if k == 0 else month_mean(albedo_nodes(ops), i)) for k, (wt, ops) in enumerate(states)) / sum(wt for wt, _ in states), a_clr]
            for key, layer in layers.items():
                a_c = month_mean(albedo_nodes(ops_clr, layer), i)
                A_with[key][:, i] = [sum(wt * (a_c if k == 0 else month_mean(albedo_nodes(ops, layer), i)) for k, (wt, ops) in enumerate(states)) / sum(wt for wt, _ in states), a_c]
            print(f"  month {mon}, latitude {lat[i]:+.1f}: exact columns done ({time.time() - t00:.0f} s)", flush=True)

        M = dict(lat=lat.tolist(), insolation_W_m2=insol.tolist(),
                 scene=dict(cloud_fraction=f_cld.tolist(), cloud_tau_mean=np.asarray(t_mean).tolist(), cloud_sigma=np.asarray(sig).tolist(),
                            cloud_pressure_hPa=p_c.tolist(), surface_scale=d0["c_scale"].tolist(), water_g_cm2=np.asarray(W_col).tolist()),
                 albedo=dict(ceres_all_toa=ceres["A_all_toa"][mon - 1][idx].tolist(), ceres_clr_toa=ceres["A_clr_toa"][mon - 1][idx].tolist(),
                             exact_all_toa=A_free[0].tolist(), exact_clr_toa=A_free[1].tolist()),
                 cases={})
        for m in MATERIALS:
            tab = tabs[m]; phi = li.particle_factor(tab)
            K_true, d_true = K_of(tab, A_free[0], A_free[1])
            Kc_true = d_true["srf_clear_state"]
            fit_err = float(np.nanmax(np.abs(np.r_[d_true["A_all_fit"] - below(A_free[0]), d_true["A_clr_fit"] - below(A_free[1])])))
            for tau in TAUS:
                At = A_with[(m, tau)]
                res = {}
                K_none, _ = K_of(tab, At[0], At[1]); res["none"] = K_none / K_true - 1.0
                K_gray, _ = K_of(tab, li.gray_unmix(At[0], phi, tau), li.gray_unmix(At[1], phi, tau)); res["gray"] = K_gray / K_true - 1.0
                rec_alb = {}
                for name, kw in (("chain", dict(saturation=True, reflection=True)), ("chain_linear", dict(saturation=False, reflection=False))):
                    u = li.unmix_albedo_pair(tab, mu_c, W, At[0], At[1], tau, aux, r_above, rbar, specscene=specscene, **kw)
                    K_u, _ = K_of(tab, u["A_all_toa"], u["A_clr_toa"]); res[name] = K_u / K_true - 1.0
                    rec_alb[name] = dict(all=(u["A_all_toa"] - A_free[0]).tolist(), clr=(u["A_clr_toa"] - A_free[1]).tolist(), n_iter=int(u["n_iter"]))
                F_full = li.layer_forcing(tab, mu_c, W, below(A_free[0]), below(A_free[1]), tau, aux, True, True, specscene=specscene)
                F_exact = -insol * (At[0] - A_free[0]); Fc_exact = -insol * (At[1] - A_free[1])
                M["cases"][f"{m}|{tau:g}"] = dict(
                    material=m, tau_448=tau, phi=phi, scene_fit_max_abs=fit_err,
                    K_true_W_m2_per_tau=K_true.tolist(),
                    imprint_exact=dict(all=(At[0] - A_free[0]).tolist(), clr=(At[1] - A_free[1]).tolist()),
                    gray_over_exact_imprint=((li.gray_unmix(At[0], phi, tau) - At[0]) / (A_free[0] - At[0])).tolist(),
                    albedo_error=dict(gray=dict(all=(li.gray_unmix(At[0], phi, tau) - A_free[0]).tolist(), clr=(li.gray_unmix(At[1], phi, tau) - A_free[1]).tolist()), **rec_alb),
                    residual={k: v.tolist() for k, v in res.items()},
                    forcing_exact_W_m2=F_exact.tolist(), forcing_exact_clear_W_m2=Fc_exact.tolist(),
                    kernel_linear_over_exact=(K_true * tau / F_exact).tolist(), kernel_full_over_exact=(F_full["all"] / F_exact).tolist(),
                    kernel_linear_over_exact_clear=(Kc_true * tau / Fc_exact).tolist(), kernel_full_over_exact_clear=(F_full["clear"] / Fc_exact).tolist())
            print(f"  month {mon}, {m}: inverses done ({time.time() - t00:.0f} s)", flush=True)
        rec["months"][str(mon)] = M
        with open(OUT / "unmix_closure_scenes.json", "w") as fh:               # checkpoint per month
            json.dump(rec, fh, indent=1)
    summarize(rec)
    with open(OUT / "unmix_closure_scenes.json", "w") as fh:
        json.dump(rec, fh, indent=1)
    print(f"wrote outputs/paper2/unmix_closure_scenes.json ({time.time() - t00:.0f} s)")
    report(rec)


def summarize(rec: dict) -> None:
    pc = 100.0
    lat = np.array(rec["setup"]["latitudes"]); cw = np.cos(np.radians(lat))
    months = list(rec["months"])
    inv = ("none", "gray", "chain", "chain_linear")

    def stats(v):
        v = np.asarray(v, float); v = v[np.isfinite(v)]
        return dict(n=int(len(v)), median=float(np.median(v)), min=float(v.min()), max=float(v.max()))
    S = dict(rule="residual_pct: the conversion on the recovered pair over the conversion on the exact layer-free pair, minus 1, in %. "
                  "'cells' = all latitudes and months of the group; 'global' = the cosine-latitude-weighted forcing error over the "
                  "weighted forcing, the four months averaged (the conversion per unit optical depth is the monthly-mean forcing, so the "
                  "weight carries the insolation); 'zonal' = the same per latitude over the four months. kernel_*_over_exact: the chain's "
                  "forcing on the true scene (linear, and with the saturation and multiple-reflection factors) over the exact column's",
             by_tau={}, by_material={}, zonal={}, finite_depth={})

    def collect(mats, tau):
        K = np.array([[rec["months"][mo]["cases"][f"{m}|{tau:g}"]["K_true_W_m2_per_tau"] for mo in months] for m in mats])          # (mat, month, lat)
        R = {k: np.array([[rec["months"][mo]["cases"][f"{m}|{tau:g}"]["residual"][k] for mo in months] for m in mats]) for k in inv}
        return K, R

    def block(mats, tau):
        K, R = collect(mats, tau)
        out = {}
        for k in inv:
            g = [float(np.sum(cw * K[a] * R[k][a]) / np.sum(cw * K[a])) * pc for a in range(len(mats))]       # per material, months and latitudes
            out[k] = dict(cells=stats(R[k] * pc), **{"global": (g[0] if len(mats) == 1 else dict(median=float(np.median(g)), min=float(min(g)), max=float(max(g))))})
        return out
    mats = rec["setup"]["materials"]
    for tau in rec["setup"]["tau_448"]:
        S["by_tau"][f"tau={tau:g}"] = block(mats, tau)
        S["by_material"][f"tau={tau:g}"] = {m: block([m], tau) for m in mats}
        K, R = collect(mats, tau)
        S["zonal"][f"tau={tau:g}"] = {k: {f"{L:+.1f}": dict(median=float(np.median(z)), min=float(z.min()), max=float(z.max()))
                                           for L, z in zip(lat, (np.sum(K * R[k], axis=1) / np.sum(K, axis=1) * pc).T)} for k in inv}   # per latitude over months; stats over materials
        fd = {}
        for key in ("kernel_linear_over_exact", "kernel_full_over_exact", "kernel_linear_over_exact_clear", "kernel_full_over_exact_clear"):
            X = np.array([[rec["months"][mo]["cases"][f"{m}|{tau:g}"][key] for mo in months] for m in mats])
            Fx = np.array([[rec["months"][mo]["cases"][f"{m}|{tau:g}"]["forcing_exact_clear_W_m2" if key.endswith("clear") else "forcing_exact_W_m2"] for mo in months] for m in mats])
            g = [float(np.sum(cw * Fx[a] * X[a]) / np.sum(cw * Fx[a])) for a in range(len(mats))]
            fd[key] = dict(cells=stats(X), global_by_material=dict(zip(mats, g)),
                           zonal={f"{L:+.1f}": float(np.median(z)) for L, z in zip(lat, (np.sum(Fx * X, axis=1) / np.sum(Fx, axis=1)).T)})
        G = np.array([[rec["months"][mo]["cases"][f"{m}|{tau:g}"]["gray_over_exact_imprint"] for mo in months] for m in mats])
        fd["gray_over_exact_imprint"] = dict(cells=stats(G), zonal_median={f"{L:+.1f}": float(np.median(G[:, :, i])) for i, L in enumerate(lat)})
        S["finite_depth"][f"tau={tau:g}"] = fd
    S["scene_fit_max_abs"] = float(max(c["scene_fit_max_abs"] for mo in months for c in rec["months"][mo]["cases"].values()))
    S["exact_over_ceres_albedo"] = dict(
        all=stats(np.array([np.array(rec["months"][mo]["albedo"]["exact_all_toa"]) / np.array(rec["months"][mo]["albedo"]["ceres_all_toa"]) for mo in months])),
        clr=stats(np.array([np.array(rec["months"][mo]["albedo"]["exact_clr_toa"]) / np.array(rec["months"][mo]["albedo"]["ceres_clr_toa"]) for mo in months])))
    rec["summary"] = S
    try:
        rec["config"] = __import__("paper2_config").record_meta()
    except Exception:
        pass


def report(rec: dict) -> None:
    S = rec["summary"]
    f = lambda d: f"{d['median']:+.2f} [{d['min']:+.2f}, {d['max']:+.2f}]"
    print("\nresidual % of the forcing, all materials: cells median [min, max] | global median over materials [min, max]")
    for t, B in S["by_tau"].items():
        print(f"  {t}: " + "; ".join(f"{k} {f(B[k]['cells'])} | {f(B[k]['global'])}" for k in B))
    print("\nzonal residual % (median over materials), tau = 0.05: latitude: none / gray / chain")
    Z = S["zonal"]["tau=0.05"]
    for L in Z["none"]:
        print(f"  {L}: {Z['none'][L]['median']:+.2f} / {Z['gray'][L]['median']:+.2f} / {Z['chain'][L]['median']:+.3f}")
    print("\nchain over exact column on the true scene: tau: linear cells | full cells | global by material (full) ; clear state linear | full")
    for t, F in S["finite_depth"].items():
        print(f"  {t}: {f(F['kernel_linear_over_exact']['cells'])} | {f(F['kernel_full_over_exact']['cells'])} | "
              + ", ".join(f"{m} {v:.3f}" for m, v in F['kernel_full_over_exact']['global_by_material'].items())
              + f" ; clear {f(F['kernel_linear_over_exact_clear']['cells'])} | {f(F['kernel_full_over_exact_clear']['cells'])}; gray/exact imprint {f(F['gray_over_exact_imprint']['cells'])}")
    print(f"\nscene solve of the chain on the exact pair: largest |fit - target| {S['scene_fit_max_abs']:.2e}; exact / CERES albedo all {f(S['exact_over_ceres_albedo']['all'])}, clear {f(S['exact_over_ceres_albedo']['clr'])}")


if __name__ == "__main__":
    if "--summary-only" in sys.argv:
        _rec = json.load(open(OUT / "unmix_closure_scenes.json")); summarize(_rec)
        json.dump(_rec, open(OUT / "unmix_closure_scenes.json", "w"), indent=1); report(_rec)
    else:
        main()
