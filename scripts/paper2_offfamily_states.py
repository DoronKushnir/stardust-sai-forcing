"""paper2_offfamily_states.py -- round 72 (the coagulation assumption of the monitoring-target study):
how large is the error of the conversion when the particles leave the coagulation family by (1) a sulfuric-acid coating or
(2) a sorting of the sizes by sedimentation, while the estimator still assumes the family?

The estimator is the one of paper2_monitoring_target.py --prior coagulation: the two colours (756/448, 1544/448) against the
single-lognormal family of the material restricted to the median radii of the coagulation sequence and the widths 1.31-1.60,
kernel = the single-sounding channel errors over sqrt(N), N = the median number of soundings of a band-month.  No noise is
drawn: the numbers are the systematic error of the estimator on the exact colours of each state.
The reference family is evaluated here on a FINE grid (FINE_RMED x FINE_SIGMA) so that the result isolates the effect of
leaving the family.  On the published grid (41 x 12 over 80-800 nm and 1.05-1.60, 98 members inside the restriction) the
kernel at N ~ 50 is narrower than the spacing of the members, and the unperturbed parents already carry a discretisation
error; that error is stored for comparison ('parents_published_grid') and is not part of this test.

Simulated states.  Each of the 36 coagulation states of the material (the parents) is perturbed:
  coating        every particle carries a concentric shell of sulfuric acid (the calibrated background member, 65 wt % at
                 223 K) of the same thickness t = 5, 10, 20, 40 nm (condensation in the kinetic regime grows every radius by
                 the same amount).  Coated-sphere optics: Bohren & Huffman (1983) BHCOAT, with the phase function added here.
                 The measured extinction is that of the coated particles and the true forcing is theirs.
  sedimentation  a layer with a Gaussian vertical profile of standard deviation sigma_z in which every size has fallen by
                 v(r) t, v the Stokes fall speed with the Cunningham slip correction at 20 km, and a = v(r_v) t / sigma_z
                 the fall of the volume-median radius r_v of the parent in units of sigma_z (a = 0.5, 1, 2).
                 'column': the product uses the optical depth of the layer in the three channels, so that a sorting of the
                 sizes INSIDE the layer cancels in the measured colours and in the forcing.  What remains is the loss below
                 the tropopause, at SED_DEPTH sigma_z below the initial centre of the layer (4 km for sigma_z = 2 km): the
                 number distribution of the column is the parent times the fraction of each size still above it,
                 Phi_normal(SED_DEPTH - a v(r)/v(r_v)).
                 'level': one altitude, d sigma_z below the initial centre (d = -1 above, 0, +1): the parent times
                 exp(-(d - a v(r)/v(r_v))^2 / 2).  This is the error of a conversion applied level by level and is NOT the
                 error of the layer product.
                 The fall speed of r_v is stored ('fall_speed_m_per_day'); for the injected silica it is ~15 m per day, so
                 that a ~ 1 after about four months if nothing lifts or mixes the layer.

Forcing of a state per unit 448-nm extinction, global annual mean between 60S and 60N:
  shortwave      the conversion of the parent (srf_master_full.json, srf_sw_glob) times Phi(state)/Phi(parent): the scene
                 part of the parent is kept (it varies by a few per cent over the family).
  longwave       the instantaneous term I = r . K_I, r the absorption per unit 448-nm extinction of the state and K_I the
                 kernel of paper2_ref6_lw_monthly.terms on the annual AIRS all-sky spectrum; scaled as I(parent, record
                 grid) times (r . K_I)(state)/(r . K_I)(parent) on the grid of this script.
  instantaneous  the sum.  Errors are in per cent of the nominal instantaneous forcing (the injected size distribution).

Reported per material and perturbation, over the 36 parents: the error of the estimated instantaneous forcing (median and
largest magnitude), its shift against the unperturbed parent, the same for the shortwave term in per cent of the shortwave
forcing, and the change of the true forcing per unit extinction.

Checks stored in the record: the coated-sphere code with shell = core against the homogeneous tables (Q_ext, Q_sca, the
upscatter fraction); the absorption ratio of the parents on this grid against the cached one.

Output: outputs/paper2/offfamily_states.json
Usage:  python scripts/paper2_offfamily_states.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
sys.path.insert(0, str(_PARENT)); sys.path.insert(0, str(_THIS.parent))
import paper2_ref6_common as C                                                                           # noqa: E402

OUT = C.OUT
MATS = C.MATS
THICK_NM = [5.0, 10.0, 20.0, 40.0]
SED_A = [0.5, 1.0, 2.0]; SED_D = [-1.0, 0.0, 1.0]; SED_DEPTH = 2.0
FINE_RMED_N = 121; FINE_SIGMA = np.linspace(1.28, 1.60, 33)
N_MU = 200                                                 # the grid of the homogeneous tables (analyze_extinction_to_albedo.N_MU)


def bhcoat_phase(x, y, m1, m2, mu=None):
    """Q_ext, Q_sca (per outer cross section) and, with mu, the upscatter fraction beta_bar of a coated sphere.
    BH83 BHCOAT (the routine of sensitivity_sulfate_coating_round62.bhcoat) with the angular sums added."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    y = np.where(y <= x, x * (1 + 1e-9), y)
    nstop = np.floor(y + 4 * y ** (1 / 3) + 2); nmax = int(np.max(nstop)) + 1; tol = 1e-8
    x1, x2, y2 = m1 * x, m2 * x, m2 * y
    d0x1 = np.cos(x1) / np.sin(x1); d0x2 = np.cos(x2) / np.sin(x2); d0y2 = np.cos(y2) / np.sin(y2)
    psi0y, psi1y = np.cos(y), np.sin(y); chi0y, chi1y = -np.sin(y), np.cos(y)
    xi1y = psi1y - 1j * chi1y
    chi0y2, chi1y2 = -np.sin(y2), np.cos(y2); chi0x2, chi1x2 = -np.sin(x2), np.cos(x2)
    qext = np.zeros_like(x); qsca = np.zeros_like(x); active = np.ones(x.shape, bool)
    if mu is not None:
        S1 = np.zeros((len(x), len(mu)), complex); S2 = np.zeros_like(S1); pi0 = np.zeros_like(mu); pi1 = np.ones_like(mu)
    err = np.seterr(all="ignore")
    for n in range(1, nmax + 1):
        rn = float(n); upd = nstop >= n
        psiy = (2 * rn - 1) * psi1y / y - psi0y; chiy = (2 * rn - 1) * chi1y / y - chi0y; xiy = psiy - 1j * chiy
        d1y2 = 1 / (rn / y2 - d0y2) - rn / y2; d1x1 = 1 / (rn / x1 - d0x1) - rn / x1; d1x2 = 1 / (rn / x2 - d0x2) - rn / x2
        chix2 = (2 * rn - 1) * chi1x2 / x2 - chi0x2; chiy2 = (2 * rn - 1) * chi1y2 / y2 - chi0y2
        chipx2 = chi1x2 - rn * chix2 / x2; chipy2 = chi1y2 - rn * chiy2 / y2
        ancap = (m2 * d1x1 - m1 * d1x2) / (m2 * d1x1 * chix2 - m1 * chipx2) / (chix2 * d1x2 - chipx2)
        brack = ancap * (chiy2 * d1y2 - chipy2)
        bncap = (m2 * d1x2 - m1 * d1x1) / (m2 * chipx2 - m1 * d1x1 * chix2) / (chix2 * d1x2 - chipx2)
        crack = bncap * (chiy2 * d1y2 - chipy2)
        a1, a2 = brack * chipy2, brack * chiy2; a3, a4 = crack * chipy2, crack * chiy2
        conv = (np.abs(a1) < tol * np.abs(d1y2)) & (np.abs(a2) < tol) & (np.abs(a3) < tol * np.abs(d1y2)) & (np.abs(a4) < tol)
        bad = ~(np.isfinite(a1) & np.isfinite(a2) & np.isfinite(a3) & np.isfinite(a4))
        active = active & ~conv & ~bad
        brack = np.where(active, brack, 0.0); crack = np.where(active, crack, 0.0)
        dnbar = (d1y2 - brack * chipy2) / (1 - brack * chiy2); gnbar = (d1y2 - crack * chipy2) / (1 - crack * chiy2)
        an = ((dnbar / m2 + rn / y) * psiy - psi1y) / ((dnbar / m2 + rn / y) * xiy - xi1y)
        bn = ((m2 * gnbar + rn / y) * psiy - psi1y) / ((m2 * gnbar + rn / y) * xiy - xi1y)
        an = np.where(upd, an, 0.0); bn = np.where(upd, bn, 0.0)
        qsca = qsca + (2 * rn + 1) * (np.abs(an) ** 2 + np.abs(bn) ** 2); qext = qext + (2 * rn + 1) * (an + bn).real
        if mu is not None:
            pin = pi1 if n == 1 else ((2 * rn - 1) / (rn - 1)) * mu * pi1 - (rn / (rn - 1)) * pi0
            if n > 1:
                pi0, pi1 = pi1, pin
            taun = rn * mu * pin - (rn + 1) * (pi0 if n > 1 else 0.0)
            f = (2 * rn + 1) / (rn * (rn + 1))
            S1 += f * (an[:, None] * pin[None, :] + bn[:, None] * taun[None, :]); S2 += f * (an[:, None] * taun[None, :] + bn[:, None] * pin[None, :])
        psi0y, psi1y = np.where(upd, psi1y, psi0y), np.where(upd, psiy, psi1y)
        chi0y, chi1y = np.where(upd, chi1y, chi0y), np.where(upd, chiy, chi1y)
        xi1y = psi1y - 1j * chi1y
        chi0x2, chi1x2 = np.where(upd, chi1x2, chi0x2), np.where(upd, chix2, chi1x2)
        chi0y2, chi1y2 = np.where(upd, chi1y2, chi0y2), np.where(upd, chiy2, chi1y2)
        d0x1 = np.where(upd, d1x1, d0x1); d0x2 = np.where(upd, d1x2, d0x2); d0y2 = np.where(upd, d1y2, d0y2)
    np.seterr(**err)
    assert np.all(np.isfinite(qext)), "BHCOAT produced non-finite Q_ext"
    qe, qs = qext * 2 / y ** 2, qsca * 2 / y ** 2
    if mu is None:
        return qe, qs, None
    # analytic normalisation (as miepython norm="4pi"): int P dOmega = 4 pi, so that an unresolved forward peak does not enter
    P = 2.0 * (np.abs(S1) ** 2 + np.abs(S2) ** 2) / (y ** 2 * qs)[:, None]
    return qe, qs, np.trapezoid(P * np.arccos(mu)[None, :], mu, axis=1) / (2.0 * np.pi)


def coated_cross_sections(mc, ms, r, t, lam, mu=None):
    """C_ext, C_sca, C_up (m2) of coated spheres: core radii r, shell thickness t, on the wavelengths lam."""
    ro = r + t; ce = np.empty((len(r), len(lam))); cs = np.empty_like(ce); cu = np.empty_like(ce) if mu is not None else None
    for j, l in enumerate(lam):
        qe, qs, b = bhcoat_phase(2 * np.pi * r / l, 2 * np.pi * ro / l, complex(mc[j]), complex(ms[j]), mu)
        g = np.pi * ro ** 2
        ce[:, j] = qe * g; cs[:, j] = qs * g
        if mu is not None:
            cu[:, j] = b * qs * g
    return ce, cs, cu


def fall_speed_ratio(r, r_ref, rho):
    """Stokes fall speed with the Cunningham slip correction at 20 km (55 hPa, 217 K), relative to the radius r_ref;
    the mean free path (m) and the fall speed of r_ref (m per day) for the density rho."""
    mfp = 0.066e-6 * (1013.25 / 55.0) * (217.0 / 293.15) * (1 + 110.4 / 293.15) / (1 + 110.4 / 217.0)    # mean free path of air, m
    cc = lambda a: 1 + (mfp / a) * (1.257 + 0.4 * np.exp(-1.1 * a / mfp))
    eta = 1.716e-5 * (217.0 / 273.15) ** 1.5 * (273.15 + 110.4) / (217.0 + 110.4)                         # Sutherland, Pa s
    v_ref = 2 * r_ref ** 2 * rho * 9.75 * cc(r_ref) / (9 * eta) * 86400.0
    return (r ** 2 * cc(r)) / (r_ref ** 2 * cc(r_ref)), mfp, v_ref


def main() -> None:
    from scipy.interpolate import RegularGridInterpolator
    from sage3.psd import LognormalPSD
    from scipy.special import ndtr
    pu = C.load("pu", "paper2_product_uncertainty.py"); mb = pu.mb; ea = pu.ea; CH = pu.CH
    qp = C.load("qp", "analyze_q_profile.py"); srflw = qp.srflw; lwmod = qp.lwab_module(); airs = lwmod.airs
    import paper2_ref6_lw_monthly as lwm
    M = C.J("srf_master_full.json"); rc = C.r_cache(); MT = C.J("monitoring_target_coag.json")
    n_med = int(round(MT["soundings"]["band_month_four_months"]["median"]))
    errs = {c: e / np.sqrt(n_med) for c, e in mb.ERR_LEVELS["sounding"].items()}
    Cinv = np.linalg.inv(mb._cov(CH, errs))
    mu = np.linspace(-1.0, 1.0, N_MU)

    # ---- the longwave kernel K_I of the annual scene between 60S and 60N (the construction of paper2_ref6_lw_monthly.terms)
    lat = np.load(OUT / "product_uncertainty_local_points.npz")["lat"]; wl = np.cos(np.deg2rad(lat))
    lam, tbar, wdown = qp.above_slab(20.0); lam_c = C.lam_grid(srflw)
    B = np.array([np.pi * ea.planck_B(lam, float(t)) for t in srflw.t_layer(lat)])
    ok = tbar >= lwmod.TBAR_MIN
    wt = np.zeros_like(lam); wt[1:] += 0.5 * np.diff(lam); wt[:-1] += 0.5 * np.diff(lam)
    Mint = np.array([np.interp(lam, lam_c, np.eye(len(lam_c))[j], left=0.0, right=0.0) for j in range(len(lam_c))])
    U_toa = airs.scene_U_toa(lam, lat, "all")
    U = np.where(ok[None, :], (U_toa - wdown[None, :]) / np.where(ok, tbar, 1.0)[None, :], B)
    aI = tbar[None, :] * (lwm.D_A * U - 2.0 * B)
    KI = ((np.sum(aI * wl[:, None], axis=0) / wl.sum()) * wt) @ Mint.T                                    # (lam_c,)

    ms_sw = None; ms_lw = None
    R = dict(note=__doc__.split("Output:")[0].strip(), thickness_nm=THICK_NM, sedimentation_a=SED_A, sedimentation_d=SED_D, sedimentation_depth_of_tropopause_sigma_z=SED_DEPTH, n_soundings_kernel=n_med,
             estimator="coagulation prior: reference family restricted to the median radii of the sequence and the widths 1.31-1.60; noise-free",
             units="errors in per cent of |nominal instantaneous forcing| (inst) or of |shortwave forcing of the state| (sw)", materials={})
    for m in MATS:
        tab = ea.build_tables(m); r = tab["r_m"]; lam_sw = tab["lam_m"]
        ld = ea.MATERIALS[m]["loader"](); mc_sw = np.asarray(ld(lam_sw), complex); mc_lw = np.asarray(ld(lam_c), complex)
        if ms_sw is None:
            ls = ea.MATERIALS["sulfate"]["loader"](); ms_sw = np.asarray(ls(lam_sw), complex); ms_lw = np.asarray(ls(lam_c), complex)
        rho_c = ea.MATERIALS[m]["rho_kg_m3"]; rho_s = ea.MATERIALS["sulfate"]["rho_kg_m3"]
        pts = [p for p in M["points"] if p["material"] == m]
        coag_i = [i for i, p in enumerate(pts) if p["family"] == "coag"]; env_i = [i for i, p in enumerate(pts) if p["family"] == "envelope"]
        i_nom = next(i for i, p in enumerate(pts) if p["family"] == "coag" and p["N"] == 1.0 and abs(p["sigma"] - ea.NOMINAL_SIGMA) < 1e-9)
        # ---- the estimator
        rm_c = np.array([pts[i]["rmed_nm"] for i in coag_i])
        S0 = -pts[i_nom]["srf_sw_glob"] / (pts[i_nom]["scene_part"] * pts[i_nom]["phi"])
        rr = np.array(sorted({pts[i]["rmed_nm"] for i in env_i})); sg = np.array(sorted({pts[i]["sigma"] for i in env_i}))
        eidx = {(pts[i]["rmed_nm"], pts[i]["sigma"]): i for i in env_i}
        itp = RegularGridInterpolator((np.log(rr), sg), np.array([[pts[eidx[(a, b)]]["scene_part"] for b in sg] for a in rr]), bounds_error=False, fill_value=None)
        scene = lambda fam_: itp(np.stack([np.log(np.clip(fam_["rmed"], rr[0], rr[-1])), np.clip(fam_["sigma"], sg[0], sg[-1])], axis=1))
        t_sw0 = np.array([p["srf_sw_glob"] for p in pts]); t_I0 = rc[f"{m}|truth"] @ KI
        den = abs(t_sw0[i_nom] + t_I0[i_nom])

        def estimator(S_fam, f_sw, f_I, mask):
            def estimate(s_obs):
                d = S_fam - s_obs[None, :]
                chi2 = np.where(mask, np.einsum("ij,jk,ik->i", d, Cinv, d), np.inf)
                w = np.exp(-0.5 * (chi2 - chi2.min())); w /= w.sum()
                return float(w @ f_sw), float(w @ f_I), float(chi2.min())
            return estimate

        # ---- homogeneous absorption cross sections on (r, lam_c) and the coated tables
        ca_h = np.empty((len(r), len(lam_c)))
        for j, l in enumerate(lam_c):
            ca_h[:, j] = srflw.mie_efficiencies(2 * np.pi * r / l, complex(mc_lw[j]))[2] * np.pi * r ** 2
        hom = dict(ce=tab["q_ext"] * (np.pi * r ** 2)[:, None], cu=tab["beta"] * tab["q_sca"] * (np.pi * r ** 2)[:, None], ca=ca_h)
        # the published grid (98 members inside the restriction) and the fine grid of this test
        famp = mb._family(tab, C.FAM_RMED, C.FAM_SIGMA)
        maskp = (famp["rmed"] >= rm_c.min() - 1e-6) & (famp["rmed"] <= rm_c.max() + 1e-6) & (famp["sigma"] >= ea.NOMINAL_SIGMA - 0.03)
        est_pub = estimator(np.stack([famp["s"][c] for c in CH[1:]], axis=1), -S0 * famp["q"] * scene(famp), rc[f"{m}|fam"] @ KI, maskp)
        fam = mb._family(tab, np.geomspace(rm_c.min(), rm_c.max(), FINE_RMED_N), FINE_SIGMA)
        rI_f = np.array([(np.trapezoid(ca_h * LognormalPSD(a * 1e-9, b, n0_m3=1.0).dn_dr(r)[:, None], r, axis=0)
                          / ea.k_ext_at(ea.psd_spectra(tab, a, b), ea.ANCHOR_NM)) @ KI for a, b in zip(fam["rmed"], fam["sigma"])])
        estimate = estimator(np.stack([fam["s"][c] for c in CH[1:]], axis=1), -S0 * fam["q"] * scene(fam), rI_f, np.ones(len(fam["q"]), bool))
        # check: shell = core reproduces the homogeneous tables
        ce0, cs0, cu0 = coated_cross_sections(mc_sw, mc_sw, r, 0.0 * r + 1e-12, lam_sw, mu)
        ce0l, cs0l, _ = coated_cross_sections(mc_lw, mc_lw, r, 0.0 * r + 1e-12, lam_c)
        big = r > 0.1e-6
        chk = dict(q_ext_max_rel=float(np.max(np.abs(ce0 / hom["ce"] - 1))), q_sca_max_rel=float(np.max(np.abs(cs0 / (tab["q_sca"] * (np.pi * r ** 2)[:, None]) - 1))),
                   upscatter_max_rel_r_above_100nm=float(np.max(np.abs(cu0[big] / hom["cu"][big] - 1))),
                   q_abs_lw_max_rel_where_significant=float(np.max(np.abs((ce0l - cs0l) / ca_h - 1)[ca_h > 1e-3 * ca_h.max()])))
        coated = {}
        for t_nm in THICK_NM:
            ce, cs, cu = coated_cross_sections(mc_sw, ms_sw, r, t_nm * 1e-9, lam_sw, mu)
            cel, csl, _ = coated_cross_sections(mc_lw, ms_lw, r, t_nm * 1e-9, lam_c)
            coated[t_nm] = dict(ce=ce, cu=cu, ca=cel - csl)
            print(f"{m}: coated tables t = {t_nm:.0f} nm", flush=True)

        def state(tabs, n_r):
            """colours, Phi, r . K_I and the 448-nm extinction (per unit number) of the number distribution n_r on the grid r."""
            k_ext = np.trapezoid(tabs["ce"] * n_r[:, None], r, axis=0); k_up = np.trapezoid(tabs["cu"] * n_r[:, None], r, axis=0)
            sp = dict(lam_m=lam_sw, k_ext=k_ext, k_up=k_up)
            ka = ea.k_ext_at(sp, ea.ANCHOR_NM)
            s = np.array([np.log(ea.k_ext_at(sp, c) / ka) for c in CH[1:]])
            return s, ea.solar_upscatter_per_tau(sp, ea.ANCHOR_NM), float((np.trapezoid(tabs["ca"] * n_r[:, None], r, axis=0) / ka) @ KI), ka

        cases = {f"coating_{t:.0f}nm": ("coat", t) for t in THICK_NM}
        cases |= {f"column_a{a:g}": ("col", a) for a in SED_A}
        cases |= {f"level_a{a:g}_d{d:+g}": ("sed", (a, d)) for a in SED_A for d in SED_D}
        res = {k: [] for k in cases}; par = []; rchk = []; parp = []; vfall = []
        for i in coag_i:
            p = pts[i]; n0 = LognormalPSD(p["rmed_nm"] * 1e-9, p["sigma"], n0_m3=1.0).dn_dr(r)
            s0, phi0, I0, ka0 = state(hom, n0)
            rchk.append(I0 / t_I0[i] - 1)
            e_sw0, e_I0, c0 = estimate(s0)
            base = dict(sw=t_sw0[i], I=t_I0[i]); err0 = (e_sw0 + e_I0 - base["sw"] - base["I"]) / den * 100
            ep_sw, ep_I, cp = est_pub(s0)
            parp.append(dict(err_inst=(ep_sw + ep_I - base["sw"] - base["I"]) / den * 100, err_sw_pct_of_sw=(ep_sw / base["sw"] - 1) * 100, chi2_min=cp))
            par.append(dict(N=p["N"], sigma=p["sigma"], err_inst=err0, err_sw_pct_of_sw=(e_sw0 / base["sw"] - 1) * 100, chi2_min=c0,
                            colour_check=[float(s0[k] - np.log(p["k_ext_channels"][f"{c:.0f}"] / p["k_ext_channels"]["448"])) for k, c in enumerate(CH[1:])]))
            r_v = p["rmed_nm"] * 1e-9 * np.exp(3 * np.log(p["sigma"]) ** 2); vr, mfp, v_ref = fall_speed_ratio(r, r_v, rho_c); vfall.append(v_ref)
            mass = lambda n_: np.trapezoid(r ** 3 * n_, r)
            for k, (kind, x) in cases.items():
                extra = {}
                if kind == "coat":
                    tabs, n_r = coated[x], n0
                    extra["shell_mass_over_core_mass"] = float(rho_s * np.trapezoid(((r + x * 1e-9) ** 3 - r ** 3) * n0, r) / (rho_c * mass(n0)))
                else:
                    n_r = n0 * (ndtr(SED_DEPTH - x * vr) if kind == "col" else np.exp(-0.5 * (x[1] - x[0] * vr) ** 2)); tabs = hom
                    extra["mass_over_parent"] = float(mass(n_r) / mass(n0))
                    rv_new = np.exp(np.trapezoid(np.log(r) * r ** 3 * n_r, r) / mass(n_r))
                    extra["volume_mean_log_radius_ratio"] = float(rv_new / np.exp(np.trapezoid(np.log(r) * r ** 3 * n0, r) / mass(n0)))
                s1, phi1, I1, ka1 = state(tabs, n_r)
                t_sw = base["sw"] * phi1 / phi0; t_I = base["I"] * I1 / I0
                e_sw, e_I, c1 = estimate(s1)
                err = (e_sw + e_I - t_sw - t_I) / den * 100
                res[k].append(dict(err_inst=err, shift_inst=err - err0, err_sw_pct_of_sw=(e_sw / t_sw - 1) * 100,
                                   shift_sw_pct_of_sw=(e_sw / t_sw - 1) * 100 - par[-1]["err_sw_pct_of_sw"],
                                   true_sw_change_pct=(phi1 / phi0 - 1) * 100, true_I_change_pct=(I1 / I0 - 1) * 100,
                                   extinction_448_change_pct=(ka1 / ka0 - 1) * 100, colour_shift=[float(v) for v in (s1 - s0)], chi2_min=c1, **extra))
        st = lambda v: dict(median=float(np.median(v)), median_abs=float(np.median(np.abs(v))), max_abs=float(np.max(np.abs(v))), min=float(np.min(v)), max=float(np.max(v)))
        summ = {}
        for k, L in res.items():
            summ[k] = {q: st([d[q] for d in L]) for q in ("err_inst", "shift_inst", "err_sw_pct_of_sw", "shift_sw_pct_of_sw", "true_sw_change_pct", "true_I_change_pct", "extinction_448_change_pct", "chi2_min")}
            for q in ("shell_mass_over_core_mass", "mass_over_parent", "volume_mean_log_radius_ratio"):
                if q in L[0]:
                    summ[k][q] = st([d[q] for d in L])
            summ[k]["injected_state"] = L[coag_i.index(i_nom)]
        R["materials"][m] = dict(parents=dict(err_inst=st([d["err_inst"] for d in par]), err_sw_pct_of_sw=st([d["err_sw_pct_of_sw"] for d in par]),
                                              chi2_min=st([d["chi2_min"] for d in par]),
                                              colour_check_max_abs=float(np.max(np.abs([d["colour_check"] for d in par])))),
                                 parents_published_grid=dict(err_inst=st([d["err_inst"] for d in parp]), err_sw_pct_of_sw=st([d["err_sw_pct_of_sw"] for d in parp]),
                                                             rms_inst=float(np.sqrt(np.mean([d["err_inst"] ** 2 for d in parp]))), chi2_min=st([d["chi2_min"] for d in parp])),
                                 parents_fine_grid_rms_inst=float(np.sqrt(np.mean([d["err_inst"] ** 2 for d in par]))),
                                 fall_speed_m_per_day=dict(injected_state=float(vfall[coag_i.index(i_nom)]), min=float(min(vfall)), max=float(max(vfall))),
                                 checks=chk | dict(absorption_ratio_parents_against_cache_max_rel=float(np.max(np.abs(rchk))), mean_free_path_um=float(mfp * 1e6)),
                                 sw_over_inst_nominal=float(abs(t_sw0[i_nom]) / den), summary=summ, per_parent=res, parents_list=par)
        print(f"{m}: checks {json.dumps({k: round(v, 5) for k, v in R['materials'][m]['checks'].items()})}", flush=True)
        print(f"  parents, instantaneous error rms: fine grid {R['materials'][m]['parents_fine_grid_rms_inst']:.2f} %, published grid {R['materials'][m]['parents_published_grid']['rms_inst']:.2f} %; fall speed {json.dumps({k: round(v, 1) for k, v in R['materials'][m]['fall_speed_m_per_day'].items()})} m/day", flush=True)
        for k, s_ in summ.items():
            ex = s_.get("shell_mass_over_core_mass", s_.get("mass_over_parent"))
            print(f"  {k:16s} SW shift (% of SW) med {s_['shift_sw_pct_of_sw']['median']:+6.2f} max|.| {s_['shift_sw_pct_of_sw']['max_abs']:5.2f} | inst shift (% of inst) med {s_['shift_inst']['median']:+6.2f} "
                  f"max|.| {s_['shift_inst']['max_abs']:5.2f} | true SW {s_['true_sw_change_pct']['median']:+6.1f} % true I {s_['true_I_change_pct']['median']:+6.1f} % | "
                  f"{'shell/core mass' if k.startswith('coating') else 'mass kept'} {ex['min']:.2f}-{ex['max']:.2f}", flush=True)
    R["config"] = __import__("paper2_config").record_meta()
    json.dump(R, open(OUT / "offfamily_states.json", "w"), indent=1, default=float)
    print("wrote", OUT / "offfamily_states.json")


if __name__ == "__main__":
    main()
