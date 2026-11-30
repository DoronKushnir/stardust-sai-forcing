"""paper2_rrtmg_column_test.py -- the chain and RRTMG-SW under the same
approximation (Paper 2 round 23, the author: run RRTMG on the cloud VM).

Single clear-sky column over a gray Lambertian surface at fixed solar
zenith cosines, with the Part-1 nominal fresh-silica layer at ~20 km given
to RRTMG-SW as per-band optics (tau, single-scattering albedo, asymmetry
parameter per RRTMG-SW band, from the Mie ensemble), against Eq. (3) of the
paper at the same angles with the same gray surface, the doubling Rayleigh
column below the layer and the same ozone column above it.  RRTMG is also
run band by band (aerosol in one band at a time), which gives the per-band
forcing contributions the chain's integrand can be compared with.

Three modes:
  --prepare   (this machine, needs the repo) writes
              outputs/paper2/rrtmg_column/inputs.json: the mu0 and surface
              albedo grids, the per-band aerosol optics per unit tau_449,
              an ozone profile, and the chain's forcing per unit tau_449 at
              every (mu0, a_s), full spectral scene and RRTMG-band emulated,
              with and without ozone.
  --vm        (on the VM, needs only numpy + climlab with RRTMG) reads
              inputs.json next to the script and writes rrtmg_out.json:
              dASR per unit tau_449 at every (mu0, a_s), all bands and band
              by band, with and without ozone.
  --compare   (this machine) reads both, prints the ratios and writes
              outputs/paper2/rrtmg_column_test.json.

Usage on the VM:  scp inputs.json + this script; python paper2_rrtmg_column_test.py --vm
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
OUT_DIR = _THIS.parent.parent / "outputs" / "paper2" / "rrtmg_column"
# RRTMG-SW bands in the order of the Fortran/climlab arrays (bands 16..29):
# index 0 = 2600-3250 cm-1 ... index 12 = 38000-50000 cm-1, index 13 = 820-2600 cm-1
RRTMG_SW_BANDS_CM = [(2600, 3250), (3250, 4000), (4000, 4650), (4650, 5150), (5150, 6150), (6150, 7700),
                     (7700, 8050), (8050, 12850), (12850, 16000), (16000, 22650), (22650, 29000),
                     (29000, 38000), (38000, 50000), (820, 2600)]
MU0_GRID = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
ALBEDO_GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
TAU449 = 0.01                  # thin layer: linear regime for both sides
P_LAYER_HPA = 55.0             # ~20 km
O3_DU = 300.0
S0 = 1361.0


# ---------------------------------------------------------------------------
def prepare() -> None:
    import importlib.util
    sys.path.insert(0, str(_THIS.parent.parent))
    spec = importlib.util.spec_from_file_location("vsm", _THIS.parent / "validate_srf_model.py")
    vsm = importlib.util.module_from_spec(spec); spec.loader.exec_module(vsm)
    srfgeo, ext2alb, specscene = vsm.srfgeo, vsm.ext2alb, vsm.specscene
    from sage3.atmosphere import xsec_ozone_serdyuchenko

    r0, s0 = srfgeo.NOMINAL_RMED_NM, srfgeo.NOMINAL_SIGMA
    ens = srfgeo.ensemble_phase("silica", r0, s0)
    tab = specscene.material_tables("silica", r0, s0)       # beta_mu on MU0_GRID x lam
    lam = ens["lam_m"]
    s_l = ext2alb.solar_spectrum(lam); s_l /= np.trapezoid(s_l, lam)
    k_ratio = ens["k_ext"] / np.interp(ext2alb.STORED_COLUMN_ANCHOR_NM * 1e-9, lam, ens["k_ext"])   # tau(lam)/tau449: the test layer is defined at 449 nm
    omega = ens["omega"]
    # asymmetry parameter from the ensemble phase function P_ens(theta, lam)
    th = ens["theta"]; P = ens["P_ens"]                       # (n_lam, n_theta)
    if P.shape[0] != len(lam):
        P = P.T
    mu_t = np.cos(th)
    g = (np.trapezoid(P * (mu_t * np.sin(th))[None, :], th, axis=1)
         / np.trapezoid(P * np.sin(th)[None, :], th, axis=1))
    # per-band optics per unit tau449 (solar-weighted band means; tau additive,
    # omega weighted by tau, g weighted by tau*omega)
    nu = 1e-2 / lam
    idx = np.full(len(lam), -1)
    for b, (lo, hi) in enumerate(RRTMG_SW_BANDS_CM):
        idx[(nu >= lo) & (nu < hi)] = b
    dl = np.gradient(lam)
    band = []
    for b in range(14):
        m = idx == b
        if not m.any():
            band.append(dict(tau_per_tau449=0.0, ssa=0.99, asym=0.7, solar_fraction=0.0, n_points=0)); continue
        w = s_l[m] * dl[m]; W = w.sum()
        tau_b = float((w * k_ratio[m]).sum() / W)
        ssa_b = float((w * k_ratio[m] * omega[m]).sum() / (w * k_ratio[m]).sum())
        g_b = float((w * k_ratio[m] * omega[m] * g[m]).sum() / (w * k_ratio[m] * omega[m]).sum())
        band.append(dict(tau_per_tau449=tau_b, ssa=ssa_b, asym=g_b, solar_fraction=float(W / (s_l * dl).sum()), n_points=int(m.sum())))

    # ozone: Lacis-Hansen shape u(z) ~ 1/(1+exp((z-20)/5)), 300 DU total, on a pressure grid
    z = np.linspace(0, 80, 161)
    prof = 1.0 / (1.0 + np.exp((z - 20.0) / 5.0))
    dens = -np.gradient(prof, z); dens /= np.trapezoid(dens, z)
    col_above_layer_frac = float(np.trapezoid(dens[z >= 20.0], z[z >= 20.0]))
    p_hpa = 1013.25 * np.exp(-z / 7.5)
    sig_o3 = np.nan_to_num(xsec_ozone_serdyuchenko(lam), nan=0.0)
    tau_o3_above = sig_o3 * O3_DU * 2.687e20 * col_above_layer_frac

    # the chain at fixed mu0 over a gray surface: below-layer doubling Rayleigh column
    f_below = 1.0 - np.exp(-20.0 / 8.0)
    tau_rb = specscene.rayleigh_tau(lam) * f_below
    rbar_ray = specscene.rx.spherical_albedo(tau_rb)
    bbar = ens["beta_bar"]
    # forward-scattering redistribution (hypothesis test, round 24): the part of
    # the beam the layer scatters forward reaches the scene at new zenith
    # angles mu' and is reflected with A(mu') instead of A(mu0); the TOA
    # upward flux changes by (1-beta) w tau [A_f - A(mu0)], A_f the scene
    # albedo averaged over the forward-scattered directions.  Azimuth-
    # averaged quadrature on the ensemble phase function P_ens(theta, lam).
    Pn = P / np.trapezoid(P * np.sin(th)[None, :], th, axis=1)[:, None]      # (lam, theta), int P sin dth = 1
    phi_q = np.linspace(0.0, np.pi, 91)
    cos_th, sin_th = np.cos(th), np.sin(th)

    def scene_albedo_of_mu(mu, a_s):                 # mu (...,) -> (..., lam)
        r = specscene.rx.plane_albedo(np.clip(mu, 0.02, None)[..., None], tau_rb)
        return r + a_s * (1.0 - r) * (1.0 - rbar_ray) / (1.0 - a_s * rbar_ray)

    chain = {}
    for mu0 in MU0_GRID:
        r_ray = specscene.rx.plane_albedo(np.array([mu0]), tau_rb[None, :])[0]
        beta = np.array([np.interp(mu0, srfgeo.MU0_GRID, tab["beta_mu"][:, j]) for j in range(len(lam))])
        # new downward cosine after scattering by Theta at azimuth phi
        s0 = np.sqrt(max(0.0, 1.0 - mu0 ** 2))
        mu_new = mu0 * cos_th[:, None] - s0 * sin_th[:, None] * np.cos(phi_q)[None, :]   # (theta, phi), >0 = still downward
        down = mu_new > 0.0
        w_q = (sin_th[:, None] * np.ones_like(phi_q)[None, :]) / np.pi            # azimuth-averaged weight
        for a_s in ALBEDO_GRID:
            A_lam = r_ray + a_s * (1.0 - r_ray) * (1.0 - rbar_ray) / (1.0 - a_s * rbar_ray)
            A_new = scene_albedo_of_mu(np.where(down, mu_new, 0.5), a_s)              # (theta, phi, lam)
            num = np.trapezoid(np.trapezoid(Pn.T[:, None, :] * (w_q * down)[:, :, None] * A_new, phi_q, axis=1), th, axis=0)
            den = np.trapezoid(np.trapezoid(Pn.T[:, None, :] * (w_q * down)[:, :, None], phi_q, axis=1), th, axis=0)
            A_f = num / np.where(den > 0, den, 1.0)                                     # (lam,)
            beta_chk = 1.0 - den                                                        # upscatter fraction from the same quadrature
            for o3 in (True, False):
                t_o3 = np.exp(-tau_o3_above * (1.0 / mu0 + 2.0)) if o3 else np.ones_like(lam)
                for banded in (False, True):
                    A_, t_, be_, sw_, bb_ = A_lam, t_o3, beta, omega * k_ratio, omega * k_ratio * bbar
                    if banded:
                        bm = lambda x: vsm.rrtmg_band_mean(x, lam, s_l)
                        A_, t_, be_, sw_, bb_ = bm(A_lam), bm(t_o3), bm(beta), bm(omega * k_ratio), bm(omega * k_ratio * bbar)
                    integ = s_l * t_ * (1.0 - A_) * (sw_ * be_ - 2.0 * A_ * bb_ * mu0)
                    # Eq. 3 at one solar angle: no mu0 in front (the slant path 1/mu0
                    # of the beam term cancels the mu0 of the insolation)
                    val = -S0 * np.trapezoid(integ, lam) * TAU449                # W m-2 at tau449 = TAU449
                    per_band = []
                    for b in range(14):
                        m = idx == b
                        per_band.append(float(-S0 * np.trapezoid(np.where(m, integ, 0.0), lam) * TAU449) if m.sum() > 1 else 0.0)
                    fwd = -S0 * np.trapezoid(s_l * t_ * omega * k_ratio * (1.0 - beta_chk) * (A_f - A_lam), lam) * TAU449
                    chain[f"mu0={mu0}|a_s={a_s}|o3={int(o3)}|banded={int(banded)}"] = dict(
                        total=float(val), per_band=per_band, fwd_term=float(fwd), total_with_fwd=float(val + fwd),
                        beta_mean_check=float(np.trapezoid(s_l * beta_chk, lam)), beta_mean_table=float(np.trapezoid(s_l * beta, lam)))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rec = dict(note="inputs for the RRTMG-SW single-column test; forcing values in W m-2 at tau449 = TAU449 "
                    "(linear regime), negative = cooling",
               tau449=TAU449, p_layer_hpa=P_LAYER_HPA, S0=S0, mu0=MU0_GRID, albedo=ALBEDO_GRID,
               o3_du=O3_DU, o3_profile=dict(z_km=z.tolist(), p_hpa=p_hpa.tolist(), density_per_km=dens.tolist()),
               rrtmg_sw_bands_cm=RRTMG_SW_BANDS_CM, aerosol_bands=band,
               material="silica fresh (Part-1 nominal PSD)", rmed_nm=r0, sigma=s0,
               chain=chain)
    with open(OUT_DIR / "inputs.json", "w") as fh:
        json.dump(rec, fh, indent=1)
    print(f"wrote {OUT_DIR / 'inputs.json'}")
    print("per-band aerosol optics (tau/tau449, ssa, g, solar fraction):")
    for b, d in enumerate(band):
        print(f"  band {b:2d} {RRTMG_SW_BANDS_CM[b][0]:5d}-{RRTMG_SW_BANDS_CM[b][1]:5d}: {d['tau_per_tau449']:.3f} {d['ssa']:.4f} {d['asym']:.3f} {d['solar_fraction']:.3f} ({d['n_points']} pts)")


# ---------------------------------------------------------------------------
def vm() -> None:
    import climlab
    from climlab.radiation import RRTMG_SW
    inp = json.load(open(_THIS.parent / "inputs.json"))
    nlev = 60
    state = climlab.column_state(num_lev=nlev)
    p = np.asarray(state["Tatm"].domain.axes["lev"].points)              # hPa, increasing downward
    zp = np.asarray(inp["o3_profile"]["p_hpa"]); dz = np.asarray(inp["o3_profile"]["density_per_km"]); zz = np.asarray(inp["o3_profile"]["z_km"])
    # ozone vmr per layer from the column density profile (molecules per km of altitude -> vmr)
    col_total = inp["o3_du"] * 2.687e20                                   # molecules m-2
    z_of_p = np.interp(np.log(p), np.log(zp[::-1]), zz[::-1])
    dens_p = np.interp(z_of_p, zz, dz) * col_total                        # molecules m-2 per km
    # layer thickness in km from hydrostatics with H = 7.5 km
    bounds = np.clip(np.asarray(state["Tatm"].domain.axes["lev"].bounds), 1e-3, None)
    dz_km = 7.5 * np.log(bounds[1:] / bounds[:-1])
    n_o3 = dens_p * dz_km                                                 # molecules m-2 per layer
    n_air = (bounds[1:] - bounds[:-1]) * 100.0 / 9.81 / 4.81e-26          # molecules m-2 per layer
    o3_vmr = np.nan_to_num(n_o3 / n_air, nan=0.0, posinf=0.0)
    k_layer = int(np.argmin(np.abs(p - inp["p_layer_hpa"])))
    bands = inp["aerosol_bands"]
    tau_all = [b["tau_per_tau449"] * inp["tau449"] for b in bands]
    out = {}
    import time as _t
    t0 = _t.time()
    for mu0 in inp["mu0"]:
        for a_s in inp["albedo"]:
            for o3 in (True, False):
                vmr = dict(O3=o3_vmr if o3 else np.zeros_like(o3_vmr), CO2=400e-6, CH4=1.8e-6, N2O=320e-9, O2=0.21,
                           CFC11=0., CFC12=0., CFC22=0., CCL4=0.)
                # climlab 0.9: aerosol arrays are (nbndsw=14, nlay) and need iaer=10
                rad = RRTMG_SW(state=state, S0=inp["S0"], insolation=inp["S0"] * mu0, coszen=mu0, albedo=a_s,
                               absorber_vmr=vmr, iaer=10, tauaer=np.zeros((14, nlev)),
                               ssaaer=np.ones((14, nlev)) * 0.999, asmaer=np.ones((14, nlev)) * 0.7)

                def run(tau_bands):
                    rad.tauaer[...] = 0.0
                    for b, t in enumerate(tau_bands):
                        rad.tauaer[b, k_layer] = t
                        rad.ssaaer[b, k_layer] = bands[b]["ssa"]
                        rad.asmaer[b, k_layer] = bands[b]["asym"]
                    rad.compute_diagnostics()
                    return float(np.squeeze(rad.ASR))

                base = run([0.0] * 14)
                total = run(tau_all) - base
                per_band = []
                for b in range(14):
                    t = [0.0] * 14; t[b] = tau_all[b]
                    per_band.append(run(t) - base if tau_all[b] > 0 else 0.0)
                out[f"mu0={mu0}|a_s={a_s}|o3={int(o3)}"] = dict(total=total, per_band=per_band, asr_base=base)
                print(f"mu0 {mu0:.2f} a_s {a_s:.2f} o3 {int(o3)}: dASR {total:+.4f} W m-2 (base ASR {base:.1f}) "
                      f"[{_t.time() - t0:.0f} s]", flush=True)
    # round 26: the cloudy column -- an overcast liquid cloud layer (cldfrac = 1,
    # LWP chosen for tau_c ~ 1.5 LWP / r_eff with r_eff = 10 um) at ~ 600 hPa
    # over a 0.1 surface, no ozone, all bands; the clear-sky run of the same
    # configuration alongside
    cloudy = {}
    k_cld = int(np.argmin(np.abs(p - 600.0)))
    for tau_c in (5.0, 20.0, 50.0):
        lwp = tau_c * 10.0 / 1.5                                            # g m-2 at r_eff = 10 um
        for mu0 in inp["mu0"]:
            vmr = dict(O3=np.zeros_like(o3_vmr), CO2=400e-6, CH4=1.8e-6, N2O=320e-9, O2=0.21, CFC11=0., CFC12=0., CFC22=0., CCL4=0.)
            cldfrac = np.zeros(nlev); clwp = np.zeros(nlev); r_liq = np.full(nlev, 10.0); r_ice = np.full(nlev, 30.0)
            cldfrac[k_cld] = 1.0; clwp[k_cld] = lwp
            rad = RRTMG_SW(state=state, S0=inp["S0"], insolation=inp["S0"] * mu0, coszen=mu0, albedo=0.1,
                           absorber_vmr=vmr, iaer=10, tauaer=np.zeros((14, nlev)), ssaaer=np.ones((14, nlev)) * 0.999,
                           asmaer=np.ones((14, nlev)) * 0.7, icld=1, cldfrac=cldfrac, clwp=clwp, ciwp=np.zeros(nlev),
                           r_liq=r_liq, r_ice=r_ice)
            rad.compute_diagnostics(); base = float(np.squeeze(rad.ASR))
            for b, t in enumerate(tau_all):
                rad.tauaer[b, k_layer] = t; rad.ssaaer[b, k_layer] = bands[b]["ssa"]; rad.asmaer[b, k_layer] = bands[b]["asym"]
            rad.compute_diagnostics()
            cloudy[f"tau_c={tau_c}|mu0={mu0}"] = dict(total=float(np.squeeze(rad.ASR)) - base, asr_base=base,
                                                     albedo_base=1.0 - base / (inp["S0"] * mu0))
            print(f"cloud tau {tau_c:4.0f} mu0 {mu0:.2f}: dASR {cloudy[f'tau_c={tau_c}|mu0={mu0}']['total']:+.4f} (scene albedo {cloudy[f'tau_c={tau_c}|mu0={mu0}']['albedo_base']:.3f})", flush=True)
    with open(_THIS.parent / "rrtmg_out.json", "w") as fh:
        json.dump(dict(note="climlab RRTMG-SW single column, dASR [W m-2] at tau449 = inputs tau449; aerosol per band; "
                            "per_band = aerosol in that band only; cloudy = overcast liquid cloud at ~600 hPa over a 0.1 surface, no ozone",
                       climlab=climlab.__version__, out=out, cloudy=cloudy), fh, indent=1)
    print("wrote rrtmg_out.json")


# ---------------------------------------------------------------------------
def compare() -> None:
    inp = json.load(open(OUT_DIR / "inputs.json"))
    vmo = json.load(open(OUT_DIR / "rrtmg_out.json"))["out"]
    rows = []
    for mu0 in inp["mu0"]:
        for a_s in inp["albedo"]:
            for o3 in (1, 0):
                key = f"mu0={mu0}|a_s={a_s}|o3={o3}"
                if key not in vmo:
                    continue
                r = vmo[key]["total"]
                c_full = inp["chain"][key + "|banded=0"]["total"]
                c_band = inp["chain"][key + "|banded=1"]["total"]
                c_fwd = inp["chain"][key + "|banded=0"]["total_with_fwd"]
                rows.append(dict(mu0=mu0, a_s=a_s, o3=o3, rrtmg=r, chain=c_full, chain_banded=c_band, chain_with_fwd=c_fwd,
                                 chain_over_rrtmg=c_full / r if r else None, chain_banded_over_rrtmg=c_band / r if r else None,
                                 chain_with_fwd_over_rrtmg=c_fwd / r if r else None,
                                 per_band_rrtmg=vmo[key]["per_band"], per_band_chain=inp["chain"][key + "|banded=0"]["per_band"]))
    out = dict(note="chain (Eq. 3, doubling Rayleigh scene over a gray surface) vs climlab RRTMG-SW single column at fixed mu0; "
                    "ratios of the forcing per unit tau449", rows=rows)
    with open(_THIS.parent.parent / "outputs" / "paper2" / "rrtmg_column_test.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"{'mu0':>5} {'a_s':>5} o3 {'RRTMG':>9} {'chain':>9} {'ratio':>6} {'banded':>6} {'+fwd':>9} {'ratio':>6}")
    for r in rows:
        print(f"{r['mu0']:5.2f} {r['a_s']:5.2f} {r['o3']:2d} {r['rrtmg']:9.4f} {r['chain']:9.4f} {r['chain_over_rrtmg']:6.3f} "
              f"{r['chain_banded_over_rrtmg']:6.3f} {r['chain_with_fwd']:9.4f} {r['chain_with_fwd_over_rrtmg']:6.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true"); ap.add_argument("--vm", action="store_true"); ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    if a.prepare: prepare()
    elif a.vm: vm()
    elif a.compare: compare()
    else: ap.print_help()
