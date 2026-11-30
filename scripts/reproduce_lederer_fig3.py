"""reproduce_lederer_fig3.py — overlay our extinction-to-SRF chain on
Lederer 2026 Fig. 3 (SW RF per unit burden vs latitude, DOY 91).

Purpose: pinpoint the mechanism behind the ~+10% SW residual of the
validation sweep (Notes Sec. 12.7) by placing our chain directly on the
paper's own radiative-transfer validation figure.

Fig. 3 setup (paper Sect. 2.3): 10 Tg silica, monodisperse d = 0.5 um
(rho = 2200 kg/m3), globally uniform in p in [23, 83] hPa, clear sky,
annual-zonal-mean background atmosphere, day-of-year 91. Curves:
  MODTRAN, hourly + diurnal integration          (reference truth)
  original RRTMG, hourly + diurnal integration   ("3D")
  original RRTMG, single daily-averaged-mu call  ("2D")
  modified RRTMG, single daily-averaged-mu call  ("2D", the model)

We digitize the four curves from the embedded raster (grid-calibrated)
and overlay:
  A. ours, linear layer model, exact diurnal quadrature (the chain of
     analyze_srf_geometry with A = model clear-sky albedo);
  B. ours + exact per-hour Beer-Lambert saturation (corr. iii applied
     hour by hour, not at an effective angle);
  C. an emulation of the model's modified-RRTMG bypass (beta diurnally
     averaged, exponentiated once at the driver's daily-averaged mu,
     factor_bar diffuse pairing) — layer-over-albedo instead of full
     adding-doubling, so C vs B isolates the quadrature-vs-pairing term;
  D. the naive single-mu collapse beta(<mu>) (the raw Jensen error).

Digitized curves cached to CSVFiles/Lederer2026_Fig3_*.csv; figure to
figures/reproduce_lederer_fig3.png.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
from PIL import Image

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))

_spec = importlib.util.spec_from_file_location(
    "srfgeo", _THIS.parent / "analyze_srf_geometry.py")
srfgeo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(srfgeo)
ext2alb = srfgeo.ext2alb
_spec_ss = importlib.util.spec_from_file_location(
    "specscene", Path(__file__).resolve().parent / "analyze_spectral_scene_correction.py")
specscene = importlib.util.module_from_spec(_spec_ss)
_spec_ss.loader.exec_module(specscene)

S0 = srfgeo.S0_W_M2
DOY = 91
DECL = srfgeo.OBLIQUITY_RAD * np.sin(2.0 * np.pi * (DOY - 81.0) / 365.0)
M_TOT_TG = 10.0
RHO = 2200.0
R_PART_NM = 250.0
SIGMA = 1.06                    # narrow lognormal standing in for monodisperse
A_EARTH = 4.0 * np.pi * 6.371e6 ** 2
N_HOURS = 481

RAW_PNG = _PARENT / "CSVFiles" / "Lederer2026_Fig3_raw.png"
CSV_DIR = _PARENT / "CSVFiles"
FIG_DIR = _PARENT / "figures"
REF_TPL = (_PARENT / "Models" / "transport_paper" / "ref" / "n_rrtmg_test" /
           "model_ref_era5ref_minimal_notransp_{s}_n_rrtmg20.nc")

LAST_A_S = None
CURVES = {
    "modtran":     dict(label="MODTRAN (3D)", color="k"),
    "rrtmg3d":     dict(label="original RRTMG 3D", color="tab:blue"),
    "rrtmg2d_orig": dict(label="original RRTMG 2D", color="tab:blue"),
    "rrtmg2d_mod": dict(label="modified RRTMG 2D", color="tab:red"),
}


# ---------------------------------------------------------------------------
# 1. Digitization (grid-calibrated, color-separated)
# ---------------------------------------------------------------------------

def _cluster_1d(idx: np.ndarray, gap: int = 6) -> list[np.ndarray]:
    """Split sorted integer indices into clusters separated by > gap."""
    if len(idx) == 0:
        return []
    br = np.where(np.diff(idx) > gap)[0]
    return np.split(idx, br + 1)


def digitize() -> dict[str, np.ndarray]:
    img = np.asarray(Image.open(RAW_PNG).convert("RGB")).astype(int)
    H, W, _ = img.shape
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    mean = img.mean(axis=2)

    # axes frame: rows/cols that are mostly dark
    dark = mean < 110
    col_frac, row_frac = dark.mean(axis=0), dark.mean(axis=1)
    frame_c = np.where(col_frac > 0.5)[0]
    frame_r = np.where(row_frac > 0.5)[0]
    x0, x1 = frame_c.min(), frame_c.max()
    y0, y1 = frame_r.min(), frame_r.max()

    inner = np.zeros((H, W), bool)
    inner[y0 + 4:y1 - 3, x0 + 4:x1 - 3] = True

    # gridlines: grey, low-saturation, mid-brightness
    grey = ((np.abs(r - g) < 14) & (np.abs(g - b) < 14)
            & (mean > 140) & (mean < 232) & inner)
    gx = [int(np.mean(c)) for c in _cluster_1d(
        np.where(grey.sum(axis=0) > 0.45 * (y1 - y0))[0])]
    gy = [int(np.mean(c)) for c in _cluster_1d(
        np.where(grey.sum(axis=1) > 0.45 * (x1 - x0))[0])]
    if len(gx) != 9 or len(gy) != 9:
        raise RuntimeError(f"gridline detection failed: {len(gx)} x, "
                           f"{len(gy)} y (expected 9 each)")
    px2lat = np.poly1d(np.polyfit(gx, np.arange(-80, 81, 20), 1))
    px2rf = np.poly1d(np.polyfit(gy, np.arange(0.0, -0.81, -0.1), 1))

    # legend box mask (top-center; located as the dense white block that
    # interrupts the 0.0 and -0.1 gridlines) — use a generous fixed box
    # calibrated in data units: lat in [-38, 32], RF in [+0.03, -0.24]
    lat_of_col = px2lat(np.arange(W))
    rf_of_row = px2rf(np.arange(H))
    legend = (np.abs(lat_of_col[None, :] + 3.0) < 35.0) \
        & (rf_of_row[:, None] > -0.24)
    ok = inner & ~legend

    red_m = ok & (r > 130) & (r - g > 45) & (r - b > 45)
    blue_m = ok & (b > 130) & (b - r > 45) & (b - g > 25)
    black_m = ok & (mean < 85)

    def extract_single(mask: np.ndarray) -> np.ndarray:
        pts = []
        for c in range(x0 + 4, x1 - 3):
            rows = np.where(mask[:, c])[0]
            if len(rows) >= 2:
                pts.append((lat_of_col[c], px2rf(np.median(rows))))
        return np.array(pts)

    out = {"modtran": extract_single(black_m),
           "rrtmg2d_mod": extract_single(red_m)}

    # blue: two curves — track solid (upper) and dashed (lower) from the
    # equator outward by continuity
    cols = np.arange(x0 + 4, x1 - 3)
    clusters_by_col = {}
    for c in cols:
        rows = np.where(blue_m[:, c])[0]
        clusters_by_col[c] = [np.median(cl) for cl in _cluster_1d(rows, 8)]

    c_eq = int(np.argmin(np.abs(px2lat(cols))))  # column nearest lat 0
    start = sorted(clusters_by_col[cols[c_eq]])
    if len(start) < 2:
        raise RuntimeError("blue curves not separated at the equator")
    tracks = {"rrtmg3d": [(cols[c_eq], start[0])],
              "rrtmg2d_orig": [(cols[c_eq], start[-1])]}
    for direction in (1, -1):
        last = {k: v[0][1] for k, v in tracks.items()}
        rng = range(c_eq + direction, len(cols) if direction > 0 else -1,
                    direction)
        for ci in rng:
            cl = clusters_by_col[cols[ci]]
            if not cl:
                continue
            for key in tracks:
                d = [abs(y - last[key]) for y in cl]
                jbest = int(np.argmin(d))
                if d[jbest] < 25:
                    tracks[key].append((cols[ci], cl[jbest]))
                    last[key] = cl[jbest]
    for key, tr in tracks.items():
        tr = np.array(sorted(tr))
        out[key] = np.column_stack([px2lat(tr[:, 0]), px2rf(tr[:, 1])])

    for key, arr in out.items():
        np.savetxt(CSV_DIR / f"Lederer2026_Fig3_{key}.csv", arr,
                   delimiter=",", header="lat_deg,RF_SW_W_m2_Tg",
                   comments="")
        print(f"  digitized {key}: {len(arr)} points, "
              f"lat [{arr[:, 0].min():.1f}, {arr[:, 0].max():.1f}]")
    return out


# ---------------------------------------------------------------------------
# 2. Scene: model clear-sky albedo (annual mean of the 4 seasonal refs)
# ---------------------------------------------------------------------------

def clear_sky_albedo() -> tuple[np.ndarray, np.ndarray]:
    A_list, lat = [], None
    for s in ("DJF", "MAM", "JJA", "SON"):
        d = nc.Dataset(REF_TPL.with_name(REF_TPL.name.format(s=s)))
        lat = d.variables["lat"][:].filled(np.nan)
        dn = d.variables["SW_flux_down_clr"][:].filled(np.nan)[:, 0]
        up = d.variables["SW_flux_up_clr"][:].filled(np.nan)[:, 0]
        d.close()
        lit = dn > 5.0
        A_list.append(np.where(lit, up / np.where(lit, dn, 1.0), np.nan))
    A = np.nanmean(np.array(A_list), axis=0)
    # fill polar-night gaps by nearest valid value
    bad = ~np.isfinite(A)
    if bad.any():
        A[bad] = np.interp(lat[bad], lat[~bad], A[~bad])
    if specscene.APPLY_ABOVE_LAYER_RAYLEIGH:
        # the model's TOA clear-sky albedo -> below-layer albedo (DOY 91:
        # April mu-histogram), same conversion as for the CERES pair
        mu_c, W = srfgeo.mu_weights(lat, "M04")
        r_ab, rbar_ab = specscene.above_layer_rayleigh(mu_c, W)
        A = specscene.below_layer_albedo(A, r_ab, rbar_ab)
    return lat, A


# ---------------------------------------------------------------------------
# 3. Chain variants at DOY 91
# ---------------------------------------------------------------------------

def compute_curves(lat: np.ndarray, A: np.ndarray) -> dict[str, np.ndarray]:
    ens = srfgeo.ensemble_phase("silica", R_PART_NM, SIGMA)
    cache = ext2alb.CACHE_DIR / (f"valsrf_beta_mu_r{R_PART_NM:.0f}"
                                 f"_s{SIGMA:.2f}.npz")
    beta_mu = (np.load(cache)["beta_mu"] if cache.exists()
               else srfgeo.beta_of_mu0(ens))

    lam = ens["lam_m"]
    s_l = ext2alb.solar_spectrum(lam)
    s_l /= np.trapezoid(s_l, lam)

    m_p = RHO * (4.0 / 3.0) * np.pi * (R_PART_NM * 1e-9) ** 3
    N_col = (M_TOT_TG * 1e9 / A_EARTH) / m_p            # particles m^-2
    tau = N_col * ens["k_ext"]                          # (n_lam,)
    w_tau = tau * ens["omega"]
    bbar = ens["beta_bar"]
    print(f"  N_col = {N_col:.3e} m^-2, tau(449 nm) = "
          f"{np.interp(ext2alb.ANCHOR_NM * 1e-9, lam, tau):.4f}")

    # hourly geometry at DOY 91
    phi = np.deg2rad(lat)
    cos_h0 = np.clip(-np.tan(phi) * np.tan(DECL), -1.0, 1.0)
    h0 = np.arccos(cos_h0)                              # (n_lat,)
    h = h0[:, None] * np.linspace(-1.0, 1.0, N_HOURS)[None, :]
    mu_h = np.clip(np.sin(phi)[:, None] * np.sin(DECL)
                   + np.cos(phi)[:, None] * np.cos(DECL) * np.cos(h),
                   0.0, None)                           # (n_lat, nh)
    dh = np.diff(h, axis=1)
    hmid = 0.5 * (h[:, :-1] + h[:, 1:])
    mu_mid = np.clip(np.sin(phi)[:, None] * np.sin(DECL)
                     + np.cos(phi)[:, None] * np.cos(DECL) * np.cos(hmid),
                     0.0, None)

    def day_avg(x):
        """(1/2pi) int x dh over daylight  — 24-h mean incl. night zeros."""
        return np.sum(x * dh[..., None] if x.ndim == 3 else x * dh,
                      axis=1) / (2.0 * np.pi)

    # beta(mu(h), lambda): (n_lat, nh-1, n_lam)
    B_h = np.empty((len(lat), N_HOURS - 1, len(lam)))
    for j in range(len(lam)):
        B_h[:, :, j] = np.interp(mu_mid, srfgeo.MU0_GRID, beta_mu[:, j])

    mu24 = day_avg(mu_mid)                              # <mu>_24h
    beta24 = day_avg(B_h)                               # <beta>_24h  (lat,lam)
    mu_sunlit = mu24 / (h0 / np.pi)
    mu_insol = day_avg(mu_mid ** 2) / np.where(mu24 > 0, mu24, 1.0)

    Af = A[:, None]
    rbar_lin = 2.0 * bbar[None, :] * w_tau[None, :]
    rbar_sat = 1.0 - np.exp(-rbar_lin)
    rbar_eff = np.trapezoid(s_l * rbar_sat, lam, axis=1)
    closure = 1.0 / (1.0 - A * rbar_eff)

    out = {}

    # A: linear layer model, exact diurnal quadrature (our chain)
    integ = s_l[None, :] * (beta24 * w_tau[None, :]
                            - Af * rbar_lin * mu24[:, None])
    out["ours_linear"] = (-S0 * (1.0 - A) * np.trapezoid(integ, lam, axis=1)
                          * closure)

    # B: exact per-hour Beer-Lambert on beam + diffuse
    mu_safe = np.where(mu_mid > 1e-6, mu_mid, 1.0)[..., None]
    beam_h = np.where(mu_mid[..., None] > 1e-6,
                      mu_mid[..., None]
                      * (1.0 - np.exp(-B_h * w_tau[None, None, :] / mu_safe)),
                      0.0)
    beam = day_avg(beam_h)                              # (lat, lam)
    integ = s_l[None, :] * (beam - Af * rbar_sat * mu24[:, None])
    out["ours_exact"] = (-S0 * (1.0 - A) * np.trapezoid(integ, lam, axis=1)
                         * closure)

    # C: model bypass emulation — beta 24h-avg, single exponent at the
    # driver mu, factor_bar diffuse pairing (optical_depth_tables_aerosols)
    for eta, mu_drv in (("time", mu24), ("sunlit", mu_sunlit),
                        ("insol", mu_insol)):
        mu_d = np.where(mu_drv > 1e-3, mu_drv, 1e-3)
        fbar = mu24 / mu_d
        r_mu = 1.0 - np.exp(-beta24 * w_tau[None, :] / mu_d[:, None])
        r_bar = 1.0 - np.exp(-fbar[:, None] * rbar_lin)
        integ = s_l[None, :] * mu24[:, None] * (r_mu - Af * r_bar)
        out[f"model_emu_{eta}"] = (-S0 * (1.0 - A)
                                   * np.trapezoid(integ, lam, axis=1)
                                   * closure)

    # E: exact diurnal + SPECTRAL scene — Rayleigh-bright blue albedo
    # (where silica scatters most) + above-layer O3 Chappuis attenuation.
    # The spectral surface albedo A_s(phi) is solved so the broadband
    # daily-mean reflection reproduces the model's clear-sky albedo A(phi),
    # so this variant adds NO new broadband information — only the
    # spectral correlation our (1-A) closure ignores.
    from sage3.atmosphere import xsec_ozone_serdyuchenko

    lam_um = lam * 1e6
    tau_ray = (0.008569 * lam_um ** -4
               * (1.0 + 0.0113 * lam_um ** -2 + 0.00013 * lam_um ** -4))
    tau_ray_below = tau_ray * (1.0 - np.exp(-20.0 / 8.0))

    # Rayleigh beam upscatter fraction beta_R(mu0) by the same double
    # quadrature as beta_of_mu0 (P = 3/4 (1 + cos^2))
    mu_q = np.linspace(0.0, 1.0, 161)
    phi_q = np.linspace(0.0, np.pi, 161)
    smu = np.sqrt(1.0 - mu_q ** 2)
    beta_R = np.empty(len(srfgeo.MU0_GRID))
    for a, m0 in enumerate(srfgeo.MU0_GRID):
        sm0 = np.sqrt(1.0 - m0 ** 2)
        cos_t = -mu_q[:, None] * m0 + smu[:, None] * sm0 * np.cos(phi_q)
        P = 0.75 * (1.0 + cos_t ** 2)
        inner = np.trapezoid(P, phi_q, axis=1) / np.pi
        beta_R[a] = 0.5 * np.trapezoid(inner, mu_q)
    bR_h = np.interp(mu_mid, srfgeo.MU0_GRID, beta_R)   # (lat, nh-1)

    sig_o3 = xsec_ozone_serdyuchenko(lam)               # m^2 / molecule
    N_O3_ABOVE = 300.0 * 2.687e20 * 0.55                # 55% of 300 DU
    tau_o3 = sig_o3 * N_O3_ABOVE                        # (n_lam,)

    mu_c = np.clip(mu_mid, 0.02, None)[..., None]       # (lat, nh-1, 1)
    if specscene.RAYLEIGH_EXACT:
        # round 11: exact conservative-Rayleigh doubling tables (same as the
        # operational scene, scripts/rayleigh_exact.py)
        r_ray_h = np.where(mu_mid[..., None] > 1e-6,
                           specscene.rx.plane_albedo(mu_c, tau_ray_below[None, None, :]), 0.0)
        rbar_ray = specscene.rx.spherical_albedo(tau_ray_below)
    else:
        r_ray_h = 1.0 - np.exp(-bR_h[..., None] * tau_ray_below[None, None, :]
                               / mu_c)                  # beam Rayleigh refl
        rbar_ray = 1.0 - np.exp(-tau_ray_below)         # diffuse (secant 2)
    lit = (mu_mid > 1e-6)[..., None]

    def scene_albedo(A_s):                              # (lat,) -> (lat,nh-1,lam)
        As = A_s[:, None, None]
        return np.where(lit, r_ray_h + As * (1.0 - r_ray_h)
                        * (1.0 - rbar_ray[None, None, :])
                        / (1.0 - As * rbar_ray[None, None, :]), 0.0)

    # solve A_s so daily broadband reflection matches the model's A(phi)
    target = A * np.trapezoid(s_l, lam) * mu24
    lo = np.zeros(len(lat))
    hi = np.full(len(lat), 0.97)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        refl = np.trapezoid(
            s_l[None, :] * day_avg(mu_mid[..., None] * scene_albedo(mid)),
            lam, axis=1)
        lo, hi = np.where(refl < target, mid, lo), np.where(refl < target,
                                                            hi, mid)
    A_s = 0.5 * (lo + hi)
    global LAST_A_S
    LAST_A_S = A_s                                      # round 33: kept for the record (against the columns' own surface)
    A_lam_h = scene_albedo(A_s)                         # (lat, nh-1, lam)

    t_o3 = np.exp(-tau_o3[None, None, :] * (1.0 / mu_c + 2.0))
    beam_sat = 1.0 - np.exp(-B_h * w_tau[None, None, :] / mu_c)
    rbar_sat3 = rbar_sat[:, None, :] * np.ones_like(A_lam_h)
    for key, to3 in (("ours_spectral_eq3", t_o3), ("ours_spectral_noO3_eq3", 1.0)):
        integ_h = np.where(
            lit,
            to3 * (1.0 - A_lam_h) * mu_mid[..., None]
            * (beam_sat - A_lam_h * rbar_sat3)
            / (1.0 - A_lam_h * rbar_sat3),
            0.0)
        out[key] = -S0 * np.trapezoid(s_l[None, :] * day_avg(integ_h),
                                      lam, axis=1)

    # G (round 25): the adding kernel on the same gray scene, per hour; the
    # in-layer saturation and the layer-scene closure as in variant E
    K = specscene.ak.Kernel(ens, f"valsrf_r{R_PART_NM:.0f}_s{SIGMA:.2f}")
    mu_grid = np.concatenate([[1e-3], np.geomspace(0.005, 1.0, 80)])
    dR_grid = K.delta_R(mu_grid, np.broadcast_to(tau_ray_below[None, :], (len(lat), len(lam))),
                        np.broadcast_to(A_s[:, None], (len(lat), len(lam))))          # (lat, n_grid, lam)
    if specscene.GAS_ABSORPTION:
        # round 32: the gases below the layer (linear form, water column of the model's reference state, April)
        dR0 = K.delta_R(mu_grid, np.broadcast_to(tau_ray_below[None, :], (len(lat), len(lam))), np.zeros((len(lat), len(lam))))
        W_col, _ = specscene.h2o_climatology().columns(lat, 4, None)
        D = specscene.gas_table(lam, s_l).darkening(mu_grid[None, :], W_col[:, None], 1.0)       # (lat, n_grid, lam)
        dR_grid = dR0 + D * (dR_grid - dR0)
    dR_h = np.empty((len(lat), N_HOURS - 1, len(lam)))
    for i in range(len(lat)):
        for j in range(len(lam)):
            dR_h[i, :, j] = np.interp(mu_mid[i], mu_grid, dR_grid[i, :, j])
    sat_h = np.where(mu_mid[..., None] > 1e-6, beam_sat / np.clip(B_h * w_tau[None, None, :] / mu_c, 1e-12, None), 1.0)
    for key, to3 in (("ours_spectral", t_o3), ("ours_spectral_noO3", 1.0)):
        integ_h = np.where(lit, to3 * mu_mid[..., None] * dR_h * tau[None, None, :] * sat_h
                           / (1.0 - A_lam_h * rbar_sat3), 0.0)
        out[key] = -S0 * np.trapezoid(s_l[None, :] * day_avg(integ_h), lam, axis=1)

    # F (round 23): the same spectral scene at the model's spectral
    # resolution -- every wavelength-dependent factor replaced by its
    # solar-weighted mean over the 14 RRTMG-SW bands (scene albedo per hour,
    # ozone transmission, beta per hour, scattering optical depth, diffuse
    # upscatter), so that the within-band correlation of the blue-peaked
    # scattering with the blue-bright scene is dropped as RRTMG drops it
    _spec_v = importlib.util.spec_from_file_location(
        "vsm", _THIS.parent / "validate_srf_model.py")
    vsm = importlib.util.module_from_spec(_spec_v)
    _spec_v.loader.exec_module(vsm)
    bm = lambda x: vsm.rrtmg_band_mean(x, lam, s_l)
    A_b, t_b, B_b = bm(A_lam_h), bm(t_o3), bm(B_h)
    w_b = bm(w_tau)
    rbar_lin_b = bm(rbar_lin)
    rbar_sat_b = (1.0 - np.exp(-rbar_lin_b))[:, None, :] * np.ones_like(A_b)
    beam_b = 1.0 - np.exp(-B_b * w_b[None, None, :] / mu_c)
    integ_h = np.where(lit, t_b * (1.0 - A_b) * mu_mid[..., None]
                       * (beam_b - A_b * rbar_sat_b) / (1.0 - A_b * rbar_sat_b), 0.0)
    out["ours_spectral_rrtmgbands"] = -S0 * np.trapezoid(s_l[None, :] * day_avg(integ_h), lam, axis=1)

    # D: naive single-mu collapse — beta evaluated AT the daily mean mu
    B_at = np.array([np.interp(mu24, srfgeo.MU0_GRID, beta_mu[:, j])
                     for j in range(len(lam))]).T        # (lat, lam)
    r_mu = 1.0 - np.exp(-B_at * w_tau[None, :] / np.where(
        mu24 > 1e-3, mu24, 1e-3)[:, None])
    integ = s_l[None, :] * mu24[:, None] * (r_mu - Af * rbar_sat)
    out["naive_collapse"] = (-S0 * (1.0 - A)
                             * np.trapezoid(integ, lam, axis=1) * closure)

    return {k: v / M_TOT_TG for k, v in out.items()}    # per Tg


# ---------------------------------------------------------------------------
# 4. Overlay figure
# ---------------------------------------------------------------------------

def main() -> None:
    print("Digitizing Fig. 3 ...")
    dig = digitize()
    print("Scene (model clear-sky albedo, annual mean) ...")
    lat, A = clear_sky_albedo()
    print("Chain variants at DOY 91 ...")
    ours = compute_curves(lat, A)

    # ---- round 33: the chain on the columns themselves.  The per-angle MODTRAN columns behind the published
    # figure (CSVFiles/modtran_python_runs) are integrated over the day by scripts/paper2_fig3_decomposition.py,
    # together with the chain's adding kernel and exact column evaluated on the same columns
    # (scripts/paper2_modtran_fixed_angle.py); the earlier reproduction solved a gray surface to the model's
    # annual-mean clear-sky albedo instead, which is kept here as the dotted curve.
    import json
    dec_fn = _PARENT / "outputs" / "paper2" / "fig3_decomposition.json"
    cols = None
    if dec_fn.exists():
        dec = json.load(open(dec_fn))["variants"]
        base, full = dec.get("base"), dec.get("_sap_o3b_rab_o3m")
        if base is not None:
            L = np.array(sorted(float(x) for x in base["per_lat"]))
            g = lambda v, k: np.array([v["per_lat"][str(l)][k] for l in L])
            cols = dict(lat=L, modtran=g(base, "modtran"), kernel=g(base, "kernel"), exact_base=g(base, "exact"),
                        exact_full=g(full, "exact") if full is not None else None,
                        bands_base=base["bands"], bands_full=full["bands"] if full is not None else None)
    # ---- round 34 (the author: "can't we run these RRTMG variants ourselves, to avoid digitizing?"): the RRTMG variants of
    # the published figure run with the model group's own code on the Fig.-3 configuration and reference state
    # (scripts/paper2_model_fig3_test.py on the VM -> outputs/paper2/model_fig3_test.json), per Tg, at the solar
    # constant of the MODTRAN columns and without the distance factor, as the columns are integrated
    run = None
    run_fn = _PARENT / "outputs" / "paper2" / "model_fig3_test.json"
    if run_fn.exists():
        rj = json.load(open(run_fn))
        nrm = 1361.0 / rj["S0"] / rj["distance_factor"] / rj["mass_Tg"]
        c0 = rj["cases"]["0"]
        run = dict(lat=np.array(rj["lat"], float), **{k: np.array(c0[k], float) * nrm for k in
                   ("twostream_hourly", "twostream_daily", "bypass_daily", "bypass_hourly")})
    lat_m, rf_m = dig["modtran"].T
    o = np.argsort(lat_m)
    rf_m_i = np.interp(lat, lat_m[o], rf_m[o])
    if cols is not None:
        ref_lat, ref = cols["lat"], cols["modtran"]
    else:
        ref_lat, ref = lat_m[o], rf_m[o]
    ref_i = np.interp(lat, ref_lat, ref)                       # the reference the ratios are taken to

    fig, (ax, axr) = plt.subplots(1, 2, figsize=(15.0 / 2.54, 15.0 / 2.54 * 0.66))
    ax.plot(*dig["modtran"].T, "-", color="0.6", lw=1.0, label="MODTRAN, published curve (digitized)")
    if cols is not None:
        ax.plot(cols["lat"], cols["modtran"], "k-", lw=1.8, label="MODTRAN, its columns integrated over the day")
    if run is not None:
        ax.plot(run["lat"], run["twostream_hourly"], "-", color="tab:blue", lw=1.0, label="original RRTMG, hourly (the model's code)")
        ax.plot(run["lat"], run["twostream_daily"], "--", color="tab:blue", lw=1.0, label="original RRTMG, daily call (the model's code)")
        ax.plot(run["lat"], run["bypass_daily"], "--", color="tab:red", lw=1.3, label="modified RRTMG, daily call (the model's code)")
        ax.plot(run["lat"], run["bypass_hourly"], "-", color="tab:red", lw=0.8, label="modified RRTMG, hourly (the model's code)")
    else:
        ax.plot(*dig["rrtmg3d"].T, "-", color="tab:blue", lw=1.0, label="original RRTMG, hourly (digitized)")
        ax.plot(*dig["rrtmg2d_orig"].T, "--", color="tab:blue", lw=1.0, label="original RRTMG, daily call (digitized)")
        ax.plot(*dig["rrtmg2d_mod"].T, "--", color="tab:red", lw=1.3, label="modified RRTMG, daily call (digitized)")
    if cols is not None:
        ax.plot(cols["lat"], cols["kernel"], "-", color="tab:olive", lw=1.6, label="chain, adding kernel on the columns")
        if cols["exact_full"] is not None:
            ax.plot(cols["lat"], cols["exact_full"], "--", color="k", lw=1.1, label="exact column on the columns, complete above-layer column")
    # round 37: the chain on a scene solved to the model's annual-mean albedo is no longer drawn (its numbers stay in the record)
    ax.set_ylabel("SW forcing per burden [W m$^{-2}$ Tg$^{-1}$]")
    ax.set_xlabel("latitude [deg]")
    ax.set_xlim(-90, 90); ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
    ax.set_title("(a)", fontsize=10, loc="left")
    ax.set_ylim(-0.9, 0.05)
    ax.legend(fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=1, frameon=False, handlelength=2.4)

    if cols is not None:
        axr.plot(cols["lat"], np.interp(cols["lat"], lat_m[o], rf_m[o]) / cols["modtran"], "-", color="0.6", lw=1.0, label="published curve / columns")
        axr.plot(cols["lat"], cols["kernel"] / cols["modtran"], "-", color="tab:olive", lw=1.6, label="chain, adding kernel")
        if cols["exact_full"] is not None:
            axr.plot(cols["lat"], cols["exact_full"] / cols["modtran"], "--", color="k", lw=1.1, label="exact column, complete column")
    if run is not None and cols is not None:
        for key, style, col, lw_, lab in (("bypass_daily", "--", "tab:red", 1.1, "modified RRTMG, daily call"),
                                          ("bypass_hourly", "-", "tab:red", 0.8, "modified RRTMG, hourly"),
                                          ("twostream_hourly", "-", "tab:blue", 1.1, "original RRTMG, hourly")):
            axr.plot(cols["lat"], np.interp(cols["lat"], run["lat"], run[key]) / cols["modtran"], style, color=col, lw=lw_, label=lab)
    else:
        for key, style, col, lab in (("rrtmg2d_mod", "--", "tab:red", "modified RRTMG, daily call"), ("rrtmg3d", "-", "tab:blue", "original RRTMG, hourly")):
            lat_r, rf_r = dig[key].T
            oo = np.argsort(lat_r)
            axr.plot(lat, np.interp(lat, lat_r[oo], rf_r[oo]) / ref_i, style, color=col, lw=1.1, label=lab)
    axr.axhline(1.0, color="k", lw=0.6)
    axr.set_ylim(0.6, 1.6)
    axr.set_xlim(-90, 90); axr.set_xticks([-90, -60, -30, 0, 30, 60, 90])
    axr.set_xlabel("latitude [deg]")
    axr.set_ylabel("ratio to MODTRAN (columns)")
    axr.set_title("(b)", fontsize=10, loc="left")
    axr.legend(fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=1, frameon=False, handlelength=2.4)

    fig.subplots_adjust(left=0.1, right=0.98, top=0.95, bottom=0.42, wspace=0.32)
    FIG_DIR.mkdir(exist_ok=True)
    out_png = FIG_DIR / "reproduce_lederer_fig3.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"figure -> {out_png}")

    # global cos-weighted means, |lat| <= 80 to stay on the digitized range
    w = np.cos(np.deg2rad(lat)) * (np.abs(lat) <= 80.0)
    gm = lambda y: float(np.sum(y * w) / np.sum(w))
    print("\nglobal means (|lat|<=80), W m^-2 Tg^-1, and ratio to MODTRAN:")
    print(f"  MODTRAN (dig.)      {gm(rf_m_i):+.4f}")
    for key in ("ours_linear", "ours_exact", "ours_spectral_noO3",
                "ours_spectral", "ours_spectral_eq3", "ours_spectral_rrtmgbands", "model_emu_time",
                "model_emu_sunlit", "model_emu_insol", "naive_collapse"):
        print(f"  {key:20s}{gm(ours[key]):+.4f}   "
              f"{gm(ours[key]) / gm(rf_m_i):.3f}")
    lat_r, rf_r = dig["rrtmg2d_mod"].T
    o = np.argsort(lat_r)
    rr = np.interp(lat, lat_r[o], rf_r[o])
    print(f"  {'rrtmg2d_mod (dig.)':20s}{gm(rr):+.4f}   "
          f"{gm(rr) / gm(rf_m_i):.3f}")

    # ---- JSON record (Paper 2 round 22): the chain, the model, and MODTRAN
    # against each other by latitude band, clear sky, DOY 91 -- the one
    # reference-arbitrated comparison of the chain and the 2-D model
    import json
    rec = dict(note="Lederer 2026 Fig. 3 setup (10 Tg silica d=0.5 um, 23-83 hPa, clear sky, DOY 91): "
                    "cos-weighted band means of the digitized MODTRAN and modified-RRTMG-2D curves and of the "
                    "chain with the spectral scene (ours_spectral); ratios of the band means",
               bands={}, global_le80={})
    for lo, hi in [(0, 15), (15, 35), (35, 55), (55, 75), (0, 80)]:
        sel = (np.abs(lat) >= lo) & (np.abs(lat) < hi)
        wb = np.cos(np.deg2rad(lat)) * sel
        gb = lambda y: float(np.sum(y * wb) / np.sum(wb))
        rec_b = dict(modtran=gb(rf_m_i), model=gb(rr), chain=gb(ours["ours_spectral"]),
                     chain_exact_broadband=gb(ours["ours_exact"]),
                     chain_rrtmg_bands=gb(ours["ours_spectral_rrtmgbands"]),
                     chain_eq3=gb(ours["ours_spectral_eq3"]),
                     chain_eq3_over_modtran=gb(ours["ours_spectral_eq3"]) / gb(rf_m_i),
                     chain_eq3_over_model=gb(ours["ours_spectral_eq3"]) / gb(rr),
                     model_over_modtran=gb(rr) / gb(rf_m_i),
                     chain_over_modtran=gb(ours["ours_spectral"]) / gb(rf_m_i),
                     chain_over_model=gb(ours["ours_spectral"]) / gb(rr),
                     chain_rrtmg_bands_over_model=gb(ours["ours_spectral_rrtmgbands"]) / gb(rr),
                     chain_rrtmg_bands_over_modtran=gb(ours["ours_spectral_rrtmgbands"]) / gb(rf_m_i))
        (rec["global_le80"] if (lo, hi) == (0, 80) else rec["bands"]).update(
            rec_b if (lo, hi) == (0, 80) else {f"{lo}-{hi}": rec_b})
    # the model's own scheme-vs-bypass split: hourly original RRTMG (3D) and
    # the single-call original RRTMG (2D), digitized
    for key in ("rrtmg3d", "rrtmg2d_orig"):
        lk, rk = dig[key].T
        ok = np.argsort(lk)
        rki = np.interp(lat, lk[ok], rk[ok])
        for lo, hi in [(0, 15), (15, 35), (35, 55), (55, 75), (0, 80)]:
            sel = (np.abs(lat) >= lo) & (np.abs(lat) < hi)
            wb = np.cos(np.deg2rad(lat)) * sel
            gb = lambda y: float(np.sum(y * wb) / np.sum(wb))
            tgt = rec["global_le80"] if (lo, hi) == (0, 80) else rec["bands"][f"{lo}-{hi}"]
            tgt[f"{key}_over_modtran"] = gb(rki) / gb(rf_m_i)
            tgt[f"chain_over_{key}"] = gb(ours["ours_spectral"]) / gb(rki)
    rec["chain_over_model_zonal"] = dict(lat=[float(x) for x in lat],
                                         ratio=[float(x) for x in ours["ours_spectral"] / rr],
                                         ratio_rrtmg_bands=[float(x) for x in ours["ours_spectral_rrtmgbands"] / rr])
    # round 33: the chain on the columns themselves (from fig3_decomposition.json), and the scene of the earlier
    # reproduction against the columns' own surface
    if cols is not None:
        rec["columns"] = dict(note="the per-angle MODTRAN columns behind the published figure integrated over the day, and the chain's "
                                   "adding kernel (operational: the chain's Mie optics, 6000-K Planck weight, ozone above the layer at "
                                   "secant 2, no above-layer Rayleigh attenuation) and exact column (complete above-layer column with "
                                   "the reference's own layer sampling and solar spectrum) on the same columns; cos-weighted band means "
                                   "of the daily forcing per Tg; from outputs/paper2/fig3_decomposition.json",
                              bands={})
        for key, b in cols["bands_base"].items():
            fb = cols["bands_full"][key] if cols["bands_full"] is not None else None
            model_b = (rec["global_le80"] if key == "global_le80" else rec["bands"][key])["model"]        # the digitized model curve
            rec["columns"]["bands"][key] = dict(modtran_columns=b["modtran_int"], modtran_digitized=b["dig"], kernel=b["kernel"],
                                                exact_complete=(fb["exact"] if fb else None), model_digitized=model_b,
                                                digitized_over_columns=b["dig"] / b["modtran_int"],
                                                kernel_over_modtran=b["kernel_over_modtran"],
                                                exact_complete_over_modtran=(fb["exact_over_modtran"] if fb else None),
                                                model_over_modtran_columns=model_b / b["modtran_int"],
                                                kernel_over_model=b["kernel"] / model_b,
                                                earlier_scene_over_kernel=b["fig8_over_kernel"])
    # round 34: the RRTMG variants run with the model's code, band means against the integrated columns, the chain
    # against them, and the runs against the digitized published curves (the check that the run is their figure)
    if cols is not None and run is not None:
        Lc = cols["lat"]
        def bm(y, lo, hi, x=Lc):
            s_ = (np.abs(x) >= lo) & (np.abs(x) < hi); w_ = np.cos(np.deg2rad(x[s_]))
            return float(np.sum(w_ * y[s_]) / np.sum(w_))
        dg = {}
        for key in ("rrtmg3d", "rrtmg2d_orig", "rrtmg2d_mod"):
            lk, rk = dig[key].T; ok_ = np.argsort(lk); dg[key] = np.interp(Lc, lk[ok_], rk[ok_])
        rec["columns"]["run_note"] = ("'run' = the RRTMG variants computed with the model group's code on the Fig.-3 configuration "
                                      "(outputs/paper2/model_fig3_test.json), normalised to S0 = 1361 W m-2 and unit distance factor")
        for lo, hi in [(0, 15), (15, 35), (35, 55), (55, 75), (0, 80)]:
            key = f"{lo}-{hi}" if (lo, hi) != (0, 80) else "global_le80"
            b = rec["columns"]["bands"][key]
            r_ = {k: bm(np.interp(Lc, run["lat"], run[k]), lo, hi) for k in ("twostream_hourly", "twostream_daily", "bypass_daily", "bypass_hourly")}
            M_ = bm(cols["modtran"], lo, hi)
            b.update(run=r_, run_over_modtran_columns={k: v / M_ for k, v in r_.items()},
                     kernel_over_run={k: b["kernel"] / v for k, v in r_.items()},
                     exact_complete_over_run_twostream_hourly=(b["exact_complete"] / r_["twostream_hourly"] if b["exact_complete"] else None),
                     run_over_digitized=dict(twostream_hourly=r_["twostream_hourly"] / bm(dg["rrtmg3d"], lo, hi),
                                             twostream_daily=r_["twostream_daily"] / bm(dg["rrtmg2d_orig"], lo, hi),
                                             bypass_daily=r_["bypass_daily"] / bm(dg["rrtmg2d_mod"], lo, hi)),
                     bypass_daily_over_bypass_hourly=r_["bypass_daily"] / r_["bypass_hourly"],
                     bypass_hourly_over_twostream_hourly=r_["bypass_hourly"] / r_["twostream_hourly"],
                     twostream_daily_over_hourly=r_["twostream_daily"] / r_["twostream_hourly"])
            print(f"  run {key:>11}: /MODTRAN " + " ".join(f"{k} {v / M_:.3f}" for k, v in r_.items())
                  + "  | run/digitized " + " ".join(f"{k} {v:.3f}" for k, v in b["run_over_digitized"].items())
                  + f" | kernel/modified daily {b['kernel'] / r_['bypass_daily']:.3f}")
    try:
        d_ref = nc.Dataset(_PARENT / "CSVFiles" / "modtran_python_runs" / "rad_ref.nc")
        lat_ref = d_ref.variables["lat"][:].filled(np.nan); a_ref = d_ref.variables["albedo"][:].filled(np.nan); d_ref.close()
        a_s_cols = np.interp(lat, lat_ref, a_ref)
        rec["scene_solved"] = dict(note="the gray surface albedo the earlier reproduction solved to the model's annual-mean clear-sky "
                                        "albedo with the day-91 geometry, against the surface albedo of the MODTRAN columns (rad_ref.nc)",
                                   lat=[float(x) for x in lat], A_s_solved=[float(x) for x in LAST_A_S], a_s_columns=[float(x) for x in a_s_cols])
        for lo, hi in [(0, 15), (15, 35), (35, 55), (55, 75)]:
            sel = (np.abs(lat) >= lo) & (np.abs(lat) < hi)
            print(f"  scene {lo}-{hi}: solved A_s {np.mean(LAST_A_S[sel]):.3f} vs the columns' surface {np.mean(a_s_cols[sel]):.3f}")
    except Exception as e:                                                      # noqa: BLE001
        print("  (no rad_ref surface comparison:", e, ")")
    out_json = _PARENT / "outputs" / "paper2" / "lederer_fig3.json"
    with open(out_json, "w") as fh:
        rec["config"] = __import__("paper2_config").record_meta()   # round 41: anchor, ratio pair, optics conventions
        json.dump(rec, fh, indent=1)
    print(f"json -> {out_json}")
    print("  chain/model by band:", {k: round(v["chain_over_model"], 3) for k, v in rec["bands"].items()},
          "global", round(rec["global_le80"]["chain_over_model"], 3))


if __name__ == "__main__":
    main()
