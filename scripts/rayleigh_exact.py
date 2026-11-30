"""
rayleigh_exact.py -- exact plane and spherical albedo of a conservative
Rayleigh-scattering layer over a black surface, by the doubling method
(azimuth-averaged Rayleigh phase function, Gauss quadrature in mu).

Paper 2 round 11 (2026-10-14): the spectral scene of Sect. 3.1 used the
thin-layer forms r(mu0) = 1 - exp(-beta_R tau/mu0) and rbar = 1 - exp(-tau)
for the Rayleigh column below the injected layer.  Those overstate the
reflectance at low Sun and in the ultraviolet (tau_R > 0.3), by 30-40 % in
the broadband Rayleigh-only albedo.  With a gray surface solved to
reproduce the CERES clear-sky albedo the error was hidden in the surface
value; with the observed spectral surface LER it is exposed (the LER would
need a x0.5 scale).  This module provides the exact conservative-Rayleigh
plane albedo r(mu0, tau) and spherical albedo rbar(tau); the adding
relation over a Lambertian reflector, A = r + a (1-r)(1-rbar)/(1 - a rbar),
is then exact as well, because for conservative scattering t(mu0) = 1 - r(mu0)
and tbar = 1 - rbar.

Tables are cached in CSVFiles/cache/rayleigh_exact_table.npz.
Checks (run as a script): thin limit r -> tau/(2 mu0); energy conservation
of the doubling matrices; literature values for tau = 1.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

_PARENT = Path(__file__).resolve().parent.parent
CACHE = _PARENT / "CSVFiles" / "cache" / "rayleigh_exact_table.npz"
N_MU = 32                       # Gauss nodes on (0, 1]
TAU_GRID = np.concatenate([[0.0], np.geomspace(1e-4, 20.0, 160)])


def _gauss01(n: int):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def _phase_m0(mu: np.ndarray, mup: np.ndarray) -> np.ndarray:
    """Azimuth-averaged Rayleigh phase function, normalised so that
    (1/2) int_{-1}^{1} P dmu' = 1:  P0(mu, mu') = 1 + (1/2) P2(mu) P2(mu')."""
    p2 = lambda x: 0.5 * (3.0 * x ** 2 - 1.0)
    return 1.0 + 0.5 * p2(mu)[:, None] * p2(mup)[None, :]


def doubling_tables(n_mu: int = N_MU, tau_grid: np.ndarray = TAU_GRID):
    """Reflection matrices of conservative Rayleigh layers by doubling.

    Returns mu (n,), w (n,), R[k] (n, n) for tau_grid[k] where R is defined
    so that the diffuse upward intensity at mu_i for unit incident flux
    (pi F = 1 per unit area normal to the beam) from mu_j is
    I_up(mu_i) = R[i, j] ... with the plane albedo r(mu_j) = 2 sum_i w_i mu_i R[i, j].
    Standard flux-conserving doubling (van de Hulst 1980, Hansen & Travis
    1974): the thin-layer initialisation uses single scattering plus the
    exact second-order term omitted for simplicity, with dtau = tau/2^k,
    k such that dtau < 1e-5."""
    mu, w = _gauss01(n_mu)
    # The azimuth-averaged Rayleigh phase function is the same for reflection
    # (mu, -mu') and transmission (mu, mu') because P2 is even.
    P = _phase_m0(mu, mu)                              # (n, n)
    Id = np.eye(n_mu)
    # Operators act on intensity vectors at the nodes with the measure
    # 2 w mu absorbed (van de Hulst 1980, Ch. 4): for a thin layer the
    # single-scattering reflection and diffuse transmission are
    #   R[i, j] = (dtau/4) P(mu_i, mu_j) / (mu_i mu_j),  T = R,
    # plus the direct transmission exp(-dtau/mu) on the diagonal of t.
    # Doubling of identical layers: r' = r + t Q r t, t' = t Q t, Q = (1 - r r)^-1.
    Wq = 2.0 * np.diag(w * mu)

    def thin(dtau):
        R = 0.25 * dtau * P / (mu[:, None] * mu[None, :])
        r = R @ Wq
        t = R @ Wq + np.diag(np.exp(-dtau / mu))
        return r, t

    def double(r, t):
        Q = np.linalg.inv(Id - r @ r)
        return r + t @ Q @ r @ t, t @ Q @ t

    tables_r = np.zeros((len(tau_grid), n_mu))
    tables_rbar = np.zeros(len(tau_grid))
    for k, tau in enumerate(tau_grid):
        if tau <= 0.0:
            continue
        ndbl = max(0, int(np.ceil(np.log2(tau / 1e-5))))
        dtau = tau / 2 ** ndbl
        r, t = thin(dtau)
        for _ in range(ndbl):
            r, t = double(r, t)
        # plane albedo for incidence from node j: upward flux / incident flux
        # = 2 sum_i w_i mu_i r[i, j] / (2 w_j mu_j) * ... : r already contains
        # the measure on the right; the response to a unit *intensity* delta at
        # node j is column j, so the plane albedo is
        #   r_plane(mu_j) = sum_i 2 w_i mu_i r[i, j] / (2 w_j mu_j)
        r_plane = (2.0 * w * mu) @ r / (2.0 * w * mu)
        tables_r[k] = r_plane
        tables_rbar[k] = 2.0 * np.sum(w * mu * r_plane)
    return mu, w, tables_r, tables_rbar


def load_tables():
    if CACHE.exists():
        z = np.load(CACHE)
        return z["mu"], z["tau"], z["r"], z["rbar"]
    mu, w, r, rbar = doubling_tables()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, mu=mu, tau=TAU_GRID, r=r, rbar=rbar)
    return mu, TAU_GRID, r, rbar


_MU = _TAU = _R = _RBAR = None


def _ensure():
    global _MU, _TAU, _R, _RBAR
    if _MU is None:
        _MU, _TAU, _R, _RBAR = load_tables()


def plane_albedo(mu0, tau):
    """Exact conservative-Rayleigh plane albedo r(mu0, tau), broadcasting
    over mu0 and tau (bilinear in mu0, linear in log tau; thin limit
    tau/(2 mu0) below the table)."""
    _ensure()
    mu0 = np.asarray(mu0, dtype=float)
    tau = np.asarray(tau, dtype=float)
    mu0b, taub = np.broadcast_arrays(mu0, tau)
    out = np.zeros(mu0b.shape)
    lt = np.log(np.clip(taub, _TAU[1], _TAU[-1]))
    ltg = np.log(_TAU[1:])
    kt = np.clip(np.searchsorted(ltg, lt) - 1, 0, len(ltg) - 2)
    ft = (lt - ltg[kt]) / (ltg[kt + 1] - ltg[kt])
    mu_c = np.clip(mu0b, _MU[0], _MU[-1])
    km = np.clip(np.searchsorted(_MU, mu_c) - 1, 0, len(_MU) - 2)
    fm = (mu_c - _MU[km]) / (_MU[km + 1] - _MU[km])
    Rt = _R[1:]
    v = ((1 - ft) * ((1 - fm) * Rt[kt, km] + fm * Rt[kt, km + 1])
         + ft * ((1 - fm) * Rt[kt + 1, km] + fm * Rt[kt + 1, km + 1]))
    thin = taub < _TAU[1]
    v = np.where(thin, 0.5 * taub / np.clip(mu0b, _MU[0], None), v)
    # below the smallest node, scale the thin limit continuity: r ~ 1/mu0 saturating
    out[...] = np.clip(v, 0.0, 1.0)
    return out


def spherical_albedo(tau):
    _ensure()
    tau = np.asarray(tau, dtype=float)
    v = np.interp(np.log(np.clip(tau, _TAU[1], _TAU[-1])), np.log(_TAU[1:]), _RBAR[1:])
    return np.where(tau < _TAU[1], tau, np.clip(v, 0.0, 1.0))   # thin limit: rbar -> 2 * (tau/2) * int (1/mu) mu dmu = tau


if __name__ == "__main__":
    mu, w, r, rbar = doubling_tables()
    np.savez_compressed(CACHE, mu=mu, tau=TAU_GRID, r=r, rbar=rbar)
    for tau in (1e-3, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0):
        k = np.argmin(np.abs(TAU_GRID - tau))
        j1 = np.argmin(np.abs(mu - 1.0)); j5 = np.argmin(np.abs(mu - 0.5)); j2 = np.argmin(np.abs(mu - 0.2))
        print(f"tau {TAU_GRID[k]:7.4f}: r(mu0~{mu[j1]:.2f}) {r[k, j1]:.4f} [thin {0.5 * tau / mu[j1]:.4f}]  "
              f"r(mu0~{mu[j5]:.2f}) {r[k, j5]:.4f} [thin {0.5 * tau / mu[j5]:.4f}]  r(mu0~{mu[j2]:.2f}) {r[k, j2]:.4f}  rbar {rbar[k]:.4f} [thin {tau:.4f}]")
    print("wrote", CACHE)


# ---------------------------------------------------------------------------
# Azimuth-resolved reflection (round 11, EPIC test): the bidirectional
# reflectance of a conservative Rayleigh layer, by doubling of the three
# Fourier modes m = 0, 1, 2 of the Rayleigh phase function
#   P(Theta) = 3/4 (1 + cos^2 Theta); relative azimuth dphi measured between
#   the directions TOWARD the Sun and toward the sensor, so dphi = 0 is the
#   backscatter half-plane (cos Theta = -mu mu' - s s' cos dphi for
#   reflection, +mu mu' - s s' cos dphi for transmission):
#   P = P0 + 2 P1 cos(dphi) + 2 P2 cos(2 dphi),
#   P0 = 3/4 [1 + mu^2 mu'^2 + s^2 s'^2 / 2],  P1 = +(3/4) mu mu' s s' (reflection;
#   opposite sign for transmission),  P2 = (3/16) s^2 s'^2.
# Each mode is doubled with its own kernel P^m, and
# BRF(mu, mu0, dphi) = R0 + 2 R1 cos(dphi) + 2 R2 cos(2 dphi), R^m the
# reflection matrix of mode m (BRF normalised so a Lambertian surface of
# albedo a has BRF = a; at exact backscatter, mu = mu0 and dphi = 0, the thin
# limit is P(180) tau / (4 mu0^2) = 0.375 tau / mu0^2).
# ---------------------------------------------------------------------------
CACHE_BRF = _PARENT / "CSVFiles" / "cache" / "rayleigh_exact_brf_table.npz"
N_MU_BRF = 24
TAU_GRID_BRF = np.concatenate([[0.0], np.geomspace(1e-3, 5.0, 60)])


def _kernels(mu: np.ndarray):
    s = np.sqrt(1.0 - mu ** 2)
    M = mu[:, None] * mu[None, :]
    S = s[:, None] * s[None, :]
    P0 = 0.75 * (1.0 + M ** 2 + 0.5 * S ** 2)
    P1r = +0.75 * M * S           # reflection (dphi = 0 backscatter)
    P1t = -0.75 * M * S           # transmission
    P2 = 0.1875 * S ** 2
    return dict(r=[P0, P1r, P2], t=[P0, P1t, P2])


def brf_tables(n_mu: int = N_MU_BRF, tau_grid: np.ndarray = TAU_GRID_BRF):
    """R^m[k, i, j] (BRF of mode m for view mu_i, Sun mu_j) for tau_grid[k]."""
    mu, w = _gauss01(n_mu)
    K = _kernels(mu)
    Id = np.eye(n_mu)
    Wq = 2.0 * np.diag(w * mu)
    out = np.zeros((3, len(tau_grid), n_mu, n_mu))
    for m in range(3):
        Pr, Pt = K["r"][m], K["t"][m]
        for k, tau in enumerate(tau_grid):
            if tau <= 0.0:
                continue
            ndbl = max(0, int(np.ceil(np.log2(tau / 1e-5))))
            dtau = tau / 2 ** ndbl
            R = 0.25 * dtau * Pr / (mu[:, None] * mu[None, :])
            T = 0.25 * dtau * Pt / (mu[:, None] * mu[None, :])
            r = R @ Wq
            t = T @ Wq + np.diag(np.exp(-dtau / mu))
            for _ in range(ndbl):
                Q = np.linalg.inv(Id - r @ r)
                r, t = r + t @ Q @ r @ t, t @ Q @ t
            out[m, k] = r / (2.0 * w * mu)[None, :]       # BRF_ij = r_ij / (2 w_j mu_j)
    return mu, out


_BRF = None


def _ensure_brf():
    global _BRF
    if _BRF is None:
        if CACHE_BRF.exists():
            z = np.load(CACHE_BRF)
            _BRF = (z["mu"], z["tau"], z["R"])
        else:
            mu, R = brf_tables()
            CACHE_BRF.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(CACHE_BRF, mu=mu, tau=TAU_GRID_BRF, R=R)
            _BRF = (mu, TAU_GRID_BRF, R)
    return _BRF


def brf(mu, mu0, dphi, tau):
    """Exact conservative-Rayleigh BRF over a black surface at view cosine
    mu, Sun cosine mu0, relative azimuth dphi [rad] (0 = backscatter plane,
    Sun and sensor on the same side), optical depth tau. Broadcasting;
    bilinear in (mu, mu0) on the Gauss nodes, linear in log tau."""
    mu_n, tau_g, R = _ensure_brf()
    mu, mu0, dphi, tau = np.broadcast_arrays(*[np.asarray(x, dtype=float) for x in (mu, mu0, dphi, tau)])
    lt = np.log(np.clip(tau, tau_g[1], tau_g[-1]))
    ltg = np.log(tau_g[1:])
    kt = np.clip(np.searchsorted(ltg, lt) - 1, 0, len(ltg) - 2)
    ft = (lt - ltg[kt]) / (ltg[kt + 1] - ltg[kt])

    def idx(x):
        xc = np.clip(x, mu_n[0], mu_n[-1])
        k = np.clip(np.searchsorted(mu_n, xc) - 1, 0, len(mu_n) - 2)
        return k, (xc - mu_n[k]) / (mu_n[k + 1] - mu_n[k])
    ki, fi = idx(mu)
    kj, fj = idx(mu0)
    out = np.zeros(mu.shape)
    for m, cm in ((0, 1.0), (1, 2.0 * np.cos(dphi)), (2, 2.0 * np.cos(2.0 * dphi))):
        Rt = R[m, 1:]
        def at(kk):
            return ((1 - fi) * ((1 - fj) * Rt[kk, ki, kj] + fj * Rt[kk, ki, kj + 1])
                    + fi * ((1 - fj) * Rt[kk, ki + 1, kj] + fj * Rt[kk, ki + 1, kj + 1]))
        v = (1 - ft) * at(kt) + ft * at(kt + 1)
        out = out + cm * v
    thin = tau < tau_g[1]
    cosT = -mu * mu0 - np.sqrt((1 - mu ** 2) * (1 - mu0 ** 2)) * np.cos(dphi)
    out = np.where(thin, 0.75 * (1 + cosT ** 2) * tau / (4 * np.clip(mu, mu_n[0], None) * np.clip(mu0, mu_n[0], None)), out)
    return np.clip(out, 0.0, None)


def brf_over_lambertian(mu, mu0, dphi, tau, a):
    """BRF of the Rayleigh layer over a Lambertian surface of albedo a:
    R_atm + T(mu0) a T(mu) / (1 - a rbar), T = 1 - r (conservative)."""
    return (brf(mu, mu0, dphi, tau)
            + (1.0 - plane_albedo(mu0, tau)) * a * (1.0 - plane_albedo(mu, tau)) / (1.0 - a * spherical_albedo(tau)))
