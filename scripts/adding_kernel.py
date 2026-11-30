"""adding_kernel.py -- the first-order adding kernel of a thin scattering
layer on an angularly resolved scene (Paper 2 round 25, the author: adopt the
adding kernel).

The scene below the layer is a conservative Rayleigh column of optical
depth tau_R over a Lambertian reflector of albedo a (the clear state:
surface a_lambda under the whole below-layer column; the cloudy state: the
cloud-plus-below stack A23 of App. A2 under the above-cloud column).  The
layer is the aerosol ensemble with its azimuth-averaged phase function.  To
first order in the layer optical depth tau, the change of the top-of-scene
plane albedo for incidence at mu0 is

    dR(mu0) / tau = A + B + C + D,
    A = w beta(mu0) / mu0                      beam upscatter (Eq. 3's beam term)
    B = sum_i v_i r_cs[i, mu0] / f_mu0         backscatter of the actual upwelling
                                               radiance (Eq. 3 assumes it isotropic)
    C = [w (1-beta) A_f(mu0) - A(mu0)] / mu0   the forward-scattered beam is
                                               reflected at its new angles, A_f
    D = re-reflection by the scene of the light the layer scatters back down

with r_cs the reflection operator of the Rayleigh-over-Lambertian stack
(r_ray + a/(1 - a rbar) (t_ray 1)(f^T t_ray)), v_i = -2 w_i [1 - w (1 - beta_i)],
f_i = 2 w_i mu_i the flux weights of the 32 Gauss nodes.  For tau_R = 0 the
kernel reduces exactly to Eq. (3), (1-a) beta/mu0 - 2 a (1-a) beta_bar with
beta_bar = int beta dmu.  Everything the scene contributes is tabulated on
the Rayleigh tau grid once per (material, PSD) and interpolated in log tau
and in mu, so a per-cell evaluation costs what Eq. (3) costs.

Validation: scripts/paper2_column_adding.py (exact doubling-adding column at
finite tau) and the Lambertian limit (Eq. 3), see verify().
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import itertools
import numpy as np

_THIS = Path(__file__).resolve()
_PARENT = _THIS.parent.parent
_spec = importlib.util.spec_from_file_location("rayleigh_exact", _THIS.parent / "rayleigh_exact.py")
rx = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(rx)

N_MU = 32
N_PHI = 181
TAU_GRID = rx.TAU_GRID                                  # [0, 1e-4 .. 20], 161 values
OP_CACHE = _PARENT / "CSVFiles" / "cache" / f"rayleigh_operators_n{N_MU}.npz"
CACHE_DIR = _PARENT / "CSVFiles" / "cache"


def gauss01(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def phase_m0(P_theta, theta, mu, reflection):
    """Azimuth-averaged phase function on the node grid, normalised to
    (1/2) int_{-1}^{1} P0 dmu = 1 (as the ensemble tables)."""
    phi = np.linspace(0.0, np.pi, N_PHI)
    s = np.sqrt(1.0 - mu ** 2)
    sign = -1.0 if reflection else 1.0
    cos_t = sign * mu[:, None, None] * mu[None, :, None] + s[:, None, None] * s[None, :, None] * np.cos(phi)[None, None, :]
    th_q = np.arccos(np.clip(cos_t, -1.0, 1.0))
    return np.trapezoid(np.interp(th_q, theta, P_theta), phi, axis=2) / np.pi


def layer_by_doubling(tau, omega, P_refl, P_trans, mu, w):
    """r, t operators of a homogeneous layer (van de Hulst convention of
    rayleigh_exact.py); the single-scattering start is kept thin at the
    grazing nodes (dtau * max kernel < 1e-3)."""
    n = len(mu)
    Wq = 2.0 * np.diag(w * mu)
    Id = np.eye(n)
    if tau <= 0.0:
        return np.zeros((n, n)), Id.copy()
    kmax = 0.25 * omega * max(P_refl.max(), P_trans.max()) / mu.min() ** 2
    ndbl = max(0, int(np.ceil(np.log2(tau * kmax / 1e-3))))
    dtau = tau / 2 ** ndbl
    r = (0.25 * omega * dtau * P_refl / (mu[:, None] * mu[None, :])) @ Wq
    t = (0.25 * omega * dtau * P_trans / (mu[:, None] * mu[None, :])) @ Wq + np.diag(np.exp(-dtau / mu))
    for _ in range(ndbl):
        Q = np.linalg.inv(Id - r @ r)
        r, t = r + t @ Q @ r @ t, t @ Q @ t
    return r, t


def rayleigh_operators():
    """r(tau), t(tau) of conservative Rayleigh layers on TAU_GRID (cached)."""
    if OP_CACHE.exists():
        z = np.load(OP_CACHE)
        if z["tau"].shape == TAU_GRID.shape and np.allclose(z["tau"], TAU_GRID):
            return z["mu"], z["w"], z["r"], z["t"]
    mu, w = gauss01(N_MU)
    P = rx._phase_m0(mu, mu)
    r = np.zeros((len(TAU_GRID), N_MU, N_MU)); t = np.zeros_like(r)
    for k, tau in enumerate(TAU_GRID):
        r[k], t[k] = layer_by_doubling(tau, 1.0, P, P, mu, w)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OP_CACHE, mu=mu, w=w, tau=TAU_GRID, r=r, t=t)
    return mu, w, r, t


def above_layer_top(lam_m, tau_above, tau_o3_above, tau_o3_below):
    """The above-layer column terms of the kernel (Paper 2 round 33, the author: adopt
    them): per wavelength the Rayleigh optical depth above the layer, the ozone
    optical depth above it and the ozone optical depth below it (between the
    layer and the Rayleigh column below).  Returned as the dict the Kernel takes."""
    lam = np.asarray(lam_m, float)
    return dict(lam_m=lam, tau_above=np.broadcast_to(np.asarray(tau_above, float), lam.shape).copy(),
                tau_o3_above=np.broadcast_to(np.asarray(tau_o3_above, float), lam.shape).copy(),
                tau_o3_below=np.broadcast_to(np.asarray(tau_o3_below, float), lam.shape).copy())


def _top_tag(top: dict) -> str:
    import hashlib
    arr = np.concatenate([np.round(top[k], 9).ravel() for k in ("tau_above", "tau_o3_above", "tau_o3_below")])
    return "_top" + hashlib.md5(arr.tobytes()).hexdigest()[:8]


class Kernel:
    """Tables of the first-order adding kernel for one aerosol ensemble.

    ens: dict with lam_m, theta, P_ens (n_lam, n_theta), omega (as
    analyze_srf_geometry.ensemble_phase returns).  Tables are cached under
    CSVFiles/cache/adding_kernel_<tag>.npz.

    top (round 33): the column above the layer and the ozone below it, see
    above_layer_top().  The light the layer sends up escapes through the
    Rayleigh column above the layer and the ozone above it, so every escape
    direction i carries the weight E_i = exp(-(tau_above/2 + tau_o3_above)/mu_i)
    (the conservative slab loses only the half of what it scatters that goes
    back down, first order in tau_above <= 0.05: tested against the exact
    slab adding on the MODTRAN columns, Sect. 6.1 of the paper), and the light
    that goes down to the scene and back crosses the ozone below the layer
    twice, d_i = exp(-tau_o3_below/mu_i) on each passage.  The four terms of
    the module docstring become, with A~ the scene albedo seen through both
    passages and the escape weights,
        A = w beta^E(mu0)/mu0,  B = d(mu0) sum_m v^E_m d_m r_cs[m, mu0]/f_mu0,
        C = [w <A~ P_trans> - A~(mu0)]/mu0,  D = d(mu0) w sum_p <A~ P_refl>_p w_p d_p r_cs[p, mu0]/f_mu0,
    beta^E and the forward fraction in v^E taken with the escape weights.
    The direct beam reaching the layer is attenuated by exp(-(tau_above +
    tau_o3_above)/mu0) outside the kernel (t_down()).  top = None: the
    kernel of rounds 25-32 (E = d = 1)."""

    def __init__(self, ens: dict, tag: str, top: dict | None = None):
        self.lam = ens["lam_m"]
        self.omega = np.asarray(ens["omega"], float)
        self.top = top
        if top is not None:
            if top["lam_m"].shape != self.lam.shape or not np.allclose(top["lam_m"], self.lam):
                raise ValueError("the above-layer terms must be given on the ensemble's wavelength grid")
            tag = tag + _top_tag(top)
        cache = CACHE_DIR / f"adding_kernel_{tag}_n{N_MU}.npz"
        self.mu, self.w, r, t = rayleigh_operators()
        mu, w = self.mu, self.w
        n_lam, n_tau = len(self.lam), len(TAU_GRID)
        f = 2.0 * w * mu
        if top is not None:
            self.tau_above = np.asarray(top["tau_above"], float); self.tau_o3_above = np.asarray(top["tau_o3_above"], float)
            self.d = np.exp(-top["tau_o3_below"][:, None] / mu[None, :])                             # (lam, node) ozone below, one passage
            # the Rayleigh slab above the layer: its operators per wavelength (from the Rayleigh grid), the plane
            # albedo r_pl_u(lam, mu) it shows to light from below, and the beam matrix Mt: the direct beam reaches the
            # layer attenuated by the slab and the ozone, and the part the slab scatters down reaches it at the
            # slab's transmitted directions (through the ozone at those directions), where the layer's forcing per
            # unit flux is the kernel's value at that incidence
            r_u, t_u = self.rayleigh_operator_at(self.tau_above)                                   # (lam, node, node)
            self.r_u = r_u
            self.r_pl_u = np.einsum("i,lij->lj", f, r_u) / f[None, :]
            self.T_pl_u = np.einsum("i,lij->lj", f, t_u) / f[None, :]
            self.e_o3_above = np.exp(-self.tau_o3_above[:, None] / mu[None, :])                     # (lam, node)
            e_dir = np.exp(-self.tau_above[:, None] / mu[None, :])                                  # (lam, node)
            T_s = (t_u - np.einsum("ln,mn->lmn", e_dir, np.eye(N_MU))) * (f[:, None] / f[None, :])[None]   # flux fraction scattered m <- n
            e_o3 = np.exp(-self.tau_o3_above[:, None] / mu[None, :])
            self.Mt = np.einsum("ln,mn->lmn", e_dir * e_o3, np.eye(N_MU)) + T_s * e_o3[:, :, None]   # (lam, m, n): Y(n) = sum_m X(m) Mt[m, n]
            self.rbar_u = self.r_pl_u @ f                                                       # (lam,) spherical albedo of the slab
        else:
            self.tau_above = np.zeros(n_lam); self.tau_o3_above = np.zeros(n_lam)
            self.d = np.ones((n_lam, N_MU)); self.r_pl_u = np.zeros((n_lam, N_MU)); self.T_pl_u = np.ones((n_lam, N_MU))
            self.r_u = np.zeros((n_lam, N_MU, N_MU)); self.Mt = None; self.rbar_u = np.zeros(n_lam)
        if cache.exists():
            z = np.load(cache)
            if "P_refl" in z.files and "T1E1" in z.files:
                for k in z.files:
                    setattr(self, k, z[k])
                return
            cache.unlink()                                               # older cache (no phase operators / no escape weights)
        theta = ens["theta"]; P_ens = ens["P_ens"]
        if P_ens.shape[0] != n_lam:
            P_ens = P_ens.T
        # scene tables independent of the material and of the escape weights
        r_pl = np.einsum("i,kij->kj", f, r) / f[None, :]                 # plane albedo (tau, node)
        T_pl = np.einsum("i,kij->kj", f, t) / f[None, :]                 # total transmission
        rbar = r_pl @ f                                                  # spherical albedo (tau,)
        t1 = t.sum(axis=2)                                               # t_ray 1 (tau, node)
        # the escape weight is linear in the spherical albedo abar of the scene below the layer (the slab reflects
        # the fraction r_pl_u of the escaping light back down and the scene returns abar of it):
        # E = E0 + abar E1 with E0 = exp(-tau_o3_above/mu) (1 - r_pl_u), E1 = exp(-tau_o3_above/mu) r_pl_u, and every
        # table is linear in E, so two sets of tables (suffix 0 and 1) are built and combined at evaluation with the
        # scene's own abar (Rayleigh column plus surface); without the above-layer terms E1 = 0
        # E = E0 + a' E1 (a' = a (1 - rbar)/(1 - a rbar), the surface's part of the scene albedo at the nodes,
        # A_node = r_pl + a' T_pl): the recapture weights the slab's reflection by the scene's plane albedo at the
        # directions the slab sends the light down to (escape_weights), linear in a'
        E0 = self.escape_weights(r_pl, rbar)                                                    # (tau, lam, node)
        E1 = self.escape_weights(T_pl, rbar, direct=False)
        beta = np.zeros((n_lam, N_MU)); fwdn = np.zeros((n_lam, N_MU))
        P_refl_all = np.zeros((n_lam, N_MU, N_MU)); P_trans_all = np.zeros((n_lam, N_MU, N_MU))
        names = ("AE", "r_plE", "T1E", "B1", "B2", "Cr", "CT", "Drr", "DrT", "Dtr", "DtT")
        shapes = {"AE": (n_tau, n_lam, N_MU), "r_plE": (n_tau, n_lam, N_MU), "T1E": (n_tau, n_lam), "B1": (n_tau, n_lam, N_MU),
                  "B2": (n_tau, n_lam), "Cr": (n_tau, n_lam, N_MU), "CT": (n_tau, n_lam, N_MU), "Drr": (n_tau, n_lam, N_MU),
                  "DrT": (n_tau, n_lam, N_MU), "Dtr": (n_tau, n_lam), "DtT": (n_tau, n_lam)}
        T = {nm + sfx: np.zeros(shapes[nm]) for nm in names for sfx in ("0", "1")}

        def tables(Ei, dj, om, Pr, Pt, beta_j):
            """the kernel tables of one wavelength for the escape weights Ei (tau, node) (linear in Ei)."""
            Ep = Ei * dj[None, :]                                        # escape weight of the scene's light
            betaE = 0.5 * (Ei * w[None, :]) @ Pr                         # (tau, node) escaping upscatter
            fwdnE = 0.5 * ((Ei * w[None, :]) @ Pt) * ((1.0 - beta_j) / (0.5 * (w @ Pt)))[None, :]   # renormalised: E = 1 gives 1 - beta exactly
            out = {}
            out["AE"] = om * betaE / mu[None, :]
            v = -2.0 * w[None, :] * (Ei - om * fwdnE)                    # (tau, i)
            out["r_plE"] = np.einsum("ki,kij->kj", f[None, :] * Ep, r) / f[None, :]   # Rayleigh reflection at the nodes, escape-weighted
            out["T1E"] = np.einsum("ki,ki->k", t1, f[None, :] * Ep)      # isotropic light from the surface, transmitted up, escape-weighted
            out["B1"] = np.einsum("ki,kij->kj", v * dj[None, :], r) / f[None, :]
            out["B2"] = np.einsum("ki,ki->k", t1, v * dj[None, :])
            At = dj[None, :] * out["r_plE"]; AT = dj[None, :] * out["T1E"][:, None] * T_pl   # A~ = d (r_plE + g T1E T_pl)
            out["Cr"] = 0.5 * om * np.einsum("ki,i,ij->kj", At, w, Pt)
            out["CT"] = 0.5 * om * np.einsum("ki,i,ij->kj", AT, w, Pt)
            Qr = np.einsum("ki,i,ij->kj", At, w, Pr)                     # (tau, k'): sum_i w_i A~(i) P_refl(i,k')
            QT = np.einsum("ki,i,ij->kj", AT, w, Pr)
            out["Drr"] = om * np.einsum("kp,p,kpj->kj", Qr, w * dj, r) / f[None, :]
            out["DrT"] = om * np.einsum("kp,p,kpj->kj", QT, w * dj, r) / f[None, :]
            out["Dtr"] = om * np.einsum("kp,p,kp->k", Qr, w * dj, t1)
            out["DtT"] = om * np.einsum("kp,p,kp->k", QT, w * dj, t1)
            return out

        for j in range(n_lam):
            om = self.omega[j]
            Pr = phase_m0(P_ens[j], theta, mu, True)                      # (i, j): scattered i, incident j
            Pt = phase_m0(P_ens[j], theta, mu, False)
            P_refl_all[j], P_trans_all[j] = Pr, Pt
            beta[j] = 0.5 * (w @ Pr)                                     # upscatter for incidence at node (unweighted)
            fwdn[j] = 1.0 - beta[j]
            for sfx, Ei in (("0", E0[:, j, :]), ("1", E1[:, j, :])):
                if sfx == "1" and top is None:
                    continue
                out = tables(Ei, self.d[j], om, Pr, Pt, beta[j])
                for nm in names:
                    T[nm + sfx][:, j] = out[nm]
        self.r_pl, self.T_pl, self.rbar, self.beta, self.fwdn = r_pl, T_pl, rbar, beta, fwdn
        for k_, v_ in T.items():
            setattr(self, k_, v_)
        self.P_refl, self.P_trans = P_refl_all, P_trans_all
        np.savez_compressed(cache, r_pl=r_pl, T_pl=T_pl, rbar=rbar, beta=beta, fwdn=fwdn, P_refl=P_refl_all, P_trans=P_trans_all, **T)

    def second_illumination(self, X, r_sc, abar):
        """The forcing from the beam's light that the scene reflects and the slab sends back down (round 33):
        per unit incident flux at node n, the downward flux in direction m is (r_u r_sc)[m, n] f_m/f_n, along the
        beam's path through the slab and the ozone above (down), the ozone below (down and up), the ozone above
        (up and down again); the layer sees it with its escape-weighted forcing per unit flux X (..., lam, m);
        the series of the slab-scene reflections as 1/(1 - rbar_u abar).  Returns (..., lam, n)."""
        f = 2.0 * self.w * self.mu
        e_dir = np.exp(-self.tau_above[:, None] / self.mu[None, :]) * self.e_o3_above            # (lam, n): the beam to the scene
        Y = np.einsum("...lm,m,lm,lmi,li->...li", X, f, self.e_o3_above, self.r_u, self.e_o3_above * self.d)   # (..., lam, i)
        SI = np.einsum("...li,...lin->...ln", Y, r_sc) / f                                      # (..., lam, n)
        c = 1.0 / (1.0 - self.rbar_u * np.asarray(abar, float))                                  # (..., lam)
        return SI * (self.d * e_dir) * c[..., None]

    def escape_weights(self, A_m, abar, direct: bool = True) -> np.ndarray:
        """Escape weights E (..., lam, node) for a scene whose plane albedo at the nodes is A_m (..., node) and
        whose spherical albedo is abar (...,): the light leaving the layer in direction i is transmitted by the slab
        (T_pl_u, direct and scattered forward), or reflected back down by it into the directions m, returned by
        the scene with its plane albedo A_m, sent up again through the slab (1 - rbar_u) with the series of the
        slab-scene reflections; the ozone above absorbs along the escape direction.  direct=False returns the
        recapture part alone (the coefficient tables of the surface's part of A_m)."""
        f = 2.0 * self.w * self.mu
        abar = np.asarray(abar, float)[..., None]
        e_o3 = np.exp(-self.tau_o3_above[None, :, None] / self.mu[None, None, :])
        rec = np.einsum("...m,m,lmi->...li", np.asarray(A_m, float), f, self.r_u) / f               # (..., lam, i): reflected by the slab, then by the scene
        c = ((1.0 - self.rbar_u)[None, :] / (1.0 - self.rbar_u[None, :] * abar))[..., None]        # up again through the slab, with the series
        return e_o3 * ((self.T_pl_u[None] if direct else 0.0) + rec * c)

    def t_down(self, mu: np.ndarray) -> np.ndarray:
        """ones (n_mu, n_lam): kept for the callers of round 33's first form; the beam's passage through the
        column above the layer is applied inside delta_R / delta_R_cloud (the matrix Mt), so a kernel with
        top needs no outer ozone factor, and a kernel without top takes the (1/mu0 + 2) factor as before."""
        mu = np.clip(np.asarray(mu, float), 0.02, None)
        return np.ones((len(mu), len(self.lam)))                         # the beam attenuation is inside delta_R (Mt) since round 33

    # -- interpolation helpers -------------------------------------------
    def _tau_index(self, tau_R):
        """fractional index into TAU_GRID (log interpolation above the first node)."""
        tau_R = np.asarray(tau_R, float)
        lt = np.log(np.clip(tau_R, TAU_GRID[1], TAU_GRID[-1]))
        ltg = np.log(TAU_GRID[1:])
        k = np.clip(np.searchsorted(ltg, lt) - 1, 0, len(ltg) - 2)
        frac = (lt - ltg[k]) / (ltg[k + 1] - ltg[k])
        k = k + 1                                                        # offset for the tau = 0 node
        # below the first node: blend linearly between tau = 0 and TAU_GRID[1]
        thin = tau_R < TAU_GRID[1]
        k = np.where(thin, 0, k); frac = np.where(thin, tau_R / TAU_GRID[1], frac)
        return k, frac

    def interp_matrix(self, mu: np.ndarray) -> np.ndarray:
        """Linear interpolation matrix M (n_mu, n_node): X @ M.T maps node
        values to the incidence cosines mu (clipped to the node range)."""
        mu = np.clip(np.asarray(mu, float), self.mu[0], self.mu[-1])
        M = np.zeros((len(mu), len(self.mu)))
        k = np.clip(np.searchsorted(self.mu, mu) - 1, 0, len(self.mu) - 2)
        fr = (mu - self.mu[k]) / (self.mu[k + 1] - self.mu[k])
        M[np.arange(len(mu)), k] = 1.0 - fr
        M[np.arange(len(mu)), k + 1] = fr
        return M

    def delta_R(self, mu: np.ndarray, tau_R: np.ndarray, a: np.ndarray, parts: bool = False):
        """dR per unit layer optical depth at (mu, lambda).

        mu (n_mu,) incidence cosines; tau_R and a: (..., n_lam) Rayleigh optical
        depth between layer and reflector and reflector albedo, with any
        leading batch dimensions (cells); returns (..., n_mu, n_lam)."""
        tau_R = np.asarray(tau_R, float); a = np.asarray(a, float)
        batch = np.broadcast(tau_R, a).shape[:-1]
        tau_R = np.broadcast_to(tau_R, batch + (len(self.lam),)); a = np.broadcast_to(a, batch + (len(self.lam),))
        k, fr = self._tau_index(tau_R)                                   # (..., n_lam)
        ar = np.arange(len(self.lam))
        fr_ = fr[..., None]

        def tab(T):                                                      # (tau, lam, node) -> (..., lam, node)
            return (1 - fr_) * T[k, ar, :] + fr_ * T[k + 1, ar, :]

        def tab_s(T):                                                    # (tau, lam) -> (..., lam)
            return (1 - fr) * T[k, ar] + fr * T[k + 1, ar]

        def scene(T):                                                    # (tau, node) -> (..., lam, node)
            return (1 - fr_) * T[k, :] + fr_ * T[k + 1, :]

        r_pl, T_pl = scene(self.r_pl), scene(self.T_pl)
        rbar = (1 - fr) * self.rbar[k] + fr * self.rbar[k + 1]
        ap = a * (1.0 - rbar) / (1.0 - a * rbar)                         # a'
        g = a / (1.0 - a * rbar)
        abar = rbar + a * (1.0 - rbar) ** 2 / (1.0 - a * rbar)           # spherical albedo of the scene (round 33: the escape recapture)

        def tab2(nm):                                                    # (tau, lam, node) tables, linear in the escape weight (E = E0 + a' E1)
            return tab(getattr(self, nm + "0")) + ap[..., None] * tab(getattr(self, nm + "1"))

        def tab2s(nm):                                                   # (tau, lam) tables
            return tab_s(getattr(self, nm + "0")) + ap * tab_s(getattr(self, nm + "1"))

        A_node = r_pl + ap[..., None] * T_pl                             # the scene's plane albedo at the nodes
        if self.Mt is not None:                                          # the scene's reflection operator (..., lam, node, node), for the second illumination
            r_op, t_op = self.rayleigh_operator_at(tau_R)
            fvec = 2.0 * self.w * self.mu
            r_sc = r_op + g[..., None, None] * t_op.sum(axis=-1)[..., :, None] * (np.einsum("i,...ij->...j", fvec, t_op))[..., None, :]
        At = self.d * (tab2("r_plE") + (g * tab2s("T1E"))[..., None] * T_pl)   # A~: seen through the ozone below and the escape weights
        termA = tab2("AE")
        termB = self.d * (tab2("B1") + g[..., None] * T_pl * tab2s("B2")[..., None])
        termC = (tab2("Cr") + g[..., None] * tab2("CT") - At) / self.mu
        termD = self.d * (tab2("Drr") + g[..., None] * tab2("DrT")
                          + g[..., None] * T_pl * (tab2s("Dtr") + g * tab2s("DtT"))[..., None])
        M = self.interp_matrix(mu)                                       # (n_mu, node)

        def to_mu(X):                                                    # (..., lam, node) -> (..., n_mu, lam)
            if self.Mt is not None:                                      # round 33: the column above the layer
                # the beam through the slab and the ozone (Mt), plus the second illumination: the scene's reflection
                # of the beam, sent back down by the slab, seen by the layer with the forcing per unit flux at each
                # direction (second_illumination with the scene's operator)
                X = np.einsum("...lm,lmn->...ln", X, self.Mt) + self.second_illumination(X, r_sc, abar)
            return np.swapaxes(X @ M.T, -1, -2)

        out = dict(A=to_mu(termA), B=to_mu(termB), C=to_mu(termC), D=to_mu(termD), A_scene=np.swapaxes(A_node @ M.T, -1, -2))
        if parts:
            return out
        return out["A"] + out["B"] + out["C"] + out["D"]


    # ------------------------------------------------------------------
    # round 27: the kernel on an arbitrary scene operator, and the cloudy
    # state with a scattering cloud (doubling, Henyey-Greenstein) of solved
    # optical depth instead of a Lambertian reflector of solved reflectance
    # ------------------------------------------------------------------
    def delta_R_operator(self, mu: np.ndarray, r_s: np.ndarray) -> np.ndarray:
        """dR per unit layer optical depth from the full reflection operator
        r_s (..., n_lam, node, node) of the scene below the layer (van de
        Hulst convention of rayleigh_exact.py); returns (..., n_mu, n_lam).
        The four terms of the module docstring with r_s used directly."""
        mu_n, w = self.mu, self.w
        f = 2.0 * w * mu_n
        om = self.omega
        A_node = np.einsum("i,...lij->...lj", f, r_s) / f                              # scene plane albedo at the nodes (..., lam, node)
        v = -2.0 * w[None, :] * (1.0 - om[:, None] * (1.0 - self.beta))                 # (lam, i)
        termA = np.broadcast_to(om[:, None] * self.beta / mu_n[None, :], A_node.shape)
        termB = np.einsum("li,...lij->...lj", v, r_s) / f
        Af_num = 0.5 * om[:, None] * np.einsum("...li,i,lij->...lj", A_node, w, self.P_trans)      # (..., lam, j)
        termC = (Af_num - A_node) / mu_n
        Qb = np.einsum("...li,i,lik->...lk", A_node, w, self.P_refl)                   # sum_i w_i A(i) P_refl(i,k)
        termD = om[:, None] * np.einsum("...lk,k,...lkj->...lj", Qb, w, r_s) / f
        M = self.interp_matrix(mu)
        out = (termA + termB + termC + termD) @ M.T                                    # (..., lam, n_mu)
        return np.swapaxes(out, -1, -2)

    def rayleigh_operator_at(self, tau_R):
        """r, t Rayleigh operators at tau_R (..., n_lam) by log interpolation of the grid (..., n_lam, node, node)."""
        _, _, r, t = rayleigh_operators()
        k, fr = self._tau_index(tau_R)
        fr_ = fr[..., None, None]
        return (1 - fr_) * r[k] + fr_ * r[k + 1], (1 - fr_) * t[k] + fr_ * t[k + 1]

    # -- the scattering cloud, tabulated (round 27) -----------------------
    def _ensure_cloud(self):
        if hasattr(self, "_S_cld"):
            return
        r_s, A_node = cloud_scene_tables()
        self._r_s_cld = r_s                                                     # kept for the second illumination (float32 grid)
        G = r_s.shape[:4]
        r2 = r_s.reshape(-1, N_MU, N_MU).astype(np.float64)
        mu, w = self.mu, self.w; f = 2.0 * w * mu; om = self.omega
        n_lam = len(self.lam)
        A2 = A_node.reshape(-1, N_MU).astype(np.float64)
        abar = A2 @ f                                                           # spherical albedo of each stack (g,)
        self._abar_cld = abar.reshape(G)
        E_all = self.escape_weights(A2, abar)                                  # (g, lam, node)
        S = np.empty((n_lam, r2.shape[0], N_MU), np.float32)
        AtS = np.empty((n_lam, r2.shape[0], N_MU), np.float32) if self.Mt is not None else None
        for j in range(n_lam):
            Eg, dj = E_all[:, j, :], self.d[j]                               # (g, node), (node,)
            betaE = 0.5 * (Eg * w[None, :]) @ self.P_refl[j]                 # (g, node)
            fwdnE = 0.5 * ((Eg * w[None, :]) @ self.P_trans[j]) * ((1.0 - self.beta[j]) / (0.5 * (w @ self.P_trans[j])))[None, :]
            termA = om[j] * betaE / mu[None, :]
            v = -2.0 * w[None, :] * (Eg - om[j] * fwdnE)                     # (g, node), round 33: escape-weighted
            termB = dj * ((v * dj[None, :])[:, None, :] @ r2)[:, 0, :] / f
            At = dj * (((f * Eg * dj[None, :])[:, None, :] @ r2)[:, 0, :] / f)   # A~ of the cloudy stack (g, node)
            Af = 0.5 * om[j] * (At * w) @ self.P_trans[j]                        # (g, j)
            termC = (Af - At) / mu
            Qb = (At * w) @ self.P_refl[j]                                       # (g, k)
            termD = dj * om[j] * ((Qb * (w * dj))[:, None, :] @ r2)[:, 0, :] / f
            S[j] = termA + termB + termC + termD
            if AtS is not None:
                AtS[j] = At
        self._S_cld = S.reshape((n_lam,) + G + (N_MU,))                          # terms A + B + C + D (lam, tc, tr, fr, as, node)
        self._At_cld = AtS.reshape((n_lam,) + G + (N_MU,)) if AtS is not None else None   # A~ of the stack at the nodes
        self._A_cld = A_node

    @staticmethod
    def _idx_lin(x, grid):
        x = np.clip(np.asarray(x, float), grid[0], grid[-1])
        k = np.clip(np.searchsorted(grid, x) - 1, 0, len(grid) - 2)
        return k, (x - grid[k]) / (grid[k + 1] - grid[k])

    @staticmethod
    def _idx_log(x, grid):
        lg = np.log(grid); lx = np.log(np.clip(np.asarray(x, float), grid[0], grid[-1]))
        k = np.clip(np.searchsorted(lg, lx) - 1, 0, len(grid) - 2)
        return k, (lx - lg[k]) / (lg[k + 1] - lg[k])

    @staticmethod
    def _idx_log0(x, grid):
        """log interpolation on a grid whose first node is 0 (linear below the second node)."""
        x = np.asarray(x, float)
        lg = np.log(grid[1:]); lx = np.log(np.clip(x, grid[1], grid[-1]))
        k = np.clip(np.searchsorted(lg, lx) - 1, 0, len(lg) - 2)
        fr = (lx - lg[k]) / (lg[k + 1] - lg[k]); k = k + 1
        thin = x < grid[1]
        return np.where(thin, 0, k), np.where(thin, x / grid[1], fr)

    def _cloud_corners(self, tau_c, tau_R, frac, a_s):
        """the 16 corners of the interpolation on the (tau_c, tau_R, frac, a_s)
        grid: tau_c and frac (...,) per cell, tau_R and a_s (..., n_lam); list of
        (kc, kr, kf, ka, weight), each (..., n_lam)."""
        tau_R = np.asarray(tau_R, float); a_s = np.asarray(a_s, float)
        batch = np.broadcast(tau_R, a_s, np.asarray(tau_c, float)[..., None], np.asarray(frac, float)[..., None]).shape[:-1]
        shape = batch + (len(self.lam),)
        tau_R = np.broadcast_to(tau_R, shape); a_s = np.broadcast_to(a_s, shape)
        tau_c = np.broadcast_to(np.asarray(tau_c, float)[..., None], shape); frac = np.broadcast_to(np.asarray(frac, float)[..., None], shape)
        idx = (self._idx_log(tau_c, TAU_C_GRID), self._idx_log0(tau_R, TAU_R_GRID),
               self._idx_lin(frac, FRAC_GRID), self._idx_lin(a_s, AS_GRID))
        out = []
        for d in itertools.product((0, 1), repeat=4):
            wgt = 1.0
            ks = []
            for (k, fr), dd in zip(idx, d):
                wgt = wgt * (fr if dd else 1.0 - fr); ks.append(k + dd)
            out.append((*ks, wgt))
        return out

    def cloud_albedo(self, mu, tau_c, tau_R, frac, a_s):
        """plane albedo of the cloudy stack at the incidence cosines mu: (..., n_mu, n_lam)."""
        self._ensure_cloud()
        tabM = self._A_cld @ self.interp_matrix(mu).T                            # (tc, tr, fr, as, n_mu)
        acc = 0.0
        for kc, kr, kf, ka, wgt in self._cloud_corners(tau_c, tau_R, frac, a_s):
            acc = acc + wgt[..., None] * tabM[kc, kr, kf, ka, :]
        return np.swapaxes(acc, -1, -2)

    def delta_R_cloud(self, mu, tau_c, tau_R, frac, a_s):
        """dR per unit layer optical depth over the cloudy stack [Rayleigh frac*tau_R
        above the cloud] / [Henyey-Greenstein cloud of optical depth tau_c, by
        doubling] / [Rayleigh (1-frac)*tau_R] / [Lambertian surface a_s]: tau_c and
        frac (...,) per cell, tau_R and a_s (..., n_lam); returns (..., n_mu, n_lam)."""
        self._ensure_cloud()
        ar = np.arange(len(self.lam))
        acc = 0.0
        for kc, kr, kf, ka, wgt in self._cloud_corners(tau_c, tau_R, frac, a_s):
            acc = acc + wgt[..., None] * self._S_cld[ar, kc, kr, kf, ka, :]
        if self.Mt is not None:                                          # round 33: the column above the layer (as in delta_R)
            r_s_tab = self._r_s_cld
            r_sc = 0.0; ab = 0.0
            for kc, kr, kf, ka, wgt in self._cloud_corners(tau_c, tau_R, frac, a_s):
                r_sc = r_sc + wgt[..., None, None] * r_s_tab[kc, kr, kf, ka].astype(np.float64)
                ab = ab + wgt * self._abar_cld[kc, kr, kf, ka]
            acc = np.einsum("...lm,lmn->...ln", acc, self.Mt) + self.second_illumination(acc, r_sc, ab)
        M = self.interp_matrix(mu)
        return np.swapaxes(acc @ M.T, -1, -2)


# the cloudy stack [Rayleigh frac tau_R] / [HG cloud tau_c] / [Rayleigh (1-frac) tau_R] / [Lambertian a_s]
TAU_C_GRID = np.geomspace(0.03, 300.0, 30)                               # cloud optical depth (gray)
TAU_R_GRID = np.array([0.0, 0.003, 0.01, 0.02, 0.035, 0.06, 0.1, 0.15, 0.22, 0.32, 0.45, 0.65, 0.9, 1.3, 1.8, 2.5])   # Rayleigh below the layer
FRAC_GRID = np.linspace(0.0, 1.0, 8)                                     # fraction of it above the cloud
AS_GRID = np.linspace(0.0, 0.95, 10)                                     # surface albedo
G_CLOUD = 0.85
CLOUD_CACHE = CACHE_DIR / f"cloud_operators_hg{G_CLOUD:.2f}_n{N_MU}.npz"
SCENE_CACHE = CACHE_DIR / f"cloud_scene_hg{G_CLOUD:.2f}_n{N_MU}_v2.npz"


def hg_phase(theta, g):
    return (1.0 - g ** 2) / (1.0 + g ** 2 - 2.0 * g * np.cos(theta)) ** 1.5


def cloud_operators():
    """r_c(tau_c), t_c(tau_c) of a conservative Henyey-Greenstein cloud on
    TAU_C_GRID (doubling, azimuth-averaged phase function; cached)."""
    if CLOUD_CACHE.exists():
        z = np.load(CLOUD_CACHE)
        if z["tau"].shape == TAU_C_GRID.shape and np.allclose(z["tau"], TAU_C_GRID):
            return z["tau"], z["r"], z["t"]
    mu, w = gauss01(N_MU)
    th = np.linspace(0.0, np.pi, 4001)
    Pr = phase_m0(hg_phase(th, G_CLOUD), th, mu, True)
    Pt = phase_m0(hg_phase(th, G_CLOUD), th, mu, False)
    r = np.zeros((len(TAU_C_GRID), N_MU, N_MU)); t = np.zeros_like(r)
    for k, tau in enumerate(TAU_C_GRID):
        r[k], t[k] = layer_by_doubling(tau, 1.0, Pr, Pt, mu, w)
    np.savez_compressed(CLOUD_CACHE, tau=TAU_C_GRID, r=r, t=t)
    return TAU_C_GRID, r, t


def cloud_operator_at(tau_c):
    """r_c, t_c at tau_c (...,) by log interpolation; (..., node, node)."""
    tg, r, t = cloud_operators()
    tau_c = np.asarray(tau_c, float)
    lt = np.log(np.clip(tau_c, tg[0], tg[-1])); ltg = np.log(tg)
    k = np.clip(np.searchsorted(ltg, lt) - 1, 0, len(tg) - 2)
    fr = ((lt - ltg[k]) / (ltg[k + 1] - ltg[k]))[..., None, None]
    return (1 - fr) * r[k] + fr * r[k + 1], (1 - fr) * t[k] + fr * t[k + 1]


def cloudy_scene_operator(K: Kernel, tau_ab, tau_c, tau_be, a):
    """Reflection operator of [Rayleigh tau_ab] over [HG cloud tau_c] over
    [Rayleigh tau_be + Lambertian surface a]: tau_ab, tau_be, a (..., n_lam),
    tau_c (...,) gray.  Returns (..., n_lam, node, node)."""
    mu, w = K.mu, K.w
    f = 2.0 * w * mu
    Id = np.eye(N_MU)
    r_ab, t_ab = K.rayleigh_operator_at(tau_ab)
    r_be, t_be = K.rayleigh_operator_at(tau_be)
    rbar_be = np.einsum("i,...ij,j->...", f, r_be, np.ones(N_MU))                      # spherical albedo of the below-cloud column
    t1 = t_be.sum(axis=-1)                                                              # t_be 1
    ft = np.einsum("i,...ij->...j", f, t_be)                                            # f^T t_be
    a = np.asarray(a, float)
    r_bs = r_be + (a / (1.0 - a * rbar_be))[..., None, None] * t1[..., :, None] * ft[..., None, :]
    r_c, t_c = cloud_operator_at(tau_c)
    r_c = r_c[..., None, :, :] if np.ndim(tau_c) else r_c                              # broadcast over lambda
    t_c = t_c[..., None, :, :] if np.ndim(tau_c) else t_c
    Q = np.linalg.inv(Id - r_bs @ r_c)
    r_cbs = r_c + t_c @ Q @ r_bs @ t_c
    Q2 = np.linalg.inv(Id - r_cbs @ r_ab)
    return r_ab + t_ab @ Q2 @ r_cbs @ t_ab


def cloud_spherical_albedo(tau_c):
    """spherical albedo of the HG cloud at tau_c (...,) (log interpolation on TAU_C_GRID)."""
    tg, r, _ = cloud_operators()
    mu, w = gauss01(N_MU); f = 2.0 * w * mu
    rbar = np.einsum("i,kij,j->k", f, r, np.ones(N_MU))
    return np.interp(np.log(np.clip(np.asarray(tau_c, float), tg[0], tg[-1])), np.log(tg), rbar)


def tau_c_of_spherical_albedo(a):
    """the cloud optical depth whose spherical albedo is a (inverse of cloud_spherical_albedo)."""
    tg, r, _ = cloud_operators()
    mu, w = gauss01(N_MU); f = 2.0 * w * mu
    rbar = np.einsum("i,kij,j->k", f, r, np.ones(N_MU))
    return np.exp(np.interp(np.asarray(a, float), rbar, np.log(tg)))


def cloud_scene_tables():
    """Reflection operator r_s of the cloudy stack [Rayleigh frac*tau_R] over
    [HG cloud tau_c] over [Rayleigh (1-frac)*tau_R] over [Lambertian surface
    a_s] on the (TAU_C_GRID, TAU_R_GRID, FRAC_GRID, AS_GRID) grid, float32
    (n_tc, n_tr, n_fr, n_as, node, node), and its plane albedo at the nodes
    (n_tc, n_tr, n_fr, n_as, node); cached.  The below-cloud column is kept
    exact (a Lambertian collapse of it was 2x off at overhead Sun over thin
    clouds; round 27 tests)."""
    grids = (("tau_c", TAU_C_GRID), ("tau_r", TAU_R_GRID), ("frac", FRAC_GRID), ("a_s", AS_GRID))
    if SCENE_CACHE.exists():
        z = np.load(SCENE_CACHE)
        if all(k in z.files and z[k].shape == g.shape and np.allclose(z[k], g) for k, g in grids):
            return z["r_s"], z["A_node"]
    mu, w = gauss01(N_MU); f = 2.0 * w * mu; Id = np.eye(N_MU)
    P = rx._phase_m0(mu, mu)
    tc, r_c, t_c = cloud_operators()
    n_tc, n_tr, n_fr, n_as = len(TAU_C_GRID), len(TAU_R_GRID), len(FRAC_GRID), len(AS_GRID)
    r_s = np.zeros((n_tc, n_tr, n_fr, n_as, N_MU, N_MU), np.float32)
    for iR, tau_R in enumerate(TAU_R_GRID):
        for iF, frac in enumerate(FRAC_GRID):
            r_ab, t_ab = layer_by_doubling(tau_R * frac, 1.0, P, P, mu, w)
            r_be, t_be = layer_by_doubling(tau_R * (1.0 - frac), 1.0, P, P, mu, w)
            rbar_be = f @ r_be @ np.ones(N_MU)
            u = t_be.sum(axis=1); v = f @ t_be                                                # t_be 1, f^T t_be
            c = AS_GRID / (1.0 - AS_GRID * rbar_be)                                            # (a_s,)
            r_bs = r_be[None] + c[:, None, None] * u[None, :, None] * v[None, None, :]          # (a_s, i, j)
            Q = np.linalg.inv(Id - r_bs[None] @ r_c[:, None])                                  # (tc, a_s, i, j)
            r_cbs = r_c[:, None] + t_c[:, None] @ Q @ r_bs[None] @ t_c[:, None]
            Q = np.linalg.inv(Id - r_cbs @ r_ab)
            r_s[:, iR, iF] = r_ab + t_ab @ Q @ r_cbs @ t_ab
    A_node = (np.einsum("i,...ij->...j", f, r_s.astype(np.float64)) / f).astype(np.float32)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SCENE_CACHE, r_s=r_s, A_node=A_node, **dict(grids))
    return r_s, A_node


def verify() -> None:
    """Lambertian limit against Eq. (3), and the finite-tau exact column of
    paper2_column_adding.py (outputs/paper2/rrtmg_column_exact.json)."""
    import json, sys
    sys.path.insert(0, str(_PARENT))
    _s = importlib.util.spec_from_file_location("srfgeo", _THIS.parent / "analyze_srf_geometry.py")
    srfgeo = importlib.util.module_from_spec(_s); _s.loader.exec_module(srfgeo)
    ens = srfgeo.ensemble_phase("silica", srfgeo.NOMINAL_RMED_NM, srfgeo.NOMINAL_SIGMA)
    K = Kernel(ens, f"silica_r{srfgeo.NOMINAL_RMED_NM:.0f}_s{srfgeo.NOMINAL_SIGMA:.2f}")
    lam = K.lam
    mu0 = np.array([0.05, 0.2, 0.5, 1.0])
    # 1. Lambertian limit: tau_R = 0 -> (1-a) beta/mu - 2 a (1-a) beta_bar, beta_bar = int beta dmu
    for a in (0.0, 0.3):
        dR = K.delta_R(mu0, np.zeros_like(lam), np.full_like(lam, a))
        beta_mu0 = np.array([np.interp(mu0, K.mu, K.beta[j]) for j in range(len(lam))]).T
        bbar = K.beta @ K.w                                              # int beta dmu
        eq3 = (1 - a) * beta_mu0 / mu0[:, None] - 2 * a * (1 - a) * bbar[None, :]
        print(f"  Lambertian limit a={a}: max |kernel/Eq.3 - 1| = {np.max(np.abs(dR / eq3 - 1)):.2e}")
    # 2. exact column at tau449 = 0.01
    rec = json.load(open(_PARENT / "outputs" / "paper2" / "rrtmg_column_exact.json"))
    inp = json.load(open(_PARENT / "outputs" / "paper2" / "rrtmg_column" / "inputs.json"))
    s_l = srfgeo.ext2alb.solar_spectrum(lam, "planck")                  # the column test of rounds 24-26 (no ozone)
    k_ratio = ens["k_ext"] / np.interp(srfgeo.ext2alb.STORED_COLUMN_ANCHOR_NM * 1e-9, lam, ens["k_ext"])
    tau_rb = rx.plane_albedo  # placeholder to keep flake quiet
    _ss = importlib.util.spec_from_file_location("ss", _THIS.parent / "analyze_spectral_scene_correction.py")
    ss = importlib.util.module_from_spec(_ss); _ss.loader.exec_module(ss)
    tau_rb = ss.rayleigh_tau(lam) * (1.0 - np.exp(-20.0 / 8.0))
    print("  vs exact column (tau449 = 0.01): mu0  a_s  exact  kernel  ratio")
    for row in rec["rows"]:
        if row["a_s"] in (0.0, 0.3) and row["mu0"] in (0.05, 0.2, 0.5, 1.0):
            dR = K.delta_R(np.array([row["mu0"]]), tau_rb, np.full_like(lam, row["a_s"]))[0]
            f = -inp["S0"] * row["mu0"] * np.trapezoid(s_l * k_ratio * dR, lam) * inp["tau449"]
            print(f"    {row['mu0']:4.2f} {row['a_s']:4.2f} {row['exact']:+8.4f} {f:+8.4f} {f / row['exact']:6.3f}")


if __name__ == "__main__":
    verify()
