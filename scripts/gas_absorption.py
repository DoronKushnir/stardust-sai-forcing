"""gas_absorption.py -- water-vapour and mixed-gas (O2, CO2, CH4, N2O) absorption
below the layer, for the chain's scene (Paper 2 round 32).

The chain's column had Rayleigh scattering, ozone above the layer and the
reflectors, but no absorption by the gases of the troposphere.  MODTRAN runs
of the cloudy fixed-angle column (outputs/paper2/modtran_cloudy_runs/README.md)
showed that this matters over bright clouds: the layer's backscatter from
20 km escapes the NIR absorption that suppresses the cloud's reflection, so
the layer forces more than a gas-free column says.

Source: CSVFiles/gas_transmittance_modtran6.npz, MODTRAN 6.0.3 transmittances
of slant paths (airmass m = 1/cos, plane-parallel) through the equatorial
reference column of the model group's rad_ref.nc with the water-vapour
profile scaled to columns W [g cm-2]: T_h2o(lam, W, m) (lines x continuum)
and T_umix(lam, m) (uniformly mixed gases).  The two-way transmittance of
light that goes down at mu0 to a reflector and back up diffusely is taken at
the total path m = 1/mu0 + 1.66 (the band model is not separable; the same
absorber is traversed twice), and a reflector under part of the column (a
cloud at pressure p_c) sees the water-vapour column above it and the mixed
gases scaled by p_c/p_s.

Band means: the chain integrates over a coarse wavelength grid (36 points,
0.25-4 um); each node carries the solar-weighted mean transmittance of its
trapezoid cell, so the absorption bands enter with their correct weight.

Use in the kernel (linear form): everything reflected from below the gas is
darkened by D = T_h2o T_umix, so dR_gas = dR_black + D (dR - dR_black) and
A_gas = A_black + D (A - A_black), where the 'black' quantities are the
stack with a black reflector under the Rayleigh above it.  This is exact
where the gases absorb (Rayleigh is negligible there) and reduces to the
gas-free kernel where they do not.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

_PARENT = Path(__file__).resolve().parent.parent
TABLE = _PARENT / "CSVFiles" / "gas_transmittance_modtran6.npz"
D_DIFFUSE = 1.66                 # secant of the diffuse up path


class GasTable:
    """band-mean two-way transmittances on a wavelength grid."""

    def __init__(self, lam_m: np.ndarray, s_l: np.ndarray | None = None, table: Path = TABLE):
        z = np.load(table)
        lam_nm = z["lam_nm"][::-1]                                    # ascending
        self.W = z["W_gcm2"]; self.m = z["airmass"]
        T_h2o = z["T_h2o"][:, :, ::-1]; T_umix = z["T_umix"][:, ::-1]
        lam = np.asarray(lam_m, float)
        if s_l is None:
            s_l = np.ones_like(lam)
        # trapezoid cells around the nodes (geometric midpoints), solar-weighted means of the fine table
        edges = np.concatenate([[lam[0] ** 2 / lam[1]], np.sqrt(lam[:-1] * lam[1:]), [lam[-1] ** 2 / lam[-2]]])
        lam_f = lam_nm * 1e-9
        w_f = np.interp(lam_f, lam, s_l)                              # solar weight on the fine grid
        self.lam = lam
        self.T_h2o = np.ones((len(self.W), len(self.m), len(lam)))
        self.T_umix = np.ones((len(self.m), len(lam)))
        for k in range(len(lam)):
            sel = (lam_f >= edges[k]) & (lam_f < edges[k + 1])
            if sel.sum() == 0:
                continue                                              # outside the table (< 250 nm or > 4 um): no absorption
            ww = w_f[sel]; ww = ww / ww.sum()
            self.T_h2o[:, :, k] = (T_h2o[:, :, sel] * ww).sum(axis=-1)
            self.T_umix[:, k] = (T_umix[:, sel] * ww).sum(axis=-1)
        self.lnW = np.log(self.W); self.lnm = np.log(self.m)

    def _interp(self, T, x, grid):
        """linear interpolation of T along its first axis in ln x (clamped); x (...,) -> (..., *T.shape[1:])"""
        lx = np.clip(np.log(np.clip(np.asarray(x, float), 1e-12, None)), grid[0], grid[-1])
        k = np.clip(np.searchsorted(grid, lx, side="right") - 1, 0, len(grid) - 2)
        f = (lx - grid[k]) / (grid[k + 1] - grid[k])
        f = f.reshape(f.shape + (1,) * (T.ndim - 1))
        return (1.0 - f) * T[k] + f * T[k + 1]

    def t_h2o(self, W, m):
        """(..., n_lam) for W and m broadcastable to a common shape (...,)"""
        W, m = np.broadcast_arrays(np.asarray(W, float), np.asarray(m, float))
        TW = self._interp(self.T_h2o, W, self.lnW)                   # (..., n_m, n_lam)
        lm = np.clip(np.log(np.clip(m, 1e-12, None)), self.lnm[0], self.lnm[-1])
        k = np.clip(np.searchsorted(self.lnm, lm, side="right") - 1, 0, len(self.lnm) - 2)
        f = ((lm - self.lnm[k]) / (self.lnm[k + 1] - self.lnm[k]))[..., None]
        return (1.0 - f) * np.take_along_axis(TW, k[..., None, None], axis=-2)[..., 0, :] \
            + f * np.take_along_axis(TW, (k + 1)[..., None, None], axis=-2)[..., 0, :]

    def t_umix(self, m):
        return self._interp(self.T_umix, m, self.lnm)

    def darkening(self, mu0, W, p_frac=1.0, m_up: float = D_DIFFUSE):
        """two-way transmittance D (..., n_lam) for light incident at mu0 on a reflector under the water
        column W [g cm-2] and the fraction p_frac of the mixed-gas column; mu0, W, p_frac broadcastable."""
        mu0 = np.clip(np.asarray(mu0, float), 0.02, None)
        m = 1.0 / mu0 + m_up
        return self.t_h2o(W, m) * self.t_umix(m * np.asarray(p_frac, float))

    def darkening_matrix(self, mu, W: float, p_frac: float = 1.0):
        """D[lam, i, j] = T(path 1/mu_i + 1/mu_j) for the reflection operator between quadrature directions."""
        mu = np.asarray(mu, float)
        m = 1.0 / mu[:, None] + 1.0 / mu[None, :]
        D = self.t_h2o(np.full_like(m, W), m) * self.t_umix(m * p_frac)     # (i, j, lam)
        return np.moveaxis(D, -1, 0)


def column_above(q: np.ndarray, p_edges_pa: np.ndarray, p_top_pa: np.ndarray | float = 0.0) -> np.ndarray:
    """water-vapour column [g cm-2] above pressure p_top from specific humidity q (..., n_lev) [kg/kg]
    on layers with edges p_edges_pa (n_lev + 1, Pa, increasing downward); p_top (...,) or scalar."""
    q = np.asarray(q, float); p_edges = np.asarray(p_edges_pa, float)
    lo, hi = p_edges[:-1], p_edges[1:]
    p_top = np.asarray(p_top_pa, float)[..., None]
    dp = np.clip(np.minimum(hi, p_top) - lo, 0.0, None)              # part of each layer above p_top (p < p_top)
    return (q * dp).sum(axis=-1) / 9.80665 / 10.0                    # kg m-2 -> g cm-2


if __name__ == "__main__":
    lam = np.geomspace(0.25e-6, 4.0e-6, 36)
    s = lam ** -5 / np.expm1(1.4388e-2 / (lam * 5772.0))
    G = GasTable(lam, s)
    for W in (0.5, 2.5, 6.0):
        D = G.darkening(0.5, W)
        print(f"W {W} g/cm2, mu0 0.5: solar-weighted D {np.trapezoid(s * D, lam) / np.trapezoid(s, lam):.3f}; "
              + " ".join(f"{l*1e9:.0f}nm:{d:.2f}" for l, d in zip(lam, D) if 0.6e-6 < l < 2.6e-6))


# ---------------------------------------------------------------------------
# water-vapour climatology for the operational scene: the model group's
# seasonal reference states (ERA5-based q profiles per latitude,
# Models/transport_paper/ref/n_rrtmg_test), mapped to months
# ---------------------------------------------------------------------------
REF_TPL = _PARENT / "Models" / "transport_paper" / "ref" / "n_rrtmg_test" / "model_ref_era5ref_minimal_notransp_{s}_n_rrtmg20.nc"
H2O_REDUCED = _PARENT / "CSVFiles" / "h2o_seasonal_reference_states.npz"
SEASON_OF_MONTH = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


class H2OClimatology:
    """water-vapour columns [g cm-2] per latitude and month, full and above a pressure."""

    def __init__(self, tpl: Path = REF_TPL, reduced: Path = None):
        # round 74 (referee report 7, comment 5): the reduced archive CSVFiles/h2o_seasonal_reference_states.npz holds the
        # only fields that are read here (latitude, pressure bounds and specific humidity of the four seasonal reference
        # states) and is used when present, so that the shortwave scene does not need the model files.
        reduced = H2O_REDUCED if reduced is None else reduced
        self.q = {}; self.lat = None; self.lo = None; self.hi = None
        if Path(reduced).exists():
            z = np.load(reduced); lev_b = z["lev_bounds_hPa"] * 100.0
            self.q = {s: z[f"q_{s}"] for s in ("DJF", "MAM", "JJA", "SON")}
            self.lat = z["lat"]; self.lo = np.minimum(lev_b[:-1], lev_b[1:]); self.hi = np.maximum(lev_b[:-1], lev_b[1:])
            return
        import netCDF4 as nc
        for s in ("DJF", "MAM", "JJA", "SON"):
            d = nc.Dataset(str(tpl).format(s=s))
            lat = d.variables["lat"][:].filled(np.nan); lev_b = d.variables["lev_bounds"][:].filled(np.nan) * 100.0
            self.q[s] = d.variables["q"][:].filled(0.0)                     # (lat, lev)
            d.close()
            self.lat = lat; self.lo = np.minimum(lev_b[:-1], lev_b[1:]); self.hi = np.maximum(lev_b[:-1], lev_b[1:])

    def columns(self, lat, month: int, p_c_hpa=None):
        """(W_col, W_above) [g cm-2] at the latitudes lat (...,) for the month (1-12); W_above is the column
        above the pressure p_c_hpa (...,) (None: W_above = W_col)."""
        q = self.q[SEASON_OF_MONTH[int(month)]]
        lat = np.asarray(lat, float)
        dp = (self.hi - self.lo)[None, :]
        W_lat = (q * dp).sum(axis=1) / 9.80665 / 10.0                          # (n_lat_ref,)
        W_col = np.interp(lat, self.lat, W_lat)
        if p_c_hpa is None:
            return W_col, W_col.copy()
        p_c = np.nan_to_num(np.asarray(p_c_hpa, float), nan=1013.25) * 100.0
        # fraction of the column above p_c per reference latitude, then interpolated in latitude
        above = np.clip((p_c[..., None, None] - self.lo[None, None, :]) / (self.hi - self.lo)[None, None, :], 0.0, 1.0)   # (..., 1, lev)
        W_above_ref = (q[None, :, :] * dp[None, :, :] * above).sum(axis=-1) / 9.80665 / 10.0                          # (..., n_lat_ref)
        k = np.clip(np.searchsorted(self.lat, lat) - 1, 0, len(self.lat) - 2)
        f = np.clip((lat - self.lat[k]) / (self.lat[k + 1] - self.lat[k]), 0.0, 1.0)
        W_above = (1.0 - f) * np.take_along_axis(W_above_ref, k[..., None], axis=-1)[..., 0] + f * np.take_along_axis(W_above_ref, (k + 1)[..., None], axis=-1)[..., 0]
        return W_col, np.minimum(W_above, W_col)


def climlab_default_column(num_lev: int = 60, p_top_hpa: float | None = None):
    """water-vapour column [g cm-2] of climlab's default single column (climlab 0.9.2: Tatm linear from
    200 K at the top to 278 K at the lowest level on num_lev levels equally spaced in pressure 0-1000 hPa,
    ManabeWaterVapor with surface relative humidity 0.77, RH = 0.77 (p/ps - 0.02)/0.98, q >= 5e-6),
    the state of the RRTMG-SW column test (scripts/paper2_rrtmg_column_test.py); full column, or above p_top."""
    p = (np.arange(num_lev) + 0.5) * 1000.0 / num_lev                  # hPa, increasing downward
    T = np.linspace(200.0, 278.0, num_lev)
    es = 6.112 * np.exp(17.67 * (T - 273.15) / (T - 29.65))             # Bolton 1980 [hPa], as climlab.utils.thermo
    rh = 0.77 * (p / 1000.0 - 0.02) / 0.98
    q = np.maximum(5e-6, rh * es / p * 287.04 / 461.5)
    dp = np.full(num_lev, 1000.0 / num_lev) * 100.0                     # Pa
    if p_top_hpa is not None:
        dp = dp * np.clip((p_top_hpa - (p - 500.0 / num_lev)) / (1000.0 / num_lev), 0.0, 1.0)
    return float((q * dp).sum() / 9.80665 / 10.0)
