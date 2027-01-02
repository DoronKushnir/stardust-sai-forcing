"""The reduced seasonal water-vapor archive and its reader (scripts/gas_absorption.H2OClimatology).

The archive CSVFiles/h2o_seasonal_reference_states.npz holds the latitude grid (90), the pressure bounds (51, hPa) and the
specific humidity (kg/kg) of the four seasonal reference states of the two-dimensional model (an ERA5-based climatology).
The values below are the water columns [g cm-2], full and above 600 hPa, that the reader returned from the original
model files when the archive was written.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))


def test_archive_shape_and_columns():
    import gas_absorption as g
    z = np.load(g.H2O_REDUCED)
    assert z["lat"].shape == (90,) and z["lev_bounds_hPa"].shape == (51,)
    assert all(z[f"q_{s}"].shape == (90, 50) for s in ("DJF", "MAM", "JJA", "SON"))
    h = g.H2OClimatology()
    lat = np.array([0.0, 45.0]); pc = np.array([600.0, 600.0])
    ref = {1: [4.536423, 0.88988, 0.577896, 0.111363], 7: [4.272211, 2.559083, 0.51589, 0.328865]}
    for month, want in ref.items():
        col, above = h.columns(lat, month, pc)
        assert np.allclose(np.concatenate([col, above]), want, rtol=0, atol=2e-6)
