"""fetch_hitran.py -- download the HITRAN line lists of the line-by-line longwave steps.

The steps scripts/analyze_lw_above_layer.py and scripts/validate_q_lbl.py (and the scripts that import them) read
the tables o3_w0, co2_w0, co2_w1, h2o_w0, ch4_w0, n2o_w0, n2o_w1 in HAPI format from
CSVFiles/trace_gases/hitran_cache/.  This helper fetches them from hitran.org with HAPI (package hitran-api)
over the wavenumber windows defined in sage3/trace_gases.py.  The line lists are not shipped.

Usage: python fetch/fetch_hitran.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sage3 import trace_gases as tg  # noqa: E402

for name in ("o3", "co2", "h2o", "ch4", "n2o"):
    tg._fetch_gas_lines(tg.HITRAN_GASES[name])
    print("fetched", name, "->", tg.HITRAN_CACHE)
