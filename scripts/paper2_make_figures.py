"""
paper2_make_figures.py — regenerate one analysis figure for Paper 2 with
journal labelling, WITHOUT touching the analysis scripts or their numbers.

The wrapper patches matplotlib before running the target script in-process:
  * Figure.suptitle  -> no-op (suptitles carry internal block codes/script names)
  * Figure.savefig   -> redirected to figures/<basename>
                        (the script's own figures/ and Notes/figures/ copies
                        are NOT written)
  * pyplot.show      -> no-op
CSV/npz/json outputs of the script are produced exactly as before.

Usage:  python scripts/paper2_make_figures.py <script.py> [script args...]
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.figure as mfig  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper2_style import apply as _apply_style  # noqa: E402

_apply_style()   # Times 11 pt, true print widths (scripts may refine sizes)

_ROOT = Path(__file__).resolve().parent.parent
OUT = _ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

_orig_savefig = mfig.Figure.savefig


def _savefig(self, fname, *args, **kwargs):
    target = OUT / Path(str(fname)).name
    print(f"[paper2] figure -> {target}")
    return _orig_savefig(self, target, *args, **kwargs)


mfig.Figure.suptitle = lambda self, *a, **k: None
mfig.Figure.savefig = _savefig
plt.show = lambda *a, **k: None

script = Path(sys.argv[1]).resolve()
sys.argv = [str(script)] + sys.argv[2:]
sys.path.insert(0, str(script.parent))
runpy.run_path(str(script), run_name="__main__")
