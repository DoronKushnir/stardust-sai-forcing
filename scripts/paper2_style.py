"""
paper2_style.py — matplotlib style for the Paper-2 figures: the figure text
matches the manuscript body (Copernicus class: Times, 11 pt), and figures are
sized at their true print width so that LaTeX includes them at scale 1
(single column 8.3 cm, full width 15 cm), i.e. the fonts come out at 11 pt
on the page.

    from paper2_style import apply, SINGLE_IN, DOUBLE_IN, letter
    apply()
    fig, ax = plt.subplots(figsize=(SINGLE_IN, 0.85 * SINGLE_IN))
"""
from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt

PT = 11.0                       # body text size of the Copernicus class
SINGLE_IN = 8.3 / 2.54          # \includegraphics[width=8.3cm]
DOUBLE_IN = 15.0 / 2.54         # \includegraphics[width=15cm]  (figure*)
DPI = 300


def apply() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": PT,
        "axes.labelsize": PT,
        "axes.titlesize": PT,
        "xtick.labelsize": PT,
        "ytick.labelsize": PT,
        "legend.fontsize": PT,
        "legend.title_fontsize": PT,
        "figure.titlesize": PT,
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.borderaxespad": 0.3,
        "legend.labelspacing": 0.25,
        "legend.columnspacing": 1.0,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "savefig.dpi": DPI,
        "figure.dpi": 100,
    })


def letter(ax, s: str, x: float = 0.02, y: float = 0.97, color: str = "k") -> None:
    """Panel letter in the body font (bold), top-left corner of the axes."""
    ax.text(x, y, s, transform=ax.transAxes, fontsize=PT, fontweight="bold",
            va="top", ha="left", color=color)


def legend_height_in(n_entries: int, ncol: int, pad_in: float = 0.06) -> float:
    """Height (inches) a legend of n_entries in ncol columns needs; add it
    to the figure height so the axes keep their size."""
    import math
    rows = math.ceil(n_entries / ncol)
    return rows * PT * 1.45 / 72.0 + pad_in


def legend_height_frac(fig, n_entries: int, ncol: int, pad_in: float = 0.06) -> float:
    """Figure-height fraction a legend of n_entries in ncol columns needs."""
    return legend_height_in(n_entries, ncol, pad_in) / fig.get_size_inches()[1]


def legend_below(fig, handles, labels, ncol: int, pad_in: float = 0.06) -> float:
    """Figure-level legend centred under all axes.  Returns the bottom
    fraction to pass as tight_layout(rect=(0, frac, 1, 1))."""
    frac = legend_height_frac(fig, len(labels), ncol, pad_in)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               ncol=ncol, frameon=False)
    return frac


def legend_under(fig, ax, handles, labels, ncol: int = 1, **kw):
    """Legend centred under ONE axes (call after tight_layout, with the
    bottom space reserved through legend_height_frac)."""
    pos = ax.get_position()
    xc = 0.5 * (pos.x0 + pos.x1)
    return fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(xc, 0.0),
                      ncol=ncol, frameon=False, **kw)
