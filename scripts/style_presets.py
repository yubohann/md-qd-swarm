"""Minimal, local publication-style defaults for project progress figures."""

from __future__ import annotations

import matplotlib as mpl
from matplotlib import font_manager, rcParams


OKABE_ITO = (
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#009E73",  # bluish green
    "#F0E442",  # yellow
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#CC79A7",  # reddish purple
    "#000000",  # black
)


def rcparams() -> None:
    """Apply portable, colour-blind-safe defaults before creating a figure."""
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    rcParams["font.family"] = "sans-serif"
    if "Pretendard" in available_fonts:
        rcParams["font.sans-serif"] = ["Pretendard"]
    elif "Arial" in available_fonts:
        rcParams["font.sans-serif"] = ["Arial"]

    rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 14,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "axes.linewidth": 1.0,
            "axes.edgecolor": "black",
            "axes.labelcolor": "black",
            "axes.grid": False,
            "axes.prop_cycle": mpl.cycler(color=OKABE_ITO),
            "figure.facecolor": "white",
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
            "savefig.facecolor": "white",
            "legend.frameon": True,
            "legend.edgecolor": "black",
            "legend.framealpha": 1.0,
        }
    )
