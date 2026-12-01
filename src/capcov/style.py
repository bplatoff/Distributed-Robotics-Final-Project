"""Shared figure style, so all ten figures read as one set.

Color roles, and why each is what it is:

* Density A and density B are two *nominal* series, so they take categorical slots 1
  and 2 (blue, orange), which is also what the outline asks for. The pair validates
  on the all-pairs check, which is the right one for maps where any two marks can sit
  side by side.
* BC level and team level are *ordered* -- swapping two levels would change the
  meaning -- so they are ordinal encodings and take a single-hue blue ramp,
  light to dark, rather than categorical hues. The light end stays above 2:1 against
  a white page.
* The joint controller versus the allocate-then-cover baseline is carried by line
  style (solid versus dashed), not by a third color channel.
* Robot type on the maps is carried by marker *shape* (circle, square, star) in a
  single ink color, so the density hues keep the color channel to themselves.
* Figure 7's heatmap encodes a continuous magnitude, so it uses the full sequential
  blue ramp where the lightest step may recede toward the surface.

Every palette below was checked with the data-viz validator against a white surface
(print has one surface, so there is no dark mode to select).
"""

from __future__ import annotations

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

SURFACE = "#ffffff"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#8a8980"
GRID = "#e4e3df"

# Categorical slots 1 and 2: the two densities / the two capabilities.
CAP_COLORS = {"A": "#2a78d6", "B": "#eb6834"}

# Ordinal blue ramp, five steps, for the five overlap levels.
BC_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]
# Ordinal blue ramp, four steps, for the four team levels.
TEAM_RAMP = ["#86b6ef", "#3987e5", "#256abf", "#104281"]

# Sequential blue, 100 -> 700, for continuous magnitude (Figure 7).
SEQ_BLUE = [
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
    "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b",
]
CMAP_SEQ = LinearSegmentedColormap.from_list("capcov_blue", SEQ_BLUE)

# Robot type -> marker. Shape does the identity work on the maps.
MARKERS = {"A": "o", "B": "s", "AB": "*"}
# Sizes are deliberately graded and the types are drawn largest first, so that robots
# which end up co-located nest visibly instead of hiding one another. This is not a
# cosmetic concern: when the two densities coincide, each A-only robot converges onto
# a B-only robot exactly, and equal-sized markers would show six robots where there
# are twelve.
MARKER_SIZES = {"A": 8.0, "B": 4.5, "AB": 13.0}
# Draw order, largest to smallest.
MARKER_ORDER = ("AB", "A", "B")
TYPE_LABELS = {"A": "A-only", "B": "B-only", "AB": "AB"}


def ramp(n: int) -> list[str]:
    """n evenly spaced steps of the ordinal blue ramp."""
    if n == len(BC_RAMP):
        return list(BC_RAMP)
    if n == len(TEAM_RAMP):
        return list(TEAM_RAMP)
    idx = np.linspace(0, len(SEQ_BLUE) - 1, n + 2)[1:-1].round().astype(int)
    return [SEQ_BLUE[i] for i in idx]


def use_paper_style() -> None:
    """Matplotlib rcParams for an IEEE two-column paper."""
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": SURFACE,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,

        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "mathtext.fontset": "dejavuserif",

        # Recessive axes and grid: the data carries the emphasis.
        "axes.edgecolor": INK_SECONDARY,
        "axes.linewidth": 0.6,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "text.color": INK,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "xtick.direction": "out",
        "ytick.direction": "out",

        "lines.linewidth": 1.4,
        "lines.markersize": 4.0,

        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "legend.columnspacing": 1.2,
        "legend.labelspacing": 0.3,
    })


# IEEE column and page widths, in inches.
COL_W = 3.5
PAGE_W = 7.16


def robot_types(team_name: str) -> list[str]:
    """Per-robot type label for a team named "a+b+ab", in team construction order."""
    a, b, ab = (int(x) for x in team_name.split("+"))
    return ["A"] * a + ["B"] * b + ["AB"] * ab


def bc_label(bc: float) -> str:
    """Axis label for a grid-computed BC, rounded the way the paper reports it."""
    return f"{bc:.2f}" if bc >= 0.005 else "0.00"
