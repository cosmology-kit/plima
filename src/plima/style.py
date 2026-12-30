"""PLIMA color palette and Matplotlib plotting style."""

from __future__ import annotations

from collections.abc import Sequence

import cmasher as cmr
import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.colors import (
    BoundaryNorm,
    ListedColormap,
    to_hex,
    to_rgb,
    to_rgba,
)
from matplotlib.ticker import (
    LogFormatterMathtext,
    LogLocator,
    SymmetricalLogLocator,
)

__all__ = [
    "BLUE",
    "GREEN",
    "MINT",
    "PURPLE",
    "TEAL",
    "apply",
    "cmap",
    "cmap_discrete",
    "get_colors",
    "loglog",
    "norm",
    "palette",
    "pastelize",
    "rcparams",
    "symlog",
]

CMAP = "cmr.lavender"
CMAP_RANGE = (0.25, 0.95)
PASTEL = 0.20
N_COLORS = 5

DPI = 300
FONT_SIZE = 14
LINEWIDTH = 3

_BASE_CMAP = cmr.lavender


def pastelize(color: str | Sequence[float], amount: float = PASTEL) -> str:
    """Blend a color with white to produce a pastel shade.

    Args:
        color: Matplotlib-compatible color.
        amount: Fraction of white mixed into the color.

    Returns:
        Hexadecimal color string.

    Raises:
        ValueError: If the amount is outside the interval [0, 1].
    """
    if not 0.0 <= amount <= 1.0:
        raise ValueError("amount must lie between 0 and 1.")

    rgb = np.asarray(to_rgb(color))
    return to_hex(rgb + amount * (1.0 - rgb))


def get_colors(
    n: int,
    *,
    pastel_amount: float = PASTEL,
    alpha: float = 1.0,
) -> list[str] | list[tuple[float, float, float, float]]:
    """Sample colors from the PLIMA palette.

    Args:
        n: Number of colors.
        pastel_amount: Fraction of white mixed into each color.
        alpha: Opacity between 0 and 1.

    Returns:
        Hexadecimal colors if alpha is 1, otherwise RGBA colors.

    Raises:
        ValueError: If the number of colors, pastel amount or alpha
            is invalid.
    """
    if n < 1:
        raise ValueError("n must be positive.")

    if not 0.0 <= pastel_amount <= 1.0:
        raise ValueError("pastel_amount must lie between 0 and 1.")

    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie between 0 and 1.")

    colors = [
        pastelize(_BASE_CMAP(x), pastel_amount)
        for x in np.linspace(*CMAP_RANGE, n)
    ]

    if alpha == 1.0:
        return colors

    return [to_rgba(color, alpha) for color in colors]


_colors = get_colors(N_COLORS)

PURPLE, BLUE, TEAL, MINT, GREEN = _colors

palette = [PURPLE, GREEN, TEAL, BLUE, MINT]

cmap = ListedColormap(
    get_colors(256),
    name="plima_colors",
)

cmap_discrete = ListedColormap(
    _colors,
    name="plima_colors_discrete",
)

norm = BoundaryNorm(
    np.arange(len(palette) + 1),
    cmap_discrete.N,
)

rcparams = {
    "axes.prop_cycle": mpl.cycler(color=palette),
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "savefig.bbox": "tight",
    "font.family": "sans-serif",
    "font.size": FONT_SIZE,
    "mathtext.fontset": "dejavusans",
    "text.usetex": False,
    "axes.titlesize": FONT_SIZE,
    "axes.labelsize": FONT_SIZE - 1,
    "xtick.labelsize": FONT_SIZE - 3,
    "ytick.labelsize": FONT_SIZE - 3,
    "legend.fontsize": FONT_SIZE - 2,
    "axes.linewidth": 1.0,
    "lines.linewidth": LINEWIDTH,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "legend.frameon": True,
    "axes.grid": False,
    "axes.formatter.use_mathtext": True,
    "axes.formatter.limits": (-3, 3),
    "axes.formatter.useoffset": False,
    "axes.unicode_minus": True,
}


def apply() -> None:
    """Apply the default PLIMA Matplotlib plotting style."""
    mpl.rcParams.update(rcparams)


def _log_ticks(axis: Axis, numticks: int) -> None:
    """Configure powers-of-ten ticks on a logarithmic axis."""
    axis.set_major_locator(LogLocator(base=10, numticks=numticks))
    axis.set_major_formatter(LogFormatterMathtext(base=10, labelOnlyBase=True))


def loglog(ax: Axes, *, numticks: int = 8) -> None:
    """Apply logarithmic scales with powers-of-ten tick labels.

    Args:
        ax: Matplotlib axes.
        numticks: Maximum number of major ticks requested per axis.
    """
    ax.set_xscale("log")
    ax.set_yscale("log")

    _log_ticks(ax.xaxis, numticks)
    _log_ticks(ax.yaxis, numticks)


def symlog(
    ax: Axes,
    *,
    linthresh: float,
    numticks: int = 9,
) -> None:
    """Apply a logarithmic x-axis and symmetric logarithmic y-axis.

    Args:
        ax: Matplotlib axes.
        linthresh: Half-width of the linear region around zero.
        numticks: Target maximum number of major ticks per axis.
    """
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=linthresh)

    _log_ticks(ax.xaxis, numticks)

    locator = SymmetricalLogLocator(base=10, linthresh=linthresh)
    locator.set_params(numticks=numticks)

    ax.yaxis.set_major_locator(locator)
    ax.yaxis.set_major_formatter(
        LogFormatterMathtext(base=10, labelOnlyBase=True)
    )
