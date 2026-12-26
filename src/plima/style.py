"""PLIMA color palette and Matplotlib plotting style."""

from __future__ import annotations

from collections.abc import Sequence

import cmasher as cmr
import matplotlib as mpl
import numpy as np
from matplotlib.colors import (
    BoundaryNorm,
    ListedColormap,
    to_hex,
    to_rgb,
    to_rgba,
)

__all__ = [
    "apply",
    "cmap",
    "cmap_discrete",
    "get_colors",
    "norm",
    "palette",
    "pastelize",
    "rcparams",
]

CMAP = "cmr.lavender"
CMAP_RANGE = (0.4, 0.95)
PASTEL = 0.25
N_COLORS = 5

DPI = 300
FONT_SIZE = 14
LINEWIDTH = 1.5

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


palette = get_colors(N_COLORS)

cmap = ListedColormap(
    get_colors(256),
    name="plima_colors",
)

cmap_discrete = ListedColormap(
    palette,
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
    "font.family": "serif",
    "font.size": FONT_SIZE,
    "mathtext.fontset": "stix",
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
    "legend.frameon": False,
    "axes.grid": False,
}


def apply() -> None:
    """Apply the default PLIMA Matplotlib plotting style."""
    mpl.rcParams.update(rcparams)
