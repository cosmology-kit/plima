"""Tests for the PLIMA plotting style."""

from collections.abc import Sequence

import cmasher as cmr
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_hex, to_rgb, to_rgba
from matplotlib.ticker import (
    LogFormatterMathtext,
    LogLocator,
    SymmetricalLogLocator,
)

from plima import style


@pytest.mark.parametrize(
    ("color", "amount", "expected"),
    [
        ("black", 0.0, "#000000"),
        ("black", 0.5, "#808080"),
        ("black", 1.0, "#ffffff"),
        ("white", 0.5, "#ffffff"),
        ("red", 0.5, "#ff8080"),
        ((0.0, 0.0, 0.0, 0.5), 0.5, "#808080"),
    ],
)
def test_pastelize(
    color: str | Sequence[float],
    amount: float,
    expected: str,
) -> None:
    """Tests that pastelization blends colors with white."""
    assert style.pastelize(color, amount) == expected


@pytest.mark.parametrize("amount", [-0.1, 1.1, np.nan, np.inf])
def test_pastelize_invalid_amount(amount: float) -> None:
    """Tests that invalid pastelization amounts are rejected."""
    with pytest.raises(ValueError, match="amount"):
        style.pastelize("black", amount)


@pytest.mark.parametrize("n", [1, 2, 5, 10, 256])
def test_get_colors(n: int) -> None:
    """Tests that palette sampling returns valid hexadecimal colors."""
    colors = style.get_colors(n)

    assert len(colors) == n
    assert all(isinstance(color, str) for color in colors)
    assert all(to_hex(color) == color for color in colors)


def test_palette_sampling() -> None:
    """Tests that colors follow the configured CMasher sampling range."""
    samples = np.linspace(*style.CMAP_RANGE, style.N_COLORS)
    expected = [
        style.pastelize(cmr.lavender(x), style.PASTEL) for x in samples
    ]

    assert style.palette == expected


def test_palette_defaults() -> None:
    """Tests that the default palette contains five pastel colors."""
    assert style.N_COLORS == 5
    assert style.PASTEL == 0.25
    assert style.CMAP_RANGE == (0.4, 0.95)
    assert style.palette == style.get_colors(5)


def test_get_colors_without_pastelization() -> None:
    """Tests that zero pastelization preserves the sampled colors."""
    samples = np.linspace(*style.CMAP_RANGE, 5)
    expected = [to_hex(cmr.lavender(x)) for x in samples]

    assert style.get_colors(5, pastel_amount=0.0) == expected


def test_get_colors_full_pastelization() -> None:
    """Tests that full pastelization produces white colors."""
    assert style.get_colors(5, pastel_amount=1.0) == ["#ffffff"] * 5


def test_pastelization_brightness() -> None:
    """Tests that pastelization increases RGB channel intensities."""
    original = np.array(to_rgb("#123456"))
    pastel = np.array(to_rgb(style.pastelize("#123456")))

    assert np.all(pastel >= original)


@pytest.mark.parametrize("alpha", [0.0, 0.25, 0.5, 0.75])
def test_get_colors_alpha(alpha: float) -> None:
    """Tests that palette colors preserve the requested opacity."""
    colors = style.get_colors(5, alpha=alpha)
    expected = [to_rgba(color, alpha) for color in style.palette]

    np.testing.assert_allclose(colors, expected)


@pytest.mark.parametrize("n", [0, -1, -10])
def test_get_colors_invalid_n(n: int) -> None:
    """Tests that nonpositive palette sizes are rejected."""
    with pytest.raises(ValueError, match="positive"):
        style.get_colors(n)


@pytest.mark.parametrize("amount", [-0.1, 1.1, np.nan, np.inf])
def test_get_colors_invalid_pastel_amount(amount: float) -> None:
    """Tests that invalid palette pastelization amounts are rejected."""
    with pytest.raises(ValueError, match="pastel_amount"):
        style.get_colors(5, pastel_amount=amount)


@pytest.mark.parametrize("alpha", [-0.1, 1.1, np.nan, np.inf])
def test_get_colors_invalid_alpha(alpha: float) -> None:
    """Tests that invalid opacity values are rejected."""
    with pytest.raises(ValueError, match="alpha"):
        style.get_colors(5, alpha=alpha)


def test_continuous_colormap() -> None:
    """Tests that the continuous colormap uses the PLIMA palette."""
    assert style.cmap.N == 256
    assert style.cmap.name == "plima_colors"
    assert list(style.cmap.colors) == style.get_colors(256)


def test_discrete_colormap() -> None:
    """Tests that the discrete colormap contains the default colors."""
    assert style.cmap_discrete.N == style.N_COLORS
    assert style.cmap_discrete.name == "plima_colors_discrete"
    assert list(style.cmap_discrete.colors) == style.palette


def test_discrete_norm() -> None:
    """Tests that the discrete normalization maps bins to colors."""
    np.testing.assert_array_equal(
        style.norm.boundaries,
        np.arange(style.N_COLORS + 1),
    )

    np.testing.assert_array_equal(
        style.norm(np.arange(style.N_COLORS) + 0.5),
        np.arange(style.N_COLORS),
    )


def test_apply() -> None:
    """Tests that applying the style updates Matplotlib settings."""
    with mpl.rc_context():
        style.apply()

        for key, expected in style.rcparams.items():
            assert mpl.rcParams[key] == mpl.rcParams.validate[key](expected)


def test_style_context() -> None:
    """Tests that a temporary style does not modify global settings."""
    original = mpl.rcParams["figure.dpi"]

    with mpl.rc_context(style.rcparams):
        assert mpl.rcParams["figure.dpi"] == 300
        assert mpl.rcParams["savefig.dpi"] == 300

    assert mpl.rcParams["figure.dpi"] == original


def test_color_cycle() -> None:
    """Tests that the plotting color cycle matches the default palette."""
    assert style.rcparams["axes.prop_cycle"].by_key()["color"] == (
        style.palette
    )


def test_loglog() -> None:
    """Tests that logarithmic axes use powers-of-ten ticks."""
    fig, ax = plt.subplots()

    try:
        style.loglog(ax)

        assert ax.get_xscale() == "log"
        assert ax.get_yscale() == "log"

        for axis in (ax.xaxis, ax.yaxis):
            assert isinstance(axis.get_major_locator(), LogLocator)
            assert isinstance(axis.get_major_formatter(), LogFormatterMathtext)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("linthresh", [1e-3, 1e-5, 1e-8])
def test_symlog(linthresh: float) -> None:
    """Tests that signed logarithmic axes preserve the linear region."""
    fig, ax = plt.subplots()

    try:
        style.symlog(ax, linthresh=linthresh)

        assert ax.get_xscale() == "log"
        assert ax.get_yscale() == "symlog"
        assert ax.yaxis.get_transform().linthresh == linthresh

        assert isinstance(ax.xaxis.get_major_locator(), LogLocator)
        assert isinstance(ax.yaxis.get_major_locator(), SymmetricalLogLocator)
        assert isinstance(ax.yaxis.get_major_formatter(), LogFormatterMathtext)
    finally:
        plt.close(fig)


def test_symlog_signed_ticks() -> None:
    """Tests that signed logarithmic ticks include both signs and zero."""
    fig, ax = plt.subplots()

    try:
        style.symlog(ax, linthresh=1e-5)
        ax.set_ylim(-1.0, 1.0)

        ticks = ax.get_yticks()

        assert np.any(ticks < 0)
        assert np.any(ticks > 0)
        assert 0 in ticks
    finally:
        plt.close(fig)
