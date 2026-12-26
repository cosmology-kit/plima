"""Tests for interoperability between PLIMA and LFKit."""

from functools import partial

import numpy as np
import pytest
from lfkit.lf import (
    lf_weighted_average,
    mean_luminosity,
    red_blue,
    red_fraction,
)
from lfkit.lf.models.schechter import schechter
from lfkit.photometry.luminosities import luminosity_ratio
from numpy.typing import ArrayLike, NDArray

from plima import (
    alignment_pk,
    ia_amp,
    ia_lum_amp,
    ia_lum_broken_amp,
    ia_lumfunc_amp,
    ia_pop_amp,
)

Z = np.array([0.1, 0.5, 1.0, 1.5])
M_BRIGHT = -24.0
M_FAINT = -18.0
M_REFERENCE = -21.0

RED_LF = partial(
    schechter,
    phi_star=0.003,
    m_star=-21.0,
    alpha=-0.5,
)

TOTAL_LF = partial(
    schechter,
    phi_star=0.01,
    m_star=-21.0,
    alpha=-0.5,
)


def luminosity_alignment_weight(
    magnitude: ArrayLike,
    z: ArrayLike,
    *,
    beta: float = 1.0,
) -> NDArray[np.float64]:
    """Return the luminosity dependent alignment weight."""
    return ia_lum_amp(
        z,
        a_ia=1.0,
        luminosity_ratio=luminosity_ratio(magnitude, M_REFERENCE),
        beta=beta,
    )


def broken_alignment_weight(
    magnitude: ArrayLike,
    z: ArrayLike,
    *,
    beta_low: float = 0.0,
    beta_high: float = 1.0,
) -> NDArray[np.float64]:
    """Return the broken luminosity power law alignment weight."""
    return ia_lum_broken_amp(
        z,
        a_ia=1.0,
        luminosity_ratio=luminosity_ratio(magnitude, M_REFERENCE),
        beta_low=beta_low,
        beta_high=beta_high,
    )


@pytest.mark.parametrize("weight", [-2.0, 0.0, 1.0, 2.0])
def test_constant_lf_weight(weight: float) -> None:
    """Tests that constant LF weights recover constant alignment."""
    average = lf_weighted_average(
        Z,
        RED_LF,
        m_bright=M_BRIGHT,
        m_faint=M_FAINT,
        weight=weight,
    )

    actual = ia_lumfunc_amp(
        Z,
        a_ia=2.0,
        luminosity_weighted_average=average,
    )

    np.testing.assert_allclose(actual, 2.0 * weight)


def test_luminosity_first_moment() -> None:
    """Tests that unit luminosity slope recovers mean luminosity."""
    average = lf_weighted_average(
        Z,
        RED_LF,
        m_bright=M_BRIGHT,
        m_faint=M_FAINT,
        weight=luminosity_alignment_weight,
        weight_kwargs={"beta": 1.0},
    )

    expected = mean_luminosity(
        Z,
        RED_LF,
        m_bright=M_BRIGHT,
        m_faint=M_FAINT,
        m_reference=M_REFERENCE,
    )

    np.testing.assert_allclose(average, expected)


@pytest.mark.parametrize("beta", [-0.5, 0.0, 1.0, 2.0])
def test_broken_luminosity_equal_slopes(beta: float) -> None:
    """Tests that equal broken slopes recover the single power law."""
    single = lf_weighted_average(
        Z,
        RED_LF,
        m_bright=M_BRIGHT,
        m_faint=M_FAINT,
        weight=luminosity_alignment_weight,
        weight_kwargs={"beta": beta},
    )

    broken = lf_weighted_average(
        Z,
        RED_LF,
        m_bright=M_BRIGHT,
        m_faint=M_FAINT,
        weight=broken_alignment_weight,
        weight_kwargs={"beta_low": beta, "beta_high": beta},
    )

    np.testing.assert_allclose(broken, single)


def test_red_fraction_alignment() -> None:
    """Tests that LFKit red fractions propagate into IA amplitudes."""
    red_frac = red_fraction(
        Z,
        RED_LF,
        TOTAL_LF,
        m_bright=M_BRIGHT,
        m_faint=M_FAINT,
    )

    np.testing.assert_allclose(red_frac, 0.3)

    actual = ia_lumfunc_amp(
        Z,
        a_ia=2.0,
        red_frac=red_frac,
        luminosity_weighted_average=1.0,
    )

    np.testing.assert_allclose(actual, 0.6)


def test_population_alignment() -> None:
    """Tests that LFKit population fractions compose with IA models."""
    blue_lf = partial(
        schechter,
        phi_star=0.007,
        m_star=-21.0,
        alpha=-0.5,
    )

    red_frac, blue_frac = red_blue(
        Z,
        RED_LF,
        blue_lf,
        m_bright=M_BRIGHT,
        m_faint=M_FAINT,
    )

    actual = ia_pop_amp(
        amps=[2.0, -1.0],
        fracs=[red_frac, blue_frac],
    )

    np.testing.assert_allclose(actual, -0.1)


@pytest.mark.parametrize("family", ["la", "nla"])
def test_lf_weighted_spectra(family: str) -> None:
    """Tests that LF-weighted amplitudes propagate into GI and II."""
    average = lf_weighted_average(
        Z,
        RED_LF,
        m_bright=M_BRIGHT,
        m_faint=M_FAINT,
        weight=broken_alignment_weight,
    )

    red_frac = red_fraction(
        Z,
        RED_LF,
        TOTAL_LF,
        m_bright=M_BRIGHT,
        m_faint=M_FAINT,
    )

    amplitude = ia_amp(
        f"{family}_lumfunc",
        z=Z,
        a_ia=2.0,
        red_frac=red_frac,
        luminosity_weighted_average=average,
    )

    matter = np.ones((Z.size, 5))
    growth = 1.0 / (1.0 + Z)

    actual = alignment_pk(
        matter,
        growth,
        0.3,
        amplitude=amplitude,
    )

    expected = alignment_pk(
        matter,
        growth,
        0.3,
        amplitude=0.6 * average,
    )

    for name in ("matter_intrinsic", "intrinsic_intrinsic"):
        np.testing.assert_allclose(actual[name], expected[name])
