"""Tests for broken luminosity power-law alignment models."""

import numpy as np
import pytest

from plima import ia_amp, ia_lum_amp, ia_lum_broken_amp
from plima.utils.constants import DEFAULT_PIVOT_REDSHIFT


def test_broken_lum_formula() -> None:
    """Tests that both luminosity branches follow their power laws."""
    actual = ia_lum_broken_amp(
        DEFAULT_PIVOT_REDSHIFT,
        a_ia=2.0,
        luminosity_ratio=[0.25, 0.5, 1.0, 2.0, 4.0],
        beta_low=1.0,
        beta_high=2.0,
    )

    np.testing.assert_allclose(actual, [0.5, 1.0, 2.0, 8.0, 32.0])


def test_broken_lum_plateau() -> None:
    """Tests that a zero faint-end slope produces a plateau."""
    actual = ia_lum_broken_amp(
        DEFAULT_PIVOT_REDSHIFT,
        a_ia=2.0,
        luminosity_ratio=[0.1, 0.5, 1.0, 2.0],
        beta_low=0.0,
        beta_high=1.0,
    )

    np.testing.assert_allclose(actual, [2.0, 2.0, 2.0, 4.0])


@pytest.mark.parametrize("a_ia", [-2.0, 0.0, 2.0])
def test_broken_lum_continuity(a_ia: float) -> None:
    """Tests that the amplitude is continuous at the luminosity break."""
    actual = ia_lum_broken_amp(
        DEFAULT_PIVOT_REDSHIFT,
        a_ia=a_ia,
        luminosity_ratio=[1.0 - 1e-9, 1.0, 1.0 + 1e-9],
        beta_low=-0.5,
        beta_high=2.0,
    )

    np.testing.assert_allclose(actual, a_ia, rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("beta", [-2.0, 0.0, 1.0, 2.0])
def test_broken_lum_single_powerlaw_limit(beta: float) -> None:
    """Tests that equal slopes recover the single luminosity power law."""
    z = np.linspace(0.0, 2.0, 8)
    ratio = np.geomspace(0.1, 10.0, 8)

    kwargs = {
        "a_ia": 1.5,
        "luminosity_ratio": ratio,
        "eta": 1.2,
    }

    expected = ia_lum_amp(z, beta=beta, **kwargs)

    actual = ia_lum_broken_amp(z, beta_low=beta, beta_high=beta, **kwargs)

    np.testing.assert_allclose(actual, expected, rtol=1e-12)


def test_broken_lum_reference_invariance() -> None:
    """Tests that changing the reference luminosity preserves amplitudes."""
    ratio = np.geomspace(0.1, 10.0, 8)

    expected = ia_lum_broken_amp(
        0.5,
        a_ia=1.5,
        luminosity_ratio=ratio,
        break_ratio=2.0,
    )

    actual = ia_lum_broken_amp(
        0.5,
        a_ia=1.5,
        luminosity_ratio=3.0 * ratio,
        break_ratio=6.0,
    )

    np.testing.assert_allclose(actual, expected, rtol=1e-12)


@pytest.mark.parametrize("family", ["la", "nla"])
def test_broken_lum_registration(family: str) -> None:
    """Tests that registered models support equivalent coordinates."""
    z = np.linspace(0.0, 2.0, 8)

    kwargs = {
        "a_ia": 1.5,
        "luminosity_ratio": np.geomspace(0.1, 10.0, 8),
        "beta_low": 0.2,
        "beta_high": 1.2,
        "eta": 0.8,
    }

    expected = ia_lum_broken_amp(z, **kwargs)

    actual = ia_amp(
        f"{family}_lum_broken",
        a=1.0 / (1.0 + z),
        **kwargs,
    )

    np.testing.assert_allclose(actual, expected, rtol=1e-12)


@pytest.mark.parametrize(
    "name,value",
    [
        ("luminosity_ratio", 0.0),
        ("luminosity_ratio", -1.0),
        ("luminosity_ratio", np.nan),
        ("luminosity_ratio", np.inf),
        ("break_ratio", 0.0),
        ("break_ratio", -1.0),
        ("break_ratio", np.nan),
        ("break_ratio", np.inf),
        ("beta_low", np.nan),
        ("beta_high", np.inf),
        ("eta", np.nan),
        ("a_ia", np.inf),
        ("pivot_redshift", -1.0),
        ("z", -1.0),
    ],
)
def test_broken_lum_invalid_parameters(
    name: str,
    value: float,
) -> None:
    """Tests that invalid model parameters are rejected."""
    kwargs = {
        "z": 0.5,
        "a_ia": 1.5,
        "luminosity_ratio": 1.0,
    }
    kwargs[name] = value

    with pytest.raises(ValueError):
        ia_lum_broken_amp(**kwargs)


def test_broken_lum_coordinates() -> None:
    """Tests that equivalent coordinates give identical amplitudes."""
    z = np.linspace(0.0, 2.0, 8)

    kwargs = {
        "a_ia": 1.5,
        "luminosity_ratio": np.geomspace(0.1, 10.0, 8),
        "break_ratio": 1.5,
        "beta_low": 0.2,
        "beta_high": 1.2,
        "eta": 0.8,
    }

    expected = ia_lum_broken_amp(z=z, **kwargs)
    actual = ia_lum_broken_amp(a=1.0 / (1.0 + z), **kwargs)

    np.testing.assert_allclose(actual, expected, rtol=1e-12)


@pytest.mark.parametrize(
    "coords",
    [
        {},
        {"z": 0.5, "a": 0.5},
        {"a": 0.0},
        {"a": np.nan},
    ],
)
def test_broken_lum_invalid_coordinates(
    coords: dict[str, float],
) -> None:
    """Tests that invalid coordinate specifications are rejected."""
    with pytest.raises(ValueError):
        ia_lum_broken_amp(
            a_ia=1.5,
            luminosity_ratio=1.0,
            **coords,
        )
