"""Tests for evolving halo mass alignment models."""

import numpy as np
import pytest

from plima import ia_amp, ia_mass_amp, ia_mass_z_amp
from plima.utils.constants import DEFAULT_PIVOT_HALO_MASS


def test_herle_pivot_amplitude() -> None:
    """Tests that the published pivot amplitudes are reproduced."""
    actual = ia_mass_z_amp(
        z=[0.0, 0.5, 1.0, 1.5],
        halo_mass=DEFAULT_PIVOT_HALO_MASS,
        alpha0=6.64,
        alpha1=12.69,
        alpha2=-2.18,
        beta0=0.88,
        beta1=-0.50,
        beta2=0.26,
    )

    np.testing.assert_allclose(actual, [6.64, 12.44, 17.15, 20.77])


def test_herle_mass_redshift_formula() -> None:
    """Tests that the published mass-redshift model is reproduced."""
    z = np.linspace(0.0, 1.5, 16)
    mass = np.geomspace(1e13, 3e14, 16)

    actual = ia_mass_z_amp(
        z,
        halo_mass=mass,
        alpha0=6.64,
        alpha1=12.69,
        alpha2=-2.18,
        beta0=0.88,
        beta1=-0.50,
        beta2=0.26,
    )

    expected = (6.64 + 12.69 * z - 2.18 * z**2) * (mass / 10**13.5) ** (
        0.88 - 0.50 * z + 0.26 * z**2
    )

    np.testing.assert_allclose(actual, expected, rtol=1e-12)


@pytest.mark.parametrize("alpha0", [-2.0, 0.0, 2.0])
@pytest.mark.parametrize("beta0", [-1.0, 0.0, 1.0])
def test_mass_z_constant_limit(
    alpha0: float,
    beta0: float,
) -> None:
    """Tests that zero evolution recovers the mass-only model."""
    z = np.linspace(0.0, 2.0, 8)
    mass = np.geomspace(1e13, 1e14, 8)
    red_frac = np.linspace(0.2, 1.0, 8)

    expected = ia_mass_amp(
        a_ia=alpha0,
        beta=beta0,
        halo_mass=mass,
        red_frac=red_frac,
    )

    actual = ia_mass_z_amp(
        z,
        alpha0=alpha0,
        beta0=beta0,
        halo_mass=mass,
        red_frac=red_frac,
    )

    np.testing.assert_allclose(actual, expected, rtol=1e-12)


@pytest.mark.parametrize("family", ["la", "nla"])
def test_mass_z_registration(family: str) -> None:
    """Tests that registered models support equivalent coordinates."""
    z = np.linspace(0.0, 1.5, 8)

    kwargs = {
        "halo_mass": np.geomspace(1e13, 1e14, 8),
        "alpha0": 1.5,
        "alpha1": 0.8,
        "alpha2": -0.1,
        "beta0": 0.7,
        "beta1": -0.2,
        "beta2": 0.1,
    }

    expected = ia_mass_z_amp(z=z, **kwargs)

    actual = ia_amp(
        family + "_m_z",
        a=1.0 / (1.0 + z),
        **kwargs,
    )

    np.testing.assert_allclose(actual, expected, rtol=1e-12)


@pytest.mark.parametrize(
    "name",
    ["alpha0", "alpha1", "alpha2", "beta0", "beta1", "beta2"],
)
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_mass_z_invalid_coefficients(
    name: str,
    value: float,
) -> None:
    """Tests that nonfinite evolution coefficients are rejected."""
    kwargs = {
        "z": 0.5,
        "halo_mass": DEFAULT_PIVOT_HALO_MASS,
        "alpha0": 1.5,
        "beta0": 0.7,
    }

    kwargs[name] = value

    with pytest.raises(ValueError, match=name):
        ia_mass_z_amp(**kwargs)


@pytest.mark.parametrize(
    "coords",
    [
        {},
        {"z": 0.5, "a": 0.5},
        {"z": -1.0},
        {"a": 0.0},
        {"a": np.nan},
    ],
)
def test_mass_z_invalid_coordinates(
    coords: dict[str, float],
) -> None:
    """Tests that invalid coordinate specifications are rejected."""
    with pytest.raises(ValueError):
        ia_mass_z_amp(
            halo_mass=DEFAULT_PIVOT_HALO_MASS,
            alpha0=1.5,
            beta0=0.7,
            **coords,
        )
