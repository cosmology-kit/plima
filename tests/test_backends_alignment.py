"""Tests for shared intrinsic alignment spectrum calculations."""

import numpy as np
import pytest
from numpy.typing import ArrayLike

from plima.backends.alignment import (
    alignment_power_spectra,
    resolve_alignment_model,
)
from plima.utils.constants import C1_RHO_CRITICAL
from plima.utils.validators import validate_grid


def test_validate_grid() -> None:
    """Tests that valid grids are returned without reordering."""
    k, z = validate_grid([0.01, 0.1, 1.0], [0.0, 0.5])

    np.testing.assert_array_equal(k, [0.01, 0.1, 1.0])
    np.testing.assert_array_equal(z, [0.0, 0.5])


@pytest.mark.parametrize(
    "values",
    [
        [],
        0.1,
        [[0.1, 0.2]],
        [0.2, 0.1],
        [0.1, 0.1],
        [0.1, np.nan],
        [0.1, np.inf],
        [-0.1, 0.2],
    ],
)
@pytest.mark.parametrize("axis", ["k", "z"])
def test_invalid_grid(values: ArrayLike, axis: str) -> None:
    """Tests that invalid coordinate grids are rejected."""
    grids = {"k": [0.1, 1.0], "z": [0.0, 1.0]}
    grids[axis] = values

    with pytest.raises(ValueError, match=axis):
        validate_grid(**grids)


def test_zero_wavenumber() -> None:
    """Tests that zero wavenumbers are rejected."""
    with pytest.raises(ValueError, match="k"):
        validate_grid([0.0, 1.0], [0.0, 1.0])


@pytest.mark.parametrize(
    "amplitude",
    [1.5, -1.5, 0.0, [1.0, 2.0, 3.0]],
)
def test_alignment_power_spectra(amplitude: ArrayLike) -> None:
    """Tests that numerical spectra reproduce the alignment equations."""
    matter = np.arange(1.0, 13.0).reshape(3, 4)
    growth = np.array([1.0, 0.8, 0.6])
    omega_m = 0.3

    spectra = alignment_power_spectra(
        matter, growth, omega_m, amplitude=amplitude
    )

    response = (-np.asarray(amplitude) * C1_RHO_CRITICAL * omega_m / growth)[
        :, None
    ]

    assert set(spectra) == {
        "matter_intrinsic",
        "intrinsic_intrinsic",
    }

    np.testing.assert_allclose(spectra["matter_intrinsic"], response * matter)
    np.testing.assert_allclose(
        spectra["intrinsic_intrinsic"], response**2 * matter
    )


@pytest.mark.parametrize(
    ("matter", "growth", "amplitude"),
    [
        (np.ones(4), [1.0, 0.8], 1.0),
        (np.ones((2, 4)), [1.0], 1.0),
        (np.ones((2, 4)), [[1.0, 0.8]], 1.0),
        (np.ones((2, 4)), [1.0, 0.0], 1.0),
        (np.ones((2, 4)), [1.0, -0.8], 1.0),
        (np.ones((2, 4)), [1.0, np.nan], 1.0),
        (-np.ones((2, 4)), [1.0, 0.8], 1.0),
        (np.full((2, 4), np.nan), [1.0, 0.8], 1.0),
        (np.empty((2, 0)), [1.0, 0.8], 1.0),
        (np.ones((2, 4)), [1.0, 0.8], [1.0, 2.0, 3.0]),
        (np.ones((2, 4)), [1.0, 0.8], np.inf),
    ],
)
def test_invalid_spectrum_inputs(
    matter: ArrayLike,
    growth: ArrayLike,
    amplitude: ArrayLike,
) -> None:
    """Tests that invalid numerical spectrum inputs are rejected."""
    with pytest.raises(ValueError):
        alignment_power_spectra(matter, growth, 0.3, amplitude=amplitude)


@pytest.mark.parametrize("family", ["la", "nla"])
@pytest.mark.parametrize("suffix", ["", "_z", "_m", "_lf"])
def test_resolve_alignment_model(family: str, suffix: str) -> None:
    """Tests that alignment models select the correct matter power."""
    z = np.linspace(0.0, 2.0, 5)
    amplitude = np.linspace(1.0, 2.0, z.size)

    nonlinear, actual = resolve_alignment_model(
        family + suffix, z, amplitude=amplitude
    )

    assert nonlinear == (family == "nla")
    np.testing.assert_array_equal(actual, amplitude)
