"""Tests for shared intrinsic alignment spectrum calculations."""

import numpy as np
import pytest
from numpy.typing import ArrayLike

from plima import register_ia_model
from plima.backends.alignment import (
    alignment_pk,
    resolve_alignment_model,
)
from plima.models import model_registry
from plima.utils.constants import C1_RHO_CRITICAL
from plima.utils.types import FloatArray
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
def test_alignment_pk(amplitude: ArrayLike) -> None:
    """Tests that numerical spectra reproduce the alignment equations."""
    matter = np.arange(1.0, 13.0).reshape(3, 4)
    growth = np.array([1.0, 0.8, 0.6])
    omega_m = 0.3

    spectra = alignment_pk(matter, growth, omega_m, amplitude=amplitude)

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
        alignment_pk(matter, growth, 0.3, amplitude=amplitude)


@pytest.mark.parametrize("family", ["la", "nla"])
@pytest.mark.parametrize(
    "suffix",
    [
        "",
        "_z",
        "_m",
        "_m_z",
        "_lumfunc",
        "_z_powlaw",
        "_lum",
        "_lum_broken",
        "_pop",
    ],
)
def test_resolve_alignment_model(family: str, suffix: str) -> None:
    """Tests that alignment models select the correct matter power."""
    z = np.linspace(0.0, 2.0, 5)
    amplitude = np.linspace(1.0, 2.0, z.size)

    nonlinear, actual = resolve_alignment_model(
        family + suffix, z, amplitude=amplitude
    )

    assert nonlinear == (family == "nla")
    np.testing.assert_array_equal(actual, amplitude)


@pytest.mark.parametrize("family", ["la", "nla"])
@pytest.mark.parametrize("with_redshift", [True, False])
def test_custom_alignment_model(
    monkeypatch: pytest.MonkeyPatch,
    family: str,
    with_redshift: bool,
) -> None:
    """Tests that new models resolve without hardcoded names."""
    monkeypatch.setattr(model_registry, "MODEL_REGISTRY", {})

    if with_redshift:

        @register_ia_model("custom", family=family)
        def model(z: ArrayLike, *, a_ia: float) -> FloatArray:
            return np.full_like(z, a_ia)
    else:

        @register_ia_model("custom", family=family)
        def model(*, a_ia: float) -> float:
            return a_ia

    z = np.array([0.0, 0.5, 1.0])
    nonlinear, amplitude = resolve_alignment_model("custom", z, a_ia=2.0)

    assert nonlinear == (family == "nla")
    np.testing.assert_array_equal(amplitude, [2.0, 2.0, 2.0])


@pytest.mark.parametrize("family", ["la", "nla"])
def test_resolve_alignment_z_powlaw(family: str) -> None:
    """Tests that redshift power law models resolve physical inputs."""
    z = np.linspace(0.0, 2.0, 5)

    nonlinear, amplitude = resolve_alignment_model(
        family + "_z_powlaw",
        z,
        a_ia=1.5,
        eta=2.0,
        pivot_redshift=0.5,
    )

    assert nonlinear == (family == "nla")
    np.testing.assert_allclose(amplitude, 1.5 * ((1.0 + z) / 1.5) ** 2)


@pytest.mark.parametrize("family", ["la", "nla"])
def test_resolve_alignment_lum(family: str) -> None:
    """Tests that luminosity models resolve physical inputs."""
    z = np.array([0.0, 0.62, 1.0])
    ratio = np.array([0.5, 1.0, 2.0])

    nonlinear, amplitude = resolve_alignment_model(
        family + "_lum",
        z,
        a_ia=1.5,
        luminosity_ratio=ratio,
        beta=2.0,
        eta=1.0,
    )

    assert nonlinear == (family == "nla")

    np.testing.assert_allclose(amplitude, 1.5 * ratio**2 * (1.0 + z) / 1.62)


@pytest.mark.parametrize("family", ["la", "nla"])
def test_resolve_alignment_lum_broken(family: str) -> None:
    """Tests that broken luminosity models resolve physical inputs."""
    z = np.array([0.0, 0.62, 1.0])
    ratio = np.array([0.5, 1.0, 2.0])

    nonlinear, amplitude = resolve_alignment_model(
        family + "_lum_broken",
        z,
        a_ia=1.5,
        luminosity_ratio=ratio,
        beta_low=0.0,
        beta_high=2.0,
        eta=1.0,
    )

    expected = 1.5 * np.array([1.0, 1.0, 4.0]) * (1.0 + z) / 1.62

    assert nonlinear == (family == "nla")
    np.testing.assert_allclose(amplitude, expected)


@pytest.mark.parametrize("family", ["la", "nla"])
def test_resolve_alignment_mass_z(family: str) -> None:
    """Tests that evolving mass models resolve physical inputs."""
    z = np.array([0.0, 0.5, 1.0])
    ratio = np.array([0.5, 1.0, 2.0])

    nonlinear, amplitude = resolve_alignment_model(
        family + "_m_z",
        z,
        halo_mass=10**13.5 * ratio,
        alpha0=1.5,
        alpha1=0.8,
        beta0=0.7,
        beta1=-0.2,
    )

    expected = (1.5 + 0.8 * z) * ratio ** (0.7 - 0.2 * z)

    assert nonlinear == (family == "nla")
    np.testing.assert_allclose(amplitude, expected)
