"""Tests for population-dependent intrinsic alignment models."""

import numpy as np
import pytest
from numpy.typing import ArrayLike

from plima import alignment_pk, ia_amp, ia_pop_amp
from plima.backends.alignment import resolve_alignment_model


@pytest.mark.parametrize(
    "amps,fracs,expected",
    [
        ([2.0, -0.5], [0.7, 0.3], 1.25),
        ([2.0, 0.0], [0.7, 0.3], 1.4),
        ([2.0, -2.0], [0.5, 0.5], 0.0),
        ([2.0, -0.5], [1.0, 0.0], 2.0),
        ([2.0, -0.5], [0.0, 1.0], -0.5),
        ([3.0], [1.0], 3.0),
        ([1.0, 2.0, 3.0], [0.2, 0.3, 0.5], 2.3),
    ],
)
def test_pop_formula(
    amps: ArrayLike,
    fracs: ArrayLike,
    expected: float,
) -> None:
    """Tests that population mixing follows the weighted amplitude."""
    np.testing.assert_allclose(
        ia_pop_amp(amps=amps, fracs=fracs),
        expected,
    )


def test_pop_evolving() -> None:
    """Tests that amplitudes and fractions can evolve together."""
    actual = ia_pop_amp(
        amps=[[2.0, 3.0, 4.0], [-1.0, -2.0, -3.0]],
        fracs=[[0.8, 0.6, 0.4], [0.2, 0.4, 0.6]],
    )

    np.testing.assert_allclose(actual, [1.4, 1.0, -0.2])


def test_pop_constant_fracs() -> None:
    """Tests that constant fractions broadcast over redshift."""
    actual = ia_pop_amp(
        amps=[[2.0, 3.0, 4.0], [0.0, 0.0, 0.0]],
        fracs=[0.5, 0.5],
    )

    np.testing.assert_allclose(actual, [1.0, 1.5, 2.0])


def test_pop_constant_amps() -> None:
    """Tests that constant amplitudes broadcast over redshift."""
    actual = ia_pop_amp(
        amps=[2.0, 0.0],
        fracs=[[0.2, 0.5, 0.8], [0.8, 0.5, 0.2]],
    )

    np.testing.assert_allclose(actual, [0.4, 1.0, 1.6])


def test_pop_permutation_invariance() -> None:
    """Tests that population ordering does not affect the amplitude."""
    amps = np.array([1.0, 2.0, -3.0])
    fracs = np.array([0.2, 0.3, 0.5])

    expected = ia_pop_amp(amps=amps, fracs=fracs)
    actual = ia_pop_amp(amps=amps[::-1], fracs=fracs[::-1])

    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("family", ["la", "nla"])
def test_pop_registration(family: str) -> None:
    """Tests that population models resolve through the public API."""
    actual = ia_amp(
        family + "_pop",
        amps=[2.0, -0.5],
        fracs=[0.7, 0.3],
    )

    np.testing.assert_allclose(actual, 1.25)


@pytest.mark.parametrize("family", ["la", "nla"])
def test_pop_backend_resolution(family: str) -> None:
    """Tests that population models resolve the correct spectrum family."""
    z = np.array([0.0, 0.5, 1.0])

    nonlinear, actual = resolve_alignment_model(
        family + "_pop",
        z,
        amps=[2.0, 0.0],
        fracs=[[0.2, 0.5, 0.8], [0.8, 0.5, 0.2]],
    )

    assert nonlinear == (family == "nla")
    np.testing.assert_allclose(actual, [0.4, 1.0, 1.6])


def test_pop_spectra() -> None:
    """Tests that population mixing preserves coherent cross terms."""
    matter = np.ones((3, 4))
    growth = np.array([1.0, 0.8, 0.6])

    red = alignment_pk(matter, growth, 0.3, amplitude=2.0)
    blue = alignment_pk(matter, growth, 0.3, amplitude=-1.0)

    effective = ia_pop_amp(
        amps=[2.0, -1.0],
        fracs=[0.7, 0.3],
    )

    actual = alignment_pk(matter, growth, 0.3, amplitude=effective)

    expected_gi = (
        0.7 * red["matter_intrinsic"] + 0.3 * blue["matter_intrinsic"]
    )

    expected_ii = expected_gi**2 / matter

    np.testing.assert_allclose(actual["matter_intrinsic"], expected_gi)
    np.testing.assert_allclose(actual["intrinsic_intrinsic"], expected_ii)


@pytest.mark.parametrize(
    "amps,fracs",
    [
        ([], []),
        (2.0, 1.0),
        ([1.0, 2.0], [1.0]),
        ([1.0, 2.0], [-0.1, 1.1]),
        ([1.0, 2.0], [0.2, 0.3]),
        ([1.0, 2.0], [0.7, 0.7]),
        ([1.0, 2.0], [0.0, 0.0]),
        ([np.nan, 2.0], [0.5, 0.5]),
        ([np.inf, 2.0], [0.5, 0.5]),
        ([1.0, 2.0], [np.nan, 0.5]),
        ([1.0, 2.0], [np.inf, 0.5]),
        ([[[1.0]], [[2.0]]], [0.5, 0.5]),
        ([[1.0, 2.0], [3.0, 4.0]], [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]),
        ([1.0, 2.0], [[0.5, 0.2], [0.5, 0.3]]),
    ],
)
def test_pop_invalid_inputs(
    amps: ArrayLike,
    fracs: ArrayLike,
) -> None:
    """Tests that invalid population inputs are rejected."""
    with pytest.raises(ValueError):
        ia_pop_amp(amps=amps, fracs=fracs)
