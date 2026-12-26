"""Tests for cosmological coordinate conventions."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from plima import (
    halo_params,
    ta_amps,
    tatt_amps,
    tatt_coeffs,
    tt_amps,
)
from plima.utils.converters import redshift_to_scale_factor


@pytest.mark.parametrize(
    ("function", "params"),
    [
        (ta_amps, {"a1": 1.5, "eta1": 1.2}),
        (tt_amps, {"a2": 0.8, "eta2": -0.5}),
        (
            tatt_amps,
            {
                "a1": 1.5,
                "a2": 0.8,
                "a1delta": 0.4,
                "eta1": 1.2,
                "eta2": -0.5,
                "eta1delta": 0.7,
            },
        ),
        (
            tatt_coeffs,
            {
                "growth_factor": [0.9, 0.7, 0.5],
                "omega_m": 0.3,
                "a1": 1.5,
                "a2": 0.8,
                "a1delta": 0.4,
                "eta1": 1.2,
            },
        ),
        (
            halo_params,
            {
                "a_ia": 1.5,
                "eta_ia": 1.2,
                "a1h": 0.002,
                "eta_1h": -0.5,
            },
        ),
    ],
)
def test_model_coordinates(
    function: Callable[..., Any],
    params: dict[str, Any],
) -> None:
    """Tests that physical models give equivalent results for z and a."""
    z = np.array([0.2, 0.6, 1.2])
    a = redshift_to_scale_factor(z)

    expected = function(z=z, **params)
    actual = function(a=a, **params)

    assert actual.keys() == expected.keys()

    for name in expected:
        np.testing.assert_allclose(
            actual[name],
            expected[name],
            rtol=1e-12,
        )


@pytest.mark.parametrize(
    "function",
    [ta_amps, tt_amps, tatt_amps, halo_params],
)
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
def test_model_invalid_coordinates(
    function: Callable[..., Any],
    coords: dict[str, float],
) -> None:
    """Tests that invalid model coordinate specifications are rejected."""
    with pytest.raises(ValueError):
        function(**coords)
