"""Tests for the public intrinsic alignment amplitude interface."""

import numpy as np
import pytest

from plima import ia_amp
from plima.models.model_registry import get_model


@pytest.mark.parametrize(
    ("model", "kwargs"),
    [
        ("nla", {"z": [0.0, 0.5, 1.0], "a_ia": 1.5}),
        (
            "nla_z",
            {"z": [0.0, 0.5, 1.0], "a_ia": 1.5, "b_ia": 0.5},
        ),
        (
            "nla_m",
            {
                "a_ia": 1.5,
                "red_frac": 0.3,
                "halo_mass": [1e12, 1e13, 1e14],
                "beta": 0.5,
            },
        ),
        (
            "nla_lumfunc",
            {
                "z": [0.0, 0.5, 1.0],
                "a_ia": 1.5,
                "luminosity_weighted_average": [0.5, 1.0, 1.5],
            },
        ),
    ],
)
def test_ia_amp(model: str, kwargs: dict) -> None:
    """Tests that the public interface evaluates registered amplitudes."""
    expected = get_model(model)(**kwargs)
    np.testing.assert_allclose(ia_amp(model, **kwargs), expected)


@pytest.mark.parametrize("model", ["ta", "tt", "tatt", "halo"])
def test_spectrum_model(model: str) -> None:
    """Tests that spectrum-based models are rejected."""
    with pytest.raises(ValueError, match="explicit power spectra"):
        ia_amp(model)


def test_unknown_model() -> None:
    """Tests that unknown models raise an error."""
    with pytest.raises(KeyError):
        ia_amp("unknown")


def test_missing_parameters() -> None:
    """Tests that missing required parameters raise an error."""
    with pytest.raises(TypeError):
        ia_amp("nla", z=[0.0, 1.0])


@pytest.mark.parametrize("family", ["la", "nla"])
@pytest.mark.parametrize(
    ("suffix", "params"),
    [
        ("", {"a_ia": 1.5}),
        ("_z", {"a_ia": 1.5, "b_ia": 0.8}),
        ("_z_powlaw", {"a_ia": 1.5, "eta": 2.0}),
        (
            "_lum",
            {
                "a_ia": 1.5,
                "luminosity_ratio": 2.0,
                "beta": 0.7,
                "eta": 1.2,
            },
        ),
        (
            "_lumfunc",
            {
                "a_ia": 1.5,
                "luminosity_weighted_average": [1.0, 1.5, 2.0],
                "red_frac": 0.6,
                "eta_low_z": 1.0,
                "eta_high_z": 2.0,
            },
        ),
    ],
)
def test_ia_amp_coordinates(
    family: str,
    suffix: str,
    params: dict,
) -> None:
    """Tests that redshift and scale factor give equivalent amplitudes."""
    z = np.array([0.2, 0.6, 1.2])
    a = 1.0 / (1.0 + z)
    model = family + suffix

    expected = ia_amp(model, z=z, **params)
    actual = ia_amp(model, a=a, **params)

    np.testing.assert_allclose(actual, expected, rtol=1e-12)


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
def test_ia_amp_invalid_coordinates(coords: dict[str, float]) -> None:
    """Tests that invalid coordinate specifications are rejected."""
    with pytest.raises(ValueError):
        ia_amp("nla", a_ia=1.5, **coords)
