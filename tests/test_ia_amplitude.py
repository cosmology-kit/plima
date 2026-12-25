"""Tests for the public intrinsic alignment amplitude interface."""

import numpy as np
import pytest

from plima import ia_amplitude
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
                "red_fraction": 0.3,
                "halo_mass": [1e12, 1e13, 1e14],
                "beta": 0.5,
            },
        ),
        (
            "nla_lf",
            {
                "z": [0.0, 0.5, 1.0],
                "a_ia": 1.5,
                "luminosity_weighted_average": [0.5, 1.0, 1.5],
            },
        ),
    ],
)
def test_ia_amplitude(model: str, kwargs: dict) -> None:
    """Tests that the public interface evaluates registered amplitudes."""
    expected = get_model(model)(**kwargs)
    np.testing.assert_allclose(ia_amplitude(model, **kwargs), expected)


@pytest.mark.parametrize("model", ["ta", "tt", "tatt", "halo_model"])
def test_spectrum_model(model: str) -> None:
    """Tests that spectrum-based models are rejected."""
    with pytest.raises(ValueError, match="explicit power spectra"):
        ia_amplitude(model)


def test_unknown_model() -> None:
    """Tests that unknown models raise an error."""
    with pytest.raises(KeyError):
        ia_amplitude("unknown")


def test_missing_parameters() -> None:
    """Tests that missing required parameters raise an error."""
    with pytest.raises(TypeError):
        ia_amplitude("nla", z=[0.0, 1.0])
