"""Tests for the unified CCL intrinsic alignment backend."""

from typing import Any

import numpy as np
import pyccl as ccl
import pytest

from plima.backends.ccl.builder import build_ccl_ia_model
from plima.models.model_registry import list_model_aliases


@pytest.fixture(scope="module")
def cosmo() -> ccl.Cosmology:
    """Return a cosmology with nonlinear matter power."""
    return ccl.CosmologyVanillaLCDM(
        transfer_function="bbks",
        matter_power_spectrum="halofit",
    )


@pytest.mark.parametrize(
    ("canonical", "name"),
    [
        (canonical, name)
        for canonical, aliases in list_model_aliases().items()
        for name in (canonical, *aliases)
    ],
)
def test_registered_model(
    cosmo: ccl.Cosmology, canonical: str, name: str
) -> None:
    """Tests that registered IA models return valid CCL power spectra."""
    z = np.linspace(0, 3, 32)
    k = np.geomspace(1e-4, 1e2, 128)
    a = 1 / (1 + z[::-1])

    constant = {"a_ia": 1.5}
    redshift = {"a_ia": 1.5, "b_ia": 1.1}
    luminosity = {
        "a_ia": 1.5,
        "luminosity_weighted_average": np.ones_like(z),
        "red_fraction": 0.3,
    }
    mass = {
        "a_ia": 1.5,
        "red_fraction": 0.3,
        "halo_mass": 1e13,
        "beta": 0.5,
    }

    inputs: dict[str, dict[str, Any]] = {
        "la": constant,
        "la_z": redshift,
        "la_lf": luminosity,
        "la_m": mass,
        "nla": constant,
        "nla_z": redshift,
        "nla_lf": luminosity,
        "nla_m": mass,
        "tatt": {"a1": 1.5, "a2": 0.5, "a1delta": 0.5},
        "halo_model": {"k": k, "a": a, "a_ia": 1.5},
    }

    result = build_ccl_ia_model(cosmo, name, z, **inputs[canonical])

    assert result["model_name"] == name
    assert result["canonical_model_name"] == canonical
    assert result["backend"] == "ccl"

    spectra = result["spectra"]

    assert {"matter_intrinsic", "intrinsic_intrinsic"} <= spectra.keys()

    for spectrum in spectra.values():
        assert isinstance(spectrum, ccl.Pk2D)
        assert np.all(np.isfinite(spectrum(k, a)))


def test_unknown_model(cosmo: ccl.Cosmology) -> None:
    """Tests that unknown IA models raise an error."""
    with pytest.raises(KeyError):
        build_ccl_ia_model(cosmo, "unknown", [0.0, 1.0])


def test_missing_parameters(cosmo: ccl.Cosmology) -> None:
    """Tests that missing required model parameters raise an error."""
    with pytest.raises(TypeError):
        build_ccl_ia_model(cosmo, "nla", [0.0, 1.0])


def test_unexpected_parameters(cosmo: ccl.Cosmology) -> None:
    """Tests that unexpected model parameters raise an error."""
    with pytest.raises(TypeError):
        build_ccl_ia_model(cosmo, "nla", [0.0, 1.0], a_ia=1.0, unknown=1.0)


def test_la_nla_power_prescriptions(cosmo: ccl.Cosmology) -> None:
    """Tests that LA and NLA use different matter power prescriptions."""
    z = np.linspace(0, 3, 100)
    k = np.geomspace(0.1, 10, 30)
    a = 0.8

    la = build_ccl_ia_model(cosmo, "la", z, a_ia=1.5)["spectra"]
    nla = build_ccl_ia_model(cosmo, "nla", z, a_ia=1.5)["spectra"]

    expected = cosmo.nonlin_matter_power(k, a) / cosmo.linear_matter_power(
        k, a
    )

    for name in ("matter_intrinsic", "intrinsic_intrinsic"):
        np.testing.assert_allclose(
            nla[name](k, a) / la[name](k, a),
            expected,
            rtol=1e-5,
        )
