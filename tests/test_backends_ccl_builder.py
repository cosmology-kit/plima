"""Tests for the CCL intrinsic alignment power spectrum interface."""

import numpy as np
import pyccl as ccl
import pytest

from plima import ia_amp, ia_pk


@pytest.fixture(scope="module")
def cosmo() -> ccl.Cosmology:
    """Return a cosmology with nonlinear matter power."""
    return ccl.CosmologyVanillaLCDM(
        transfer_function="bbks",
        matter_power_spectrum="halofit",
    )


@pytest.mark.parametrize(
    "model",
    [
        "tatt",
        "halo",
    ],
)
def test_ia_pk(cosmo: ccl.Cosmology, model: str) -> None:
    """Tests that spectrum-based models return valid CCL power spectra."""
    z = np.linspace(0, 3, 32)
    k = np.geomspace(1e-4, 1e2, 128)
    a = 1 / (1 + z[::-1])

    if model == "tatt":
        spectra = ia_pk(cosmo, model, k=k, z=z, a1=1.5, a2=0.5, a1delta=0.5)
    else:
        spectra = ia_pk(cosmo, model, k=k, z=z, a_ia=1.5)

    assert set(spectra) == {
        "matter_intrinsic",
        "intrinsic_intrinsic",
    }

    for spectrum in spectra.values():
        assert isinstance(spectrum, ccl.Pk2D)
        assert np.all(np.isfinite(spectrum(k, a)))


def test_unknown_model(cosmo: ccl.Cosmology) -> None:
    """Tests that unknown models raise an error."""
    with pytest.raises(KeyError):
        ia_pk(
            cosmo,
            "unknown",
            k=np.geomspace(1e-3, 10, 32),
            z=np.linspace(0, 1, 16),
        )


@pytest.mark.parametrize(
    "model",
    [
        "la",
        "la_z",
        "la_m",
        "la_lumfunc",
        "nla",
        "nla_z",
        "nla_m",
        "nla_lumfunc",
    ],
)
def test_alignment_pk(
    cosmo: ccl.Cosmology,
    model: str,
) -> None:
    """Tests that alignment models return valid power spectra."""
    spectra = ia_pk(
        cosmo,
        model,
        k=np.geomspace(1e-4, 1e2, 128),
        z=np.linspace(0, 3, 32),
        amplitude=1.5,
    )

    assert set(spectra) == {
        "matter_intrinsic",
        "intrinsic_intrinsic",
    }

    for spectrum in spectra.values():
        assert isinstance(spectrum, ccl.Pk2D)
        assert np.all(np.isfinite(spectrum(0.1, 0.8)))


@pytest.mark.parametrize("model", ["la", "nla"])
def test_matter_power_override(
    cosmo: ccl.Cosmology,
    model: str,
) -> None:
    """Tests that the matter power prescription cannot be overridden."""
    with pytest.raises(TypeError):
        ia_pk(
            cosmo,
            model,
            k=np.geomspace(1e-3, 10, 32),
            z=np.linspace(0, 1, 16),
            amplitude=1.5,
            nonlinear=True,
        )


def test_missing_parameters(cosmo: ccl.Cosmology) -> None:
    """Tests that missing required parameters raise an error."""
    with pytest.raises(TypeError):
        ia_pk(cosmo, "tatt")


def test_unexpected_parameters(cosmo: ccl.Cosmology) -> None:
    """Tests that unexpected parameters raise an error."""
    with pytest.raises(TypeError):
        ia_pk(
            cosmo,
            "tatt",
            k=np.geomspace(1e-3, 10, 32),
            z=np.linspace(0, 1, 16),
            unknown=1,
        )


@pytest.mark.parametrize("model", ["la", "nla", "la_z", "nla_z"])
def test_physical_amplitude_parameters(
    cosmo: ccl.Cosmology,
    model: str,
) -> None:
    """Tests that physical parameters and explicit amplitudes agree."""
    z = np.linspace(0, 3, 100)
    k = np.geomspace(1e-3, 10, 100)

    kwargs = {"a_ia": 1.5}

    if model.endswith("_z"):
        kwargs["b_ia"] = 0.5

    amplitude = ia_amp(model, z=z, **kwargs)

    direct = ia_pk(cosmo, model, k=k, z=z, **kwargs)
    explicit = ia_pk(cosmo, model, k=k, z=z, amplitude=amplitude)

    for key in direct:
        np.testing.assert_allclose(
            direct[key](k, 0.8),
            explicit[key](k, 0.8),
        )


def test_la_nla_matter_power(cosmo: ccl.Cosmology) -> None:
    """Tests that LA and NLA use the correct matter power spectra."""
    z = np.linspace(0, 3, 100)
    k = np.geomspace(1e-3, 10, 100)
    a = 0.8

    la = ia_pk(cosmo, "la", k=k, z=z, a_ia=1.5)
    nla = ia_pk(cosmo, "nla", k=k, z=z, a_ia=1.5)

    expected = cosmo.get_nonlin_power()(k, a) / cosmo.get_linear_power()(k, a)

    for key in la:
        np.testing.assert_allclose(
            nla[key](k, a) / la[key](k, a),
            expected,
            rtol=1e-3,
        )


def test_conflicting_amplitude_parameters(
    cosmo: ccl.Cosmology,
) -> None:
    """Tests that conflicting amplitude inputs are rejected."""
    with pytest.raises(TypeError, match="not both"):
        ia_pk(
            cosmo,
            "nla",
            k=np.geomspace(1e-3, 10, 32),
            z=np.linspace(0, 1, 16),
            amplitude=1.5,
            a_ia=2.0,
        )


@pytest.mark.parametrize("family", ["la", "nla"])
@pytest.mark.parametrize("variant", ["m", "lumfunc"])
def test_extended_alignment_spectra(
    cosmo: ccl.Cosmology,
    family: str,
    variant: str,
) -> None:
    """Tests that mass and luminosity dependent spectra are consistent."""
    z = np.linspace(0, 3, 32)
    k = np.geomspace(1e-3, 10, 64)
    model = f"{family}_{variant}"

    if variant == "m":
        kwargs = {
            "a_ia": 1.5,
            "red_frac": np.linspace(0.2, 0.8, z.size),
            "halo_mass": np.geomspace(1e12, 1e14, z.size),
            "beta": 0.5,
        }
        amplitude = ia_amp(model, **kwargs)
    else:
        kwargs = {
            "a_ia": 1.5,
            "luminosity_weighted_average": np.linspace(0.5, 1.5, z.size),
        }
        amplitude = ia_amp(model, z=z, **kwargs)

    direct = ia_pk(cosmo, model, k=k, z=z, **kwargs)

    explicit = ia_pk(
        cosmo,
        model,
        k=k,
        z=z,
        amplitude=amplitude,
    )

    assert set(direct) == set(explicit)

    for key in direct:
        np.testing.assert_allclose(
            direct[key](k, 0.8),
            explicit[key](k, 0.8),
        )
