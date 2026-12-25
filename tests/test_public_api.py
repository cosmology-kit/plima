"""Tests for the public PLIMA interface."""

import pytest

import plima


@pytest.mark.parametrize("name", plima.__all__)
def test_public_function(name: str) -> None:
    """Tests that exported public functions are callable."""
    assert callable(getattr(plima, name))


def test_builtin_models_registered() -> None:
    """Tests that importing PLIMA registers all built-in models."""
    expected = {
        "halo_model": "halo_model",
        "la": "la",
        "la_lf": "la",
        "la_luminosity": "la",
        "la_m": "la",
        "la_z": "la",
        "la_z_powerlaw": "la",
        "nla": "nla",
        "nla_lf": "nla",
        "nla_luminosity": "nla",
        "nla_m": "nla",
        "nla_z": "nla",
        "nla_z_powerlaw": "nla",
        "ta": "tatt",
        "tatt": "tatt",
        "tt": "tatt",
    }

    assert expected.keys() <= set(plima.list_models())

    for name, family in expected.items():
        assert plima.get_model_family(name) == family
        assert callable(plima.get_model(name))


def test_core_public_api() -> None:
    """Tests that essential scientific functions remain public."""
    expected = {
        "ia_power_spectra",
        "ia_amplitude",
        "register_ia_model",
        "get_model",
        "get_model_family",
        "list_models",
        "alignment_amplitude",
        "alignment_z_amplitude",
        "alignment_z_powerlaw_amplitude",
        "alignment_mass_amplitude",
        "alignment_lf_amplitude",
        "alignment_luminosity_amplitude",
        "alignment_response",
        "alignment_power_spectra",
        "red_fraction_from_lumfunc",
        "ta_amplitudes",
        "tt_amplitudes",
        "tatt_amplitudes",
        "tatt_normalized_coefficients",
        "halo_model_ia_parameters",
        "halo_model_power_components",
        "halo_model_windowed_power_spectra",
        "make_ccl_ia_only_wl_tracer",
    }

    assert expected <= set(plima.__all__)
