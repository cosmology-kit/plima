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
        "halo": "halo",
        "la": "la",
        "la_lumfunc": "la",
        "la_lum": "la",
        "la_lum_broken": "la",
        "la_m": "la",
        "la_m_z": "la",
        "la_pop": "la",
        "la_z": "la",
        "la_z_powlaw": "la",
        "nla": "nla",
        "nla_lumfunc": "nla",
        "nla_lum": "nla",
        "nla_lum_broken": "nla",
        "nla_m": "nla",
        "nla_m_z": "nla",
        "nla_pop": "nla",
        "nla_z": "nla",
        "nla_z_powlaw": "nla",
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
        "ia_pk",
        "ia_amp",
        "register_ia_model",
        "get_model",
        "get_model_family",
        "list_models",
        "ia_const_amp",
        "ia_z_amp",
        "ia_z_powlaw_amp",
        "ia_mass_amp",
        "ia_mass_z_amp",
        "ia_pop_amp",
        "ia_lumfunc_amp",
        "ia_lum_amp",
        "ia_lum_broken_amp",
        "ia_response",
        "alignment_pk",
        "red_frac_from_lumfunc",
        "ta_amps",
        "tt_amps",
        "tatt_amps",
        "tatt_coeffs",
        "halo_params",
        "halo_pk_components",
        "halo_windowed_pk",
        "make_ccl_ia_tracer",
    }

    assert expected <= set(plima.__all__)
