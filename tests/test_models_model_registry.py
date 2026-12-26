"""Tests for intrinsic alignment model registration."""

import pytest

from plima import (
    get_model,
    get_model_family,
    list_models,
    register_ia_model,
)
from plima.models import model_registry


def test_registered_models() -> None:
    """Tests that all built-in models are registered."""
    assert set(list_models()) == {
        "la",
        "nla",
        "la_z",
        "nla_z",
        "la_z_powlaw",
        "nla_z_powlaw",
        "la_m",
        "la_m_z",
        "la_pop",
        "nla_m",
        "nla_m_z",
        "nla_pop",
        "la_lumfunc",
        "nla_lumfunc",
        "la_lum",
        "nla_lum",
        "la_lum_broken",
        "nla_lum_broken",
        "ta",
        "tt",
        "tatt",
        "halo",
    }


def test_register_model(monkeypatch) -> None:
    """Tests that registration preserves the original function."""
    monkeypatch.setattr(model_registry, "MODEL_REGISTRY", {})

    @model_registry.register_ia_model("example")
    def model():
        return 1.0

    assert get_model("example") is model
    assert list_models() == ("example",)


def test_duplicate_model(monkeypatch) -> None:
    """Tests that duplicate model names are rejected."""
    monkeypatch.setattr(model_registry, "MODEL_REGISTRY", {})

    @model_registry.register_ia_model("example")
    def model():
        return 1.0

    with pytest.raises(ValueError, match="already registered"):
        model_registry.register_ia_model("example")(model)


def test_normalized_model_name() -> None:
    """Tests that model names are case insensitive."""
    assert get_model(" NLA ") is get_model("nla")


def test_unknown_model() -> None:
    """Tests that unknown models raise a helpful error."""
    with pytest.raises(KeyError, match="Unknown model"):
        get_model("unknown")


def test_shared_function_families() -> None:
    """Tests that model families belong to names rather than functions."""
    assert get_model("la") is get_model("nla")
    assert get_model_family("la") == "la"
    assert get_model_family("nla") == "nla"


def test_invalid_family() -> None:
    """Tests that unknown spectrum families are rejected."""
    with pytest.raises(ValueError, match="Unknown spectrum family"):
        register_ia_model("example", family="unknown")
