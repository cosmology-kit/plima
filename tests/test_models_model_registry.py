"""Tests for intrinsic alignment model registration."""

import pytest

from plima import get_model, list_models
from plima.models import model_registry


def test_registered_models() -> None:
    """Tests that all built-in models are registered."""
    assert set(list_models()) == {
        "la",
        "nla",
        "la_z",
        "nla_z",
        "la_m",
        "nla_m",
        "la_lf",
        "nla_lf",
        "ta",
        "tt",
        "tatt",
        "halo_model",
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
