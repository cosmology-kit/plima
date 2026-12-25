"""Python Library for Intrinsic Alignment Models and Amplitudes."""

from plima.backends.builder import ia_power_spectra
from plima.models.alignment import ia_amplitude
from plima.models.model_registry import get_model, list_models

__all__ = [
    "ia_amplitude",
    "ia_power_spectra",
    "get_model",
    "list_models",
]
