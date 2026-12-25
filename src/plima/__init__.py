"""Python Library for Intrinsic Alignment Models and Amplitudes."""

from plima.backends.alignment import alignment_power_spectra
from plima.backends.builder import ia_power_spectra
from plima.models.alignment import (
    alignment_response,
    ia_amplitude,
    red_fraction_from_lumfunc,
)
from plima.models.model_registry import (
    get_model,
    get_model_family,
    list_models,
    register_ia_model,
)

__all__ = [
    "alignment_power_spectra",
    "alignment_response",
    "get_model",
    "get_model_family",
    "ia_amplitude",
    "ia_power_spectra",
    "list_models",
    "red_fraction_from_lumfunc",
    "register_ia_model",
]
