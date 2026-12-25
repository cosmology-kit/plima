"""Python library for intrinsic alignment models and power spectra."""

from plima.backends.alignment import alignment_power_spectra
from plima.backends.builder import ia_power_spectra
from plima.backends.ccl import make_ccl_ia_only_wl_tracer
from plima.backends.halo_model import (
    halo_model_power_components,
    halo_model_windowed_power_spectra,
)
from plima.models.alignment import (
    alignment_amplitude,
    alignment_lf_amplitude,
    alignment_luminosity_amplitude,
    alignment_mass_amplitude,
    alignment_response,
    alignment_z_amplitude,
    alignment_z_powerlaw_amplitude,
    ia_amplitude,
    red_fraction_from_lumfunc,
)
from plima.models.halo_model import halo_model_ia_parameters
from plima.models.model_registry import (
    get_model,
    get_model_family,
    list_models,
    register_ia_model,
)
from plima.models.tatt import (
    ta_amplitudes,
    tatt_amplitudes,
    tatt_normalized_coefficients,
    tt_amplitudes,
)

__all__ = [
    "alignment_amplitude",
    "alignment_lf_amplitude",
    "alignment_luminosity_amplitude",
    "alignment_mass_amplitude",
    "alignment_power_spectra",
    "alignment_response",
    "alignment_z_amplitude",
    "alignment_z_powerlaw_amplitude",
    "get_model",
    "get_model_family",
    "halo_model_ia_parameters",
    "halo_model_power_components",
    "halo_model_windowed_power_spectra",
    "ia_amplitude",
    "ia_power_spectra",
    "list_models",
    "make_ccl_ia_only_wl_tracer",
    "red_fraction_from_lumfunc",
    "register_ia_model",
    "ta_amplitudes",
    "tatt_amplitudes",
    "tatt_normalized_coefficients",
    "tt_amplitudes",
]
