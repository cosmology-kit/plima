"""Python library for intrinsic alignment models and power spectra."""

from plima.backends.alignment import alignment_pk
from plima.backends.builder import ia_pk
from plima.backends.ccl import make_ccl_ia_tracer
from plima.backends.halo import (
    halo_pk_components,
    halo_windowed_pk,
)
from plima.models.alignment import (
    ia_amp,
    ia_const_amp,
    ia_lum_amp,
    ia_lum_broken_amp,
    ia_lumfunc_amp,
    ia_mass_amp,
    ia_mass_z_amp,
    ia_pop_amp,
    ia_response,
    ia_z_amp,
    ia_z_powlaw_amp,
    red_frac_from_lumfunc,
)
from plima.models.halo import halo_params
from plima.models.model_registry import (
    get_model,
    get_model_family,
    list_models,
    register_ia_model,
)
from plima.models.tatt import (
    ta_amps,
    tatt_amps,
    tatt_coeffs,
    tt_amps,
)

__all__ = [
    "alignment_pk",
    "get_model",
    "get_model_family",
    "halo_params",
    "halo_pk_components",
    "halo_windowed_pk",
    "ia_amp",
    "ia_const_amp",
    "ia_lum_amp",
    "ia_lum_broken_amp",
    "ia_lumfunc_amp",
    "ia_mass_amp",
    "ia_mass_z_amp",
    "ia_pk",
    "ia_pop_amp",
    "ia_response",
    "ia_z_amp",
    "ia_z_powlaw_amp",
    "list_models",
    "make_ccl_ia_tracer",
    "red_frac_from_lumfunc",
    "register_ia_model",
    "ta_amps",
    "tatt_amps",
    "tatt_coeffs",
    "tt_amps",
]
