"""Public intrinsic alignment power spectrum interface."""

from __future__ import annotations

from typing import Any

from plima.backends.alignment import resolve_alignment_model
from plima.backends.camb import ia_power_spectra as camb_spectra
from plima.backends.ccl import make_ccl_alignment_power_spectra
from plima.backends.ccl_halo_model import make_ccl_halo_model_power_spectra
from plima.backends.ccl_tatt import make_ccl_tatt_power_spectra
from plima.backends.classy import ia_power_spectra as class_spectra
from plima.models.model_registry import get_model
from plima.utils.validators import as_finite_float_array

__all__ = [
    "ia_power_spectra",
]


def ia_power_spectra(
    cosmo: Any,
    model: str,
    *,
    backend: str = "ccl",
    **kwargs: Any,
) -> dict[str, Any]:
    """Evaluate intrinsic alignment power spectra.

    Args:
        cosmo: Cosmology or results object of the selected backend.
        model: Registered intrinsic alignment model name.
        backend: Cosmological backend: ccl, camb, or class.
        **kwargs: Parameters of the selected model.

    Returns:
        Intrinsic alignment spectra as CCL objects or NumPy arrays.

    Raises:
        KeyError: If the model is not registered.
        ValueError: If the backend or model combination is unsupported.
    """
    backend = backend.strip().lower()
    model = model.strip().lower()

    get_model(model)

    if backend == "camb":
        return camb_spectra(cosmo, model, **kwargs)

    if backend == "class":
        return class_spectra(cosmo, model, **kwargs)

    if backend != "ccl":
        raise ValueError(f"Unsupported backend {backend!r}.")

    if model == "tatt":
        return make_ccl_tatt_power_spectra(cosmo, **kwargs)

    if model == "halo_model":
        return make_ccl_halo_model_power_spectra(cosmo, **kwargs)

    if "z" not in kwargs:
        raise TypeError("Missing required parameter: z.")

    z = as_finite_float_array(kwargs.pop("z"), name="z")

    nonlinear, amplitude = resolve_alignment_model(
        model, z, **kwargs
    )

    return make_ccl_alignment_power_spectra(
        cosmo,
        z,
        amplitude=amplitude,
        nonlinear=nonlinear,
    )
