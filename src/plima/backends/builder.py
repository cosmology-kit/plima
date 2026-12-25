"""Public intrinsic alignment power spectrum interface."""

from __future__ import annotations

from typing import Any

from plima.backends.alignment import (
    alignment_grid,
    alignment_power_spectra,
    resolve_alignment_model,
)
from plima.backends.camb import matter_inputs as camb_inputs
from plima.backends.classy import matter_inputs as class_inputs
from plima.models.model_registry import get_model
from plima.utils.validators import as_finite_float_array

__all__ = ["ia_power_spectra"]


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
        TypeError: If required parameters are missing.
    """
    backend = backend.strip().lower()
    model = model.strip().lower()

    get_model(model)

    if backend not in ("ccl", "camb", "class"):
        raise ValueError(f"Unsupported backend {backend!r}.")

    if model in ("tatt", "halo_model"):
        if backend != "ccl":
            raise ValueError(f"{model!r} currently requires CCL.")

        # CCL is an optional dependency.
        if model == "tatt":
            from plima.backends.ccl_tatt import (  # noqa: PLC0415
                make_ccl_tatt_power_spectra,
            )

            return make_ccl_tatt_power_spectra(cosmo, **kwargs)

        from plima.backends.ccl_halo_model import (  # noqa: PLC0415
            make_ccl_halo_model_power_spectra,
        )

        return make_ccl_halo_model_power_spectra(cosmo, **kwargs)

    if "z" not in kwargs:
        raise TypeError("Missing required parameter: z.")

    z = as_finite_float_array(kwargs.pop("z"), name="z")

    if backend == "ccl":
        from plima.backends.ccl import (  # noqa: PLC0415
            make_ccl_alignment_power_spectra,
        )

        nonlinear, amplitude = resolve_alignment_model(
            model, z, **kwargs
        )

        return make_ccl_alignment_power_spectra(
            cosmo,
            z,
            amplitude=amplitude,
            nonlinear=nonlinear,
        )

    if "k" not in kwargs:
        raise TypeError("Missing required parameter: k.")

    k, z = alignment_grid(kwargs.pop("k"), z)

    options = {}
    if backend == "camb" and "growth_k" in kwargs:
        options["growth_k"] = kwargs.pop("growth_k")

    nonlinear, amplitude = resolve_alignment_model(
        model, z, **kwargs
    )

    inputs = camb_inputs if backend == "camb" else class_inputs

    matter_power, growth, omega_m = inputs(
        cosmo,
        k=k,
        z=z,
        nonlinear=nonlinear,
        **options,
    )

    return alignment_power_spectra(
        matter_power,
        growth,
        omega_m,
        amplitude=amplitude,
    )
