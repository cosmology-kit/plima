"""Public intrinsic alignment power spectrum interface."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from plima.backends.alignment import (
    alignment_grid,
    alignment_power_spectra,
    resolve_alignment_model,
)
from plima.backends.camb import matter_inputs as camb_inputs
from plima.backends.ccl import (
    make_ccl_alignment_power_spectra,
    make_cosmology_calculator,
    to_pk2d,
)
from plima.backends.ccl_halo_model import make_ccl_halo_model_power_spectra
from plima.backends.classy import matter_inputs as class_inputs
from plima.backends.tatt import make_tatt_power_spectra
from plima.models.model_registry import get_model
from plima.utils.converters import redshift_to_scale_factor

__all__ = ["ia_power_spectra"]


def ia_power_spectra(
    cosmo: Any,
    model: str,
    *,
    k: ArrayLike,
    z: ArrayLike,
    backend: str = "ccl",
    **kwargs: Any,
) -> dict[str, Any]:
    """Evaluate intrinsic alignment power spectra.

    Args:
        cosmo: Cosmology or results object of the selected backend.
        model: Registered intrinsic alignment model name.
        k: Increasing wavenumbers in inverse Mpc.
        z: Increasing nonnegative redshifts.
        backend: Cosmological backend: ccl, camb, or class.
        **kwargs: Parameters of the selected model.

    Returns:
        Matter intrinsic and intrinsic intrinsic spectra in Mpc cubed.
        CCL returns Pk2D objects. CAMB and CLASS return arrays with
        shape (n_z, n_k). Additional spectra may be model dependent.

    Raises:
        KeyError: If the model is not registered.
        ValueError: If the grids or backend are invalid, or the model
            is unsupported by the selected backend.
        TypeError: If required model parameters are missing.
    """
    backend = backend.strip().lower()
    model = model.strip().lower()

    get_model(model)

    if backend not in ("ccl", "camb", "class"):
        raise ValueError(f"Unsupported backend {backend!r}.")

    k, z = alignment_grid(k, z)

    if backend == "ccl":
        if k.size < 4 or z.size < 4:
            raise ValueError("CCL requires at least four points per grid.")

    if model == "halo_model":
        if backend == "ccl":
            a = redshift_to_scale_factor(z[::-1])

            return make_ccl_halo_model_power_spectra(
                cosmo,
                k=k,
                a=a,
                **kwargs,
            )

        if k.size < 4 or z.size < 4:
            raise ValueError(
                "The halo model requires at least four "
                "wavenumbers and redshifts."
            )

        calculator_options = kwargs.pop("calculator_options", {})
        prescription = kwargs.get("prescription", "windowed")

        nonlinear = prescription == "windowed" or not kwargs.get(
            "use_linear_2h", True
        )

        calculator = make_cosmology_calculator(
            cosmo,
            backend=backend,
            k=k,
            z=z,
            nonlinear=nonlinear,
            **calculator_options,
        )

        a = redshift_to_scale_factor(z[::-1])

        spectra = make_ccl_halo_model_power_spectra(
            calculator,
            k=k,
            a=a,
            **kwargs,
        )

        return {
            name: np.asarray(power(k, a))[::-1]
            for name, power in spectra.items()
        }

    if model in ("ta", "tt", "tatt"):
        spectra = make_tatt_power_spectra(
            cosmo,
            k=k,
            z=z,
            backend=backend,
            model=model,
            **kwargs,
        )

        if backend == "ccl":
            return to_pk2d(spectra, k=k, z=z)

        return spectra

    options = {}
    if backend == "camb" and "growth_k" in kwargs:
        options["growth_k"] = kwargs.pop("growth_k")

    nonlinear, amplitude = resolve_alignment_model(model, z, **kwargs)

    if backend == "ccl":
        return make_ccl_alignment_power_spectra(
            cosmo,
            k=k,
            z=z,
            amplitude=amplitude,
            nonlinear=nonlinear,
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
