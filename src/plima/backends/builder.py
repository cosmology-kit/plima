"""Public intrinsic alignment power spectrum interface."""

from __future__ import annotations

from typing import Any

from numpy.typing import ArrayLike

from plima.backends import BACKENDS
from plima.backends.alignment import (
    alignment_pk,
    resolve_alignment_model,
)
from plima.backends.ccl import to_pk2d
from plima.backends.halo import make_halo_pk
from plima.backends.tatt import make_tatt_pk
from plima.models.model_registry import get_model_family
from plima.utils.converters import resolve_z
from plima.utils.validators import validate_grid

__all__ = ["ia_pk"]


def ia_pk(
    cosmo: Any,
    model: str,
    *,
    k: ArrayLike,
    z: ArrayLike | None = None,
    a: ArrayLike | None = None,
    backend: str = "ccl",
    **kwargs: Any,
) -> dict[str, Any]:
    """Evaluate intrinsic alignment power spectra.

    Supply exactly one of z or a. Coordinate-dependent parameters
    must follow the ordering of the supplied grid.

    Args:
        cosmo: Cosmology or results object of the selected backend.
        model: Registered intrinsic alignment model name.
        k: Increasing wavenumbers in inverse Mpc.
        z: Increasing nonnegative redshifts.
        a: Decreasing scale factors, supplied instead of z.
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

    family = get_model_family(model)

    if backend not in BACKENDS:
        raise ValueError(f"Unsupported backend {backend!r}.")

    k, z = validate_grid(k, resolve_z(z, a=a))

    if backend == "ccl":
        if k.size < 4 or z.size < 4:
            raise ValueError("CCL requires at least four points per grid.")

    if family == "halo":
        return make_halo_pk(
            cosmo,
            k=k,
            z=z,
            backend=backend,
            model=model,
            **kwargs,
        )

    if family == "tatt":
        spectra = make_tatt_pk(
            cosmo,
            k=k,
            z=z,
            backend=backend,
            model=model,
            **kwargs,
        )
    else:
        options = {}
        if backend == "camb" and "growth_k" in kwargs:
            options["growth_k"] = kwargs.pop("growth_k")

        nonlinear, amplitude = resolve_alignment_model(model, z, **kwargs)

        matter_power, growth, omega_m = BACKENDS[backend].matter_inputs(
            cosmo,
            k=k,
            z=z,
            nonlinear=nonlinear,
            **options,
        )

        spectra = alignment_pk(
            matter_power,
            growth,
            omega_m,
            amplitude=amplitude,
        )

    if backend == "ccl":
        return to_pk2d(spectra, k=k, z=z)

    return spectra
