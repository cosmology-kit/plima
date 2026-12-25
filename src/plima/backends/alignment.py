"""Shared array calculations for intrinsic alignment spectra."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from plima.models.alignment import alignment_response, ia_amplitude
from plima.utils.types import FloatArray
from plima.utils.validators import (
    as_finite_float_array,
    validate_non_negative,
    validate_positive,
)

__all__ = [
    "alignment_grid",
    "alignment_power_spectra",
    "resolve_alignment_model",
]


def alignment_grid(
    k: ArrayLike,
    z: ArrayLike,
) -> tuple[FloatArray, FloatArray]:
    """Validate wavenumber and redshift grids.

    Args:
        k: Wavenumbers in inverse Mpc.
        z: Redshifts.

    Returns:
        Increasing wavenumber and redshift arrays.
    """
    k = as_finite_float_array(k, name="k")
    z = as_finite_float_array(z, name="z")

    validate_positive(k, name="k")
    validate_non_negative(z, name="z")

    for name, values in (("k", k), ("z", z)):
        if (
            values.ndim != 1
            or values.size == 0
            or np.any(np.diff(values) <= 0)
        ):
            raise ValueError(
                f"{name} must be a nonempty increasing one-dimensional grid."
            )

    return k, z


def alignment_power_spectra(
    matter_power: ArrayLike,
    growth_factor: ArrayLike,
    omega_m: float,
    *,
    amplitude: ArrayLike | float,
) -> dict[str, FloatArray]:
    """Return intrinsic alignment spectra from numerical inputs.

    Args:
        matter_power: Matter power in Mpc cubed, with shape (n_z, n_k).
        growth_factor: Normalized growth factor with shape (n_z,).
        omega_m: Present day matter density fraction.
        amplitude: Scalar or redshift dependent alignment amplitude.

    Returns:
        Matter intrinsic and intrinsic intrinsic power spectrum arrays.
    """
    matter_power = as_finite_float_array(matter_power, name="matter_power")
    growth_factor = as_finite_float_array(growth_factor, name="growth_factor")
    amplitude = as_finite_float_array(amplitude, name="amplitude")

    validate_non_negative(matter_power, name="matter_power")

    if (
        matter_power.ndim != 2
        or growth_factor.ndim != 1
        or matter_power.shape[0] != growth_factor.size
        or matter_power.size == 0
    ):
        raise ValueError(
            "Expected matter_power with shape (n_z, n_k) "
            "and growth_factor with shape (n_z,)."
        )

    amplitude = np.broadcast_to(amplitude, growth_factor.shape)

    response = alignment_response(
        growth_factor,
        omega_m,
        amplitude=amplitude,
    )[:, None]

    return {
        "matter_intrinsic": response * matter_power,
        "intrinsic_intrinsic": response**2 * matter_power,
    }


def resolve_alignment_model(
    model: str,
    z: FloatArray,
    *,
    amplitude: ArrayLike | float | None = None,
    **kwargs: Any,
) -> tuple[bool, FloatArray]:
    """Resolve the matter power prescription and alignment amplitude.

    Args:
        model: Registered LA or NLA model name.
        z: Redshift grid.
        amplitude: Optional explicit alignment amplitude.
        **kwargs: Physical amplitude model parameters.

    Returns:
        Nonlinear matter power flag and alignment amplitude.
    """
    model = model.strip().lower()

    if model not in (
        "la",
        "la_z",
        "la_m",
        "la_lf",
        "nla",
        "nla_z",
        "nla_m",
        "nla_lf",
    ):
        raise ValueError(f"Unsupported alignment model {model!r}.")

    if amplitude is None:
        if not model.endswith("_m"):
            kwargs["z"] = z

        amplitude = ia_amplitude(model, **kwargs)
    elif kwargs:
        raise TypeError(
            "Supply either amplitude or physical parameters, not both."
        )

    amplitude = as_finite_float_array(amplitude, name="amplitude")

    return model.startswith("nla"), np.broadcast_to(amplitude, z.shape)
