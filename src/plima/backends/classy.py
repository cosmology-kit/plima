"""CLASS power spectra for linear and nonlinear intrinsic alignments."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

from plima.backends.alignment import (
    alignment_grid,
    alignment_power_spectra,
    resolve_alignment_model,
)
from plima.utils.types import FloatArray

if TYPE_CHECKING:
    from classy import Class

__all__ = [
    "ia_power_spectra",
]


def ia_power_spectra(
    cosmo: Class,
    model: str,
    *,
    k: ArrayLike,
    z: ArrayLike,
    amplitude: ArrayLike | float | None = None,
    **kwargs: Any,
) -> dict[str, FloatArray]:
    """Return intrinsic alignment spectra using CLASS results.

    Args:
        cosmo: Computed CLASS cosmology with matter power available.
        model: Registered LA or NLA model name.
        k: Wavenumbers in inverse Mpc.
        z: Redshifts.
        amplitude: Optional explicit alignment amplitude.
        **kwargs: Physical amplitude model parameters.

    Returns:
        Intrinsic alignment spectra in Mpc cubed with shape (n_z, n_k).
    """
    k, z = alignment_grid(k, z)

    nonlinear, amplitude = resolve_alignment_model(
        model, z, amplitude=amplitude, **kwargs
    )

    growth = np.array([
        cosmo.scale_independent_growth_factor(float(zz))
        for zz in z
    ])

    k_grid = np.broadcast_to(k, (z.size, k.size)).copy()

    matter_power = cosmo.get_pk_all(
        k_grid,
        z,
        pk_output="non_linear" if nonlinear else "linear",
        interpolation="accurate",
    )

    return alignment_power_spectra(
        matter_power,
        growth,
        cosmo.Omega_m(),
        amplitude=amplitude,
    )
