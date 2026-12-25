"""CLASS power spectra for linear and nonlinear intrinsic alignments."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from plima.utils.types import FloatArray

if TYPE_CHECKING:
    from classy import Class

__all__ = [
    "matter_inputs",
]


def matter_inputs(
    cosmo: Class,
    *,
    k: ArrayLike,
    z: ArrayLike,
    nonlinear: bool,
) -> tuple[FloatArray, FloatArray, float]:
    """Extract cosmological inputs from CLASS.

    Args:
        cosmo: Computed CLASS cosmology.
        k: Validated wavenumbers in inverse Mpc.
        z: Validated redshifts.
        nonlinear: Whether to use nonlinear matter power.

    Returns:
        Matter power in Mpc cubed, normalized growth factor, and
        present day matter density fraction.
    """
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

    return matter_power, growth, cosmo.Omega_m()
