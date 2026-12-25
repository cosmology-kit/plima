"""CCL power spectra for linear and nonlinear intrinsic alignments."""

from __future__ import annotations

import numpy as np
import pyccl as ccl
from numpy.typing import ArrayLike

from plima.backends.alignment import (
    alignment_grid,
    alignment_power_spectra,
)
from plima.utils.converters import redshift_to_scale_factor

__all__ = [
    "make_ccl_alignment_power_spectra",
]


def make_ccl_alignment_power_spectra(
    cosmo: ccl.Cosmology,
    *,
    k: ArrayLike,
    z: ArrayLike,
    amplitude: ArrayLike | float,
    nonlinear: bool = True,
) -> dict[str, ccl.Pk2D]:
    """Return intrinsic alignment power spectra as CCL objects.

    Args:
        cosmo: CCL cosmology.
        k: Increasing wavenumbers in inverse Mpc.
        z: Increasing redshift grid.
        amplitude: Scalar or redshift dependent alignment amplitude.
        nonlinear: Whether to use nonlinear matter power.

    Returns:
        Matter intrinsic and intrinsic intrinsic CCL power spectra.

    Raises:
        ValueError: If the grids or amplitudes are invalid.
    """
    k, z = alignment_grid(k, z)

    if k.size < 4 or z.size < 4:
        raise ValueError("CCL requires at least four points per grid.")

    a = redshift_to_scale_factor(z[::-1])
    amplitude = np.broadcast_to(amplitude, z.shape)[::-1]

    matter_power = (
        cosmo.get_nonlin_power() if nonlinear else cosmo.get_linear_power()
    )

    spectra = alignment_power_spectra(
        matter_power(k, a),
        cosmo.growth_factor(a),
        cosmo["Omega_m"],
        amplitude=amplitude,
    )

    return {
        name: ccl.Pk2D(
            a_arr=a,
            lk_arr=np.log(k),
            pk_arr=power,
            is_logp=False,
        )
        for name, power in spectra.items()
    }
