"""CCL power spectra for linear and nonlinear intrinsic alignments."""

from __future__ import annotations

import numpy as np
import pyccl as ccl
from numpy.typing import ArrayLike

from plima.backends.alignment import alignment_power_spectra
from plima.utils.validators import as_finite_float_array

__all__ = [
    "make_ccl_alignment_power_spectra",
]


def make_ccl_alignment_power_spectra(
    cosmo: ccl.Cosmology,
    z: ArrayLike,
    *,
    amplitude: ArrayLike | float,
    nonlinear: bool = True,
) -> dict[str, ccl.Pk2D]:
    """Return intrinsic alignment power spectra as CCL objects.

    Args:
        cosmo: CCL cosmology.
        z: Increasing redshift grid.
        amplitude: Scalar or redshift dependent alignment amplitude.
        nonlinear: Whether to use nonlinear matter power.

    Returns:
        Matter intrinsic and intrinsic intrinsic CCL power spectra.
    """
    z = as_finite_float_array(z, name="z")
    amplitude = as_finite_float_array(amplitude, name="amplitude")

    if z.ndim != 1 or z.size < 2 or np.any(z < 0) or np.any(np.diff(z) <= 0):
        raise ValueError("z must be a strictly increasing redshift grid.")

    amplitude = np.broadcast_to(amplitude, z.shape)

    matter_power = (
        cosmo.get_nonlin_power() if nonlinear else cosmo.get_linear_power()
    )

    a, lk, _ = matter_power.get_spline_arrays()
    a = np.union1d(a, 1.0 / (1.0 + z))

    spectra = alignment_power_spectra(
        matter_power(np.exp(lk), a),
        cosmo.growth_factor(a),
        cosmo["Omega_m"],
        amplitude=np.interp(1.0 / a - 1.0, z, amplitude),
    )

    return {
        name: ccl.Pk2D(
            a_arr=a,
            lk_arr=lk,
            pk_arr=power,
            is_logp=False,
        )
        for name, power in spectra.items()
    }
