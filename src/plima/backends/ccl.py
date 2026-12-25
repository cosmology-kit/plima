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
from plima.utils.types import FloatArray

__all__ = [
    "make_ccl_alignment_power_spectra",
    "matter_inputs",
    "to_pk2d",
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

    matter_power, growth, omega_m = matter_inputs(
        cosmo, k=k, z=z, nonlinear=nonlinear
    )

    spectra = alignment_power_spectra(
        matter_power,
        growth,
        omega_m,
        amplitude=amplitude,
    )

    return to_pk2d(spectra, k=k, z=z)


def matter_inputs(
    cosmo: ccl.Cosmology,
    *,
    k: FloatArray,
    z: FloatArray,
    nonlinear: bool,
) -> tuple[FloatArray, FloatArray, float]:
    """Extract cosmological inputs from CCL.

    Args:
        cosmo: CCL cosmology.
        k: Validated wavenumbers in inverse Mpc.
        z: Validated increasing redshifts.
        nonlinear: Whether to use nonlinear matter power.

    Returns:
        Matter power in Mpc cubed, normalized growth factor, and
        present day matter density fraction.
    """
    a = redshift_to_scale_factor(z[::-1])

    power = cosmo.get_nonlin_power() if nonlinear else cosmo.get_linear_power()

    return (
        np.asarray(power(k, a)).reshape(z.size, k.size)[::-1],
        np.asarray(cosmo.growth_factor(a)).reshape(z.size)[::-1],
        cosmo["Omega_m"],
    )


def to_pk2d(
    spectra: dict[str, FloatArray],
    *,
    k: FloatArray,
    z: FloatArray,
) -> dict[str, ccl.Pk2D]:
    """Convert numerical power spectra to CCL objects.

    Args:
        spectra: Power spectra with shape (n_z, n_k).
        k: Increasing wavenumbers in inverse Mpc.
        z: Increasing redshifts.

    Returns:
        Power spectra represented as CCL Pk2D objects.
    """
    a = redshift_to_scale_factor(z[::-1])

    return {
        name: ccl.Pk2D(
            a_arr=a,
            lk_arr=np.log(k),
            pk_arr=power[::-1],
            is_logp=False,
        )
        for name, power in spectra.items()
    }
