"""CCL power spectrum and tracer utilities."""

from __future__ import annotations

import numpy as np
import pyccl as ccl
from numpy.typing import ArrayLike

from plima.backends.alignment import (
    alignment_grid,
    alignment_power_spectra,
)
from plima.models.tatt import unity_ia_bias
from plima.utils.converters import redshift_to_scale_factor
from plima.utils.types import FloatArray
from plima.utils.validators import (
    as_finite_float_array,
    validate_greater_than,
)

__all__ = [
    "make_ccl_alignment_power_spectra",
    "make_ccl_ia_only_wl_tracer",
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


def make_ccl_ia_only_wl_tracer(
    cosmo: ccl.Cosmology,
    z: ArrayLike,
    nz: ArrayLike,
) -> ccl.WeakLensingTracer:
    """Return a CCL weak lensing tracer containing only IA response.

    The IA bias is set to unity for spectra that already include the
    intrinsic alignment response. Pass these spectra to ``ccl.angular_cl``
    through ``p_of_k_a``.

    Args:
        cosmo: CCL cosmology object.
        z: Redshift values for the source distribution.
        nz: Source redshift distribution values.

    Returns:
        CCL ``WeakLensingTracer`` with ``has_shear=False`` and unity IA bias.

    Raises:
        ValueError: If any redshift value is not finite.
        ValueError: If any redshift value is less than or equal to ``-1``.
        ValueError: If ``nz`` does not have the same shape as ``z``.
    """
    z = as_finite_float_array(z, name="z")
    nz = as_finite_float_array(nz, name="nz")

    validate_greater_than(z, threshold=-1.0, name="z")

    if nz.shape != z.shape:
        msg = "nz must have the same shape as z."
        raise ValueError(msg)

    return ccl.WeakLensingTracer(
        cosmo,
        dndz=(z, nz),
        has_shear=False,
        ia_bias=unity_ia_bias(z),
        use_A_ia=False,
    )
