"""CCL power spectra for linear and nonlinear intrinsic alignments."""

from __future__ import annotations

import numpy as np
import pyccl as ccl
from numpy.typing import ArrayLike

from plima.backends.ccl.spectrum_registry import register_ia_spectra
from plima.models.alignment import alignment_response
from plima.utils.constants import C1
from plima.utils.validators import as_finite_float_array


def make_ccl_alignment_power_spectra(
    cosmo: ccl.Cosmology,
    z: ArrayLike,
    *,
    amplitude: ArrayLike | float,
    nonlinear: bool = True,
) -> dict[str, ccl.Pk2D]:
    """Return matter intrinsic and intrinsic intrinsic power spectra.

    Args:
        cosmo: CCL cosmology.
        z: Increasing redshift grid of the intrinsic alignment amplitude.
        amplitude: Intrinsic alignment amplitude sampled at ``z``.
        nonlinear: Whether to use nonlinear rather than linear matter power.

    Returns:
        Matter intrinsic and intrinsic intrinsic CCL power spectra.

    Raises:
        ValueError: If the redshift grid is invalid or the amplitude is
            nonfinite or incompatible with the redshift grid.
    """
    z = as_finite_float_array(z, name="z")
    amplitude = as_finite_float_array(amplitude, name="amplitude")

    if z.ndim != 1 or z.size < 2 or np.any(z < 0) or np.any(np.diff(z) <= 0):
        raise ValueError("z must be a strictly increasing redshift grid.")

    amplitude = np.broadcast_to(amplitude, z.shape)

    matter_power = (
        cosmo.get_nonlin_power() if nonlinear else cosmo.get_linear_power()
    )

    a, lk, pk = matter_power.get_spline_arrays()
    a = np.union1d(a, 1.0 / (1.0 + z))
    pk = matter_power(np.exp(lk), a)

    response = alignment_response(
        cosmo.growth_factor(a),
        cosmo["Omega_m"],
        amplitude=np.interp(1.0 / a - 1.0, z, amplitude),
        c1_rho_critical=C1 * ccl.physical_constants.RHO_CRITICAL,
    )

    return {
        "matter_intrinsic": ccl.Pk2D(
            a_arr=a,
            lk_arr=lk,
            pk_arr=response[:, None] * pk,
            is_logp=False,
        ),
        "intrinsic_intrinsic": ccl.Pk2D(
            a_arr=a,
            lk_arr=lk,
            pk_arr=response[:, None] ** 2 * pk,
            is_logp=False,
        ),
    }


@register_ia_spectra("la", from_amplitude=True)
@register_ia_spectra("la_z", from_amplitude=True)
@register_ia_spectra(
    "la_m",
    from_amplitude=True,
    amplitude_requires_z=False,
)
@register_ia_spectra("la_lf", from_amplitude=True)
def la_power_spectra(
    cosmo: ccl.Cosmology,
    z: ArrayLike,
    *,
    amplitude: ArrayLike | float,
) -> dict[str, ccl.Pk2D]:
    """Return linear alignment power spectra.

    Args:
        cosmo: CCL cosmology.
        z: Redshift grid.
        amplitude: Intrinsic alignment amplitude.

    Returns:
        Linear alignment power spectra.
    """
    return make_ccl_alignment_power_spectra(
        cosmo, z, amplitude=amplitude, nonlinear=False
    )


@register_ia_spectra("nla", from_amplitude=True)
@register_ia_spectra("nla_z", from_amplitude=True)
@register_ia_spectra(
    "nla_m",
    from_amplitude=True,
    amplitude_requires_z=False,
)
@register_ia_spectra("nla_lf", from_amplitude=True)
def nla_power_spectra(
    cosmo: ccl.Cosmology,
    z: ArrayLike,
    *,
    amplitude: ArrayLike | float,
) -> dict[str, ccl.Pk2D]:
    """Return nonlinear alignment power spectra.

    Args:
        cosmo: CCL cosmology.
        z: Redshift grid.
        amplitude: Intrinsic alignment amplitude.

    Returns:
        Nonlinear alignment power spectra.
    """
    return make_ccl_alignment_power_spectra(
        cosmo, z, amplitude=amplitude, nonlinear=True
    )
