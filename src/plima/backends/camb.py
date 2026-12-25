"""CAMB power spectra for linear and nonlinear intrinsic alignments."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from plima.utils.types import FloatArray

if TYPE_CHECKING:
    from camb.results import CAMBdata

__all__ = [
    "matter_inputs",
]


def matter_inputs(
    cosmo: CAMBdata,
    *,
    k: ArrayLike,
    z: ArrayLike,
    nonlinear: bool,
    growth_k: float = 0.01,
) -> tuple[FloatArray, FloatArray, float]:
    """Extract cosmological inputs from CAMB.

    Args:
        cosmo: Computed CAMB cosmology.
        k: Validated wavenumbers in inverse Mpc.
        z: Validated redshifts.
        nonlinear: Whether to use nonlinear matter power.
        growth_k: Reference wavenumber for normalized linear growth.

    Returns:
        Matter power in Mpc cubed, normalized growth factor, and
        present day matter density fraction.
    """
    if not np.isfinite(growth_k) or growth_k <= 0:
        raise ValueError("growth_k must be finite and positive.")

    omega_m = sum(
        cosmo.get_Omega(component)
        for component in ("cdm", "baryon", "nu")
    )

    growth_z = np.union1d(0.0, z)

    delta = cosmo.get_redshift_evolution(
        growth_k,
        growth_z,
        vars=["delta_tot"],
    )[:, 0]

    growth = np.interp(z, growth_z, delta / delta[0])

    power = cosmo.get_matter_power_interpolator(
        nonlinear=nonlinear,
        hubble_units=False,
        k_hunit=False,
    )

    if (
        k[0] < power.kmin
        or k[-1] > power.kmax
        or z[0] < power.zmin
        or z[-1] > power.zmax
    ):
        raise ValueError(
            "Requested grid lies outside the CAMB matter power range."
        )

    matter_power = power.P(z, k, grid=True)

    return matter_power, growth, omega_m
