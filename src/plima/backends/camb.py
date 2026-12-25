"""CAMB power spectra for linear and nonlinear intrinsic alignments."""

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
    from camb.results import CAMBdata

__all__ = [
    "ia_power_spectra",
]


def ia_power_spectra(
    cosmo: CAMBdata,
    model: str,
    *,
    k: ArrayLike,
    z: ArrayLike,
    amplitude: ArrayLike | float | None = None,
    growth_k: float = 0.01,
    **kwargs: Any,
) -> dict[str, FloatArray]:
    """Return intrinsic alignment spectra using CAMB results.

    Args:
        cosmo: CAMB results with matter power spectra calculated.
        model: Registered LA or NLA model name.
        k: Wavenumbers in inverse Mpc.
        z: Redshifts.
        amplitude: Optional explicit alignment amplitude.
        growth_k: Reference wavenumber in inverse Mpc used to
            estimate the normalized linear growth factor.
        **kwargs: Physical amplitude model parameters.

    Returns:
        Intrinsic alignment spectra in Mpc cubed with shape (n_z, n_k).
    """
    k, z = alignment_grid(k, z)

    nonlinear, amplitude = resolve_alignment_model(
        model, z, amplitude=amplitude, **kwargs
    )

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

    return alignment_power_spectra(
        matter_power,
        growth,
        omega_m,
        amplitude=amplitude,
    )
