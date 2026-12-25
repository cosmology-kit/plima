"""Cosmological inputs from CAMB."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from camb.constants import COBE_CMBTemp, neutrino_mass_fac
from numpy.typing import ArrayLike
from scipy.interpolate import CubicSpline

from plima.utils.converters import scale_factor_to_redshift
from plima.utils.types import FloatArray

if TYPE_CHECKING:
    from camb.results import CAMBdata

__all__ = [
    "background_inputs",
    "cosmology_parameters",
    "matter_inputs",
    "matter_power_grid",
    "growth_factor",
    "omega_m",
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
    return (
        matter_power_grid(cosmo, k=k, z=z, nonlinear=nonlinear),
        growth_factor(cosmo, z=z, growth_k=growth_k),
        omega_m(cosmo),
    )


def omega_m(cosmo: CAMBdata) -> float:
    """Return the present-day total matter density fraction."""
    return sum(
        cosmo.get_Omega(component) for component in ("cdm", "baryon", "nu")
    )


def growth_factor(
    cosmo: CAMBdata,
    *,
    z: ArrayLike,
    growth_k: float = 0.01,
) -> FloatArray:
    """Return normalized linear matter growth from CAMB.

    Args:
        cosmo: Computed CAMB cosmology.
        z: Redshift values.
        growth_k: Reference wavenumber in inverse Mpc.

    Returns:
        Linear growth normalized at redshift zero.

    Raises:
        ValueError: If the reference wavenumber is invalid.
    """
    if not np.isfinite(growth_k) or growth_k <= 0:
        raise ValueError("growth_k must be finite and positive.")

    growth_z = np.union1d(0.0, z)
    delta = cosmo.get_redshift_evolution(
        growth_k,
        growth_z,
        vars=["delta_tot"],
    )[:, 0]

    return np.interp(z, growth_z, delta / delta[0])


def matter_power_grid(
    cosmo: CAMBdata,
    *,
    k: ArrayLike,
    z: ArrayLike,
    nonlinear: bool,
) -> FloatArray:
    """Extract the matter power spectrum on a validated grid.

    Args:
        cosmo: Computed cosmology.
        k: Wavenumbers in inverse Mpc.
        z: Redshifts.
        nonlinear: Whether to use nonlinear matter power.

    Returns:
        Matter power in Mpc cubed with shape (n_z, n_k).
    """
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

    return power.P(z, k, grid=True)


def cosmology_parameters(cosmo: CAMBdata) -> dict[str, float | list[float]]:
    """Extract cosmological parameters for CCL calculator mode.

    Args:
        cosmo: Computed CAMB cosmology.

    Returns:
        Cosmological parameters in CCL conventions.

    Raises:
        ValueError: If the cosmology cannot be translated faithfully.
    """
    params = cosmo.Params

    if params.DarkEnergy.use_tabulated_w:
        raise ValueError(
            "Tabulated dark energy is not supported by the halo model adapter."
        )

    masses = 0.0
    temperature = 0.71611
    neff = params.N_eff

    if params.num_nu_massive:
        numbers = np.asarray(params.nu_mass_numbers, dtype=int)
        degeneracies = np.asarray(params.nu_mass_degeneracies)
        fractions = np.asarray(params.nu_mass_fractions)

        temperatures = (4.0 / 11.0) ** (1.0 / 3.0) * (
            degeneracies / numbers
        ) ** 0.25

        if not np.allclose(temperatures, temperatures[0], rtol=1e-8):
            raise ValueError(
                "Unequal neutrino temperatures are not supported."
            )

        temperature = float(temperatures[0])

        mass_sum = (
            params.omnuh2
            * neutrino_mass_fac
            * (COBE_CMBTemp / params.TCMB) ** 3
            / (temperature / (4.0 / 11.0) ** (1.0 / 3.0)) ** 3
        )

        masses = np.repeat(
            mass_sum * fractions / numbers,
            numbers,
        ).tolist()

        neff = (
            params.num_nu_massless
            + sum(numbers) * (temperature / (4.0 / 11.0) ** (1.0 / 3.0)) ** 4
        )

    return {
        "Omega_c": cosmo.get_Omega("cdm"),
        "Omega_b": cosmo.get_Omega("baryon"),
        "Omega_k": cosmo.get_Omega("K"),
        "Omega_g": cosmo.get_Omega("photon"),
        "h": params.H0 / 100.0,
        "n_s": params.InitPower.ns,
        "A_s": params.InitPower.As,
        "Neff": neff,
        "T_CMB": params.TCMB,
        "m_nu": masses,
        "T_ncdm": temperature,
        "w0": params.DarkEnergy.w,
        "wa": params.DarkEnergy.wa,
    }


def background_inputs(
    cosmo: CAMBdata,
    *,
    a: FloatArray,
    growth_k: float = 0.01,
) -> tuple[dict[str, FloatArray], dict[str, FloatArray]]:
    """Extract background and growth quantities from CAMB.

    Args:
        cosmo: Computed CAMB cosmology.
        a: Increasing scale factor grid ending at unity.
        growth_k: Reference wavenumber in inverse Mpc.

    Returns:
        Background and growth dictionaries for CCL calculator mode.
    """
    z = scale_factor_to_redshift(a[::-1])

    growth = growth_factor(cosmo, z=z, growth_k=growth_k)[::-1]

    growth_rate = CubicSpline(
        np.log(a),
        np.log(growth),
    ).derivative()(np.log(a))

    background = {
        "a": a,
        "chi": cosmo.comoving_radial_distance(z)[::-1],
        "h_over_h0": (cosmo.hubble_parameter(z) / cosmo.Params.H0)[::-1],
    }

    growth_data = {
        "a": a,
        "growth_factor": growth,
        "growth_rate": growth_rate,
    }

    return background, growth_data
