"""Cosmological inputs from CLASS."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from plima.utils.converters import scale_factor_to_redshift
from plima.utils.types import FloatArray

if TYPE_CHECKING:
    from classy import Class

__all__ = [
    "background_inputs",
    "cosmology_parameters",
    "matter_inputs",
    "matter_power_grid",
    "growth_factor",
    "omega_m",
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
    return (
        matter_power_grid(cosmo, k=k, z=z, nonlinear=nonlinear),
        growth_factor(cosmo, z=z),
        omega_m(cosmo),
    )


def omega_m(cosmo: Class) -> float:
    """Return the present-day total matter density fraction."""
    return cosmo.Omega_m()


def growth_factor(
    cosmo: Class,
    *,
    z: ArrayLike,
) -> FloatArray:
    """Return normalized linear matter growth from CLASS.

    Args:
        cosmo: Computed CLASS cosmology.
        z: Redshift values.

    Returns:
        Scale-independent linear growth normalized at redshift zero.
    """
    return np.array(
        [cosmo.scale_independent_growth_factor(float(zz)) for zz in z]
    )


def matter_power_grid(
    cosmo: Class,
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
    k_grid = np.broadcast_to(k, (z.size, k.size)).copy()

    return cosmo.get_pk_all(
        k_grid,
        z,
        pk_output="non_linear" if nonlinear else "linear",
        interpolation="accurate",
    )


def cosmology_parameters(cosmo: Class) -> dict[str, float | list[float]]:
    """Extract cosmological parameters for CCL calculator mode.

    Args:
        cosmo: Computed CLASS cosmology.

    Returns:
        Cosmological parameters in CCL conventions.

    Raises:
        ValueError: If the cosmology cannot be translated faithfully.
    """
    count = int(cosmo.pars.get("N_ncdm", 0))
    masses = 0.0
    temperature = 0.71611

    if count:
        if "m_ncdm" not in cosmo.pars:
            raise ValueError("Explicit CLASS neutrino masses are required.")

        masses = [
            float(value) for value in str(cosmo.pars["m_ncdm"]).split(",")
        ]

        temperatures = [
            float(value)
            for value in str(cosmo.pars.get("T_ncdm", "0.71611")).split(",")
        ]

        if len(masses) != count:
            raise ValueError("Inconsistent CLASS neutrino masses.")

        if not np.allclose(temperatures, temperatures[0], rtol=1e-8):
            raise ValueError(
                "Unequal neutrino temperatures are not supported."
            )

        temperature = temperatures[0]

        for name, default in (
            ("deg_ncdm", "1"),
            ("ksi_ncdm", "0"),
            ("use_ncdm_psd_files", "0"),
        ):
            values = [
                float(value)
                for value in str(cosmo.pars.get(name, default)).split(",")
            ]

            if not np.allclose(values, float(default)):
                raise ValueError(
                    f"Unsupported CLASS neutrino configuration: {name}."
                )

    if cosmo.Omega_fld() != 0.0 and cosmo.Omega_Lambda() != 0.0:
        raise ValueError(
            "Mixed cosmological constant and fluid dark energy "
            "are not supported by the halo model adapter."
        )

    return {
        "Omega_c": cosmo.Omega_cdm(),
        "Omega_b": cosmo.Omega_b(),
        "Omega_k": cosmo.Omega_k(),
        "Omega_g": cosmo.Omega_g(),
        "h": cosmo.h(),
        "n_s": cosmo.n_s(),
        "A_s": cosmo.get_current_derived_parameters(["A_s"])["A_s"],
        "Neff": cosmo.Neff(),
        "T_CMB": cosmo.T_cmb(),
        "m_nu": masses,
        "T_ncdm": temperature,
        "w0": float(cosmo.pars.get("w0_fld", -1.0)),
        "wa": float(cosmo.pars.get("wa_fld", 0.0)),
    }


def background_inputs(
    cosmo: Class,
    *,
    a: FloatArray,
) -> tuple[dict[str, FloatArray], dict[str, FloatArray]]:
    """Extract background and growth quantities from CLASS.

    Args:
        cosmo: Computed CLASS cosmology.
        a: Increasing scale factor grid ending at unity.

    Returns:
        Background and growth dictionaries for CCL calculator mode.
    """
    z = scale_factor_to_redshift(a)

    background = {
        "a": a,
        "chi": np.asarray(cosmo.comoving_distance(z)),
        "h_over_h0": np.asarray(cosmo.Hubble(z) / cosmo.Hubble(0.0)),
    }

    growth_data = {
        "a": a,
        "growth_factor": growth_factor(cosmo, z=z),
        "growth_rate": np.array(
            [cosmo.scale_independent_growth_factor_f(float(zz)) for zz in z]
        ),
    }

    return background, growth_data
