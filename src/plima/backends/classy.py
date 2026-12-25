"""CLASS power spectra for linear and nonlinear intrinsic alignments."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from plima.utils.types import FloatArray

if TYPE_CHECKING:
    from classy import Class

__all__ = [
    "background_inputs",
    "cosmology_parameters",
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
    growth = np.array(
        [cosmo.scale_independent_growth_factor(float(zz)) for zz in z]
    )

    k_grid = np.broadcast_to(k, (z.size, k.size)).copy()

    matter_power = cosmo.get_pk_all(
        k_grid,
        z,
        pk_output="non_linear" if nonlinear else "linear",
        interpolation="accurate",
    )

    return matter_power, growth, cosmo.Omega_m()


def cosmology_parameters(cosmo: Class) -> dict[str, float]:
    """Extract cosmological parameters for CCL calculator mode.

    Args:
        cosmo: Computed CLASS cosmology.

    Returns:
        Cosmological parameters in CCL conventions.

    Raises:
        ValueError: If the cosmology cannot be translated faithfully.
    """
    if cosmo.pars.get("N_ncdm", 0):
        raise ValueError(
            "The halo model CLASS adapter does not yet support "
            "massive neutrinos."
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
        "m_nu": 0.0,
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
    z = 1.0 / a - 1.0

    background = {
        "a": a,
        "chi": np.asarray(cosmo.comoving_distance(z)),
        "h_over_h0": np.asarray(cosmo.Hubble(z) / cosmo.Hubble(0.0)),
    }

    growth_data = {
        "a": a,
        "growth_factor": np.array(
            [cosmo.scale_independent_growth_factor(float(zz)) for zz in z]
        ),
        "growth_rate": np.array(
            [cosmo.scale_independent_growth_factor_f(float(zz)) for zz in z]
        ),
    }

    return background, growth_data
