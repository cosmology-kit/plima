"""CCL power spectrum and tracer utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pyccl as ccl
from numpy.typing import ArrayLike

from plima.backends.alignment import (
    alignment_grid,
    alignment_power_spectra,
)
from plima.backends.camb import (
    background_inputs as camb_background,
)
from plima.backends.camb import (
    cosmology_parameters as camb_parameters,
)
from plima.backends.camb import matter_power_grid as camb_power
from plima.backends.classy import (
    background_inputs as class_background,
)
from plima.backends.classy import (
    cosmology_parameters as class_parameters,
)
from plima.backends.classy import matter_power_grid as class_power
from plima.models.tatt import unity_ia_bias
from plima.utils.converters import redshift_to_scale_factor
from plima.utils.types import FloatArray
from plima.utils.validators import (
    as_finite_float_array,
    validate_greater_than,
)

__all__ = [
    "make_cosmology_calculator",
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


def make_cosmology_calculator(
    cosmo: Any,
    *,
    backend: str,
    k: FloatArray,
    z: FloatArray,
    nonlinear: bool = True,
    growth_k: float = 0.01,
    k_min: float = 5e-5,
    k_max: float = 15.0,
    nk: int = 1024,
    na: int = 128,
    na_background: int = 500,
) -> ccl.CosmologyCalculator:
    """Construct a CCL calculator from an external cosmology.

    The original matter power spectra are preserved without
    renormalization. The calculator normalization is obtained
    by integrating the imported linear matter power spectrum.

    Args:
        cosmo: Computed external cosmology.
        backend: Cosmological backend, either CAMB or CLASS.
        k: Requested wavenumbers in inverse Mpc.
        z: Requested redshifts.
        nonlinear: Whether to import nonlinear matter power.
        growth_k: CAMB growth reference wavenumber in inverse Mpc.
        k_min: Minimum internal wavenumber in inverse Mpc.
        k_max: Maximum internal wavenumber in inverse Mpc.
        nk: Number of internal wavenumber samples.
        na: Number of internal power spectrum scale factors.
        na_background: Number of background scale factors.

    Returns:
        CCL calculator containing the external cosmological quantities.

    Raises:
        ValueError: If the backend or internal grid is invalid.
    """
    if backend not in ("camb", "class"):
        raise ValueError(f"Unsupported calculator backend: {backend!r}.")

    k, z = alignment_grid(k, z)

    if z[0] < 0.0:
        raise ValueError("Halo model redshifts must be non-negative.")

    if (
        not np.isfinite(k_min)
        or not np.isfinite(k_max)
        or not 0.0 < k_min < k_max
    ):
        raise ValueError("Invalid internal wavenumber bounds.")

    for name, size in (
        ("nk", nk),
        ("na", na),
        ("na_background", na_background),
    ):
        if not isinstance(size, (int, np.integer)) or size < 4:
            raise ValueError(f"{name} must be an integer >= 4.")

    k_power = np.geomspace(
        min(k_min, k[0]),
        max(k_max, k[-1]),
        nk,
    )

    a_power = np.geomspace(
        1.0 / (1.0 + max(z[-1], 0.01)),
        1.0,
        na,
    )

    z_power = 1.0 / a_power[::-1] - 1.0

    a_background = np.geomspace(
        min(1e-4, a_power[0]),
        1.0,
        na_background,
    )

    if backend == "camb":
        parameters = camb_parameters(cosmo)
        background, growth = camb_background(
            cosmo,
            a=a_background,
            growth_k=growth_k,
        )
        power = camb_power
        omega_m = sum(
            cosmo.get_Omega(component) for component in ("cdm", "baryon", "nu")
        )
    else:
        parameters = class_parameters(cosmo)
        background, growth = class_background(
            cosmo,
            a=a_background,
        )
        power = class_power
        omega_m = cosmo.Omega_m()

    linear_power = power(
        cosmo,
        k=k_power,
        z=z_power,
        nonlinear=False,
    )

    pk_linear = {
        "a": a_power,
        "k": k_power,
        "delta_matter:delta_matter": linear_power[::-1],
    }

    pk_nonlin = None

    if nonlinear:
        nonlinear_power = power(
            cosmo,
            k=k_power,
            z=z_power,
            nonlinear=True,
        )

        pk_nonlin = {
            "a": a_power,
            "k": k_power,
            "delta_matter:delta_matter": nonlinear_power[::-1],
        }

    calculator = ccl.CosmologyCalculator(
        **parameters,
        background=background,
        growth=growth,
        pk_linear=pk_linear,
        pk_nonlin=pk_nonlin,
    )

    if not np.isclose(
        calculator["Omega_m"],
        omega_m,
        rtol=1e-5,
        atol=0.0,
    ):
        raise ValueError(
            "The source matter density cannot be reproduced "
            "by the CCL calculator."
        )

    calculator.sigma8()

    return calculator
