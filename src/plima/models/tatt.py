"""TATT intrinsic alignment amplitude models.

This module provides array safe helpers for tidal alignment and tidal torquing
amplitudes.

The functions here do not compute IA power spectra. They only prepare the
redshift dependent amplitudes and normalized coefficients needed by downstream
codes such as CCL or a Fisher forecasting pipeline.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from plima.models.alignment import ia_response
from plima.models.model_registry import (
    get_model,
    get_model_family,
    register_ia_model,
)
from plima.utils.constants import C1_RHO_CRITICAL, DEFAULT_PIVOT_REDSHIFT
from plima.utils.converters import resolve_z
from plima.utils.types import FloatArray
from plima.utils.validators import (
    as_finite_float_array,
    validate_finite,
    validate_greater_than,
    validate_positive,
)

__all__ = [
    "ta_amps",
    "tt_amps",
    "tatt_amps",
    "tatt_coeffs",
]


@register_ia_model("tatt", family="tatt")
def tatt_amps(
    z: ArrayLike | None = None,
    *,
    a: ArrayLike | None = None,
    a1: ArrayLike = 1.0,
    a2: ArrayLike = 0.0,
    a1delta: ArrayLike | None = None,
    b_ta: ArrayLike | None = None,
    eta1: float = 0.0,
    eta2: float = 0.0,
    eta1delta: float = 0.0,
    z_pivot: float = DEFAULT_PIVOT_REDSHIFT,
) -> dict[str, FloatArray]:
    """Return redshift dependent TATT amplitudes.

    Amplitudes may be scalars or arrays broadcastable to the redshift
    grid. Redshift power laws multiply the supplied amplitudes.
    Use zero evolution indices for precomputed evolving amplitudes.
    When b_ta is supplied, a1delta(z) = b_ta(z) * a1(z).

    Args:
        z: Redshift values.
        a: Scale factor values supplied instead of z.
        a1: Scalar or redshift-dependent tidal alignment amplitude.
        a2: Scalar or redshift-dependent tidal torquing amplitude.
        a1delta: Independent scalar or redshift-dependent density
            weighting amplitude. Defaults to zero.
        b_ta: Scalar or redshift-dependent density weighting bias.
            Mutually exclusive with independent density weighting.
        eta1: Redshift evolution index for ``a1``.
        eta2: Redshift evolution index for ``a2``.
        eta1delta: Redshift evolution index for ``a1delta``.
        z_pivot: Pivot redshift.

    Returns:
        Dictionary containing ``a1``, ``a2``, and ``a1delta`` arrays.

    Raises:
        ValueError: If any numerical input is not finite.
        ValueError: If any redshift value is less than or equal to ``-1``.
        ValueError: If ``z_pivot`` is less than or equal to ``-1``.
    """
    z = resolve_z(z, a=a)

    validate_finite(eta1, name="eta1")
    validate_finite(eta2, name="eta2")
    validate_finite(eta1delta, name="eta1delta")
    validate_finite(z_pivot, name="z_pivot")
    validate_greater_than(z_pivot, threshold=-1.0, name="z_pivot")

    redshift_ratio = (1.0 + z) / (1.0 + z_pivot)

    if b_ta is not None:
        if a1delta is not None or eta1delta != 0.0:
            raise ValueError(
                "Supply either b_ta or independent density weighting."
            )

    a1_z = (
        np.broadcast_to(
            as_finite_float_array(a1, name="a1"),
            z.shape,
        )
        * redshift_ratio**eta1
    )

    a2_z = (
        np.broadcast_to(
            as_finite_float_array(a2, name="a2"),
            z.shape,
        )
        * redshift_ratio**eta2
    )

    if b_ta is not None:
        a1delta_z = a1_z * np.broadcast_to(
            as_finite_float_array(b_ta, name="b_ta"),
            z.shape,
        )
    else:
        a1delta_z = (
            np.broadcast_to(
                as_finite_float_array(
                    0.0 if a1delta is None else a1delta,
                    name="a1delta",
                ),
                z.shape,
            )
            * redshift_ratio**eta1delta
        )

    return {
        "a1": as_finite_float_array(a1_z, name="a1"),
        "a2": as_finite_float_array(a2_z, name="a2"),
        "a1delta": as_finite_float_array(a1delta_z, name="a1delta"),
    }


@register_ia_model("ta", family="tatt")
def ta_amps(
    z: ArrayLike | None = None,
    *,
    a: ArrayLike | None = None,
    a1: ArrayLike = 1.0,
    a1delta: ArrayLike | None = None,
    b_ta: ArrayLike | None = None,
    eta1: float = 0.0,
    eta1delta: float = 0.0,
    z_pivot: float = DEFAULT_PIVOT_REDSHIFT,
) -> dict[str, FloatArray]:
    """Return tidal alignment amplitudes with zero tidal torquing.

    Args:
        z: Redshift values.
        a: Scale factor values supplied instead of z.
        a1: Linear tidal alignment amplitude.
        a1delta: Independent density weighting amplitude.
        b_ta: Scalar or redshift-dependent density weighting bias.
            Mutually exclusive with independent density weighting.
        eta1: Redshift evolution index for ``a1``.
        eta1delta: Redshift evolution index for ``a1delta``.
        z_pivot: Pivot redshift.

    Returns:
        TATT amplitudes restricted to tidal alignment.
    """
    return tatt_amps(
        z,
        a=a,
        a1=a1,
        a2=0.0,
        a1delta=a1delta,
        b_ta=b_ta,
        eta1=eta1,
        eta1delta=eta1delta,
        z_pivot=z_pivot,
    )


@register_ia_model("tt", family="tatt")
def tt_amps(
    z: ArrayLike | None = None,
    *,
    a: ArrayLike | None = None,
    a2: ArrayLike = 1.0,
    eta2: float = 0.0,
    z_pivot: float = DEFAULT_PIVOT_REDSHIFT,
) -> dict[str, FloatArray]:
    """Return pure tidal torquing amplitudes.

    Args:
        z: Redshift values.
        a: Scale factor values supplied instead of z.
        a2: Quadratic tidal torquing amplitude.
        eta2: Redshift evolution index for ``a2``.
        z_pivot: Pivot redshift.

    Returns:
        TATT amplitudes restricted to tidal torquing.
    """
    return tatt_amps(
        z,
        a=a,
        a1=0.0,
        a2=a2,
        a1delta=0.0,
        eta2=eta2,
        z_pivot=z_pivot,
    )


def tatt_coeffs(
    z: ArrayLike | None = None,
    *,
    a: ArrayLike | None = None,
    growth_factor: ArrayLike,
    omega_m: float,
    model: str = "tatt",
    c1_rho_critical: float = C1_RHO_CRITICAL,
    omega_m_fid: float = 0.3,
    use_omega_m_squared_for_c2: bool = False,
    **kwargs: ArrayLike | None,
) -> dict[str, FloatArray]:
    """Return normalized TATT coefficients.

    These are the coefficients used by PT IA tracers.

    ``c1`` is the linear tidal alignment coefficient.

    ``c2`` is the quadratic tidal torquing coefficient.

    ``cdelta`` is the source density weighting coefficient.

    Args:
        z: Redshift values.
        a: Scale factor values supplied instead of z.
        growth_factor: Linear growth factor evaluated at ``z``.
        omega_m: Matter density parameter for the cosmology.
        model: Registered TATT amplitude model.
        c1_rho_critical: IA normalization constant.
        omega_m_fid: Fiducial matter density parameter used by one ``c2``
            convention.
        use_omega_m_squared_for_c2: If true, use the convention with
            ``omega_m ** 2 / omega_m_fid`` for ``c2``. If false, use the
            convention with one power of ``omega_m``.
        **kwargs: Parameters of the selected amplitude model.

    Returns:
        Dictionary containing ``c1``, ``c2``, and ``cdelta`` arrays.

    Raises:
        ValueError: If any numerical input is not finite.
        ValueError: If any redshift value is less than or equal to ``-1``.
        ValueError: If any growth factor value is not positive.
        ValueError: If ``omega_m`` is not positive.
        ValueError: If ``omega_m_fid`` is not positive.
    """
    z = resolve_z(z, a=a)
    growth_factor = as_finite_float_array(
        growth_factor,
        name="growth_factor",
    )
    if growth_factor.shape != z.shape:
        msg = "growth_factor must have the same shape as z."
        raise ValueError(msg)

    validate_positive(growth_factor, name="growth_factor")
    validate_positive(omega_m, name="omega_m")
    validate_positive(omega_m_fid, name="omega_m_fid")
    validate_positive(c1_rho_critical, name="c1_rho_critical")

    if get_model_family(model) != "tatt":
        raise ValueError(f"Unsupported tidal alignment model {model!r}.")

    amplitudes = get_model(model)(z, **kwargs)

    a1_z = amplitudes["a1"]
    a2_z = amplitudes["a2"]
    a1delta_z = amplitudes["a1delta"]

    c1 = ia_response(
        growth_factor,
        omega_m,
        amplitude=a1_z,
        c1_rho_critical=c1_rho_critical,
    )
    cdelta = ia_response(
        growth_factor,
        omega_m,
        amplitude=a1delta_z,
        c1_rho_critical=c1_rho_critical,
    )

    if use_omega_m_squared_for_c2:
        c2_prefactor = 5.0 * c1_rho_critical * omega_m**2 / omega_m_fid
    else:
        c2_prefactor = 5.0 * c1_rho_critical * omega_m

    c2 = a2_z * c2_prefactor / growth_factor**2

    return {
        "c1": np.asarray(c1, dtype=np.float64),
        "c2": np.asarray(c2, dtype=np.float64),
        "cdelta": np.asarray(cdelta, dtype=np.float64),
    }
