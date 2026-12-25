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

from plima.models.alignment import alignment_response
from plima.models.model_registry import get_model, register_ia_model
from plima.utils.constants import C1_RHO_CRITICAL, DEFAULT_PIVOT_REDSHIFT
from plima.utils.types import FloatArray
from plima.utils.validators import (
    as_finite_float_array,
    validate_finite,
    validate_greater_than,
    validate_positive,
)

__all__ = [
    "ta_amplitudes",
    "tt_amplitudes",
    "tatt_amplitudes",
    "tatt_normalized_coefficients",
    "unity_ia_bias",
]


@register_ia_model("tatt", amplitude=False)
def tatt_amplitudes(
    z: ArrayLike,
    *,
    a1: float = 1.0,
    a2: float = 0.0,
    a1delta: float = 0.0,
    eta1: float = 0.0,
    eta2: float = 0.0,
    eta1delta: float = 0.0,
    z_pivot: float = DEFAULT_PIVOT_REDSHIFT,
) -> dict[str, FloatArray]:
    """Return redshift dependent TATT amplitudes.

    Args:
        z: Redshift values.
        a1: Linear tidal alignment amplitude at the pivot redshift.
        a2: Quadratic tidal torquing amplitude at the pivot redshift.
        a1delta: Source density weighting amplitude at the pivot redshift.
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
    z = as_finite_float_array(z, name="z")

    validate_finite(a1, name="a1")
    validate_finite(a2, name="a2")
    validate_finite(a1delta, name="a1delta")
    validate_finite(eta1, name="eta1")
    validate_finite(eta2, name="eta2")
    validate_finite(eta1delta, name="eta1delta")
    validate_finite(z_pivot, name="z_pivot")
    validate_greater_than(z, threshold=-1.0, name="z")
    validate_greater_than(z_pivot, threshold=-1.0, name="z_pivot")

    redshift_ratio = (1.0 + z) / (1.0 + z_pivot)

    return {
        "a1": np.asarray(a1 * redshift_ratio**eta1, dtype=np.float64),
        "a2": np.asarray(a2 * redshift_ratio**eta2, dtype=np.float64),
        "a1delta": np.asarray(
            a1delta * redshift_ratio**eta1delta,
            dtype=np.float64,
        ),
    }


@register_ia_model("ta", amplitude=False)
def ta_amplitudes(
    z: ArrayLike,
    *,
    a1: float = 1.0,
    a1delta: float = 0.0,
    eta1: float = 0.0,
    eta1delta: float = 0.0,
    z_pivot: float = DEFAULT_PIVOT_REDSHIFT,
) -> dict[str, FloatArray]:
    """Return tidal alignment amplitudes with zero tidal torquing.

    Args:
        z: Redshift values.
        a1: Linear tidal alignment amplitude.
        a1delta: Source density weighting amplitude.
        eta1: Redshift evolution index for ``a1``.
        eta1delta: Redshift evolution index for ``a1delta``.
        z_pivot: Pivot redshift.

    Returns:
        TATT amplitudes restricted to tidal alignment.
    """
    return tatt_amplitudes(
        z,
        a1=a1,
        a2=0.0,
        a1delta=a1delta,
        eta1=eta1,
        eta1delta=eta1delta,
        z_pivot=z_pivot,
    )


@register_ia_model("tt", amplitude=False)
def tt_amplitudes(
    z: ArrayLike,
    *,
    a2: float = 1.0,
    eta2: float = 0.0,
    z_pivot: float = DEFAULT_PIVOT_REDSHIFT,
) -> dict[str, FloatArray]:
    """Return pure tidal torquing amplitudes.

    Args:
        z: Redshift values.
        a2: Quadratic tidal torquing amplitude.
        eta2: Redshift evolution index for ``a2``.
        z_pivot: Pivot redshift.

    Returns:
        TATT amplitudes restricted to tidal torquing.
    """
    return tatt_amplitudes(
        z,
        a1=0.0,
        a2=a2,
        a1delta=0.0,
        eta2=eta2,
        z_pivot=z_pivot,
    )


def tatt_normalized_coefficients(
    z: ArrayLike,
    *,
    growth_factor: ArrayLike,
    omega_m: float,
    model: str = "tatt",
    c1_rho_critical: float = C1_RHO_CRITICAL,
    omega_m_fid: float = 0.3,
    use_omega_m_squared_for_c2: bool = False,
    **kwargs: float,
) -> dict[str, FloatArray]:
    """Return normalized TATT coefficients.

    These are the coefficients used by PT IA tracers.

    ``c1`` is the linear tidal alignment coefficient.

    ``c2`` is the quadratic tidal torquing coefficient.

    ``cdelta`` is the source density weighting coefficient.

    Args:
        z: Redshift values.
        growth_factor: Linear growth factor evaluated at ``z``.
        omega_m: Matter density parameter for the cosmology.
        model: Tidal alignment model: ta, tt, or tatt.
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
    z = as_finite_float_array(z, name="z")
    growth_factor = as_finite_float_array(
        growth_factor,
        name="growth_factor",
    )
    if growth_factor.shape != z.shape:
        msg = "growth_factor must have the same shape as z."
        raise ValueError(msg)

    validate_greater_than(z, threshold=-1.0, name="z")
    validate_positive(growth_factor, name="growth_factor")
    validate_positive(omega_m, name="omega_m")
    validate_positive(omega_m_fid, name="omega_m_fid")
    validate_positive(c1_rho_critical, name="c1_rho_critical")

    if model not in ("ta", "tt", "tatt"):
        raise ValueError(f"Unsupported tidal alignment model {model!r}.")

    amplitudes = get_model(model)(z, **kwargs)

    a1_z = amplitudes["a1"]
    a2_z = amplitudes["a2"]
    a1delta_z = amplitudes["a1delta"]

    c1 = alignment_response(
        growth_factor,
        omega_m,
        amplitude=a1_z,
        c1_rho_critical=c1_rho_critical,
    )
    cdelta = alignment_response(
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


def unity_ia_bias(
    z: ArrayLike,
) -> tuple[FloatArray, FloatArray]:
    """Return a unity IA bias tuple.

    This is useful when the IA amplitudes are already included at the PT power
    spectrum level.

    Args:
        z: Redshift values.

    Returns:
        Tuple ``(z, ones)``.

    Raises:
        ValueError: If any redshift value is not finite.
        ValueError: If any redshift value is less than or equal to ``-1``.
    """
    z = as_finite_float_array(z, name="z")
    validate_greater_than(z, threshold=-1.0, name="z")

    return z, np.ones_like(z, dtype=np.float64)
