"""CCL backend helpers for TATT intrinsic alignment power spectra.

This module connects PLIMA TATT amplitude models to CCL PT tracers and Pk2D
objects.

The model normalization lives in ``plima.models.tatt``. This file only handles
CCL specific objects such as ``PTIntrinsicAlignmentTracer``,
``PTMatterTracer``, ``EulerianPTCalculator``, ``WeakLensingTracer``, and
``Pk2D``.

For TATT, IA amplitudes are included in the perturbation theory ``Pk2D``
objects. These spectra should be passed to ``ccl.angular_cl`` through
``p_of_k_a``. The IA only weak lensing tracer should use a unity IA bias.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyccl as ccl
import pyccl.nl_pt as pt
from numpy.typing import ArrayLike

from plima.backends.alignment import alignment_grid
from plima.models.tatt import tatt_normalized_coefficients, unity_ia_bias
from plima.utils.constants import C1_RHO_CRITICAL, DEFAULT_PIVOT_REDSHIFT
from plima.utils.converters import redshift_to_scale_factor
from plima.utils.validators import as_finite_float_array, validate_greater_than

__all__ = [
    "make_ccl_tatt_pt_tracer",
    "make_ccl_ia_only_wl_tracer",
    "make_ccl_tatt_power_spectra",
]


def make_ccl_tatt_pt_tracer(
    z: ArrayLike,
    *,
    growth_factor: ArrayLike,
    omega_m: float,
    a1: float = 1.0,
    a2: float = 0.0,
    a1delta: float = 0.0,
    eta1: float = 0.0,
    eta2: float = 0.0,
    eta1delta: float = 0.0,
    z_pivot: float = DEFAULT_PIVOT_REDSHIFT,
    c1_rho_critical: float = C1_RHO_CRITICAL,
    omega_m_fid: float = 0.3,
    use_omega_m_squared_for_c2: bool = False,
):
    """Return a CCL PT intrinsic alignment tracer for TATT.

    Args:
        z: Redshift values.
        growth_factor: Linear growth factor evaluated at ``z``.
        omega_m: Matter density parameter for the cosmology.
        a1: Linear tidal alignment amplitude at the pivot redshift.
        a2: Quadratic tidal torquing amplitude at the pivot redshift.
        a1delta: Source density weighting amplitude at the pivot redshift.
        eta1: Redshift evolution index for ``a1``.
        eta2: Redshift evolution index for ``a2``.
        eta1delta: Redshift evolution index for ``a1delta``.
        z_pivot: Pivot redshift.
        c1_rho_critical: IA normalization constant.
        omega_m_fid: Fiducial matter density parameter used by one ``c2``
            convention.
        use_omega_m_squared_for_c2: If true, use the convention with
            ``omega_m ** 2 / omega_m_fid`` for ``c2``.

    Returns:
        CCL ``PTIntrinsicAlignmentTracer``.
    """
    z = as_finite_float_array(z, name="z")
    coefficients = tatt_normalized_coefficients(
        z,
        growth_factor=growth_factor,
        omega_m=omega_m,
        a1=a1,
        a2=a2,
        a1delta=a1delta,
        eta1=eta1,
        eta2=eta2,
        eta1delta=eta1delta,
        z_pivot=z_pivot,
        c1_rho_critical=c1_rho_critical,
        omega_m_fid=omega_m_fid,
        use_omega_m_squared_for_c2=use_omega_m_squared_for_c2,
    )

    return pt.PTIntrinsicAlignmentTracer(
        c1=(z, coefficients["c1"]),
        c2=(z, coefficients["c2"]),
        cdelta=(z, coefficients["cdelta"]),
    )


def make_ccl_ia_only_wl_tracer(
    cosmo,
    z: ArrayLike,
    nz: ArrayLike,
):
    """Return a CCL weak lensing tracer containing only IA response.

    This tracer is intended for TATT PT spectra. The IA amplitude is set to
    unity because the TATT amplitudes are already included in the ``Pk2D``
    object passed to ``ccl.angular_cl``.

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


def make_ccl_tatt_power_spectra(
    cosmo: ccl.Cosmology,
    *,
    k: ArrayLike,
    z: ArrayLike,
    a1: float = 1.0,
    a2: float = 0.0,
    a1delta: float = 0.0,
    eta1: float = 0.0,
    eta2: float = 0.0,
    eta1delta: float = 0.0,
    z_pivot: float = DEFAULT_PIVOT_REDSHIFT,
    c1_rho_critical: float = C1_RHO_CRITICAL,
    omega_m_fid: float = 0.3,
    use_omega_m_squared_for_c2: bool = False,
    pt_calculator=None,
    matter_tracer=None,
    return_ia_bb: bool = False,
    calculator_kwargs: dict[str, Any] | None = None,
) -> dict[str, ccl.Pk2D]:
    """Return CCL TATT power spectra.

    Args:
        cosmo: CCL cosmology object.
        k: Increasing wavenumbers in inverse Mpc.
        z: Increasing redshift values.
        a1: Linear tidal alignment amplitude at the pivot redshift.
        a2: Quadratic tidal torquing amplitude at the pivot redshift.
        a1delta: Source density weighting amplitude at the pivot redshift.
        eta1: Redshift evolution index for ``a1``.
        eta2: Redshift evolution index for ``a2``.
        eta1delta: Redshift evolution index for ``a1delta``.
        z_pivot: Pivot redshift.
        c1_rho_critical: IA normalization constant.
        omega_m_fid: Fiducial matter density parameter used by one ``c2``
            convention.
        use_omega_m_squared_for_c2: If true, use the convention with
            ``omega_m ** 2 / omega_m_fid`` for ``c2``.
        pt_calculator: Optional existing CCL PT calculator.
        matter_tracer: Optional existing CCL matter PT tracer.
        return_ia_bb: Whether to also compute the IA B mode auto spectrum.
        calculator_kwargs: Keyword arguments used if a PT calculator is made.

    Returns:
        Matter intrinsic and intrinsic intrinsic power spectra,
        including the optional B mode auto spectrum.
    """
    k, z = alignment_grid(k, z)

    if k.size < 4 or z.size < 4:
        raise ValueError("CCL requires at least four points per grid.")

    a = redshift_to_scale_factor(z[::-1])

    scale_factor = redshift_to_scale_factor(z)
    growth_factor = ccl.growth_factor(cosmo, scale_factor)
    omega_m = cosmo["Omega_m"]

    ia_tracer = make_ccl_tatt_pt_tracer(
        z,
        growth_factor=growth_factor,
        omega_m=omega_m,
        a1=a1,
        a2=a2,
        a1delta=a1delta,
        eta1=eta1,
        eta2=eta2,
        eta1delta=eta1delta,
        z_pivot=z_pivot,
        c1_rho_critical=c1_rho_critical,
        omega_m_fid=omega_m_fid,
        use_omega_m_squared_for_c2=use_omega_m_squared_for_c2,
    )

    if matter_tracer is None:
        matter_tracer = pt.PTMatterTracer()

    if pt_calculator is None:
        options = {
            "with_NC": False,
            "with_IA": True,
            "log10k_min": -4.0,
            "log10k_max": 2.0,
            "nk_per_decade": 20,
        }
        options.update(calculator_kwargs or {})
        pt_calculator = pt.EulerianPTCalculator(**options)

    pt_calculator.update_ingredients(cosmo)

    spectra = {
        "matter_intrinsic": pt_calculator.get_biased_pk2d(
            matter_tracer, tracer2=ia_tracer
        ),
        "intrinsic_intrinsic": pt_calculator.get_biased_pk2d(
            ia_tracer, tracer2=ia_tracer
        ),
    }

    if return_ia_bb:
        spectra["intrinsic_intrinsic_bb"] = pt_calculator.get_biased_pk2d(
            ia_tracer, tracer2=ia_tracer, return_ia_bb=True
        )

    result = {}
    lk = np.log(k)

    for name, spectrum in spectra.items():
        native_a, native_lk, _ = spectrum.get_spline_arrays()

        if (
            lk[0] < native_lk[0] - 1e-10
            or lk[-1] > native_lk[-1] + 1e-10
            or a[0] < native_a[0] - 1e-10
            or a[-1] > native_a[-1] + 1e-10
        ):
            raise ValueError(
                "Requested grid lies outside the TATT power range."
            )

        result[name] = ccl.Pk2D(
            a_arr=a,
            lk_arr=lk,
            pk_arr=spectrum(k, a),
            is_logp=False,
        )

    return result
