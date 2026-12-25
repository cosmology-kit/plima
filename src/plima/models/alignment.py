"""Linear and nonlinear intrinsic alignment models.

The alignment amplitudes and responses are independent of the matter
power spectrum prescription. Linear alignment uses linear matter power,
while nonlinear alignment uses nonlinear matter power.
"""

from __future__ import annotations

from inspect import signature
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from plima.models.model_registry import (
    get_model,
    get_model_family,
    register_ia_model,
)
from plima.utils.constants import (
    C1_RHO_CRITICAL,
    DEFAULT_HIGH_Z_PIVOT_REDSHIFT,
    DEFAULT_LOW_Z_PIVOT_REDSHIFT,
    DEFAULT_PIVOT_HALO_MASS,
    DEFAULT_PIVOT_REDSHIFT,
)
from plima.utils.converters import (
    redshift_to_scale_factor,
    resolve_z,
)
from plima.utils.validators import (
    as_finite_float_array,
    validate_finite,
    validate_frac,
    validate_greater_than,
    validate_positive,
)

__all__ = [
    "ia_amp",
    "ia_const_amp",
    "ia_mass_amp",
    "ia_mass_z_amp",
    "ia_pop_amp",
    "ia_lum_amp",
    "ia_lum_broken_amp",
    "ia_z_amp",
    "ia_z_powlaw_amp",
    "red_frac_from_lumfunc",
    "ia_lumfunc_amp",
    "ia_response",
]


@register_ia_model("la", family="la")
@register_ia_model("nla", family="nla")
def ia_const_amp(
    z: ArrayLike | None = None,
    *,
    a: ArrayLike | None = None,
    a_ia: float,
) -> NDArray[np.float64]:
    """Return a constant IA amplitude on a redshift grid.

    Args:
        z: Redshift values where the amplitude should be evaluated.
        a: Scale factor values supplied instead of z.
        a_ia: Constant intrinsic alignment amplitude.

    Returns:
        Array with the same shape as ``z`` containing the constant amplitude.

    Raises:
        ValueError: If any redshift value is not finite.
    """
    z = resolve_z(z, a=a)

    return np.full_like(z, float(a_ia), dtype=np.float64)


@register_ia_model("la_z", family="la")
@register_ia_model("nla_z", family="nla")
def ia_z_amp(
    z: ArrayLike | None = None,
    *,
    a: ArrayLike | None = None,
    a_ia: float,
    b_ia: float,
    pivot_redshift: float = DEFAULT_PIVOT_REDSHIFT,
) -> NDArray[np.float64]:
    """Return the KiDS style redshift dependent IA amplitude.

    Args:
        z: Redshift values where the amplitude should be evaluated. Values
            may be negative for future scale factors, but must be greater
            than ``-1``.
        a: Scale factor values supplied instead of z.
        a_ia: Intrinsic alignment amplitude at the pivot redshift.
        b_ia: Linear scale factor dependence of the IA amplitude.
        pivot_redshift: Pivot redshift used to define the redshift dependence.
            This may be negative, but must be greater than ``-1``.

    Returns:
        Redshift dependent IA amplitude evaluated at ``z``.

    Raises:
        ValueError: If any redshift value is less than or equal to ``-1``.
        ValueError: If ``pivot_redshift`` is less than or equal to ``-1``.
    """
    z = resolve_z(z, a=a)
    validate_greater_than(
        pivot_redshift,
        threshold=-1.0,
        name="pivot_redshift",
    )

    scale_factor = redshift_to_scale_factor(z)
    pivot_scale_factor = redshift_to_scale_factor(pivot_redshift)

    return a_ia + b_ia * (scale_factor / pivot_scale_factor - 1.0)


@register_ia_model("la_z_powlaw", family="la")
@register_ia_model("nla_z_powlaw", family="nla")
def ia_z_powlaw_amp(
    z: ArrayLike | None = None,
    *,
    a: ArrayLike | None = None,
    a_ia: float,
    eta: float = 0.0,
    pivot_redshift: float = DEFAULT_PIVOT_REDSHIFT,
) -> NDArray[np.float64]:
    """Return a power law redshift dependent IA amplitude.

    The redshift scaling follows the parameterization of Joachimi
    et al. (2011), arXiv:1008.3491.

    Args:
        z: Redshift values greater than minus one.
        a: Scale factor values supplied instead of z.
        a_ia: Intrinsic alignment amplitude at the pivot redshift.
        eta: Power law exponent of the redshift dependence.
        pivot_redshift: Redshift used to normalize the power law.

    Returns:
        Redshift dependent intrinsic alignment amplitude.

    Raises:
        ValueError: If inputs are nonfinite or redshifts are not
            greater than minus one.
    """
    z = resolve_z(z, a=a)

    validate_greater_than(
        pivot_redshift, threshold=-1.0, name="pivot_redshift"
    )
    validate_finite(a_ia, name="a_ia")
    validate_finite(eta, name="eta")

    return a_ia * ((1.0 + z) / (1.0 + pivot_redshift)) ** eta


@register_ia_model("la_lum", family="la")
@register_ia_model("nla_lum", family="nla")
def ia_lum_amp(
    z: ArrayLike | None = None,
    *,
    a: ArrayLike | None = None,
    a_ia: float,
    luminosity_ratio: ArrayLike,
    beta: float = 0.0,
    eta: float = 0.0,
    pivot_redshift: float = DEFAULT_PIVOT_REDSHIFT,
) -> NDArray[np.float64]:
    """Return a luminosity and redshift dependent IA amplitude.

    The parameterization follows Joachimi et al. (2011),
    arXiv:1008.3491.

    Args:
        z: Redshift values greater than minus one.
        a: Scale factor values supplied instead of z.
        a_ia: IA amplitude at the reference luminosity and redshift.
        luminosity_ratio: Luminosity relative to a reference luminosity.
            Must be positive and broadcastable with ``z``.
        beta: Power law exponent of the luminosity dependence.
        eta: Power law exponent of the redshift dependence.
        pivot_redshift: Redshift used to normalize the power law.

    Returns:
        Luminosity and redshift dependent intrinsic alignment amplitude.

    Raises:
        ValueError: If inputs are nonfinite, luminosity ratios are not
            positive, or redshifts are not greater than minus one.
    """
    luminosity_ratio = as_finite_float_array(
        luminosity_ratio, name="luminosity_ratio"
    )
    validate_positive(luminosity_ratio, name="luminosity_ratio")
    validate_finite(beta, name="beta")

    amplitude = ia_z_powlaw_amp(
        z,
        a=a,
        a_ia=a_ia,
        eta=eta,
        pivot_redshift=pivot_redshift,
    )

    return amplitude * luminosity_ratio**beta


@register_ia_model("la_m", family="la")
@register_ia_model("nla_m", family="nla")
def ia_mass_amp(
    *,
    a_ia: ArrayLike,
    red_frac: ArrayLike = 1.0,
    halo_mass: ArrayLike,
    beta: ArrayLike,
    pivot_halo_mass: float = DEFAULT_PIVOT_HALO_MASS,
) -> NDArray[np.float64]:
    """Return a galaxy type and halo mass dependent IA amplitude.

    Args:
        a_ia: Intrinsic alignment amplitude at the pivot mass.
        red_frac: Red galaxy fraction. Defaults to a pure red population.
        halo_mass: Halo mass values.
        beta: Halo mass power-law exponent, scalar or array.
        pivot_halo_mass: Pivot halo mass used to normalize the mass scaling.
            Defaults to the pivot halo mass used in arXiv:2409.15416 and arXiv:2503.19441.

    Returns:
        IA amplitude weighted by red fraction and halo mass.

    Raises:
        ValueError: If ``red_frac`` is outside the interval from zero to one.
        ValueError: If any halo mass value is not positive.
        ValueError: If ``pivot_halo_mass`` is not positive.
    """
    a_ia = as_finite_float_array(a_ia, name="a_ia")
    beta = as_finite_float_array(beta, name="beta")

    validate_positive(pivot_halo_mass, name="pivot_halo_mass")

    red_frac = as_finite_float_array(red_frac, name="red_frac")
    halo_mass = as_finite_float_array(halo_mass, name="halo_mass")

    validate_frac(red_frac, name="red_frac")
    validate_positive(halo_mass, name="halo_mass")

    return a_ia * red_frac * (halo_mass / pivot_halo_mass) ** beta


@register_ia_model("la_m_z", family="la")
@register_ia_model("nla_m_z", family="nla")
def ia_mass_z_amp(
    z: ArrayLike | None = None,
    *,
    a: ArrayLike | None = None,
    halo_mass: ArrayLike,
    alpha0: float,
    beta0: float,
    alpha1: float = 0.0,
    alpha2: float = 0.0,
    beta1: float = 0.0,
    beta2: float = 0.0,
    red_frac: ArrayLike = 1.0,
    pivot_halo_mass: float = DEFAULT_PIVOT_HALO_MASS,
) -> NDArray[np.float64]:
    """Evaluate a halo mass and redshift dependent IA amplitude.

    Follows the functional form of Herle et al. (2026),
    arXiv:2607.00785, equations 12-14. The normalization and
    mass exponent evolve quadratically with redshift.

    The published calibration applies to central LRGs with
    halo masses of approximately 1e13 to 3e14 solar masses
    and redshifts up to 1.5.

    Args:
        z: Redshift values.
        a: Scale factor values supplied instead of z.
        halo_mass: Halo mass values.
        alpha0: Constant amplitude coefficient.
        beta0: Constant mass exponent coefficient.
        alpha1: Linear redshift amplitude coefficient.
        alpha2: Quadratic redshift amplitude coefficient.
        beta1: Linear redshift mass exponent coefficient.
        beta2: Quadratic redshift mass exponent coefficient.
        red_frac: Red galaxy fraction.
        pivot_halo_mass: Pivot halo mass.

    Returns:
        Halo mass and redshift dependent alignment amplitudes.

    Raises:
        ValueError: If coordinates or model parameters are invalid.
    """
    z = resolve_z(z, a=a)

    for name, value in (
        ("alpha0", alpha0),
        ("alpha1", alpha1),
        ("alpha2", alpha2),
        ("beta0", beta0),
        ("beta1", beta1),
        ("beta2", beta2),
    ):
        validate_finite(value, name=name)

    amplitude = alpha0 + z * (alpha1 + alpha2 * z)
    beta = beta0 + z * (beta1 + beta2 * z)

    return ia_mass_amp(
        a_ia=amplitude,
        halo_mass=halo_mass,
        beta=beta,
        red_frac=red_frac,
        pivot_halo_mass=pivot_halo_mass,
    )


@register_ia_model("la_lum_broken", family="la")
@register_ia_model("nla_lum_broken", family="nla")
def ia_lum_broken_amp(
    z: ArrayLike | None = None,
    *,
    a: ArrayLike | None = None,
    a_ia: float,
    luminosity_ratio: ArrayLike,
    break_ratio: float = 1.0,
    beta_low: float = 0.0,
    beta_high: float = 1.0,
    eta: float = 0.0,
    pivot_redshift: float = DEFAULT_PIVOT_REDSHIFT,
) -> NDArray[np.float64]:
    """Evaluate a broken luminosity power-law amplitude.

    Motivated by Fortuna et al. (2021), arXiv:2109.02556,
    with optional power-law redshift evolution.

    Args:
        z: Redshift values.
        a: Scale factor values supplied instead of z.
        a_ia: Amplitude at the luminosity break and pivot redshift.
        luminosity_ratio: Luminosity relative to a reference luminosity.
        break_ratio: Break luminosity relative to the same reference.
        beta_low: Power-law slope below the luminosity break.
        beta_high: Power-law slope above the luminosity break.
        eta: Redshift evolution exponent.
        pivot_redshift: Pivot redshift.

    Returns:
        Intrinsic alignment amplitudes.

    Raises:
        ValueError: If coordinates or model parameters are invalid.
    """
    luminosity_ratio = as_finite_float_array(
        luminosity_ratio, name="luminosity_ratio"
    )
    validate_positive(luminosity_ratio, name="luminosity_ratio")
    validate_positive(break_ratio, name="break_ratio")
    validate_finite(beta_low, name="beta_low")
    validate_finite(beta_high, name="beta_high")

    ratio = luminosity_ratio / break_ratio
    beta = np.where(ratio < 1.0, beta_low, beta_high)

    amplitude = ia_z_powlaw_amp(
        z,
        a=a,
        a_ia=a_ia,
        eta=eta,
        pivot_redshift=pivot_redshift,
    )

    return np.asarray(amplitude * ratio**beta, dtype=np.float64)


@register_ia_model("la_pop", family="la")
@register_ia_model("nla_pop", family="nla")
def ia_pop_amp(
    *,
    amps: ArrayLike,
    fracs: ArrayLike,
) -> NDArray[np.float64]:
    """Return the effective amplitude of mixed galaxy populations.

    Assumes deterministic linear or nonlinear alignment responses
    to the same underlying tidal field. Population fractions
    represent the relative weights of the populations in the
    combined shape sample.

    This prescription does not describe stochastic alignment
    correlations or independent satellite halo contributions.

    Args:
        amps: Population alignment amplitudes with shape
            (n_pop,) or (n_pop, n_z).
        fracs: Population fractions with shape (n_pop,) or
            (n_pop, n_z). Fractions must sum to unity at each
            redshift.

    Returns:
        Effective scalar or redshift dependent alignment amplitude.

    Raises:
        ValueError: If inputs have invalid shapes, contain nonfinite
            values, or have invalid population fractions.
    """
    amps = as_finite_float_array(amps, name="amps")
    fracs = as_finite_float_array(fracs, name="fracs")

    for name, values in (("amps", amps), ("fracs", fracs)):
        if values.ndim not in (1, 2) or values.size == 0:
            raise ValueError(
                f"{name} must have shape (n_pop,) or (n_pop, n_z)."
            )

    if amps.shape[0] != fracs.shape[0]:
        raise ValueError("Population counts must match.")

    validate_frac(fracs, name="fracs")

    if not np.allclose(np.sum(fracs, axis=0), 1.0, rtol=0.0, atol=1e-10):
        raise ValueError("Population fractions must sum to unity.")

    if amps.ndim < fracs.ndim:
        amps = amps[:, None]
    elif fracs.ndim < amps.ndim:
        fracs = fracs[:, None]

    return np.asarray(np.sum(amps * fracs, axis=0), dtype=np.float64)


def ia_response(
    growth_factor: ArrayLike,
    omega_m: float,
    *,
    amplitude: ArrayLike | float,
    c1_rho_critical: float = C1_RHO_CRITICAL,
) -> NDArray[np.float64]:
    """Return the IA response multiplying the matter power spectrum.

    Args:
        growth_factor: Linear growth factor evaluated at the redshifts of
            interest.
        omega_m: Present day matter density fraction.
        amplitude: IA amplitude. This may be a scalar or an array matching
            the shape of ``growth_factor``.
        c1_rho_critical: Conventional IA normalization ``C1 * rho_crit``.

    Returns:
        IA response factor used in ``P_deltaI = response * P_delta``.

    Raises:
        ValueError: If any growth factor value is not positive.
        ValueError: If ``omega_m`` is not positive.
        ValueError: If ``c1_rho_critical`` is not positive.
    """
    growth_factor = as_finite_float_array(growth_factor, name="growth_factor")
    amplitude = as_finite_float_array(amplitude, name="amplitude")

    validate_positive(growth_factor, name="growth_factor")
    validate_positive(omega_m, name="omega_m")
    validate_positive(c1_rho_critical, name="c1_rho_critical")

    prefactor = c1_rho_critical * omega_m / growth_factor

    return -amplitude * prefactor


def red_frac_from_lumfunc(
    z: ArrayLike | None = None,
    *,
    a: ArrayLike | None = None,
    red_lf: Any,
    all_lf: Any,
    m_bright: float,
    m_faint: float,
    n_m: int = 512,
) -> NDArray[np.float64]:
    """Return the red galaxy fraction using LFKit luminosity functions.

    Args:
        z: Redshift values where the red fraction should be evaluated.
        a: Scale factor values supplied instead of z.
        red_lf: LFKit luminosity function for the red galaxy population.
        all_lf: LFKit luminosity function or callable for the full galaxy
            population.
        m_bright: Bright absolute magnitude limit.
        m_faint: Faint absolute magnitude limit.
        n_m: Number of magnitude samples used by LFKit for the integral.

    Returns:
        Red galaxy fraction evaluated at each redshift.

    Raises:
        ValueError: If any redshift value is less than or equal to ``-1``.
        ValueError: If ``m_faint`` is not greater than ``m_bright``.
        ValueError: If ``n_m`` is less than two.
        ValueError: If LFKit returns values outside the interval from zero to one.
    """
    z = resolve_z(z, a=a)
    validate_greater_than(m_faint, threshold=m_bright, name="m_faint")
    validate_greater_than(n_m, threshold=1, name="n_m")

    fraction = np.empty_like(z, dtype=np.float64)

    for index, redshift in np.ndenumerate(z):
        fraction[index] = red_lf.fractions.red_fraction(
            float(redshift),
            all_lf,
            m_bright=m_bright,
            m_faint=m_faint,
            n_m=int(n_m),
        )

    validate_frac(fraction, name="red_frac")

    return fraction


@register_ia_model("la_lumfunc", family="la")
@register_ia_model("nla_lumfunc", family="nla")
def ia_lumfunc_amp(
    z: ArrayLike | None = None,
    *,
    a: ArrayLike | None = None,
    luminosity_weighted_average: ArrayLike,
    a_ia: float,
    red_frac: ArrayLike | float = 1.0,
    eta_low_z: float = 0.0,
    eta_high_z: float = 0.0,
    low_z_pivot: float = DEFAULT_LOW_Z_PIVOT_REDSHIFT,
    high_z_pivot: float = DEFAULT_HIGH_Z_PIVOT_REDSHIFT,
) -> NDArray[np.float64]:
    """Return a luminosity function weighted IA amplitude.

    Args:
        z: Redshift values where the amplitude should be evaluated. Values
            may be negative for future scale factors, but must be greater
            than ``-1``.
        a: Scale factor values supplied instead of z.
        luminosity_weighted_average: Luminosity dependent IA weight, usually
            computed from a luminosity function or galaxy sample.
        a_ia: Overall intrinsic alignment amplitude.
        red_frac: Red galaxy fraction multiplying the IA amplitude.
        eta_low_z: Power law redshift evolution applied at all redshifts.
        eta_high_z: Additional high redshift power law evolution.
        low_z_pivot: Pivot redshift for the low redshift evolution term. This
            may be negative, but must be greater than ``-1``.
        high_z_pivot: Redshift above which the high redshift evolution term is
            applied. This may be negative, but must be greater than ``-1``.

    Returns:
        Redshift, red fraction, and luminosity weighted IA amplitude.

    Raises:
        ValueError: If any redshift value is less than or equal to ``-1``.
        ValueError: If either redshift pivot is less than or equal to ``-1``.
        ValueError: If ``red_frac`` is outside the interval from zero to one.
    """
    z = resolve_z(z, a=a)
    luminosity_weighted_average = as_finite_float_array(
        luminosity_weighted_average,
        name="luminosity_weighted_average",
    )
    red_frac = as_finite_float_array(red_frac, name="red_frac")

    validate_greater_than(low_z_pivot, threshold=-1.0, name="low_z_pivot")
    validate_greater_than(high_z_pivot, threshold=-1.0, name="high_z_pivot")
    validate_frac(red_frac, name="red_frac")

    redshift_amplitude = a_ia * np.ones_like(z, dtype=np.float64)
    redshift_amplitude *= ((1.0 + z) / (1.0 + low_z_pivot)) ** eta_low_z
    redshift_amplitude *= np.where(
        z > high_z_pivot,
        ((1.0 + z) / (1.0 + high_z_pivot)) ** eta_high_z,
        1.0,
    )

    return redshift_amplitude * red_frac * luminosity_weighted_average


def ia_amp(
    model: str,
    **kwargs: Any,
) -> NDArray[np.float64]:
    """Return the amplitude of a registered alignment model.

    Args:
        model: Registered alignment model name.
        **kwargs: Physical parameters of the selected amplitude model.

    Returns:
        Intrinsic alignment amplitude.

    Raises:
        KeyError: If the model is not registered.
        ValueError: If the model does not return an alignment amplitude.
        TypeError: If model parameters are missing or unexpected.
    """
    function = get_model(model)

    if get_model_family(model) not in ("la", "nla"):
        raise ValueError(f"Model {model!r} requires explicit power spectra.")

    if "z" in signature(function).parameters:
        kwargs["z"] = resolve_z(
            kwargs.pop("z", None),
            a=kwargs.pop("a", None),
        )

    amplitude = function(**kwargs)

    return np.asarray(amplitude, dtype=np.float64)
