"""Shared halo model intrinsic alignment power spectra."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pyccl as ccl
from numpy.typing import ArrayLike

from plima.backends.ccl import (
    make_cosmology_calculator,
    pk2d_from_array,
    pk_grid,
)
from plima.models.alignment import ia_response
from plima.models.model_registry import get_model, get_model_family
from plima.utils.constants import C1_RHO_CRITICAL
from plima.utils.converters import (
    redshift_to_scale_factor,
    resolve_z,
    scale_factor_to_redshift,
)
from plima.utils.types import FloatArray
from plima.utils.validators import (
    as_finite_float_array,
    validate_grid,
    validate_positive,
)

__all__ = [
    "halo_central_response",
    "halo_pk_components",
    "halo_windowed_pk",
    "make_halo_pk",
]


def halo_central_response(
    cosmo: Any,
    a: ArrayLike,
    *,
    a_ia: ArrayLike = 1.0,
    c1_rho_critical: float = C1_RHO_CRITICAL,
) -> FloatArray:
    """Return the signed central intrinsic alignment response.

    Args:
        cosmo: CCL cosmology or cosmology calculator.
        a: Scale factor values.
        a_ia: Intrinsic alignment amplitude.
        c1_rho_critical: Positive IA normalization constant.

    Returns:
        Signed alignment response evaluated at each scale factor.

    Raises:
        ValueError: If any numerical input is not finite.
        ValueError: If any scale factor value is not positive.
        ValueError: If scale factor values are not one dimensional.
    """
    a = as_finite_float_array(a, name="a")

    if a.ndim != 1:
        msg = "a must be one dimensional."
        raise ValueError(msg)

    validate_positive(a, name="a")
    return ia_response(
        cosmo.growth_factor(a),
        cosmo["Omega_m"],
        amplitude=a_ia,
        c1_rho_critical=c1_rho_critical,
    )


def halo_pk_components(
    cosmo: Any,
    *,
    k: ArrayLike,
    z: ArrayLike | None = None,
    a: ArrayLike | None = None,
    model: str = "halo",
    mass_def: str | ccl.halos.MassDef | None = None,
    hmc: ccl.halos.HMCalculator | None = None,
    concentration: ccl.halos.Concentration | None = None,
    hod_kwargs: dict[str, Any] | None = None,
    use_linear_2h: bool = True,
    include_2h: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    """Return CCL halo model IA power spectrum components.

    Central alignments use the shared signed linear alignment response.
    Satellite alignments retain the native CCL Fourier sign convention.
    Satellite profiles, galaxy number density normalization, and halo
    integrals are evaluated by CCL.

    Args:
        cosmo: CCL cosmology or cosmology calculator.
        k: Comoving wavenumber array in inverse Mpc.
        z: Increasing nonnegative redshifts.
        a: Decreasing scale factors supplied instead of z.
        model: Registered halo model parameterization.
        mass_def: Halo mass definition. Defaults to the calculator's mass
            definition if supplied, otherwise ``200m``.
        hmc: Optional CCL halo model calculator.
        concentration: Optional CCL concentration relation.
        hod_kwargs: Additional keyword arguments for SatelliteShearHOD.
        use_linear_2h: If True, use linear matter power for two halo terms.
        include_2h: Whether to calculate explicit two halo contributions.
        **kwargs: Physical model parameters.

    Returns:
        Dictionary containing CCL ``Pk2D`` component spectra.

    Raises:
        ValueError: If any numerical input is not finite.
        ValueError: If any wavenumber or scale factor value is not positive.
    """
    k, z = validate_grid(k, resolve_z(z, a=a))
    a = redshift_to_scale_factor(z[::-1])
    parameters = _resolve_halo_params(model, a, **kwargs)

    return _halo_components(
        cosmo,
        k=k,
        a=a,
        parameters=parameters,
        mass_def=mass_def,
        hmc=hmc,
        concentration=concentration,
        hod_kwargs=hod_kwargs,
        use_linear_2h=use_linear_2h,
        include_2h=include_2h,
    )


def _halo_grid(
    k: ArrayLike,
    a: ArrayLike,
) -> tuple[FloatArray, FloatArray]:
    """Validate halo model calculation grids.

    Args:
        k: Wavenumber grid in inverse Mpc.
        a: Scale factor grid.

    Returns:
        Validated wavenumber and scale factor arrays.

    Raises:
        ValueError: If either grid is invalid.
    """
    k = as_finite_float_array(k, name="k")
    a = as_finite_float_array(a, name="a")

    if k.ndim != 1:
        msg = "k must be one dimensional."
        raise ValueError(msg)

    if a.ndim != 1:
        msg = "a must be one dimensional."
        raise ValueError(msg)

    if k.size == 0 or a.size == 0:
        msg = "k and a must be nonempty."
        raise ValueError(msg)

    validate_positive(k, name="k")
    validate_positive(a, name="a")
    return k, a


def _resolve_halo_params(
    model: str,
    a: FloatArray,
    **kwargs: Any,
) -> dict[str, FloatArray]:
    """Evaluate the registered halo model on the scale factor grid.

    Args:
        model: Registered halo model name.
        a: Scale factor grid.
        **kwargs: Physical model parameters.

    Returns:
        Evaluated central and satellite alignment parameters.

    Raises:
        ValueError: If the model family or parameter arrays are invalid.
    """
    if get_model_family(model) != "halo":
        raise ValueError(f"{model!r} is not a halo model.")

    values = get_model(model)(scale_factor_to_redshift(a), **kwargs)

    parameters = {}
    for name in ("a_ia", "a1h", "b"):
        array = as_finite_float_array(values[name], name=name)
        parameters[name] = np.broadcast_to(array, a.shape)

    if not np.all(parameters["b"] == parameters["b"][0]):
        raise ValueError("The satellite slope b must be constant.")

    return parameters


def _halo_components(
    cosmo: Any,
    *,
    k: FloatArray,
    a: FloatArray,
    parameters: dict[str, FloatArray],
    mass_def: str | ccl.halos.MassDef | None,
    hmc: ccl.halos.HMCalculator | None,
    concentration: ccl.halos.Concentration | None,
    hod_kwargs: dict[str, Any] | None,
    use_linear_2h: bool,
    include_2h: bool,
) -> dict[str, ccl.Pk2D]:
    """Calculate halo spectra from evaluated physical parameters.

    Args:
        cosmo: CCL cosmology or cosmology calculator.
        k: Wavenumber grid in inverse Mpc.
        a: Scale factor grid.
        parameters: Evaluated halo alignment parameters.
        mass_def: Halo mass definition.
        hmc: Optional halo model calculator.
        concentration: Optional concentration relation.
        hod_kwargs: Additional satellite profile parameters.
        use_linear_2h: Whether to use linear two halo matter power.
        include_2h: Whether to calculate two halo contributions.

    Returns:
        Halo model component power spectra.
    """
    if mass_def is None:
        mass_def = hmc.mass_def if hmc is not None else "200m"

    mass_def = ccl.halos.MassDef.create_instance(mass_def)

    if hmc is None:
        hmc = ccl.halos.HMCalculator(
            mass_function=ccl.halos.MassFuncTinker10(mass_def=mass_def),
            halo_bias=ccl.halos.HaloBiasTinker10(mass_def=mass_def),
            mass_def=mass_def,
        )
    elif hmc.mass_def != mass_def:
        msg = "hmc and mass_def must use the same mass definition."
        raise ValueError(msg)

    if concentration is None:
        concentration = ccl.halos.ConcentrationDuffy08(mass_def=mass_def)
    elif concentration.mass_def != mass_def:
        msg = "concentration and mass_def must use the same mass definition."
        raise ValueError(msg)

    hod_kwargs = {} if hod_kwargs is None else dict(hod_kwargs)

    reserved = {"mass_def", "concentration", "a1h", "b"}
    if reserved.intersection(hod_kwargs):
        msg = "hod_kwargs cannot override explicit halo model parameters."
        raise ValueError(msg)

    satellite_shear = ccl.halos.SatelliteShearHOD(
        concentration=concentration,
        mass_def=mass_def,
        a1h=float(parameters["a1h"][0]),
        b=float(parameters["b"][0]),
        **hod_kwargs,
    )

    matter_profile = ccl.halos.HaloProfileNFW(
        mass_def=mass_def,
        concentration=concentration,
        truncated=True,
        fourier_analytic=True,
    )

    satellite_amplitude = parameters["a1h"]

    def evaluate_satellite_integral(
        function: Callable[..., FloatArray],
        *profiles: Any,
        **kwargs: Any,
    ) -> FloatArray:
        """Evaluate a halo integral with evolving satellite alignment."""
        if np.all(satellite_amplitude == satellite_amplitude[0]):
            return function(cosmo, hmc, k, a, *profiles, **kwargs)

        values = np.empty((a.size, k.size))

        for i, aa in enumerate(a):
            satellite_shear.update_parameters(
                a1h=float(satellite_amplitude[i]),
            )
            values[i] = function(cosmo, hmc, k, aa, *profiles, **kwargs)

        return values

    def satellite_power(
        profile: Any,
        **kwargs: Any,
    ) -> ccl.Pk2D:
        """Return a satellite alignment power spectrum."""
        values = evaluate_satellite_integral(
            ccl.halos.halomod_power_spectrum,
            profile,
            **kwargs,
        )
        return pk2d_from_array(k=k, a=a, pk=values)

    ii_1h_ss = satellite_power(
        satellite_shear,
        prof_2pt=ccl.halos.Profile2ptHOD(),
        get_2h=False,
    )

    gi_1h_s = satellite_power(
        matter_profile,
        prof2=satellite_shear,
        get_2h=False,
    )

    if not include_2h:
        return {
            "ii_1h_ss": ii_1h_ss,
            "gi_1h_s": gi_1h_s,
        }

    central_response = halo_central_response(cosmo, a, a_ia=parameters["a_ia"])

    pk_matter = (
        cosmo.get_linear_power() if use_linear_2h else cosmo.get_nonlin_power()
    )
    matter_power = pk_matter(k, a)

    matter_power = pk_grid(
        matter_power,
        k=k,
        a=a,
        name="matter_power",
    )

    central_matter_pk = pk2d_from_array(
        k=k,
        a=a,
        pk=central_response[:, None] * matter_power,
    )

    ii_2h_ss = satellite_power(
        satellite_shear,
        get_1h=False,
        p_of_k_a=pk_matter,
    )

    satellite_bias = evaluate_satellite_integral(
        ccl.halos.halomod_bias_1pt,
        satellite_shear,
    )

    satellite_bias_pk = pk2d_from_array(
        k=k,
        a=a,
        pk=satellite_bias,
    )

    ii_2h_cs = central_matter_pk * satellite_bias_pk

    ii_2h_cc = pk2d_from_array(
        k=k,
        a=a,
        pk=central_response[:, None] ** 2 * matter_power,
    )

    gi_2h_s = satellite_power(
        matter_profile,
        prof2=satellite_shear,
        get_1h=False,
        p_of_k_a=pk_matter,
    )

    gi_2h_c = central_matter_pk

    return {
        "ii_1h_ss": ii_1h_ss,
        "ii_2h_ss": ii_2h_ss,
        "ii_2h_cs": ii_2h_cs,
        "ii_2h_cc": ii_2h_cc,
        "ii_total": ii_1h_ss + ii_2h_ss + 2 * ii_2h_cs + ii_2h_cc,
        "gi_1h_s": gi_1h_s,
        "gi_2h_s": gi_2h_s,
        "gi_2h_c": gi_2h_c,
        "gi_total": gi_1h_s + gi_2h_s + gi_2h_c,
    }


def halo_windowed_pk(
    cosmo: Any,
    *,
    k: ArrayLike,
    z: ArrayLike | None = None,
    a: ArrayLike | None = None,
    ia_pk: dict[str, Any],
    a_ia: ArrayLike = 1.0,
    k_1h: float | None = None,
    k_2h: float | None = None,
) -> dict[str, Any]:
    """Return windowed CCL halo model IA spectra.

    The prescription combines damped nonlinear alignment spectra with
    windowed one halo satellite contributions, following the approach
    of Fortuna et al. (2021, arXiv:2003.02700).

    Args:
        cosmo: CCL cosmology or cosmology calculator.
        k: Comoving wavenumber array in inverse Mpc.
        z: Increasing nonnegative redshifts.
        a: Decreasing scale factors supplied instead of z.
        ia_pk: Output from
            ``halo_pk_components``.
        a_ia: Effective central intrinsic alignment amplitude,
            scalar or array aligned with the supplied coordinate.
        k_1h: One halo transition scale in inverse Mpc. If None, use ``4 * cosmo["h"]``.
        k_2h: Two halo damping scale in inverse Mpc. If None, use ``6 * cosmo["h"]``.

    Returns:
        Dictionary containing combined spectra and components.

    Raises:
        KeyError: If required spectra are missing.
        ValueError: If any numerical input is not finite.
        ValueError: If any wavenumber, scale factor, or transition scale is not
            positive.
    """
    k, z = validate_grid(k, resolve_z(z, a=a))
    a = redshift_to_scale_factor(z[::-1])
    a_ia = as_finite_float_array(a_ia, name="a_ia")
    a_ia = np.broadcast_to(a_ia, z.shape)[::-1]

    return _halo_windowed_pk(
        cosmo,
        k=k,
        a=a,
        ia_pk=ia_pk,
        a_ia=a_ia,
        k_1h=k_1h,
        k_2h=k_2h,
    )


def _halo_windowed_pk(
    cosmo: Any,
    *,
    k: FloatArray,
    a: FloatArray,
    ia_pk: dict[str, Any],
    a_ia: FloatArray,
    k_1h: float | None,
    k_2h: float | None,
) -> dict[str, Any]:
    """Compute windowed spectra on a validated CCL grid.

    Args:
        cosmo: CCL cosmology or cosmology calculator.
        k: Increasing wavenumber grid.
        a: Increasing scale factor grid.
        ia_pk: Halo power spectrum components.
        a_ia: Central alignment amplitudes aligned with a.
        k_1h: One halo transition scale.
        k_2h: Two halo damping scale.

    Returns:
        Windowed intrinsic alignment power spectra.
    """
    if k_1h is None:
        k_1h = 4.0 * cosmo["h"]
    if k_2h is None:
        k_2h = 6.0 * cosmo["h"]

    validate_positive(k_1h, name="k_1h")
    validate_positive(k_2h, name="k_2h")

    central_response = halo_central_response(cosmo, a, a_ia=a_ia)
    matter_power = pk_grid(
        cosmo.nonlin_matter_power(k, a),
        k=k,
        a=a,
        name="matter_power",
    )

    two_halo_window = np.exp(-((k / k_2h) ** 2)).reshape(1, -1)
    one_halo_window = (1.0 - np.exp(-((k / k_1h) ** 2))).reshape(1, -1)

    ii_nla = pk2d_from_array(
        k=k,
        a=a,
        pk=central_response[:, None] ** 2 * matter_power * two_halo_window,
    )

    gi_nla = pk2d_from_array(
        k=k,
        a=a,
        pk=central_response[:, None] * matter_power * two_halo_window,
    )

    ii_1h_values = pk_grid(ia_pk["ii_1h_ss"](k, a), k=k, a=a, name="ii_1h_ss")
    gi_1h_values = pk_grid(ia_pk["gi_1h_s"](k, a), k=k, a=a, name="gi_1h_s")

    ii_1h = pk2d_from_array(
        k=k,
        a=a,
        pk=ii_1h_values * one_halo_window,
    )

    gi_1h = pk2d_from_array(
        k=k,
        a=a,
        pk=gi_1h_values * one_halo_window,
    )

    return {
        "ii": ii_nla + ii_1h,
        "gi": gi_nla + gi_1h,
        "ii_nla": ii_nla,
        "gi_nla": gi_nla,
        "ii_1h": ii_1h,
        "gi_1h": gi_1h,
    }


def _halo_pk(
    cosmo: Any,
    *,
    k: ArrayLike,
    a: ArrayLike,
    model: str = "halo",
    k_1h: float | None = None,
    k_2h: float | None = None,
    mass_def: str | ccl.halos.MassDef | None = None,
    hmc: ccl.halos.HMCalculator | None = None,
    concentration: ccl.halos.Concentration | None = None,
    hod_kwargs: dict[str, Any] | None = None,
    use_linear_2h: bool = True,
    prescription: str = "windowed",
    **kwargs: Any,
) -> dict[str, ccl.Pk2D]:
    """Return halo model intrinsic alignment power spectra.

    The full prescription combines explicit one and two halo terms.
    The windowed prescription combines nonlinear central alignment
    spectra with satellite one halo terms using the transition windows
    of Fortuna et al. (2021, arXiv:2003.02700).

    This is an effective halo model rather than a reproduction of the
    population-dependent Fortuna model. Galaxy population fractions and
    luminosity dependence are not calculated explicitly and may be
    incorporated into effective alignment amplitudes.

    Satellite shear profiles and their radial cutoff conventions are
    inherited from the installed CCL version.

    Args:
        cosmo: CCL cosmology or cosmology calculator.
        k: Comoving wavenumber array in inverse Mpc.
        a: Scale factor array.
        model: Registered halo model parameterization.
        k_1h: One halo transition scale in inverse Mpc.
        k_2h: Two halo damping scale in inverse Mpc.
        mass_def: Halo mass definition. Defaults to the calculator's mass
            definition if supplied, otherwise ``200m``.
        hmc: Optional CCL halo model calculator.
        concentration: Optional CCL concentration relation.
        hod_kwargs: Additional keyword arguments for SatelliteShearHOD.
        use_linear_2h: Whether to use linear matter power for the full
            prescription.
        prescription: Either ``full`` or ``windowed``.
        **kwargs: Physical model parameters.

    Returns:
        Matter intrinsic and intrinsic intrinsic power spectra.
    """
    if prescription not in ("full", "windowed"):
        msg = "prescription must be 'full' or 'windowed'."
        raise ValueError(msg)

    if prescription == "full" and (k_1h is not None or k_2h is not None):
        msg = "Windowing scales require the windowed prescription."
        raise ValueError(msg)

    k, a = _halo_grid(k, a)
    parameters = _resolve_halo_params(model, a, **kwargs)

    components = _halo_components(
        cosmo,
        k=k,
        a=a,
        parameters=parameters,
        mass_def=mass_def,
        hmc=hmc,
        concentration=concentration,
        hod_kwargs=hod_kwargs,
        use_linear_2h=use_linear_2h,
        include_2h=prescription == "full",
    )

    if prescription == "full":
        return {
            "matter_intrinsic": components["gi_total"],
            "intrinsic_intrinsic": components["ii_total"],
        }

    spectra = _halo_windowed_pk(
        cosmo,
        k=k,
        a=a,
        ia_pk=components,
        a_ia=parameters["a_ia"],
        k_1h=k_1h,
        k_2h=k_2h,
    )

    return {
        "matter_intrinsic": spectra["gi"],
        "intrinsic_intrinsic": spectra["ii"],
    }


def make_halo_pk(
    cosmo: Any,
    *,
    k: ArrayLike,
    z: ArrayLike,
    backend: str = "ccl",
    calculator_options: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, ccl.Pk2D] | dict[str, FloatArray]:
    """Evaluate halo model intrinsic alignment power spectra.

    Args:
        cosmo: Cosmology of the selected backend.
        k: Increasing wavenumbers in inverse Mpc.
        z: Increasing nonnegative redshifts.
        backend: Cosmological backend: ccl, camb, or class.
        calculator_options: Optional external cosmology calculator settings.
        **kwargs: Halo model parameters.

    Returns:
        Matter intrinsic and intrinsic intrinsic power spectra.
        CCL returns Pk2D objects. CAMB and CLASS return arrays
        with shape (n_z, n_k).

    Raises:
        ValueError: If the backend or grids are invalid.
    """
    k, z = validate_grid(k, z)

    if backend not in ("ccl", "camb", "class"):
        raise ValueError(f"Unsupported backend {backend!r}.")

    if k.size < 4 or z.size < 4:
        raise ValueError(
            "The halo model requires at least four wavenumbers and redshifts."
        )

    if backend != "ccl":
        nonlinear = kwargs.get(
            "prescription", "windowed"
        ) == "windowed" or not kwargs.get("use_linear_2h", True)

        cosmo = make_cosmology_calculator(
            cosmo,
            backend=backend,
            k=k,
            z=z,
            nonlinear=nonlinear,
            **(calculator_options or {}),
        )

    elif calculator_options is not None:
        raise ValueError(
            "Calculator options are only supported for CAMB and CLASS."
        )

    a = redshift_to_scale_factor(z[::-1])

    spectra = _halo_pk(
        cosmo,
        k=k,
        a=a,
        **kwargs,
    )

    if backend == "ccl":
        return spectra

    return {
        name: np.asarray(power(k, a))[::-1] for name, power in spectra.items()
    }
