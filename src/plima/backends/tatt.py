"""Backend-independent TATT power spectrum calculations."""

from __future__ import annotations

from typing import Any

import numpy as np
from fastpt import FASTPT
from numpy.typing import ArrayLike
from scipy.interpolate import CubicSpline

from plima.backends.alignment import alignment_grid
from plima.backends.camb import matter_inputs as camb_inputs
from plima.backends.ccl import matter_inputs as ccl_inputs
from plima.backends.classy import matter_inputs as class_inputs
from plima.models.tatt import tatt_normalized_coefficients
from plima.utils.types import FloatArray
from plima.utils.validators import (
    as_finite_float_array,
    validate_non_negative,
    validate_positive,
)

__all__ = [
    "tatt_templates",
    "make_tatt_power_spectra",
    "tatt_grid",
    "interpolate_tatt_templates",
    "tatt_power_spectra",
]


def tatt_templates(
    k: ArrayLike,
    linear_power_z0: ArrayLike,
    *,
    low_extrap: float = -5.0,
    high_extrap: float = 3.0,
    pad_factor: float = 1.0,
    p_window: tuple[float, float] | None = None,
    c_window: float = 0.75,
    include_matter_1loop: bool = False,
) -> dict[str, FloatArray]:
    """Compute present-day TATT perturbation theory templates.

    Args:
        k: Evenly logarithmically spaced wavenumbers in Mpc^-1.
        linear_power_z0: Linear matter power at redshift zero in Mpc^3.
        low_extrap: Lower log10 wavenumber extrapolation limit.
        high_extrap: Upper log10 wavenumber extrapolation limit.
        pad_factor: FFTLog padding relative to the input grid size.
        p_window: FAST-PT power spectrum tapering window.
        c_window: FAST-PT coefficient tapering parameter.
        include_matter_1loop: Whether to include the one-loop
            matter power correction.

    Returns:
        TATT templates and optional one-loop matter correction.

    Raises:
        ValueError: If the input grids or numerical settings are invalid.
    """
    k = as_finite_float_array(k, name="k")
    power = as_finite_float_array(
        linear_power_z0,
        name="linear_power_z0",
    )

    validate_positive(k, name="k")
    validate_positive(power, name="linear_power_z0")

    if k.ndim != 1 or k.size < 4 or k.size % 2:
        raise ValueError(
            "k must be a one-dimensional grid with an even "
            "number of at least four points."
        )

    if power.shape != k.shape:
        raise ValueError("linear_power_z0 must have the same shape as k.")

    spacing = np.diff(np.log(k))

    if np.any(spacing <= 0) or not np.allclose(
        spacing,
        spacing[0],
        rtol=1e-8,
        atol=1e-12,
    ):
        raise ValueError("k must be increasing and logarithmically spaced.")

    if not np.isfinite(pad_factor) or pad_factor < 0:
        raise ValueError("pad_factor must be finite and non-negative.")

    if not np.isfinite(low_extrap) or low_extrap >= np.log10(k[0]):
        raise ValueError(
            "low_extrap must lie below the input wavenumber grid."
        )

    if not np.isfinite(high_extrap) or high_extrap <= np.log10(k[-1]):
        raise ValueError(
            "high_extrap must lie above the input wavenumber grid."
        )

    if not np.isfinite(c_window) or not 0 <= c_window <= 1:
        raise ValueError("c_window must lie between zero and one.")

    if p_window is not None:
        window = as_finite_float_array(p_window, name="p_window")

        if window.shape != (2,) or np.any(window < 0):
            raise ValueError("p_window must contain two non-negative values.")

    calculator = FASTPT(
        k,
        low_extrap=low_extrap,
        high_extrap=high_extrap,
        n_pad=int(pad_factor * k.size),
    )

    options = {
        "P_window": p_window,
        "C_window": c_window,
    }

    ta = calculator.IA_ta(power, **options)
    tt = calculator.IA_tt(power, **options)
    mix = calculator.IA_mix(power, **options)

    templates = {
        "a00e": ta[0],
        "c00e": ta[1],
        "a0e0e": ta[2],
        "a0b0b": ta[3],
        "ae2e2": tt[0],
        "ab2b2": tt[1],
        "a0e2": mix[0],
        "b0e2": mix[1],
        "d0ee2": mix[2],
        "d0bb2": mix[3],
    }

    if include_matter_1loop:
        templates["matter_1loop"] = calculator.one_loop_dd(power, **options)[0]

    return templates


def tatt_power_spectra(
    matter_power: ArrayLike,
    growth_factor: ArrayLike,
    templates: dict[str, FloatArray],
    *,
    c1: ArrayLike,
    c2: ArrayLike,
    cdelta: ArrayLike,
    return_ia_bb: bool = False,
) -> dict[str, FloatArray]:
    """Assemble TATT intrinsic alignment power spectra.

    Args:
        matter_power: Leading matter power with shape (n_z, n_k).
        growth_factor: Normalized growth factor with shape (n_z,).
        templates: Present-day TATT perturbation theory templates.
        c1: Normalized tidal alignment coefficient.
        c2: Normalized tidal torquing coefficient.
        cdelta: Normalized density weighting coefficient.
        return_ia_bb: Whether to include the intrinsic B-mode spectrum.

    Returns:
        Intrinsic alignment spectra with shape (n_z, n_k).

    Raises:
        ValueError: If the input arrays have incompatible shapes.
    """
    matter_power = as_finite_float_array(
        matter_power,
        name="matter_power",
    )
    growth = as_finite_float_array(
        growth_factor,
        name="growth_factor",
    )

    validate_positive(growth, name="growth_factor")
    validate_non_negative(matter_power, name="matter_power")

    if (
        matter_power.ndim != 2
        or growth.ndim != 1
        or matter_power.shape[0] != growth.size
        or matter_power.size == 0
    ):
        raise ValueError(
            "Expected matter_power with shape (n_z, n_k) "
            "and growth_factor with shape (n_z,)."
        )

    nk = matter_power.shape[1]

    required = {
        "a00e",
        "c00e",
        "a0e0e",
        "a0b0b",
        "ae2e2",
        "ab2b2",
        "a0e2",
        "b0e2",
        "d0ee2",
        "d0bb2",
    }

    if set(templates) != required:
        raise ValueError("Expected all ten TATT templates.")

    templates = {
        name: as_finite_float_array(template, name=name)
        for name, template in templates.items()
    }

    for name, template in templates.items():
        if template.shape != (nk,):
            raise ValueError(f"Template {name!r} must have shape (n_k,).")

    c1 = np.broadcast_to(
        as_finite_float_array(c1, name="c1"),
        growth.shape,
    )[:, None]

    c2 = np.broadcast_to(
        as_finite_float_array(c2, name="c2"),
        growth.shape,
    )[:, None]

    cd = np.broadcast_to(
        as_finite_float_array(cdelta, name="cdelta"),
        growth.shape,
    )[:, None]

    g4 = growth[:, None] ** 4

    td = templates["a00e"] + templates["c00e"]
    t2 = templates["a0e2"] + templates["b0e2"]

    gi = c1 * matter_power + g4 * (cd * td + c2 * t2)

    ee = c1**2 * matter_power + g4 * (
        2 * c1 * cd * td
        + cd**2 * templates["a0e0e"]
        + c2**2 * templates["ae2e2"]
        + 2 * c1 * c2 * t2
        + 2 * cd * c2 * templates["d0ee2"]
    )

    spectra = {
        "matter_intrinsic": gi,
        "intrinsic_intrinsic": ee,
    }

    if return_ia_bb:
        spectra["intrinsic_intrinsic_bb"] = g4 * (
            cd**2 * templates["a0b0b"]
            + c2**2 * templates["ab2b2"]
            + 2 * cd * c2 * templates["d0bb2"]
        )

    return spectra


def tatt_grid(
    *,
    log10k_min: float = -4.0,
    log10k_max: float = 2.0,
    nk_per_decade: int = 40,
) -> FloatArray:
    """Construct the internal logarithmic FAST-PT grid.

    Args:
        log10k_min: Minimum log10 wavenumber in inverse Mpc.
        log10k_max: Maximum log10 wavenumber in inverse Mpc.
        nk_per_decade: Number of samples per wavenumber decade.

    Returns:
        Increasing logarithmic grid with an even number of points.

    Raises:
        ValueError: If the grid parameters are invalid.
    """
    if (
        not np.isfinite(log10k_min)
        or not np.isfinite(log10k_max)
        or log10k_min >= log10k_max
    ):
        raise ValueError("Invalid FAST-PT wavenumber limits.")

    if not isinstance(nk_per_decade, (int, np.integer)) or nk_per_decade <= 0:
        raise ValueError("nk_per_decade must be a positive integer.")

    size = max(
        4,
        int(np.ceil((log10k_max - log10k_min) * nk_per_decade)),
    )
    size += size % 2

    return np.logspace(log10k_min, log10k_max, size)


def interpolate_tatt_templates(
    k: FloatArray,
    k_pt: FloatArray,
    templates: dict[str, FloatArray],
) -> dict[str, FloatArray]:
    """Interpolate signed TATT templates onto an output grid.

    Args:
        k: Validated output wavenumbers in inverse Mpc.
        k_pt: Internal FAST-PT wavenumbers in inverse Mpc.
        templates: Present-day perturbation theory templates.

    Returns:
        Templates evaluated on the requested wavenumber grid.

    Raises:
        ValueError: If the output grid exceeds the internal grid.
    """
    if k[0] < k_pt[0] or k[-1] > k_pt[-1]:
        raise ValueError("Requested grid lies outside the TATT power range.")

    return {
        name: CubicSpline(np.log(k_pt), values, extrapolate=False)(np.log(k))
        for name, values in templates.items()
    }


def make_tatt_power_spectra(
    cosmo: Any,
    *,
    k: ArrayLike,
    z: ArrayLike,
    backend: str = "ccl",
    model: str = "tatt",
    matter_power_kind: str = "nonlinear",
    log10k_min: float = -4.0,
    log10k_max: float = 2.0,
    nk_per_decade: int = 40,
    low_extrap: float = -5.0,
    high_extrap: float = 3.0,
    pad_factor: float = 1.0,
    p_window: tuple[float, float] | None = None,
    c_window: float = 0.75,
    k_cutoff: float | None = None,
    n_exp_cutoff: float = 4.0,
    growth_k: float = 0.01,
    return_ia_bb: bool = False,
    **kwargs: Any,
) -> dict[str, FloatArray]:
    """Evaluate TA, TT or TATT spectra using a cosmological backend.

    Args:
        cosmo: Cosmology or results object of the selected backend.
        k: Increasing output wavenumbers in inverse Mpc.
        z: Increasing nonnegative redshifts.
        backend: Cosmological backend: ccl, camb, or class.
        model: Tidal alignment model: ta, tt, or tatt.
        matter_power_kind: Leading matter power prescription:
            linear, nonlinear, or pt (one-loop perturbation theory).
        log10k_min: Lower internal log10 wavenumber limit.
        log10k_max: Upper internal log10 wavenumber limit.
        nk_per_decade: Internal samples per wavenumber decade.
        low_extrap: Lower log10 wavenumber extrapolation limit.
        high_extrap: Upper log10 wavenumber extrapolation limit.
        pad_factor: FFTLog padding relative to the internal grid size.
        p_window: FAST-PT power spectrum tapering window.
        c_window: FAST-PT coefficient tapering parameter.
        k_cutoff: Optional exponential cutoff in inverse Mpc.
        n_exp_cutoff: Exponential cutoff power.
        growth_k: CAMB reference wavenumber for linear growth.
        return_ia_bb: Whether to include the intrinsic B-mode spectrum.
        **kwargs: Physical TATT model parameters.

    Returns:
        Power spectrum arrays with shape (n_z, n_k) in Mpc cubed.
    """
    k, z = alignment_grid(k, z)

    if matter_power_kind not in ("linear", "nonlinear", "pt"):
        raise ValueError("matter_power_kind must be linear, nonlinear, or pt.")

    if k_cutoff is not None:
        if not np.isfinite(k_cutoff) or k_cutoff <= 0:
            raise ValueError("k_cutoff must be finite and positive.")

    if not np.isfinite(n_exp_cutoff) or n_exp_cutoff <= 0:
        raise ValueError("n_exp_cutoff must be finite and positive.")

    backends = {
        "ccl": ccl_inputs,
        "camb": camb_inputs,
        "class": class_inputs,
    }

    if backend not in backends:
        raise ValueError(f"Unsupported backend {backend!r}.")

    inputs = backends[backend]
    options = {"growth_k": growth_k} if backend == "camb" else {}

    k_pt = tatt_grid(
        log10k_min=log10k_min,
        log10k_max=log10k_max,
        nk_per_decade=nk_per_decade,
    )

    if k[0] < k_pt[0] or k[-1] > k_pt[-1]:
        raise ValueError("Requested grid lies outside the TATT power range.")

    linear_power, _, _ = inputs(
        cosmo,
        k=k_pt,
        z=np.array([0.0]),
        nonlinear=False,
        **options,
    )

    templates = tatt_templates(
        k_pt,
        linear_power[0],
        low_extrap=low_extrap,
        high_extrap=high_extrap,
        pad_factor=pad_factor,
        p_window=p_window,
        c_window=c_window,
        include_matter_1loop=matter_power_kind == "pt",
    )
    templates = interpolate_tatt_templates(k, k_pt, templates)

    matter_power, growth, omega_m = inputs(
        cosmo,
        k=k,
        z=z,
        nonlinear=matter_power_kind == "nonlinear",
        **options,
    )

    if matter_power_kind == "pt":
        correction = templates.pop("matter_1loop")
        matter_power = matter_power + growth[:, None] ** 4 * correction

    coefficients = tatt_normalized_coefficients(
        z,
        growth_factor=growth,
        omega_m=omega_m,
        model=model,
        **kwargs,
    )

    spectra = tatt_power_spectra(
        matter_power,
        growth,
        templates,
        **coefficients,
        return_ia_bb=return_ia_bb,
    )

    if k_cutoff is not None:
        window = np.exp(-((k / k_cutoff) ** n_exp_cutoff))
        spectra = {name: power * window for name, power in spectra.items()}

    return spectra
