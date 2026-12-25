"""Backend-independent TATT power spectrum calculations."""

from __future__ import annotations

import numpy as np
from fastpt import FASTPT
from numpy.typing import ArrayLike

from plima.utils.types import FloatArray
from plima.utils.validators import (
    as_finite_float_array,
    validate_non_negative,
    validate_positive,
)

__all__ = [
    "tatt_templates",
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

    Returns:
        Dictionary of ten one-dimensional TATT templates.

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

    return {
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
