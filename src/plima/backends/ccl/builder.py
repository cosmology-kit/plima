"""Intrinsic alignment power spectrum interface."""

from __future__ import annotations

from typing import Any

import pyccl as ccl

from plima.backends.ccl.spectrum_registry import get_spectrum_model

__all__ = ["ia_power_spectra"]


def ia_power_spectra(
    cosmo: ccl.Cosmology,
    model: str,
    **kwargs: Any,
) -> dict[str, ccl.Pk2D]:
    """Evaluate intrinsic alignment power spectra.

    Args:
        cosmo: CCL cosmology.
        model: Registered intrinsic alignment model name.
        **kwargs: Parameters of the selected spectrum model.

    Returns:
        Intrinsic alignment power spectra.

    Raises:
        KeyError: If the model is not registered.
        TypeError: If model parameters are missing or unexpected.
    """
    return get_spectrum_model(model)(cosmo, **kwargs)
