"""Unified CCL backend for intrinsic alignment models."""

from __future__ import annotations

from inspect import signature
from typing import Any, TypedDict

import pyccl as ccl
from numpy.typing import ArrayLike

from plima.backends.ccl.alignment import make_ccl_alignment_power_spectra
from plima.backends.ccl.halo_model import make_ccl_halo_model_power_spectra
from plima.backends.ccl.tatt import make_ccl_tatt_power_spectra
from plima.models.model_registry import get_model, list_model_aliases

__all__ = ["CCLIAModel", "build_ccl_ia_model"]


class CCLIAModel(TypedDict):
    """CCL intrinsic alignment model and its power spectra."""

    model_name: str
    canonical_model_name: str
    family: str
    backend: str
    spectra: dict[str, ccl.Pk2D]
    metadata: dict[str, Any]


def build_ccl_ia_model(
    cosmo: ccl.Cosmology, model_name: str, z: ArrayLike, **kwargs: Any
) -> CCLIAModel:
    """Build CCL power spectra for a registered intrinsic alignment model.

    Args:
        cosmo: CCL cosmology.
        model_name: Registered intrinsic alignment model name or alias.
        z: Redshift grid of the intrinsic alignment model.
        **kwargs: Physical and numerical parameters of the selected model.

    Returns:
        Intrinsic alignment power spectra and associated model metadata.

    Raises:
        KeyError: If the model name is not registered.
        ValueError: If the model family is unsupported or its inputs are
            invalid.
        TypeError: If required model parameters are missing or unexpected
            parameters are supplied.
    """
    model_name = model_name.strip().lower()
    model_function = get_model(model_name)

    canonical_name = next(
        name
        for name, aliases in list_model_aliases().items()
        if model_name in (name, *aliases)
    )

    family = (
        "halo_model"
        if canonical_name == "halo_model"
        else canonical_name.split("_", maxsplit=1)[0]
    )

    if family in {"la", "nla"}:
        if "z" in signature(model_function).parameters:
            amplitude = model_function(z=z, **kwargs)
        else:
            amplitude = model_function(**kwargs)

        spectra = make_ccl_alignment_power_spectra(
            cosmo,
            z,
            amplitude=amplitude,
            nonlinear=family == "nla",
        )
        metadata = {"amplitude": amplitude}

    elif family == "tatt":
        result = make_ccl_tatt_power_spectra(cosmo, z, **kwargs)
        spectra = result["spectra"]
        metadata = {"raw_backend_result": result}

    elif family == "halo_model":
        result = make_ccl_halo_model_power_spectra(cosmo, **kwargs)
        spectra = {
            "matter_intrinsic": result["spectra"]["gi"],
            "intrinsic_intrinsic": result["spectra"]["ii"],
        }
        metadata = {"raw_backend_result": result}

    else:
        raise ValueError(f"Unsupported CCL IA model family: {family!r}.")

    return {
        "model_name": model_name,
        "canonical_model_name": canonical_name,
        "family": family,
        "backend": "ccl",
        "spectra": spectra,
        "metadata": metadata,
    }
