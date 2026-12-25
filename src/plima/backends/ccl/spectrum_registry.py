"""Registry for CCL intrinsic alignment power spectra."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import Any

import pyccl as ccl

from plima.models.alignment import ia_amplitude

__all__ = [
    "register_ia_spectra",
    "get_spectrum_model",
    "list_spectrum_models",
]

SpectrumFunction = Callable[..., dict[str, ccl.Pk2D]]

_SPECTRUM_REGISTRY: dict[str, SpectrumFunction] = {}


def register_ia_spectra(
    name: str,
    *,
    from_amplitude: bool = False,
    amplitude_requires_z: bool = True,
) -> Callable[[SpectrumFunction], SpectrumFunction]:
    """Register an intrinsic alignment spectrum function.

    Args:
        name: Unique model name.
        from_amplitude: Whether to evaluate the registered amplitude
            model before constructing power spectra.
        amplitude_requires_z: Whether the amplitude model accepts
            the redshift grid.

    Returns:
        Spectrum registration decorator.

    Raises:
        ValueError: If the model name is already registered.
    """
    name = name.strip().lower()

    def decorator(function: SpectrumFunction) -> SpectrumFunction:
        if name in _SPECTRUM_REGISTRY:
            raise ValueError(f"Spectrum model {name!r} is already registered.")

        if from_amplitude:

            @wraps(function)
            def evaluate(
                cosmo: ccl.Cosmology,
                *,
                z: Any,
                amplitude: Any = None,
                **kwargs: Any,
            ) -> dict[str, ccl.Pk2D]:
                if amplitude is None:
                    amplitude_kwargs = dict(kwargs)

                    if amplitude_requires_z:
                        amplitude_kwargs["z"] = z

                    amplitude = ia_amplitude(name, **amplitude_kwargs)
                elif kwargs:
                    raise TypeError(
                        "Supply either amplitude or physical parameters, "
                        "not both."
                    )

                return function(cosmo, z=z, amplitude=amplitude)

            _SPECTRUM_REGISTRY[name] = evaluate
        else:
            _SPECTRUM_REGISTRY[name] = function

        return function

    return decorator


def get_spectrum_model(name: str) -> SpectrumFunction:
    """Return a registered spectrum function.

    Args:
        name: Model name.

    Returns:
        Registered spectrum function.

    Raises:
        KeyError: If the model is not registered.
    """
    name = name.strip().lower()

    try:
        return _SPECTRUM_REGISTRY[name]
    except KeyError as error:
        available = ", ".join(list_spectrum_models())
        raise KeyError(
            f"Unknown spectrum model {name!r}. Available models: {available}."
        ) from error


def list_spectrum_models() -> tuple[str, ...]:
    """Return registered spectrum model names.

    Returns:
        Sorted tuple of model names.
    """
    return tuple(sorted(_SPECTRUM_REGISTRY))
