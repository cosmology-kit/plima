"""Registry for intrinsic alignment models."""

from __future__ import annotations

from collections.abc import Callable

from plima.utils.types import ModelFunction

__all__ = [
    "register_ia_model",
    "get_model",
    "list_models",
]

MODEL_REGISTRY: dict[str, ModelFunction] = {}


def register_ia_model(
    name: str,
    *,
    amplitude: bool = True,
) -> Callable[[ModelFunction], ModelFunction]:
    """Register an intrinsic alignment model.

    Args:
        name: Unique model name.
        amplitude: Whether the model returns an alignment amplitude.

    Returns:
        Model registration decorator.

    Raises:
        ValueError: If the model name is already registered.
    """
    name = name.strip().lower()

    def decorator(function: ModelFunction) -> ModelFunction:
        if name in MODEL_REGISTRY:
            raise ValueError(f"Model {name!r} is already registered.")

        function._plima_amplitude = amplitude
        MODEL_REGISTRY[name] = function
        return function

    return decorator


def get_model(name: str) -> ModelFunction:
    """Return a registered intrinsic alignment model.

    Args:
        name: Model name.

    Returns:
        Registered model function.

    Raises:
        KeyError: If the model is not registered.
    """
    name = name.strip().lower()

    try:
        return MODEL_REGISTRY[name]
    except KeyError as error:
        available = ", ".join(list_models())
        raise KeyError(
            f"Unknown model {name!r}. Available models: {available}."
        ) from error


def list_models() -> tuple[str, ...]:
    """Return the registered model names.

    Returns:
        Sorted tuple of model names.
    """
    return tuple(sorted(MODEL_REGISTRY))
