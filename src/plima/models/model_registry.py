"""Registry for intrinsic alignment models."""

from __future__ import annotations

from collections.abc import Callable

from plima.utils.types import ModelFunction

__all__ = [
    "register_ia_model",
    "get_model",
    "get_model_family",
    "list_models",
]

MODEL_REGISTRY: dict[str, tuple[ModelFunction, str]] = {}


def register_ia_model(
    name: str,
    *,
    family: str = "nla",
) -> Callable[[ModelFunction], ModelFunction]:
    """Register an intrinsic alignment model.

    Args:
        name: Unique model name.
        family: Spectrum family: la, nla, tatt, or halo_model.

    Returns:
        Model registration decorator.

    Raises:
        ValueError: If the model name is already registered.
    """
    name = name.strip().lower()
    family = family.strip().lower()

    if family not in ("la", "nla", "tatt", "halo_model"):
        raise ValueError(f"Unknown spectrum family {family!r}.")

    def decorator(function: ModelFunction) -> ModelFunction:
        if name in MODEL_REGISTRY:
            raise ValueError(f"Model {name!r} is already registered.")

        MODEL_REGISTRY[name] = (function, family)
        return function

    return decorator


def _get_model_entry(name: str) -> tuple[ModelFunction, str]:
    """Return a registered model and its spectrum family.

    Args:
        name: Model name.

    Returns:
        Registered model function and spectrum family.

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


def get_model(name: str) -> ModelFunction:
    """Return a registered intrinsic alignment model.

    Args:
        name: Model name.

    Returns:
        Registered model function.
    """
    return _get_model_entry(name)[0]


def get_model_family(name: str) -> str:
    """Return the spectrum family of a registered model.

    Args:
        name: Model name.

    Returns:
        Registered spectrum family.
    """
    return _get_model_entry(name)[1]


def list_models() -> tuple[str, ...]:
    """Return the registered model names.

    Returns:
        Sorted tuple of model names.
    """
    return tuple(sorted(MODEL_REGISTRY))
