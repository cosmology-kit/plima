"""Tests for shared typing aliases."""

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from plima.utils.types import FloatArray, ModelFunction


def test_float_array() -> None:
    """Tests that FloatArray aliases a NumPy float64 array."""
    assert FloatArray == NDArray[np.float64]


def test_model_function() -> None:
    """Tests that ModelFunction aliases a model callable."""
    assert ModelFunction == Callable[..., FloatArray | Mapping[str, Any]]
