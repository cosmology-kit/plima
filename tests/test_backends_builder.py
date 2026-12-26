"""Tests for the public intrinsic alignment spectrum interface."""

import numpy as np
import pyccl as ccl
import pytest

from plima import ia_pk
from plima.utils.constants import C1_RHO_CRITICAL


@pytest.mark.parametrize("backend", ["unknown", "", "invalid"])
def test_unsupported_backend(backend: str) -> None:
    """Tests that unsupported cosmological backends are rejected."""
    with pytest.raises(ValueError, match="Unsupported backend"):
        ia_pk(
            None,
            "nla",
            backend=backend,
            k=[0.01, 0.1],
            z=[0.0, 1.0],
            a_ia=1.0,
        )


@pytest.mark.parametrize("backend", ["camb", "class"])
def test_halo_insufficient_grid(backend: str) -> None:
    """Tests that the halo model rejects insufficient grid sizes."""
    with pytest.raises(ValueError, match="requires at least four"):
        ia_pk(
            None,
            "halo",
            backend=backend,
            k=[0.01, 0.1],
            z=[0.0, 1.0],
        )


@pytest.mark.parametrize("size", [1, 2, 3])
@pytest.mark.parametrize("axis", ["k", "z"])
def test_ccl_minimum_grid_size(size: int, axis: str) -> None:
    """Tests that CCL rejects grids with insufficient points."""
    grids = {
        "k": np.geomspace(1e-3, 1.0, 8),
        "z": np.linspace(0.0, 2.0, 8),
    }

    grids[axis] = grids[axis][:size]

    with pytest.raises(ValueError, match="at least four points"):
        ia_pk(
            None,
            "nla",
            amplitude=1.0,
            **grids,
        )


@pytest.mark.parametrize("model", ["la", "nla"])
def test_ccl_amplitude_ordering(model: str) -> None:
    """Tests that amplitudes remain associated with their redshifts."""
    cosmo = ccl.CosmologyVanillaLCDM(
        transfer_function="bbks",
        matter_power_spectrum="halofit",
    )

    k = np.geomspace(1e-3, 5.0, 64)
    z = np.linspace(0.0, 3.0, 32)
    a = 1.0 / (1.0 + z[::-1])

    amplitude = np.linspace(-1.0, 2.0, z.size)

    spectra = ia_pk(
        cosmo,
        model,
        k=k,
        z=z,
        amplitude=amplitude,
    )

    matter = (
        cosmo.get_linear_power() if model == "la" else cosmo.get_nonlin_power()
    )(k, a)[::-1]

    growth = cosmo.growth_factor(a)[::-1]

    response = (-amplitude * C1_RHO_CRITICAL * cosmo["Omega_m"] / growth)[
        :, None
    ]

    for spectrum in spectra.values():
        native_a, native_lk, _ = spectrum.get_spline_arrays()

        np.testing.assert_allclose(native_a, a)
        np.testing.assert_allclose(native_lk, np.log(k))

    np.testing.assert_allclose(
        spectra["matter_intrinsic"](k, a)[::-1],
        response * matter,
        rtol=1e-10,
        atol=1e-12,
    )

    np.testing.assert_allclose(
        spectra["intrinsic_intrinsic"](k, a)[::-1],
        response**2 * matter,
        rtol=1e-10,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "coords",
    [
        {},
        {"z": [0.0, 0.5, 1.0, 2.0], "a": [1.0, 0.7, 0.5, 0.3]},
        {"z": [2.0, 1.0, 0.5, 0.0]},
        {"a": [0.3, 0.5, 0.7, 1.0]},
        {"a": [1.0, 0.7, 0.5, 0.0]},
        {"z": [-0.5, 0.0, 0.5, 1.0]},
    ],
)
def test_ia_pk_invalid_coordinates(
    coords: dict[str, list[float]],
) -> None:
    """Tests that invalid public spectrum coordinates are rejected."""
    with pytest.raises(ValueError):
        ia_pk(
            None,
            "nla",
            k=np.geomspace(1e-3, 1.0, 8),
            a_ia=1.5,
            **coords,
        )
