"""Numerical convergence and runtime benchmarks for TATT models."""

from time import perf_counter

import numpy as np
import pyccl as ccl
import pytest

from plima import ia_power_spectra

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def cosmo() -> ccl.Cosmology:
    """Return the benchmark cosmology with precomputed matter power."""
    cosmology = ccl.CosmologyVanillaLCDM(
        transfer_function="bbks",
        matter_power_spectrum="halofit",
    )
    cosmology.compute_linear_power()
    cosmology.compute_nonlin_power()
    return cosmology


@pytest.mark.parametrize(
    "model,parameters",
    [
        ("ta", {"a1": 1.5, "a1delta": 0.5}),
        ("tt", {"a2": 1.0}),
        ("tatt", {"a1": 1.5, "a2": 1.0, "a1delta": 0.5}),
    ],
)
def test_tatt_convergence(
    cosmo: ccl.Cosmology,
    model: str,
    parameters: dict[str, float],
) -> None:
    """Tests that TATT spectra converge with increasing grid resolution."""
    z = np.linspace(0.0, 2.0, 32)
    k = np.geomspace(1e-3, 1.0, 128)
    a = 1.0 / (1.0 + z[::-1])

    results = {}

    for resolution in (40, 80, 160):
        start = perf_counter()

        spectra = ia_power_spectra(
            cosmo,
            model,
            k=k,
            z=z,
            nk_per_decade=resolution,
            return_ia_bb=True,
            **parameters,
        )

        elapsed = perf_counter() - start

        results[resolution] = {
            name: spectrum(k, a) for name, spectrum in spectra.items()
        }

        print(
            f"\n{model.upper()}: "
            f"nk_per_decade={resolution}, "
            f"runtime={elapsed:.6f} s"
        )

        for power in results[resolution].values():
            assert power.shape == (z.size, k.size)
            assert np.all(np.isfinite(power))

    reference = results[160]

    for resolution in (40, 80):
        print(f"\n{model.upper()}: {resolution} vs 160")

        for name, expected in reference.items():
            actual = results[resolution][name]
            scale = np.max(np.abs(expected))

            if scale == 0.0:
                np.testing.assert_allclose(actual, expected, atol=1e-12)
                continue

            residual = (actual - expected) / scale
            assert np.max(np.abs(residual)) < 1e-5

            print(f"  {name}:")
            print(f"    Maximum residual: {np.max(np.abs(residual)):.3e}")
            print(f"    RMS residual: {np.sqrt(np.mean(residual**2)):.3e}")
