"""Numerical convergence and runtime benchmarks for halo models."""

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
    cosmology.compute_sigma()
    return cosmology


@pytest.mark.parametrize("prescription", ["full", "windowed"])
def test_halo_model_convergence(
    cosmo: ccl.Cosmology,
    prescription: str,
) -> None:
    """Tests that halo model spectra converge with increasing mass resolution."""
    z = np.linspace(0.0, 2.0, 8)
    k = np.geomspace(1e-3, 10.0, 64)
    a = 1.0 / (1.0 + z[::-1])

    mass_def = ccl.halos.MassDef200m
    results = {}

    for resolution in (128, 256, 512):
        hmc = ccl.halos.HMCalculator(
            mass_function=ccl.halos.MassFuncTinker10(
                mass_def=mass_def,
            ),
            halo_bias=ccl.halos.HaloBiasTinker10(
                mass_def=mass_def,
            ),
            mass_def=mass_def,
            nM=resolution,
        )

        start = perf_counter()

        spectra = ia_power_spectra(
            cosmo,
            "halo_model",
            k=k,
            z=z,
            prescription=prescription,
            hmc=hmc,
            a_ia=1.5,
            a1h=0.001,
            b=-2.0,
        )

        elapsed = perf_counter() - start

        results[resolution] = {
            name: spectrum(k, a) for name, spectrum in spectra.items()
        }

        print(
            f"\n{prescription.upper()}: "
            f"nM={resolution}, runtime={elapsed:.6f} s"
        )

        for power in results[resolution].values():
            assert power.shape == (z.size, k.size)
            assert np.all(np.isfinite(power))

    reference = results[512]

    for resolution in (128, 256):
        print(f"\n{prescription.upper()}: {resolution} vs 512")

        for name, expected in reference.items():
            actual = results[resolution][name]
            scale = np.max(np.abs(expected))

            assert scale > 0.0

            residual = (actual - expected) / scale
            assert np.max(np.abs(residual)) < 1e-5

            print(f"  {name}:")
            print(f"    Maximum residual: {np.max(np.abs(residual)):.3e}")
            print(f"    RMS residual: {np.sqrt(np.mean(residual**2)):.3e}")
