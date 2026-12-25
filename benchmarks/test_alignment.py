"""Numerical accuracy and runtime benchmarks for alignment models."""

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


@pytest.mark.parametrize("model", ["la", "nla"])
@pytest.mark.parametrize("nz,nk", [(32, 128), (128, 512)])
def test_alignment(
    cosmo: ccl.Cosmology,
    model: str,
    nz: int,
    nk: int,
) -> None:
    """Tests that alignment spectra agree with analytical predictions."""
    z = np.linspace(0.0, 3.0, nz)
    k = np.geomspace(1e-4, 10.0, nk)
    a = 1.0 / (1.0 + z[::-1])
    amplitude = 1.5

    start = perf_counter()
    spectra = ia_power_spectra(
        cosmo,
        model,
        k=k,
        z=z,
        a_ia=amplitude,
    )
    elapsed = perf_counter() - start

    matter_power = (
        cosmo.linear_matter_power(k, a)
        if model == "la"
        else cosmo.nonlin_matter_power(k, a)
    )

    response = (
        -amplitude
        * 5e-14
        * ccl.physical_constants.RHO_CRITICAL
        * cosmo["Omega_m"]
        / cosmo.growth_factor(a)
    )[:, None]

    reference = {
        "matter_intrinsic": response * matter_power,
        "intrinsic_intrinsic": response**2 * matter_power,
    }

    print(f"\n{model.upper()}: nz={nz}, nk={nk}")
    print(f"  Runtime: {elapsed:.6f} s")

    for name, expected in reference.items():
        actual = spectra[name](k, a)
        residual = np.abs(actual / expected - 1.0)

        print(f"  {name}:")
        print(f"    Maximum residual: {np.max(residual):.3e}")
        print(f"    RMS residual: {np.sqrt(np.mean(residual**2)):.3e}")

        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-5,
            atol=0.0,
        )
