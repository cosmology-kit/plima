"""Accuracy and runtime benchmarks across cosmological backends."""

from collections.abc import Iterator
from itertools import combinations
from time import perf_counter
from typing import Any

import camb
import numpy as np
import pyccl as ccl
import pytest
from classy import Class

from plima import ia_pk
from plima.backends import BACKENDS

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def cosmologies() -> Iterator[dict[str, Any]]:
    """Return cosmologies with matching physical parameters."""
    h = 0.7
    omega_b = 0.05
    omega_c = 0.25
    a_s = 2.1e-9
    n_s = 0.96

    ccl_cosmo = ccl.Cosmology(
        Omega_c=omega_c,
        Omega_b=omega_b,
        h=h,
        A_s=a_s,
        n_s=n_s,
        m_nu=0.0,
        transfer_function="boltzmann_camb",
        matter_power_spectrum="halofit",
    )

    params = camb.CAMBparams()

    params.set_cosmology(
        H0=100.0 * h,
        ombh2=omega_b * h**2,
        omch2=omega_c * h**2,
        mnu=0.0,
        num_massive_neutrinos=0,
    )

    params.InitPower.set_params(As=a_s, ns=n_s)

    params.set_matter_power(
        redshifts=np.linspace(0.0, 3.0, 32),
        kmax=15.0,
    )

    params.NonLinear = camb.model.NonLinear_both
    params.NonLinearModel.set_params(halofit_version="takahashi")
    params.WantCls = False

    camb_cosmo = camb.get_results(params)

    class_cosmo = Class()

    class_cosmo.set(
        {
            "h": h,
            "Omega_b": omega_b,
            "Omega_cdm": omega_c,
            "A_s": a_s,
            "n_s": n_s,
            "N_ur": 3.046,
            "N_ncdm": 0,
            "output": "mPk",
            "non linear": "halofit",
            "P_k_max_1/Mpc": 15.0,
            "z_max_pk": 3.5,
        }
    )

    class_cosmo.compute()

    try:
        yield {
            "ccl": ccl_cosmo,
            "camb": camb_cosmo,
            "class": class_cosmo,
        }
    finally:
        class_cosmo.struct_cleanup()
        class_cosmo.empty()


@pytest.mark.parametrize(
    "model,parameters,tolerance",
    [
        ("la", {"a_ia": 1.5}, 2e-3),
        ("nla", {"a_ia": 1.5}, 5e-3),
        (
            "tatt",
            {
                "a1": 1.5,
                "a2": 0.8,
                "a1delta": 0.6,
                "matter_power_kind": "nonlinear",
                "log10k_max": 1.0,
                "return_ia_bb": True,
            },
            3e-3,
        ),
        (
            "halo",
            {"prescription": "full"},
            1e-3,
        ),
        (
            "halo",
            {"prescription": "windowed"},
            3e-3,
        ),
    ],
    ids=["la", "nla", "tatt", "halo-full", "halo-windowed"],
)
def test_backend_benchmark(
    cosmologies: dict[str, Any],
    model: str,
    parameters: dict[str, Any],
    tolerance: float,
) -> None:
    """Tests that matched cosmologies produce consistent IA spectra."""
    k = np.geomspace(1e-3, 5.0, 64)
    z = np.linspace(0.0, 3.0, 16)
    a = 1.0 / (1.0 + z[::-1])

    results = {}

    for backend, cosmo in cosmologies.items():
        ia_pk(
            cosmo,
            model,
            backend=backend,
            k=k,
            z=z,
            **parameters,
        )

        start = perf_counter()

        spectra = ia_pk(
            cosmo,
            model,
            backend=backend,
            k=k,
            z=z,
            **parameters,
        )

        elapsed = perf_counter() - start

        results[backend] = {
            name: spectrum(k, a)[::-1] if backend == "ccl" else spectrum
            for name, spectrum in spectra.items()
        }

        spectra_from_a = ia_pk(
            cosmo,
            model,
            backend=backend,
            k=k,
            a=a[::-1],
            **parameters,
        )

        assert spectra_from_a.keys() == spectra.keys()

        for name, spectrum in spectra_from_a.items():
            actual = spectrum(k, a)[::-1] if backend == "ccl" else spectrum
            expected = results[backend][name]

            np.testing.assert_allclose(
                actual,
                expected,
                rtol=1e-10,
                atol=1e-12,
            )

        print(f"\n{model.upper()}: {backend.upper()}, runtime={elapsed:.6f} s")

    for reference_backend, backend in combinations(results, 2):
        reference = results[reference_backend]

        print(f"\n{backend.upper()} vs {reference_backend.upper()}")

        assert set(results[backend]) == set(reference)

        for name, expected in reference.items():
            actual = results[backend][name]

            assert actual.shape == (z.size, k.size)
            assert np.all(np.isfinite(actual))

            scale = np.max(np.abs(expected))
            assert scale > 0.0

            residual = (actual - expected) / scale

            limit = 3e-4 if name == "intrinsic_intrinsic_bb" else tolerance

            if model in ("la", "nla"):
                np.testing.assert_allclose(
                    actual, expected, rtol=limit, atol=0.0
                )
            else:
                assert np.max(np.abs(residual)) < limit

            print(f"  {name}:")
            print(f"    Maximum residual: {np.max(np.abs(residual)):.3e}")
            print(f"    RMS residual: {np.sqrt(np.mean(residual**2)):.3e}")


@pytest.mark.parametrize("model", ["la", "nla"])
def test_backend_ia_response(
    cosmologies: dict[str, Any],
    model: str,
) -> None:
    """Tests that alignment normalization is backend independent."""
    k = np.geomspace(1e-3, 5.0, 64)
    z = np.linspace(0.0, 3.0, 16)
    a = 1.0 / (1.0 + z[::-1])
    amplitude = 1.5

    normalization = amplitude * 5e-14 * ccl.physical_constants.RHO_CRITICAL

    inputs = {}

    for backend, cosmo in cosmologies.items():
        matter, growth, omega_m = BACKENDS[backend].matter_inputs(
            cosmo,
            k=k,
            z=z,
            nonlinear=model == "nla",
        )

        inputs[backend] = {
            "matter_power": matter,
            "growth_factor": growth,
            "omega_m": omega_m,
        }

        spectra = ia_pk(
            cosmo,
            model,
            backend=backend,
            k=k,
            z=z,
            a_ia=amplitude,
        )

        if backend == "ccl":
            spectra = {
                name: spectrum(k, a)[::-1]
                for name, spectrum in spectra.items()
            }

        gi = spectra["matter_intrinsic"] / matter * growth[:, None] / omega_m

        ii = (
            spectra["intrinsic_intrinsic"]
            / matter
            * (growth[:, None] / omega_m) ** 2
        )

        np.testing.assert_allclose(gi, -normalization, rtol=1e-8, atol=0.0)

        np.testing.assert_allclose(ii, normalization**2, rtol=1e-8, atol=0.0)

        print(f"\n{model.upper()}: {backend.upper()}")
        print(f"  GI residual: {np.max(np.abs(gi / -normalization - 1)):.3e}")
        print(
            f"  II residual: {np.max(np.abs(ii / normalization**2 - 1)):.3e}"
        )

    for first, second in combinations(inputs, 2):
        print(f"\n{model.upper()}: {second.upper()} vs {first.upper()}")

        for name, expected in inputs[first].items():
            actual = inputs[second][name]
            residual = np.abs(actual / expected - 1.0)

            print(f"  {name}: {np.max(residual):.3e}")
