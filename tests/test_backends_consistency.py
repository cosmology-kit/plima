"""Tests for consistency between cosmological backends."""

from collections.abc import Iterator
from typing import Any

import camb
import numpy as np
import pyccl as ccl
import pytest
from classy import Class

from plima import ia_power_spectra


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
    )

    params.InitPower.set_params(As=a_s, ns=n_s)

    params.set_matter_power(
        redshifts=np.linspace(0.0, 3.0, 32),
        kmax=10.0,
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
            "output": "mPk",
            "non linear": "halofit",
            "P_k_max_1/Mpc": 10.0,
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


@pytest.mark.parametrize("backend", ["camb", "class"])
@pytest.mark.parametrize("family", ["la", "nla"])
@pytest.mark.parametrize("suffix", ["", "_z", "_m", "_lf"])
def test_backend_consistency(
    cosmologies: dict[str, Any],
    backend: str,
    family: str,
    suffix: str,
) -> None:
    """Tests that equivalent cosmologies produce consistent spectra."""
    k = np.geomspace(1e-3, 5.0, 128)
    z = np.linspace(0.0, 3.0, 32)
    a = 1.0 / (1.0 + z[::-1])

    model = family + suffix

    parameters = {
        "a_ia": 1.5,
    }

    if suffix == "_z":
        parameters["b_ia"] = 0.5

    elif suffix == "_m":
        parameters.update(
            red_fraction=np.linspace(0.2, 0.8, z.size),
            halo_mass=np.geomspace(1e12, 1e14, z.size),
            beta=0.5,
        )

    elif suffix == "_lf":
        parameters.update(
            luminosity_weighted_average=np.linspace(0.5, 1.5, z.size),
            red_fraction=np.linspace(0.2, 0.8, z.size),
            eta_low_z=0.5,
            eta_high_z=0.5,
        )

    reference = ia_power_spectra(
        cosmologies["ccl"],
        model,
        k=k,
        z=z,
        **parameters,
    )

    actual = ia_power_spectra(
        cosmologies[backend],
        model,
        backend=backend,
        k=k,
        z=z,
        **parameters,
    )

    rtol = 2e-3 if family == "la" else 5e-3

    assert set(actual) == set(reference)

    for name, spectrum in reference.items():
        expected = spectrum(k, a)[::-1]

        assert actual[name].shape == (z.size, k.size)
        assert np.all(np.isfinite(actual[name]))

        np.testing.assert_allclose(
            actual[name],
            expected,
            rtol=rtol,
            atol=0.0,
            err_msg=f"{backend}: {model}: {name}",
        )
