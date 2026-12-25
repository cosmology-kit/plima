"""Tests for the CLASS intrinsic alignment backend."""

from collections.abc import Iterator

import numpy as np
import pytest
from classy import Class

from plima import ia_power_spectra
from plima.backends.classy import matter_inputs
from plima.utils.constants import C1_RHO_CRITICAL


@pytest.fixture(scope="module")
def cosmo() -> Iterator[Class]:
    """Return a computed CLASS cosmology."""
    cosmology = Class()

    cosmology.set(
        {
            "h": 0.7,
            "Omega_b": 0.05,
            "Omega_cdm": 0.25,
            "A_s": 2.1e-9,
            "n_s": 0.96,
            "output": "mPk",
            "non linear": "halofit",
            "P_k_max_1/Mpc": 10.0,
            "z_max_pk": 3.0,
        }
    )

    cosmology.compute()

    try:
        yield cosmology
    finally:
        cosmology.struct_cleanup()
        cosmology.empty()


@pytest.mark.parametrize("model", ["la", "nla"])
@pytest.mark.parametrize("sign", [-1.0, 0.0, 1.0])
def test_alignment_spectra(cosmo: Class, model: str, sign: float) -> None:
    """Tests that CLASS spectra reproduce the alignment equations."""
    k = np.geomspace(1e-3, 5.0, 32)
    z = np.linspace(0.0, 2.0, 8)
    amplitude = sign * np.linspace(1.0, 2.0, z.size)

    spectra = ia_power_spectra(
        cosmo,
        model,
        backend="class",
        k=k,
        z=z,
        amplitude=amplitude,
    )

    power_function = cosmo.pk if model == "nla" else cosmo.pk_lin

    with pytest.warns(FutureWarning, match="deprecated"):
        power = np.array(
            [[power_function(float(kk), float(zz)) for kk in k] for zz in z]
        )

    growth = np.array(
        [cosmo.scale_independent_growth_factor(float(zz)) for zz in z]
    )

    response = (-amplitude * C1_RHO_CRITICAL * cosmo.Omega_m() / growth)[
        :, None
    ]

    assert set(spectra) == {
        "matter_intrinsic",
        "intrinsic_intrinsic",
    }

    for spectrum in spectra.values():
        assert spectrum.shape == (z.size, k.size)
        assert np.all(np.isfinite(spectrum))

    np.testing.assert_allclose(
        spectra["matter_intrinsic"],
        response * power,
        rtol=1e-6,
    )

    np.testing.assert_allclose(
        spectra["intrinsic_intrinsic"],
        response**2 * power,
        rtol=1e-6,
    )


def test_growth_normalization(cosmo: Class) -> None:
    """Tests that CLASS growth is normalized at redshift zero."""
    k = np.geomspace(1e-3, 1.0, 8)
    z = np.array([0.0, 0.5, 1.0])

    power, growth, omega_m = matter_inputs(cosmo, k=k, z=z, nonlinear=False)

    assert power.shape == (z.size, k.size)
    assert growth[0] == pytest.approx(1.0)
    assert np.all(np.diff(growth) < 0)
    assert omega_m == pytest.approx(0.3)


@pytest.mark.parametrize("nk", [1, 8])
@pytest.mark.parametrize("nz", [1, 8])
@pytest.mark.parametrize("model", ["la", "nla"])
def test_singleton_grids(cosmo: Class, nk: int, nz: int, model: str) -> None:
    """Tests that singleton grids preserve the spectrum dimensions."""
    k = np.geomspace(0.01, 1.0, nk)
    z = np.linspace(0.5, 2.0, nz)

    spectra = ia_power_spectra(
        cosmo,
        model,
        backend="class",
        k=k,
        z=z,
        a_ia=1.0,
    )

    for spectrum in spectra.values():
        assert spectrum.shape == (nz, nk)
        assert np.all(np.isfinite(spectrum))

    assert np.all(spectra["matter_intrinsic"] < 0)
    assert np.all(spectra["intrinsic_intrinsic"] > 0)
