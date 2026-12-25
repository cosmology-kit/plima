"""Tests for the CAMB intrinsic alignment backend."""

import camb
import numpy as np
import pytest
from camb.results import CAMBdata

from plima import ia_power_spectra
from plima.backends.camb import matter_inputs
from plima.utils.constants import C1_RHO_CRITICAL


@pytest.fixture(scope="module")
def cosmo() -> CAMBdata:
    """Return a computed CAMB cosmology."""
    params = camb.CAMBparams()

    params.set_cosmology(
        H0=70.0,
        ombh2=0.05 * 0.7**2,
        omch2=0.25 * 0.7**2,
        mnu=0.0,
    )

    params.InitPower.set_params(As=2.1e-9, ns=0.96)

    params.set_matter_power(
        redshifts=np.linspace(0.0, 3.0, 16),
        kmax=10.0,
    )

    params.NonLinear = camb.model.NonLinear_both
    params.WantCls = False

    return camb.get_results(params)


@pytest.mark.parametrize("model", ["la", "nla"])
@pytest.mark.parametrize("sign", [-1.0, 0.0, 1.0])
def test_alignment_spectra(cosmo: CAMBdata, model: str, sign: float) -> None:
    """Tests that CAMB spectra reproduce the alignment equations."""
    k = np.geomspace(1e-3, 5.0, 32)
    z = np.linspace(0.0, 2.0, 8)
    amplitude = sign * np.linspace(1.0, 2.0, z.size)

    spectra = ia_power_spectra(
        cosmo,
        model,
        backend="camb",
        k=k,
        z=z,
        amplitude=amplitude,
    )

    power = cosmo.get_matter_power_interpolator(
        nonlinear=model == "nla",
        hubble_units=False,
        k_hunit=False,
    ).P(z, k, grid=True)

    delta = cosmo.get_redshift_evolution(0.01, z, vars=["delta_tot"])[:, 0]

    growth = delta / delta[0]

    response = (-amplitude * C1_RHO_CRITICAL * 0.3 / growth)[:, None]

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


def test_growth_normalization(cosmo: CAMBdata) -> None:
    """Tests that CAMB growth is normalized at redshift zero."""
    k = np.geomspace(1e-3, 1.0, 8)
    z = np.array([0.0, 0.5, 1.0])

    power, growth, omega_m = matter_inputs(cosmo, k=k, z=z, nonlinear=False)

    assert power.shape == (z.size, k.size)
    assert growth[0] == pytest.approx(1.0)
    assert np.all(np.diff(growth) < 0)
    assert omega_m == pytest.approx(0.3)


def test_growth_without_zero_redshift(cosmo: CAMBdata) -> None:
    """Tests that growth normalization does not depend on the output grid."""
    k = np.geomspace(1e-3, 1.0, 8)

    _, full, _ = matter_inputs(
        cosmo, k=k, z=np.array([0.0, 0.5, 1.0]), nonlinear=False
    )

    _, partial, _ = matter_inputs(
        cosmo, k=k, z=np.array([0.5, 1.0]), nonlinear=False
    )

    np.testing.assert_allclose(partial, full[1:])


@pytest.mark.parametrize("growth_k", [0.0, -0.1, np.nan, np.inf])
def test_invalid_growth_k(cosmo: CAMBdata, growth_k: float) -> None:
    """Tests that invalid growth reference wavenumbers are rejected."""
    with pytest.raises(ValueError, match="growth_k"):
        ia_power_spectra(
            cosmo,
            "nla",
            backend="camb",
            k=[0.01, 0.1],
            z=[0.0, 1.0],
            a_ia=1.0,
            growth_k=growth_k,
        )


@pytest.mark.parametrize(
    ("k", "z"),
    [
        ([1e-12, 0.1], [0.0, 1.0]),
        ([0.1, 1e4], [0.0, 1.0]),
        ([0.01, 0.1], [0.0, 100.0]),
    ],
)
def test_outside_power_range(
    cosmo: CAMBdata, k: list[float], z: list[float]
) -> None:
    """Tests that requests outside the CAMB power range are rejected."""
    with pytest.raises(ValueError, match="CAMB matter power range"):
        ia_power_spectra(cosmo, "la", backend="camb", k=k, z=z, a_ia=1.0)


@pytest.mark.parametrize("nk", [1, 8])
@pytest.mark.parametrize("nz", [1, 8])
@pytest.mark.parametrize("model", ["la", "nla"])
def test_singleton_grids(
    cosmo: CAMBdata, nk: int, nz: int, model: str
) -> None:
    """Tests that singleton grids preserve the spectrum dimensions."""
    k = np.geomspace(0.01, 1.0, nk)
    z = np.linspace(0.5, 2.0, nz)

    spectra = ia_power_spectra(
        cosmo,
        model,
        backend="camb",
        k=k,
        z=z,
        a_ia=1.0,
    )

    for spectrum in spectra.values():
        assert spectrum.shape == (nz, nk)
        assert np.all(np.isfinite(spectrum))

    assert np.all(spectra["matter_intrinsic"] < 0)
    assert np.all(spectra["intrinsic_intrinsic"] > 0)
