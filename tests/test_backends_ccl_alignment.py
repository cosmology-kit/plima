"""Tests for CCL linear and nonlinear alignment power spectra."""

import numpy as np
import pyccl as ccl
import pytest
from numpy.typing import ArrayLike

from plima import ia_power_spectra
from plima.backends import ccl as ccl_backend
from plima.backends.ccl import make_ccl_ia_only_wl_tracer
from plima.models.alignment import alignment_z_amplitude
from plima.utils.constants import C1, C1_RHO_CRITICAL


@pytest.fixture(scope="module")
def cosmo() -> ccl.Cosmology:
    """Return a cosmology with nonlinear matter power."""
    return ccl.CosmologyVanillaLCDM(
        transfer_function="bbks",
        matter_power_spectrum="halofit",
    )


@pytest.mark.parametrize("nonlinear", [False, True])
@pytest.mark.parametrize("amplitude", [-1.5, 0.0, 1.5])
def test_alignment_spectra(
    cosmo: ccl.Cosmology, nonlinear: bool, amplitude: float
) -> None:
    """Tests that alignment spectra match the analytical predictions."""
    z = np.linspace(0, 3, 100)
    k = np.geomspace(1e-3, 10, 256)
    a = 0.7

    spectra = ia_power_spectra(
        cosmo,
        "nla" if nonlinear else "la",
        k=k,
        z=z,
        amplitude=amplitude,
    )

    pk = (
        cosmo.nonlin_matter_power(k, a)
        if nonlinear
        else cosmo.linear_matter_power(k, a)
    )

    response = (
        -amplitude
        * 5e-14
        * ccl.physical_constants.RHO_CRITICAL
        * cosmo["Omega_m"]
        / cosmo.growth_factor(a)
    )

    np.testing.assert_allclose(
        spectra["matter_intrinsic"](k, a),
        response * pk,
        rtol=1e-5,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        spectra["intrinsic_intrinsic"](k, a),
        response**2 * pk,
        rtol=1e-5,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "z",
    [
        [],
        [0.5],
        [-0.1, 0.5],
        [0.0, np.nan],
        [0.5, 0.0],
        [0.5, 0.5],
        [[0.0, 0.5]],
    ],
)
def test_invalid_redshift(cosmo: ccl.Cosmology, z: ArrayLike) -> None:
    """Tests that alignment spectra reject invalid redshift grids."""
    with pytest.raises(ValueError):
        ia_power_spectra(
            cosmo,
            "nla",
            k=np.geomspace(1e-3, 10, 32),
            z=z,
            amplitude=1.0,
        )


@pytest.mark.parametrize("amplitude", [[], [1.0, 2.0, 3.0], np.nan, np.inf])
def test_invalid_amplitude(cosmo: ccl.Cosmology, amplitude: ArrayLike) -> None:
    """Tests that alignment spectra reject invalid amplitudes."""
    with pytest.raises(ValueError):
        ia_power_spectra(
            cosmo,
            "nla",
            k=np.geomspace(1e-3, 10, 32),
            z=np.linspace(0, 1, 16),
            amplitude=amplitude,
        )


@pytest.mark.parametrize("b_ia", [0.0, 1.1])
def test_nla_matches_native_ccl(cosmo: ccl.Cosmology, b_ia: float) -> None:
    """Tests that explicit NLA spectra reproduce native CCL shear spectra."""
    z = np.linspace(0, 3, 300)
    ell = np.geomspace(20, 2000, 30)
    nz = z**2 * np.exp(-(((z - 0.5) / 0.2) ** 2))
    amplitude = alignment_z_amplitude(z, a_ia=1.5, b_ia=b_ia)

    spectra = ia_power_spectra(
        cosmo,
        "nla",
        k=np.geomspace(1e-4, 1e2, 512),
        z=z,
        amplitude=amplitude,
    )

    native = ccl.WeakLensingTracer(cosmo, dndz=(z, nz), ia_bias=(z, amplitude))
    shear = ccl.WeakLensingTracer(cosmo, dndz=(z, nz))
    intrinsic = ccl.WeakLensingTracer(
        cosmo,
        dndz=(z, nz),
        has_shear=False,
        ia_bias=(z, np.ones_like(z)),
        use_A_ia=False,
    )

    reference = ccl.angular_cl(cosmo, native, native, ell)
    gg = ccl.angular_cl(cosmo, shear, shear, ell)
    gi = ccl.angular_cl(
        cosmo,
        shear,
        intrinsic,
        ell,
        p_of_k_a=spectra["matter_intrinsic"],
    )
    ii = ccl.angular_cl(
        cosmo,
        intrinsic,
        intrinsic,
        ell,
        p_of_k_a=spectra["intrinsic_intrinsic"],
    )

    np.testing.assert_allclose(gg + 2 * gi + ii, reference, rtol=1e-4, atol=0)


def test_normalization_matches_ccl() -> None:
    """Tests that the derived IA normalization agrees with CCL."""
    expected = C1 * ccl.physical_constants.RHO_CRITICAL

    np.testing.assert_allclose(
        C1_RHO_CRITICAL,
        expected,
        rtol=1e-4,
        atol=0.0,
    )


class FakeWeakLensingTracer:
    """Fake CCL weak lensing tracer."""

    def __init__(
        self,
        cosmo,
        *,
        dndz,
        has_shear,
        ia_bias,
        use_A_ia,
    ) -> None:
        """Stores weak lensing tracer inputs."""
        self.cosmo = cosmo
        self.dndz = dndz
        self.has_shear = has_shear
        self.ia_bias = ia_bias
        self.use_A_ia = use_A_ia


def test_make_ccl_ia_only_wl_tracer_uses_unity_ia_bias(monkeypatch) -> None:
    """Tests that the IA only weak lensing tracer uses unity IA bias."""
    monkeypatch.setattr(
        ccl_backend.ccl,
        "WeakLensingTracer",
        FakeWeakLensingTracer,
    )

    cosmo = {"Omega_m": 0.3}
    z = np.array([0.1, 0.5, 1.0])
    nz = np.array([0.2, 0.5, 0.3])

    tracer = ccl_backend.make_ccl_ia_only_wl_tracer(cosmo, z, nz)

    assert isinstance(tracer, FakeWeakLensingTracer)
    assert tracer.cosmo is cosmo
    assert tracer.has_shear is False
    assert tracer.use_A_ia is False

    dndz_z, dndz_nz = tracer.dndz
    ia_z, ia_bias = tracer.ia_bias

    np.testing.assert_allclose(dndz_z, z)
    np.testing.assert_allclose(dndz_nz, nz)
    np.testing.assert_allclose(ia_z, z)
    np.testing.assert_allclose(ia_bias, np.ones_like(z))


def test_make_ccl_ia_only_wl_tracer_rejects_mismatched_shapes(
    monkeypatch,
) -> None:
    """Tests that the IA only weak lensing tracer rejects shape mismatch."""
    monkeypatch.setattr(
        ccl_backend.ccl,
        "WeakLensingTracer",
        FakeWeakLensingTracer,
    )

    cosmo = {"Omega_m": 0.3}
    z = np.array([0.1, 0.5, 1.0])
    nz = np.array([0.2, 0.5])

    with pytest.raises(ValueError, match="nz must have the same shape as z"):
        ccl_backend.make_ccl_ia_only_wl_tracer(cosmo, z, nz)


@pytest.mark.parametrize(
    ("bad_z", "match"),
    [
        ([0.0, np.nan], "z must contain only finite values."),
        ([0.0, -1.0], "z must contain only values greater than -1.0."),
    ],
)
def test_ia_tracer_rejects_invalid_redshift(
    bad_z: list[float],
    match: str,
) -> None:
    """Tests that the intrinsic alignment tracer rejects invalid redshifts."""
    with pytest.raises(ValueError, match=match):
        make_ccl_ia_only_wl_tracer(None, bad_z, [1.0, 1.0])
