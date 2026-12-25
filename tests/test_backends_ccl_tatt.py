"""Unit tests for ``plima.backends.ccl_tatt``."""

from __future__ import annotations

import numpy as np
import pyccl as ccl
import pyccl.nl_pt as pt
import pytest

from plima.backends import ccl_tatt
from plima.models.tatt import tatt_amplitudes, tatt_normalized_coefficients


class FakePTIntrinsicAlignmentTracer:
    """Fake CCL PT intrinsic alignment tracer."""

    def __init__(self, *, c1, c2, cdelta) -> None:
        """Stores PT intrinsic alignment bias inputs."""
        self.c1 = c1
        self.c2 = c2
        self.cdelta = cdelta


class FakePTMatterTracer:
    """Fake CCL PT matter tracer."""


class FakeEulerianPTCalculator:
    """Fake CCL Eulerian PT calculator."""

    def __init__(self, **kwargs) -> None:
        """Stores calculator keyword arguments."""
        self.kwargs = kwargs
        self.updated_cosmo = None
        self.calls = []

    def update_ingredients(self, cosmo) -> None:
        """Records the cosmology used to update PT ingredients."""
        self.updated_cosmo = cosmo

    def get_biased_pk2d(self, tracer1, *, tracer2, return_ia_bb=False):
        """Returns constant Pk2D spectra and records the tracer pair."""
        call = {
            "tracer1": tracer1,
            "tracer2": tracer2,
            "return_ia_bb": return_ia_bb,
        }
        self.calls.append(call)

        if return_ia_bb:
            value = 3.0
        elif isinstance(tracer1, FakePTMatterTracer):
            value = -1.0
        else:
            value = 2.0

        a = np.linspace(0.25, 1.0, 16)
        lk = np.linspace(np.log(1e-4), np.log(1e2), 32)

        return ccl.Pk2D(
            a_arr=a,
            lk_arr=lk,
            pk_arr=np.full((a.size, lk.size), value),
            is_logp=False,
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


def test_make_ccl_tatt_pt_tracer_builds_ia_tracer(monkeypatch) -> None:
    """Tests that the TATT helper builds a CCL PT IA tracer."""
    monkeypatch.setattr(
        ccl_tatt.pt,
        "PTIntrinsicAlignmentTracer",
        FakePTIntrinsicAlignmentTracer,
    )

    z = np.array([0.1, 0.5, 1.0])
    growth_factor = np.array([0.95, 0.75, 0.55])

    tracer = ccl_tatt.make_ccl_tatt_pt_tracer(
        z,
        growth_factor=growth_factor,
        omega_m=0.3,
        a1=1.2,
        a2=0.4,
        a1delta=0.7,
        eta1=0.1,
        eta2=0.2,
        eta1delta=0.3,
        z_pivot=0.5,
    )

    assert isinstance(tracer, FakePTIntrinsicAlignmentTracer)

    z_c1, c1 = tracer.c1
    z_c2, c2 = tracer.c2
    z_cdelta, cdelta = tracer.cdelta

    np.testing.assert_allclose(z_c1, z)
    np.testing.assert_allclose(z_c2, z)
    np.testing.assert_allclose(z_cdelta, z)

    assert c1.shape == z.shape
    assert c2.shape == z.shape
    assert cdelta.shape == z.shape


def test_make_ccl_ia_only_wl_tracer_uses_unity_ia_bias(monkeypatch) -> None:
    """Tests that the IA only weak lensing tracer uses unity IA bias."""
    monkeypatch.setattr(
        ccl_tatt.ccl,
        "WeakLensingTracer",
        FakeWeakLensingTracer,
    )

    cosmo = {"Omega_m": 0.3}
    z = np.array([0.1, 0.5, 1.0])
    nz = np.array([0.2, 0.5, 0.3])

    tracer = ccl_tatt.make_ccl_ia_only_wl_tracer(cosmo, z, nz)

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
        ccl_tatt.ccl,
        "WeakLensingTracer",
        FakeWeakLensingTracer,
    )

    cosmo = {"Omega_m": 0.3}
    z = np.array([0.1, 0.5, 1.0])
    nz = np.array([0.2, 0.5])

    with pytest.raises(ValueError, match="nz must have the same shape as z"):
        ccl_tatt.make_ccl_ia_only_wl_tracer(cosmo, z, nz)


def test_make_ccl_tatt_power_spectra_rejects_invalid_redshift() -> None:
    """Tests that the high level TATT helper rejects invalid redshifts."""
    cosmo = {"Omega_m": 0.3}

    with pytest.raises(ValueError, match="z"):
        ccl_tatt.make_ccl_tatt_power_spectra(
            cosmo,
            k=np.geomspace(1e-3, 10, 32),
            z=[-1.0, 0.0, 0.5, 1.0],
        )


def test_make_ccl_tatt_pt_tracer_matches_tatt_amplitudes(monkeypatch) -> None:
    """Tests that the TATT PT tracer stores the expected amplitude arrays."""
    monkeypatch.setattr(
        ccl_tatt.pt,
        "PTIntrinsicAlignmentTracer",
        FakePTIntrinsicAlignmentTracer,
    )

    z = np.array([0.0, 0.5, 1.0])
    growth_factor = np.array([1.0, 0.8, 0.6])

    tracer = ccl_tatt.make_ccl_tatt_pt_tracer(
        z,
        growth_factor=growth_factor,
        omega_m=0.3,
        a1=1.0,
        a2=2.0,
        a1delta=3.0,
        eta1=0.0,
        eta2=0.0,
        eta1delta=0.0,
        z_pivot=0.5,
    )

    _, c1 = tracer.c1
    _, c2 = tracer.c2
    _, cdelta = tracer.cdelta

    assert c1.shape == z.shape
    assert c2.shape == z.shape
    assert cdelta.shape == z.shape
    assert np.all(np.isfinite(c1))
    assert np.all(np.isfinite(c2))
    assert np.all(np.isfinite(cdelta))


def test_make_ccl_tatt_pt_tracer_reduces_to_linear_alignment_limit(
    monkeypatch,
) -> None:
    """Tests that TATT reduces to linear alignment when nonlinear terms vanish."""
    monkeypatch.setattr(
        ccl_tatt.pt,
        "PTIntrinsicAlignmentTracer",
        FakePTIntrinsicAlignmentTracer,
    )

    z = np.array([0.0, 0.5, 1.0])
    growth_factor = np.array([1.0, 0.8, 0.6])

    tracer = ccl_tatt.make_ccl_tatt_pt_tracer(
        z,
        growth_factor=growth_factor,
        omega_m=0.3,
        a1=1.0,
        a2=0.0,
        a1delta=0.0,
        eta1=0.0,
        eta2=0.0,
        eta1delta=0.0,
        z_pivot=0.5,
    )

    z_c1, c1 = tracer.c1
    z_c2, c2 = tracer.c2
    z_cdelta, cdelta = tracer.cdelta

    np.testing.assert_allclose(z_c1, z)
    np.testing.assert_allclose(z_c2, z)
    np.testing.assert_allclose(z_cdelta, z)

    assert np.all(np.isfinite(c1))
    assert np.any(c1 != 0.0)
    np.testing.assert_allclose(c2, np.zeros_like(z))
    np.testing.assert_allclose(cdelta, np.zeros_like(z))


@pytest.mark.parametrize("return_ia_bb", [False, True])
@pytest.mark.parametrize("reuse_calculator", [False, True])
def test_tatt_power_spectra(
    monkeypatch,
    return_ia_bb: bool,
    reuse_calculator: bool,
) -> None:
    """Tests that TATT constructs the requested spectra and reuses calculators."""
    monkeypatch.setattr(ccl_tatt.pt, "PTMatterTracer", FakePTMatterTracer)
    monkeypatch.setattr(
        ccl_tatt.pt,
        "PTIntrinsicAlignmentTracer",
        FakePTIntrinsicAlignmentTracer,
    )

    calculator = FakeEulerianPTCalculator()

    def make_calculator(**kwargs):
        calculator.kwargs = kwargs
        return calculator

    monkeypatch.setattr(ccl_tatt.pt, "EulerianPTCalculator", make_calculator)

    k = np.geomspace(1e-3, 10, 32)
    z = np.linspace(0.0, 0.5, 16)

    def growth_factor(cosmo, a):
        np.testing.assert_allclose(a, 1.0 / (1.0 + z))
        return np.linspace(1.0, 0.8, z.size)

    monkeypatch.setattr(ccl_tatt.ccl, "growth_factor", growth_factor)

    cosmo = {"Omega_m": 0.3}
    spectra = ccl_tatt.make_ccl_tatt_power_spectra(
        cosmo,
        k=k,
        z=z,
        a1=1.0,
        a2=0.5,
        a1delta=0.2,
        pt_calculator=calculator if reuse_calculator else None,
        calculator_kwargs={"log10k_min": -3.0},
        return_ia_bb=return_ia_bb,
    )

    expected = {
        "matter_intrinsic": -1.0,
        "intrinsic_intrinsic": 2.0,
    }

    if return_ia_bb:
        expected["intrinsic_intrinsic_bb"] = 3.0

    assert set(spectra) == set(expected)

    a = 1.0 / (1.0 + z[::-1])

    for name, value in expected.items():
        spectrum = spectra[name]
        assert isinstance(spectrum, ccl.Pk2D)

        native_a, native_lk, _ = spectrum.get_spline_arrays()

        np.testing.assert_allclose(native_a, a)
        np.testing.assert_allclose(native_lk, np.log(k))
        np.testing.assert_allclose(spectrum(k, a), value)
    assert calculator.updated_cosmo is cosmo
    assert len(calculator.calls) == 2 + int(return_ia_bb)

    matter = calculator.calls[0]["tracer1"]
    intrinsic = calculator.calls[0]["tracer2"]

    assert isinstance(matter, FakePTMatterTracer)
    assert isinstance(intrinsic, FakePTIntrinsicAlignmentTracer)
    assert calculator.calls[1]["tracer1"] is intrinsic
    assert calculator.calls[1]["tracer2"] is intrinsic

    if return_ia_bb:
        assert calculator.calls[2]["return_ia_bb"] is True

    if not reuse_calculator:
        assert calculator.kwargs["log10k_min"] == -3.0
        assert calculator.kwargs["with_IA"] is True


@pytest.mark.parametrize("sign", [1.0, -1.0, 0.0])
@pytest.mark.parametrize("omega_squared", [False, True])
def test_tatt_normalization_matches_ccl(
    sign: float,
    omega_squared: bool,
) -> None:
    """Tests that TATT coefficients agree with native CCL."""
    cosmo = ccl.Cosmology(
        Omega_c=0.25,
        Omega_b=0.05,
        h=0.7,
        n_s=0.96,
        sigma8=0.8,
        transfer_function="bbks",
        matter_power_spectrum="linear",
    )

    z = np.linspace(0.0, 3.0, 100)
    growth = cosmo.growth_factor(1.0 / (1.0 + z))

    params = {
        "a1": sign * 1.5,
        "a2": sign * 0.8,
        "a1delta": sign * 0.6,
        "eta1": 0.7,
        "eta2": -0.4,
        "eta1delta": 1.2,
    }

    amplitudes = tatt_amplitudes(z, **params)

    actual = tatt_normalized_coefficients(
        z,
        growth_factor=growth,
        omega_m=cosmo["Omega_m"],
        use_omega_m_squared_for_c2=omega_squared,
        **params,
    )

    c1, cdelta, c2 = pt.translate_IA_norm(
        cosmo,
        z=z,
        a1=amplitudes["a1"],
        a1delta=amplitudes["a1delta"],
        a2=amplitudes["a2"],
        Om_m2_for_c2=omega_squared,
    )

    for key, expected in (
        ("c1", c1),
        ("cdelta", cdelta),
        ("c2", c2),
    ):
        np.testing.assert_allclose(
            actual[key],
            expected,
            rtol=1e-4,
            atol=0.0,
        )
