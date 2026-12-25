"""Unit tests for ``plima.backends.halo_model``."""

from __future__ import annotations

from typing import Any

import numpy as np
import pyccl as ccl
import pytest

from plima import ia_power_spectra, register_ia_model
from plima.backends.ccl import pk2d_from_array, power_grid
from plima.backends.halo_model import (
    _halo_model_power_spectra,
    halo_model_central_response,
    halo_model_power_components,
    halo_model_windowed_power_spectra,
)
from plima.models import model_registry
from plima.models.halo_model import halo_model_ia_parameters
from plima.utils.constants import C1_RHO_CRITICAL
from plima.utils.types import FloatArray


@pytest.fixture
def cosmo() -> ccl.Cosmology:
    """Tests that a simple CCL cosmology can be reused by backend tests."""
    return ccl.Cosmology(
        Omega_c=0.25,
        Omega_b=0.05,
        h=0.7,
        n_s=0.96,
        sigma8=0.8,
        transfer_function="bbks",
        matter_power_spectrum="linear",
    )


@pytest.fixture
def k() -> np.ndarray:
    """Tests that a positive wavenumber grid is available."""
    return np.logspace(-3.0, 1.0, 16)


@pytest.fixture
def a() -> np.ndarray:
    """Tests that a positive scale factor grid is available."""
    return np.linspace(0.25, 1.0, 8)


@pytest.fixture
def dummy_ia_power_spectra(
    k: np.ndarray,
    a: np.ndarray,
) -> dict[str, ccl.Pk2D]:
    """Tests that dummy IA power spectra are available for windowing tests."""
    one = np.ones((a.size, k.size))
    two = 2.0 * one
    three = 3.0 * one

    return {
        "ii_1h_ss": pk2d_from_array(k=k, a=a, pk=one),
        "ii_2h_ss": pk2d_from_array(k=k, a=a, pk=two),
        "ii_2h_cs": pk2d_from_array(k=k, a=a, pk=two),
        "ii_2h_cc": pk2d_from_array(k=k, a=a, pk=two),
        "ii_total": pk2d_from_array(k=k, a=a, pk=three),
        "gi_1h_s": pk2d_from_array(k=k, a=a, pk=one),
        "gi_2h_s": pk2d_from_array(k=k, a=a, pk=two),
        "gi_2h_c": pk2d_from_array(k=k, a=a, pk=two),
        "gi_total": pk2d_from_array(k=k, a=a, pk=three),
    }


def test_halo_model_central_response_matches_expected_formula(
    cosmo: ccl.Cosmology,
    a: np.ndarray,
) -> None:
    """Tests that the central alignment response matches the expected CCL formula."""
    a_ia = 2.5
    c1_rho_critical = 0.02

    response = halo_model_central_response(
        cosmo,
        a,
        a_ia=a_ia,
        c1_rho_critical=c1_rho_critical,
    )

    expected = (
        -a_ia * c1_rho_critical * cosmo["Omega_m"] / cosmo.growth_factor(a)
    )

    np.testing.assert_allclose(response, expected)
    assert response.dtype == np.float64
    assert response.shape == a.shape


def test_halo_model_central_response_uses_default_normalization(
    cosmo: ccl.Cosmology,
    a: np.ndarray,
) -> None:
    """Tests that the central alignment response uses the shared default normalization."""
    response = halo_model_central_response(cosmo, a)

    expected = -C1_RHO_CRITICAL * cosmo["Omega_m"] / cosmo.growth_factor(a)

    np.testing.assert_allclose(response, expected)


def test_pk2d_from_array_evaluates_input_grid(
    k: np.ndarray,
    a: np.ndarray,
) -> None:
    """Tests that a Pk2D object can be built from an input grid."""
    pk = np.outer(a, k**2)

    pk2d = pk2d_from_array(k=k, a=a, pk=pk)

    values = power_grid(pk2d(k, a), k=k, a=a, name="pk")

    np.testing.assert_allclose(values, pk, rtol=1.0e-6, atol=1.0e-12)


def test_pk2d_from_array_rejects_wrong_shape(
    k: np.ndarray,
    a: np.ndarray,
) -> None:
    """Tests that Pk2D construction rejects an incompatible grid shape."""
    pk = np.ones((k.size, a.size + 1))

    with pytest.raises(ValueError, match="pk"):
        pk2d_from_array(k=k, a=a, pk=pk)


def test_power_grid_accepts_expected_shape(
    k: np.ndarray,
    a: np.ndarray,
) -> None:
    """Tests that power grid validation accepts the expected orientation."""
    values = np.ones((a.size, k.size))

    grid = power_grid(values, k=k, a=a, name="values")

    np.testing.assert_allclose(grid, values)


def test_power_grid_accepts_transposed_shape(
    k: np.ndarray,
    a: np.ndarray,
) -> None:
    """Tests that power grid validation transposes CCL style grids."""
    values = np.arange(k.size * a.size, dtype=np.float64).reshape(
        k.size, a.size
    )

    grid = power_grid(values, k=k, a=a, name="values")

    np.testing.assert_allclose(grid, values.T)


def test_power_grid_rejects_wrong_shape(
    k: np.ndarray,
    a: np.ndarray,
) -> None:
    """Tests that power grid validation rejects incompatible shapes."""
    values = np.ones((a.size + 1, k.size + 1))

    with pytest.raises(ValueError, match="values"):
        power_grid(values, k=k, a=a, name="values")


def test_halo_model_power_components_returns_expected_keys(
    cosmo: ccl.Cosmology,
    k: np.ndarray,
    a: np.ndarray,
) -> None:
    """Tests that raw halo model IA spectra return the expected components."""
    spectra = halo_model_power_components(
        cosmo,
        k=k,
        a=a,
        a_ia=1.2,
        a1h=0.001,
        b=-2.0,
    )

    assert set(spectra) == {
        "ii_1h_ss",
        "ii_2h_ss",
        "ii_2h_cs",
        "ii_2h_cc",
        "ii_total",
        "gi_1h_s",
        "gi_2h_s",
        "gi_2h_c",
        "gi_total",
    }

    for pk2d in spectra.values():
        values = power_grid(pk2d(k, a), k=k, a=a, name="spectrum")
        assert values.shape == (a.size, k.size)
        assert np.all(np.isfinite(values))


def test_halo_model_power_components_accepts_nonlinear_2h(
    cosmo: ccl.Cosmology,
    k: np.ndarray,
    a: np.ndarray,
) -> None:
    """Tests that raw halo model IA spectra can use nonlinear matter power."""
    spectra = halo_model_power_components(
        cosmo,
        k=k,
        a=a,
        use_linear_2h=False,
    )

    assert "ii_total" in spectra
    assert "gi_total" in spectra


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"k": [0.0, 1.0], "a": [0.5, 1.0]}, "k"),
        ({"k": [0.1, 1.0], "a": [0.0, 1.0]}, "a"),
        ({"k": [0.1, 1.0], "a": [0.5, 1.0], "a_ia": np.nan}, "a_ia"),
        ({"k": [0.1, 1.0], "a": [0.5, 1.0], "a1h": np.inf}, "a1h"),
        ({"k": [0.1, 1.0], "a": [0.5, 1.0], "b": np.nan}, "b"),
    ],
)
def test_halo_model_power_components_rejects_invalid_inputs(
    cosmo: ccl.Cosmology,
    kwargs: dict[str, Any],
    match: str,
) -> None:
    """Tests that raw halo model IA spectra reject invalid inputs."""
    with pytest.raises(ValueError, match=match):
        halo_model_power_components(cosmo, **kwargs)


def test_halo_model_windowed_power_spectra_returns_expected_keys(
    cosmo: ccl.Cosmology,
    k: np.ndarray,
    a: np.ndarray,
    dummy_ia_power_spectra: dict[str, ccl.Pk2D],
) -> None:
    """Tests that windowed halo model IA spectra return expected components."""
    spectra = halo_model_windowed_power_spectra(
        cosmo,
        k=k,
        a=a,
        ia_power_spectra=dummy_ia_power_spectra,
        k_1h=2.0,
        k_2h=3.0,
    )

    assert set(spectra) == {
        "ii",
        "gi",
        "ii_nla",
        "gi_nla",
        "ii_1h",
        "gi_1h",
    }

    for pk2d in spectra.values():
        values = power_grid(pk2d(k, a), k=k, a=a, name="spectrum")
        assert values.shape == (a.size, k.size)
        assert np.all(np.isfinite(values))


@pytest.mark.parametrize(
    ("k_1h", "k_2h"),
    [(None, None), (2.0, 5.0)],
)
def test_halo_model_windowed_power_spectra_uses_scales(
    cosmo: ccl.Cosmology,
    k: np.ndarray,
    a: np.ndarray,
    dummy_ia_power_spectra: dict[str, ccl.Pk2D],
    k_1h: float | None,
    k_2h: float | None,
) -> None:
    """Tests that windowed spectra use the specified transition scales."""
    spectra = halo_model_windowed_power_spectra(
        cosmo,
        k=k,
        a=a,
        ia_power_spectra=dummy_ia_power_spectra,
        k_1h=k_1h,
        k_2h=k_2h,
    )

    scale_1h = 4.0 * cosmo["h"] if k_1h is None else k_1h
    scale_2h = 6.0 * cosmo["h"] if k_2h is None else k_2h

    w1 = -np.expm1(-((k / scale_1h) ** 2))
    w2 = np.exp(-((k / scale_2h) ** 2))

    fc = (-C1_RHO_CRITICAL * cosmo["Omega_m"] / cosmo.growth_factor(a))[
        :, None
    ]

    pm = cosmo.nonlin_matter_power(k, a)

    gi_1h = dummy_ia_power_spectra["gi_1h_s"](k, a) * w1
    ii_1h = dummy_ia_power_spectra["ii_1h_ss"](k, a) * w1

    expected = {
        "gi_1h": gi_1h,
        "ii_1h": ii_1h,
        "gi_nla": fc * pm * w2,
        "ii_nla": fc**2 * pm * w2,
        "gi": fc * pm * w2 + gi_1h,
        "ii": fc**2 * pm * w2 + ii_1h,
    }

    for name, values in expected.items():
        np.testing.assert_allclose(
            spectra[name](k, a),
            values,
            rtol=1e-6,
            atol=1e-12,
            err_msg=name,
        )


def test_halo_model_windowed_power_spectra_requires_one_halo_terms(
    cosmo: ccl.Cosmology,
    k: np.ndarray,
    a: np.ndarray,
) -> None:
    """Tests that windowed halo model IA spectra require one halo components."""
    with pytest.raises(KeyError, match="ii_1h_ss"):
        halo_model_windowed_power_spectra(
            cosmo,
            k=k,
            a=a,
            ia_power_spectra={},
        )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"k": [0.0, 1.0], "a": [0.5, 1.0]}, "k"),
        ({"k": [0.1, 1.0], "a": [0.0, 1.0]}, "a"),
        ({"k": [0.1, 1.0], "a": [0.5, 1.0], "a_ia": np.nan}, "a_ia"),
        ({"k": [0.1, 1.0], "a": [0.5, 1.0], "k_1h": 0.0}, "k_1h"),
        ({"k": [0.1, 1.0], "a": [0.5, 1.0], "k_2h": -1.0}, "k_2h"),
    ],
)
def test_halo_model_windowed_power_spectra_rejects_invalid_inputs(
    cosmo: ccl.Cosmology,
    dummy_ia_power_spectra: dict[str, ccl.Pk2D],
    kwargs: dict[str, Any],
    match: str,
) -> None:
    """Tests that windowed halo model IA spectra reject invalid inputs."""
    with pytest.raises(ValueError, match=match):
        halo_model_windowed_power_spectra(
            cosmo,
            ia_power_spectra=dummy_ia_power_spectra,
            **kwargs,
        )


def test__halo_model_power_spectra(
    cosmo: ccl.Cosmology,
    k: np.ndarray,
    a: np.ndarray,
) -> None:
    """Tests that the public halo model returns the windowed spectra."""
    output = _halo_model_power_spectra(
        cosmo,
        k=k,
        a=a,
        a_ia=1.1,
        a1h=0.002,
        b=-1.8,
        k_1h=2.0,
        k_2h=3.0,
    )

    components = halo_model_power_components(
        cosmo,
        k=k,
        a=a,
        a_ia=1.1,
        a1h=0.002,
        b=-1.8,
    )

    expected = halo_model_windowed_power_spectra(
        cosmo,
        k=k,
        a=a,
        ia_power_spectra=components,
        a_ia=1.1,
        k_1h=2.0,
        k_2h=3.0,
    )

    assert set(output) == {
        "matter_intrinsic",
        "intrinsic_intrinsic",
    }

    np.testing.assert_allclose(
        output["matter_intrinsic"](k, a),
        expected["gi"](k, a),
    )
    np.testing.assert_allclose(
        output["intrinsic_intrinsic"](k, a),
        expected["ii"](k, a),
    )


def test_power_grid_rejects_nonfinite_values(
    k: np.ndarray,
    a: np.ndarray,
) -> None:
    """Tests that Pk2D grid evaluation rejects nonfinite values."""

    class BadPk2D:
        def __call__(
            self, k_eval: np.ndarray, a_eval: np.ndarray
        ) -> np.ndarray:
            values = np.ones((a_eval.size, k_eval.size))
            values[0, 0] = np.nan
            return values

    with pytest.raises(ValueError, match="bad_pk"):
        power_grid(BadPk2D()(k, a), k=k, a=a, name="bad_pk")


def test_pk2d_from_array_rejects_nonfinite_values(
    k: np.ndarray,
    a: np.ndarray,
) -> None:
    """Tests that Pk2D construction rejects nonfinite values."""
    pk = np.ones((a.size, k.size))
    pk[0, 0] = np.nan

    with pytest.raises(ValueError, match="pk"):
        pk2d_from_array(k=k, a=a, pk=pk)


def test_halo_model_central_response_rejects_scalar_scale_factor(
    cosmo: ccl.Cosmology,
) -> None:
    """Tests that the central alignment response rejects scalar scale factors."""
    with pytest.raises(ValueError, match="a"):
        halo_model_central_response(cosmo, 0.5)


def test_halo_model_central_response_rejects_multidimensional_scale_factor(
    cosmo: ccl.Cosmology,
) -> None:
    """Tests that the central alignment response rejects multidimensional scale factors."""
    with pytest.raises(ValueError, match="a must be one dimensional."):
        halo_model_central_response(cosmo, np.array([[0.5, 1.0]]))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"k": 0.1, "a": [0.5, 1.0]}, "k must be one dimensional."),
        ({"k": [0.1, 1.0], "a": 0.5}, "a must be one dimensional."),
        ({"k": [[0.1, 1.0]], "a": [0.5, 1.0]}, "k must be one dimensional."),
        ({"k": [0.1, 1.0], "a": [[0.5, 1.0]]}, "a must be one dimensional."),
    ],
)
def test_halo_model_power_components_rejects_invalid_grid_dimensions(
    cosmo: ccl.Cosmology,
    kwargs: dict[str, Any],
    match: str,
) -> None:
    """Tests that raw halo model IA spectra reject invalid grid dimensions."""
    with pytest.raises(ValueError, match=match):
        halo_model_power_components(cosmo, **kwargs)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"k": 0.1, "a": [0.5, 1.0]}, "k must be one dimensional."),
        ({"k": [0.1, 1.0], "a": 0.5}, "a must be one dimensional."),
        ({"k": [[0.1, 1.0]], "a": [0.5, 1.0]}, "k must be one dimensional."),
        ({"k": [0.1, 1.0], "a": [[0.5, 1.0]]}, "a must be one dimensional."),
    ],
)
def test_halo_model_windowed_power_spectra_rejects_invalid_grid_dimensions(
    cosmo: ccl.Cosmology,
    dummy_ia_power_spectra: dict[str, ccl.Pk2D],
    kwargs: dict[str, Any],
    match: str,
) -> None:
    """Tests that windowed halo model IA spectra reject invalid grid dimensions."""
    with pytest.raises(ValueError, match=match):
        halo_model_windowed_power_spectra(
            cosmo,
            ia_power_spectra=dummy_ia_power_spectra,
            **kwargs,
        )


def test_halo_model_power_spectra_interface(
    cosmo: ccl.Cosmology, k: np.ndarray, a: np.ndarray
) -> None:
    """Tests that the spectrum interface returns valid halo model IA spectra."""
    spectra = ia_power_spectra(cosmo, "halo_model", k=k, z=1.0 / a[::-1] - 1.0)

    assert set(spectra) == {
        "matter_intrinsic",
        "intrinsic_intrinsic",
    }

    for spectrum in spectra.values():
        assert isinstance(spectrum, ccl.Pk2D)
        values = spectrum(k, a)
        assert np.all(np.isfinite(values))


def test_halo_model_ii_two_halo_consistency(
    cosmo: ccl.Cosmology, k: np.ndarray, a: np.ndarray
) -> None:
    """Tests that signed central and satellite two halo terms are consistent."""
    spectra = halo_model_power_components(cosmo, k=k, a=a)

    mass_def = ccl.halos.MassDef200m
    concentration = ccl.halos.ConcentrationDuffy08(mass_def=mass_def)

    hmc = ccl.halos.HMCalculator(
        mass_function=ccl.halos.MassFuncTinker10(mass_def=mass_def),
        halo_bias=ccl.halos.HaloBiasTinker10(mass_def=mass_def),
    )

    satellite = ccl.halos.SatelliteShearHOD(
        mass_def=mass_def,
        concentration=concentration,
        a1h=0.001,
        b=-2.0,
    )

    matter = ccl.halos.HaloProfileNFW(
        mass_def=mass_def,
        concentration=concentration,
    )

    bs = ccl.halos.halomod_bias_1pt(cosmo, hmc, k, a, satellite)
    bm = ccl.halos.halomod_bias_1pt(cosmo, hmc, k, a, matter)

    fc = (-C1_RHO_CRITICAL * cosmo["Omega_m"] / cosmo.growth_factor(a))[
        :, None
    ]

    pm = cosmo.linear_matter_power(k, a)

    assert np.all(bs[:, 0] < 0.0)

    expected = {
        "ii_2h_cc": fc**2 * pm,
        "ii_2h_cs": fc * bs * pm,
        "ii_2h_ss": bs**2 * pm,
        "gi_2h_c": fc * pm,
        "gi_2h_s": bm * bs * pm,
        "ii_total": spectra["ii_1h_ss"](k, a) + (fc + bs) ** 2 * pm,
        "gi_total": spectra["gi_1h_s"](k, a) + (fc + bm * bs) * pm,
    }

    for name, values in expected.items():
        np.testing.assert_allclose(
            spectra[name](k, a),
            values,
            rtol=1e-6,
            atol=1e-12,
            err_msg=name,
        )


@pytest.mark.parametrize("use_linear_2h", [True, False])
def test_halo_model_zero_satellite_alignment(
    cosmo: ccl.Cosmology,
    k: np.ndarray,
    a: np.ndarray,
    use_linear_2h: bool,
) -> None:
    """Tests that zero satellite alignment recovers central-only spectra."""
    spectra = halo_model_power_components(
        cosmo,
        k=k,
        a=a,
        a1h=0.0,
        use_linear_2h=use_linear_2h,
    )

    for name in (
        "ii_1h_ss",
        "ii_2h_ss",
        "ii_2h_cs",
        "gi_1h_s",
        "gi_2h_s",
    ):
        np.testing.assert_allclose(spectra[name](k, a), 0.0, atol=1e-15)

    fc = (-C1_RHO_CRITICAL * cosmo["Omega_m"] / cosmo.growth_factor(a))[
        :, None
    ]

    pm = (
        cosmo.linear_matter_power(k, a)
        if use_linear_2h
        else cosmo.nonlin_matter_power(k, a)
    )

    np.testing.assert_allclose(
        spectra["ii_total"](k, a),
        fc**2 * pm,
        rtol=1e-6,
        atol=1e-12,
    )

    np.testing.assert_allclose(
        spectra["gi_total"](k, a),
        fc * pm,
        rtol=1e-6,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("eta_ia", "eta_1h"),
    [(0.8, 0.0), (0.0, 1.2), (0.8, 1.2)],
)
def test_halo_model_redshift_evolution(
    cosmo: ccl.Cosmology,
    k: np.ndarray,
    a: np.ndarray,
    eta_ia: float,
    eta_1h: float,
) -> None:
    """Tests that evolving halo spectra match fixed amplitudes at each redshift."""
    a_ia = 1.5
    a1h = 0.003
    z_pivot = 0.6

    evolving = halo_model_power_components(
        cosmo,
        k=k,
        a=a,
        a_ia=a_ia,
        a1h=a1h,
        eta_ia=eta_ia,
        eta_1h=eta_1h,
        z_pivot=z_pivot,
    )

    evolving_public = ia_power_spectra(
        cosmo,
        "halo_model",
        k=k,
        z=1.0 / a[::-1] - 1.0,
        a_ia=a_ia,
        a1h=a1h,
        eta_ia=eta_ia,
        eta_1h=eta_1h,
        z_pivot=z_pivot,
    )

    for aa in a[[0, a.size // 2, -1]]:
        ratio = 1.0 / (aa * (1.0 + z_pivot))
        central = a_ia * ratio**eta_ia
        satellite = a1h * ratio**eta_1h

        fixed = halo_model_power_components(
            cosmo,
            k=k,
            a=a,
            a_ia=central,
            a1h=satellite,
        )

        for name in evolving:
            np.testing.assert_allclose(
                evolving[name](k, aa),
                fixed[name](k, aa),
                rtol=1e-6,
                atol=1e-12,
                err_msg=name,
            )

        fixed_windowed = halo_model_windowed_power_spectra(
            cosmo,
            k=k,
            a=a,
            ia_power_spectra=fixed,
            a_ia=central,
        )

        for name, component in (
            ("matter_intrinsic", "gi"),
            ("intrinsic_intrinsic", "ii"),
        ):
            np.testing.assert_allclose(
                evolving_public[name](k, aa),
                fixed_windowed[component](k, aa),
                rtol=1e-6,
                atol=1e-12,
                err_msg=name,
            )


@pytest.mark.parametrize(
    ("k", "a"),
    [
        ([], [0.5, 1.0]),
        ([0.1, 1.0], []),
    ],
)
def test_halo_model_rejects_empty_grids(
    cosmo: ccl.Cosmology,
    k: list[float],
    a: list[float],
) -> None:
    """Tests that halo model spectra reject empty calculation grids."""
    with pytest.raises(ValueError, match="nonempty"):
        halo_model_power_components(cosmo, k=k, a=a)


def test_halo_model_custom_hod(
    cosmo: ccl.Cosmology,
    k: np.ndarray,
    a: np.ndarray,
) -> None:
    """Tests that custom HOD parameters modify satellite alignment spectra."""
    default = ia_power_spectra(cosmo, "halo_model", k=k, z=1.0 / a[::-1] - 1.0)

    custom = ia_power_spectra(
        cosmo,
        "halo_model",
        k=k,
        z=1.0 / a[::-1] - 1.0,
        hod_kwargs={"log10Mmin_0": 13.0, "log10M1_0": 14.0},
    )

    for name in default:
        values = custom[name](k, a)
        assert np.all(np.isfinite(values))
        assert not np.allclose(values, default[name](k, a))


def test_halo_model_custom_ingredients(
    cosmo: ccl.Cosmology,
    k: np.ndarray,
    a: np.ndarray,
) -> None:
    """Tests that explicit default halo ingredients reproduce default spectra."""
    mass_def = ccl.halos.MassDef200m

    hmc = ccl.halos.HMCalculator(
        mass_function=ccl.halos.MassFuncTinker10(mass_def=mass_def),
        halo_bias=ccl.halos.HaloBiasTinker10(mass_def=mass_def),
        mass_def=mass_def,
    )

    concentration = ccl.halos.ConcentrationDuffy08(mass_def=mass_def)

    default = ia_power_spectra(cosmo, "halo_model", k=k, z=1.0 / a[::-1] - 1.0)

    custom = ia_power_spectra(
        cosmo,
        "halo_model",
        k=k,
        z=1.0 / a[::-1] - 1.0,
        hmc=hmc,
        concentration=concentration,
    )

    for name in default:
        np.testing.assert_allclose(
            custom[name](k, a),
            default[name](k, a),
            rtol=1e-10,
            atol=1e-12,
        )


def test_halo_model_rejects_inconsistent_mass_definition(
    cosmo: ccl.Cosmology,
    k: np.ndarray,
    a: np.ndarray,
) -> None:
    """Tests that inconsistent halo mass definitions are rejected."""
    concentration = ccl.halos.ConcentrationDuffy08(mass_def="200c")

    with pytest.raises(ValueError, match="mass definition"):
        halo_model_power_components(
            cosmo,
            k=k,
            a=a,
            mass_def="200m",
            concentration=concentration,
        )


@pytest.mark.parametrize(
    "name",
    ["a1h", "b", "mass_def", "concentration"],
)
def test_halo_model_rejects_reserved_hod_parameters(
    cosmo: ccl.Cosmology,
    k: np.ndarray,
    a: np.ndarray,
    name: str,
) -> None:
    """Tests that HOD kwargs cannot override explicit model parameters."""
    with pytest.raises(ValueError, match="hod_kwargs"):
        halo_model_power_components(
            cosmo,
            k=k,
            a=a,
            hod_kwargs={name: None},
        )


@pytest.mark.parametrize("use_linear_2h", [True, False])
def test_halo_model_full_prescription(
    cosmo: ccl.Cosmology,
    k: np.ndarray,
    a: np.ndarray,
    use_linear_2h: bool,
) -> None:
    """Tests that the full prescription returns total halo model spectra."""
    components = halo_model_power_components(
        cosmo,
        k=k,
        a=a,
        use_linear_2h=use_linear_2h,
    )

    spectra = ia_power_spectra(
        cosmo,
        "halo_model",
        k=k,
        z=1.0 / a[::-1] - 1.0,
        prescription="full",
        use_linear_2h=use_linear_2h,
    )

    for name, component in (
        ("matter_intrinsic", "gi_total"),
        ("intrinsic_intrinsic", "ii_total"),
    ):
        np.testing.assert_allclose(
            spectra[name](k, a),
            components[component](k, a),
        )


def test_halo_model_one_halo_only(
    cosmo: ccl.Cosmology,
    k: np.ndarray,
    a: np.ndarray,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests that the one halo calculation skips two halo integrals."""
    original = ccl.halos.halomod_power_spectrum

    def one_halo_only(*args: Any, **kwargs: Any) -> np.ndarray:
        assert kwargs.get("get_2h") is False
        return original(*args, **kwargs)

    def unexpected_bias(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Two halo bias integral should not be evaluated.")

    monkeypatch.setattr(ccl.halos, "halomod_power_spectrum", one_halo_only)
    monkeypatch.setattr(ccl.halos, "halomod_bias_1pt", unexpected_bias)

    components = halo_model_power_components(cosmo, k=k, a=a, include_2h=False)

    assert set(components) == {"ii_1h_ss", "gi_1h_s"}

    spectra = ia_power_spectra(
        cosmo,
        "halo_model",
        k=k,
        z=1.0 / a[::-1] - 1.0,
        prescription="windowed",
    )

    for spectrum in spectra.values():
        assert np.all(np.isfinite(spectrum(k, a)))


def test_halo_model_rejects_invalid_prescription(
    cosmo: ccl.Cosmology,
    k: np.ndarray,
    a: np.ndarray,
) -> None:
    """Tests that unsupported halo model prescriptions are rejected."""
    with pytest.raises(ValueError, match="prescription"):
        ia_power_spectra(
            cosmo,
            "halo_model",
            k=k,
            z=1.0 / a[::-1] - 1.0,
            prescription="invalid",
        )


@pytest.mark.parametrize("name", ["k_1h", "k_2h"])
def test_halo_model_full_rejects_windowing_scales(
    cosmo: ccl.Cosmology,
    k: np.ndarray,
    a: np.ndarray,
    name: str,
) -> None:
    """Tests that the full prescription rejects windowing scales."""
    with pytest.raises(ValueError, match="Windowing scales"):
        ia_power_spectra(
            cosmo,
            "halo_model",
            k=k,
            z=1.0 / a[::-1] - 1.0,
            prescription="full",
            **{name: 2.0},
        )


@pytest.mark.parametrize("prescription", ["full", "windowed"])
def test_registered_custom_halo_model(
    cosmo: ccl.Cosmology,
    k: np.ndarray,
    a: np.ndarray,
    monkeypatch: pytest.MonkeyPatch,
    prescription: str,
) -> None:
    """Tests that registered halo models are evaluated exactly once."""
    monkeypatch.setattr(
        model_registry,
        "MODEL_REGISTRY",
        model_registry.MODEL_REGISTRY.copy(),
    )

    calls = []

    @register_ia_model("custom_halo", family="halo_model")
    def custom_model(z: FloatArray) -> dict[str, FloatArray]:
        calls.append(z.copy())
        return halo_model_ia_parameters(
            z,
            a_ia=1.7,
            a1h=0.002,
            b=-1.8,
            eta_ia=0.5,
            eta_1h=0.7,
        )

    z = 1.0 / a[::-1] - 1.0

    actual = ia_power_spectra(
        cosmo,
        "custom_halo",
        k=k,
        z=z,
        prescription=prescription,
    )

    expected = ia_power_spectra(
        cosmo,
        "halo_model",
        k=k,
        z=z,
        prescription=prescription,
        a_ia=1.7,
        a1h=0.002,
        b=-1.8,
        eta_ia=0.5,
        eta_1h=0.7,
    )

    assert len(calls) == 1
    np.testing.assert_allclose(calls[0], z[::-1])

    assert actual.keys() == expected.keys()

    for name in expected:
        np.testing.assert_allclose(
            actual[name](k, a),
            expected[name](k, a),
            rtol=1e-10,
            atol=1e-12,
        )


def test_halo_model_rejects_evolving_satellite_slope(
    cosmo: ccl.Cosmology,
    k: np.ndarray,
    a: np.ndarray,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests that unsupported evolving satellite slopes are rejected."""
    monkeypatch.setattr(
        model_registry,
        "MODEL_REGISTRY",
        model_registry.MODEL_REGISTRY.copy(),
    )

    @register_ia_model("evolving_slope", family="halo_model")
    def custom_model(z: FloatArray) -> dict[str, FloatArray]:
        parameters = halo_model_ia_parameters(z)
        parameters["b"] = -2.0 + 0.1 * z
        return parameters

    with pytest.raises(ValueError, match="b must be constant"):
        ia_power_spectra(
            cosmo,
            "evolving_slope",
            k=k,
            z=1.0 / a[::-1] - 1.0,
        )
