"""Unit tests for ``plima.models.tatt``."""

from __future__ import annotations

import numpy as np
import pyccl as ccl
import pyccl.nl_pt as pt
import pytest

from plima import ia_lum_amp, ia_pk, register_ia_model
from plima.models import model_registry
from plima.models.tatt import (
    ta_amps,
    tatt_amps,
    tatt_coeffs,
    tt_amps,
)
from plima.utils.constants import C1_RHO_CRITICAL, DEFAULT_PIVOT_REDSHIFT


def test_tatt_amps_defaults() -> None:
    """Tests that TATT amplitudes use the expected defaults."""
    z = np.array([0.0, DEFAULT_PIVOT_REDSHIFT, 1.0])

    amplitudes = tatt_amps(z)

    assert set(amplitudes) == {"a1", "a2", "a1delta"}
    np.testing.assert_allclose(amplitudes["a1"], np.ones_like(z))
    np.testing.assert_allclose(amplitudes["a2"], np.zeros_like(z))
    np.testing.assert_allclose(amplitudes["a1delta"], np.zeros_like(z))

    for value in amplitudes.values():
        assert value.dtype == np.float64
        assert value.shape == z.shape


def test_tatt_amps_applies_redshift_evolution() -> None:
    """Tests that TATT amplitudes apply redshift evolution."""
    z = np.array([0.0, 0.5, 1.0])
    z_pivot = 0.5

    amplitudes = tatt_amps(
        z,
        a1=2.0,
        a2=3.0,
        a1delta=4.0,
        eta1=1.0,
        eta2=2.0,
        eta1delta=-1.0,
        z_pivot=z_pivot,
    )

    ratio = (1.0 + z) / (1.0 + z_pivot)

    np.testing.assert_allclose(amplitudes["a1"], 2.0 * ratio)
    np.testing.assert_allclose(amplitudes["a2"], 3.0 * ratio**2)
    np.testing.assert_allclose(amplitudes["a1delta"], 4.0 * ratio**-1.0)


@pytest.mark.parametrize(
    ("bad_z", "match"),
    [
        ([0.0, np.nan], "z must contain only finite values."),
        ([0.0, -1.0], "z must contain only values greater than -1.0."),
        ([0.0, -2.0], "z must contain only values greater than -1.0."),
    ],
)
def test_tatt_amps_rejects_invalid_redshift(
    bad_z,
    match: str,
) -> None:
    """Tests that TATT amplitudes reject invalid redshift values."""
    with pytest.raises(ValueError, match=match):
        tatt_amps(bad_z)


@pytest.mark.parametrize(
    ("keyword", "value", "match"),
    [
        ("a1", np.nan, "a1 must contain only finite values."),
        ("a2", np.nan, "a2 must contain only finite values."),
        ("a1delta", np.nan, "a1delta must contain only finite values."),
        ("eta1", np.nan, "eta1 must contain only finite values."),
        ("eta2", np.nan, "eta2 must contain only finite values."),
        ("eta1delta", np.nan, "eta1delta must contain only finite values."),
        ("z_pivot", np.nan, "z_pivot must contain only finite values."),
        (
            "z_pivot",
            -1.0,
            "z_pivot must contain only values greater than -1.0.",
        ),
    ],
)
def test_tatt_amps_rejects_invalid_parameters(
    keyword: str,
    value: float,
    match: str,
) -> None:
    """Tests that TATT amplitudes reject invalid parameters."""
    with pytest.raises(ValueError, match=match):
        tatt_amps(np.array([0.0, 0.5]), **{keyword: value})


def test_tatt_coeffs_defaults() -> None:
    """Tests that normalized TATT coefficients use the expected defaults."""
    z = np.array([0.0, 0.5, 1.0])
    growth_factor = np.array([1.0, 0.8, 0.6])
    omega_m = 0.3

    coefficients = tatt_coeffs(
        z,
        growth_factor=growth_factor,
        omega_m=omega_m,
    )

    expected_c1 = -C1_RHO_CRITICAL * omega_m / growth_factor

    assert set(coefficients) == {"c1", "c2", "cdelta"}
    np.testing.assert_allclose(coefficients["c1"], expected_c1)
    np.testing.assert_allclose(coefficients["c2"], np.zeros_like(z))
    np.testing.assert_allclose(coefficients["cdelta"], np.zeros_like(z))

    for value in coefficients.values():
        assert value.dtype == np.float64
        assert value.shape == z.shape


def test_tatt_coeffs_applies_amplitudes() -> None:
    """Tests that normalized TATT coefficients apply TATT amplitudes."""
    z = np.array([0.0, 0.5, 1.0])
    growth_factor = np.array([1.0, 0.8, 0.5])
    omega_m = 0.31
    c1_rho_critical = 0.02
    z_pivot = 0.5

    coefficients = tatt_coeffs(
        z,
        growth_factor=growth_factor,
        omega_m=omega_m,
        a1=2.0,
        a2=3.0,
        a1delta=4.0,
        eta1=1.0,
        eta2=2.0,
        eta1delta=-1.0,
        z_pivot=z_pivot,
        c1_rho_critical=c1_rho_critical,
    )

    ratio = (1.0 + z) / (1.0 + z_pivot)
    a1_z = 2.0 * ratio
    a2_z = 3.0 * ratio**2
    a1delta_z = 4.0 * ratio**-1.0

    expected_c1 = -a1_z * c1_rho_critical * omega_m / growth_factor
    expected_c2 = a2_z * 5.0 * c1_rho_critical * omega_m / growth_factor**2
    expected_cdelta = -a1delta_z * c1_rho_critical * omega_m / growth_factor

    np.testing.assert_allclose(coefficients["c1"], expected_c1)
    np.testing.assert_allclose(coefficients["c2"], expected_c2)
    np.testing.assert_allclose(coefficients["cdelta"], expected_cdelta)


def test_tatt_coeffs_supports_omega_m_squared_c2() -> None:
    """Tests that normalized TATT coefficients support the squared c2 convention."""
    z = np.array([0.0, 0.5])
    growth_factor = np.array([1.0, 0.5])
    omega_m = 0.24
    omega_m_fid = 0.3
    c1_rho_critical = 0.02

    coefficients = tatt_coeffs(
        z,
        growth_factor=growth_factor,
        omega_m=omega_m,
        a2=2.0,
        c1_rho_critical=c1_rho_critical,
        omega_m_fid=omega_m_fid,
        use_omega_m_squared_for_c2=True,
    )

    expected_c2 = (
        2.0
        * 5.0
        * c1_rho_critical
        * omega_m**2
        / omega_m_fid
        / growth_factor**2
    )

    np.testing.assert_allclose(coefficients["c2"], expected_c2)


def test_tatt_coeffs_rejects_growth_factor_shape_mismatch() -> None:
    """Tests that normalized TATT coefficients reject growth factor shape mismatch."""
    z = np.array([0.0, 0.5])
    growth_factor = np.array([1.0, 0.8, 0.6])

    with pytest.raises(
        ValueError,
        match="growth_factor must have the same shape as z.",
    ):
        tatt_coeffs(
            z,
            growth_factor=growth_factor,
            omega_m=0.3,
        )


@pytest.mark.parametrize(
    ("growth_factor", "match"),
    [
        ([1.0, np.nan], "growth_factor must contain only finite values."),
        ([1.0, 0.0], "growth_factor must contain only positive values."),
        ([1.0, -0.1], "growth_factor must contain only positive values."),
    ],
)
def test_tatt_coeffs_rejects_invalid_growth_factor(
    growth_factor,
    match: str,
) -> None:
    """Tests that normalized TATT coefficients reject invalid growth factors."""
    with pytest.raises(ValueError, match=match):
        tatt_coeffs(
            np.array([0.0, 0.5]),
            growth_factor=growth_factor,
            omega_m=0.3,
        )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {"omega_m": 0.0},
            "omega_m must contain only positive values.",
        ),
        (
            {"omega_m": -0.1},
            "omega_m must contain only positive values.",
        ),
        (
            {"omega_m": 0.3, "omega_m_fid": 0.0},
            "omega_m_fid must contain only positive values.",
        ),
        (
            {"omega_m": 0.3, "omega_m_fid": -0.1},
            "omega_m_fid must contain only positive values.",
        ),
        (
            {"omega_m": 0.3, "c1_rho_critical": np.nan},
            "c1_rho_critical must contain only finite values.",
        ),
    ],
)
def test_tatt_coeffs_rejects_invalid_normalization_parameters(
    kwargs: dict[str, float],
    match: str,
) -> None:
    """Tests that normalized TATT coefficients reject invalid normalizations."""
    with pytest.raises(ValueError, match=match):
        tatt_coeffs(
            np.array([0.0, 0.5]),
            growth_factor=np.array([1.0, 0.8]),
            **kwargs,
        )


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

    amplitudes = tatt_amps(z, **params)

    actual = tatt_coeffs(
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


def test_ta_amps() -> None:
    """Tests that TA is the tidal alignment limit of TATT."""
    z = np.linspace(0.0, 3.0, 32)

    options = {
        "a1": -1.5,
        "a1delta": 0.6,
        "eta1": 0.7,
        "eta1delta": -0.4,
    }

    actual = ta_amps(z, **options)
    expected = tatt_amps(z, a2=0.0, **options)

    for name in expected:
        np.testing.assert_array_equal(actual[name], expected[name])


def test_tt_amps() -> None:
    """Tests that TT is the tidal torquing limit of TATT."""
    z = np.linspace(0.0, 3.0, 32)

    actual = tt_amps(z, a2=0.8, eta2=-0.4)
    expected = tatt_amps(
        z,
        a1=0.0,
        a2=0.8,
        a1delta=0.0,
        eta2=-0.4,
    )

    for name in expected:
        np.testing.assert_array_equal(actual[name], expected[name])


@pytest.mark.parametrize(
    ("model", "options"),
    [
        ("ta", {"a2": 1.0}),
        ("ta", {"eta2": 1.0}),
        ("tt", {"a1": 1.0}),
        ("tt", {"a1delta": 1.0}),
        ("tt", {"eta1": 1.0}),
        ("tt", {"eta1delta": 1.0}),
    ],
)
def test_restricted_tatt_parameters(
    model: str,
    options: dict[str, float],
) -> None:
    """Tests that inactive model parameters are rejected."""
    z = np.linspace(0.0, 3.0, 32)

    with pytest.raises(TypeError):
        tatt_coeffs(
            z,
            growth_factor=np.ones_like(z),
            omega_m=0.3,
            model=model,
            **options,
        )


def test_registered_custom_tatt_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests that registered TATT models need no hardcoded dispatch."""
    monkeypatch.setattr(
        model_registry,
        "MODEL_REGISTRY",
        model_registry.MODEL_REGISTRY.copy(),
    )

    register_ia_model("custom_tatt", family="tatt")(tatt_amps)

    z = np.linspace(0.0, 2.0, 16)
    options = {
        "growth_factor": np.ones_like(z),
        "omega_m": 0.3,
        "a1": 1.5,
        "a2": -0.5,
        "a1delta": 0.3,
    }

    actual = tatt_coeffs(z, model="custom_tatt", **options)
    expected = tatt_coeffs(z, model="tatt", **options)

    assert actual.keys() == expected.keys()

    for name in expected:
        np.testing.assert_array_equal(actual[name], expected[name])


@pytest.mark.parametrize("b_ta", [0.0, 1.0, -0.5, 2.0])
def test_tatt_density_weighting(b_ta: float) -> None:
    """Tests that density weighting follows the evolved TA amplitude."""
    z = np.linspace(0.0, 2.0, 16)

    actual = tatt_coeffs(
        z,
        growth_factor=1.0 / (1.0 + z),
        omega_m=0.3,
        a1=1.5,
        eta1=0.8,
        b_ta=b_ta,
    )

    np.testing.assert_allclose(actual["cdelta"], b_ta * actual["c1"])


def test_tatt_array_amplitudes() -> None:
    """Tests that TATT accepts precomputed evolving amplitudes."""
    z = np.linspace(0.0, 2.0, 16)
    a1 = 1.0 + z
    a2 = -0.5 * z
    a1delta = 0.3 * z

    actual = tatt_amps(
        z,
        a1=a1,
        a2=a2,
        a1delta=a1delta,
    )

    np.testing.assert_array_equal(actual["a1"], a1)
    np.testing.assert_array_equal(actual["a2"], a2)
    np.testing.assert_array_equal(actual["a1delta"], a1delta)


def test_tatt_evolving_density_weighting() -> None:
    """Tests that density weighting accepts evolving bias arrays."""
    z = np.linspace(0.0, 2.0, 16)
    a1 = 1.0 + z
    bias = 0.5 + z

    actual = tatt_amps(z, a1=a1, b_ta=bias)

    np.testing.assert_allclose(actual["a1delta"], bias * a1)


def test_ta_density_weighting() -> None:
    """Tests that TA supports tied density weighting."""
    z = np.linspace(0.0, 2.0, 16)

    actual = ta_amps(z, a1=1.5, eta1=0.8, b_ta=0.7)

    np.testing.assert_allclose(actual["a1delta"], 0.7 * actual["a1"])
    np.testing.assert_array_equal(actual["a2"], np.zeros_like(z))


@pytest.mark.parametrize(
    "options",
    [
        {"b_ta": 1.0, "a1delta": 0.0},
        {"b_ta": 1.0, "a1delta": 0.5},
        {"b_ta": 1.0, "eta1delta": 0.5},
        {"b_ta": np.nan},
        {"a1": [1.0, np.nan]},
        {"a2": [1.0, np.inf]},
        {"a1": [1.0, 2.0, 3.0]},
    ],
)
def test_tatt_rejects_invalid_composition(options: dict) -> None:
    """Tests that invalid or ambiguous amplitudes are rejected."""
    with pytest.raises(ValueError):
        tatt_amps(np.array([0.0, 1.0]), **options)


@pytest.mark.parametrize("model", ["ta", "tatt"])
def test_composed_tatt_spectra(model: str) -> None:
    """Tests that composed amplitudes propagate into IA spectra."""
    cosmo = ccl.CosmologyVanillaLCDM(
        transfer_function="bbks",
        matter_power_spectrum="linear",
    )
    z = np.linspace(0.0, 2.0, 16)
    k = np.geomspace(1e-3, 1.0, 32)
    a1 = ia_lum_amp(
        z,
        a_ia=1.5,
        luminosity_ratio=1.0 + z,
        beta=1.2,
        eta=0.7,
    )
    bias = 0.5 + z

    options = {"a2": 0.8} if model == "tatt" else {}

    tied = ia_pk(
        cosmo,
        model,
        k=k,
        z=z,
        a1=a1,
        b_ta=bias,
        return_ia_bb=True,
        **options,
    )
    independent = ia_pk(
        cosmo,
        model,
        k=k,
        z=z,
        a1=a1,
        a1delta=bias * a1,
        return_ia_bb=True,
        **options,
    )

    assert tied.keys() == independent.keys()

    a = 1.0 / (1.0 + z[::-1])

    for name in tied:
        np.testing.assert_allclose(
            tied[name](k, a),
            independent[name](k, a),
            rtol=1e-12,
            atol=0.0,
        )
