"""Unit tests for ``plima.models.alignment``."""

from __future__ import annotations

import numpy as np
import pytest

from plima.models.alignment import (
    ia_const_amp,
    ia_lum_amp,
    ia_lumfunc_amp,
    ia_mass_amp,
    ia_response,
    ia_z_amp,
    ia_z_powlaw_amp,
    red_frac_from_lumfunc,
)
from plima.models.model_registry import (
    get_model,
    list_models,
)
from plima.utils.constants import C1_RHO_CRITICAL, DEFAULT_PIVOT_HALO_MASS
from plima.utils.converters import redshift_to_scale_factor


def test_alignment_const_shape() -> None:
    """Tests that constant alignment returns the input shape."""
    z = np.array([0.0, 0.5, 1.0])

    result = ia_const_amp(z, a_ia=1.7)

    expected = np.array([1.7, 1.7, 1.7])
    np.testing.assert_allclose(result, expected)
    assert result.shape == z.shape


def test_alignment_const_bad_z() -> None:
    """Tests that constant alignment rejects bad redshift values."""
    with pytest.raises(ValueError, match="z"):
        ia_const_amp([0.0, np.nan], a_ia=1.0)


def test_alignment_z_formula() -> None:
    """Tests that redshift alignment matches the scale factor formula."""
    z = np.array([0.0, 0.5, 1.0])
    a_ia = 1.2
    b_ia = -0.4
    pivot_redshift = 0.3

    result = ia_z_amp(
        z,
        a_ia=a_ia,
        b_ia=b_ia,
        pivot_redshift=pivot_redshift,
    )

    scale_factor = redshift_to_scale_factor(z)
    pivot_scale_factor = redshift_to_scale_factor(pivot_redshift)
    expected = a_ia + b_ia * (scale_factor / pivot_scale_factor - 1.0)

    np.testing.assert_allclose(result, expected)


def test_alignment_z_pivot() -> None:
    """Tests that redshift alignment equals a_ia at the pivot."""
    result = ia_z_amp(
        [0.62],
        a_ia=2.3,
        b_ia=10.0,
        pivot_redshift=0.62,
    )

    np.testing.assert_allclose(result, [2.3])


@pytest.mark.parametrize("bad_z", [[-1.0], [-1.1]])
def test_alignment_z_bad_z(bad_z: list[float]) -> None:
    """Tests that redshift alignment rejects redshift below the limit."""
    with pytest.raises(ValueError, match="z"):
        ia_z_amp(bad_z, a_ia=1.0, b_ia=0.0)


def test_alignment_z_bad_pivot() -> None:
    """Tests that redshift alignment rejects a bad pivot redshift."""
    with pytest.raises(ValueError, match="pivot_redshift"):
        ia_z_amp(
            [0.0, 0.5],
            a_ia=1.0,
            b_ia=0.0,
            pivot_redshift=-1.0,
        )


def test_alignment_mass_formula() -> None:
    """Tests that mass alignment matches fraction and mass scaling."""
    red_frac = np.array([0.2, 0.5, 1.0])
    halo_mass = np.array(
        [
            DEFAULT_PIVOT_HALO_MASS,
            2.0 * DEFAULT_PIVOT_HALO_MASS,
            4.0 * DEFAULT_PIVOT_HALO_MASS,
        ],
    )

    result = ia_mass_amp(
        a_ia=1.5,
        red_frac=red_frac,
        halo_mass=halo_mass,
        beta=0.5,
    )

    expected = 1.5 * red_frac
    expected *= (halo_mass / DEFAULT_PIVOT_HALO_MASS) ** 0.5
    np.testing.assert_allclose(result, expected)


def test_alignment_mass_scalar() -> None:
    """Tests that mass alignment accepts scalar like inputs."""
    result = ia_mass_amp(
        a_ia=2.0,
        red_frac=0.25,
        halo_mass=2.0 * DEFAULT_PIVOT_HALO_MASS,
        beta=1.0,
    )

    np.testing.assert_allclose(result, 1.0)


@pytest.mark.parametrize(
    ("red_frac", "halo_mass", "pivot_halo_mass", "match"),
    [
        (
            [-0.1, 0.5],
            [1.0e13, 2.0e13],
            DEFAULT_PIVOT_HALO_MASS,
            "red_frac",
        ),
        (
            [0.1, 1.2],
            [1.0e13, 2.0e13],
            DEFAULT_PIVOT_HALO_MASS,
            "red_frac",
        ),
        ([0.1, 0.5], [0.0, 2.0e13], DEFAULT_PIVOT_HALO_MASS, "halo_mass"),
        ([0.1, 0.5], [1.0e13, 2.0e13], 0.0, "pivot_halo_mass"),
    ],
)
def test_alignment_mass_bad_inputs(
    red_frac: list[float],
    halo_mass: list[float],
    pivot_halo_mass: float,
    match: str,
) -> None:
    """Tests that mass alignment rejects invalid inputs."""
    with pytest.raises(ValueError, match=match):
        ia_mass_amp(
            a_ia=1.0,
            red_frac=red_frac,
            halo_mass=halo_mass,
            beta=1.0,
            pivot_halo_mass=pivot_halo_mass,
        )


def test_response_formula() -> None:
    """Tests that alignment response matches the standard prefactor."""
    growth_factor = np.array([1.0, 0.8, 0.5])
    amplitude = np.array([1.0, 2.0, 3.0])
    omega_m = 0.3

    result = ia_response(growth_factor, omega_m, amplitude=amplitude)

    expected = -amplitude * C1_RHO_CRITICAL * omega_m / growth_factor
    np.testing.assert_allclose(result, expected)


def test_response_scalar_amp() -> None:
    """Tests that alignment response broadcasts scalar amplitude."""
    growth_factor = np.array([1.0, 0.5])

    result = ia_response(growth_factor, 0.3, amplitude=2.0)

    expected = -2.0 * C1_RHO_CRITICAL * 0.3 / growth_factor
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize(
    ("growth_factor", "omega_m", "amplitude", "c1_rho_critical", "match"),
    [
        ([1.0, 0.0], 0.3, 1.0, C1_RHO_CRITICAL, "growth_factor"),
        ([1.0, 0.5], 0.0, 1.0, C1_RHO_CRITICAL, "omega_m"),
        ([1.0, 0.5], 0.3, 1.0, 0.0, "c1_rho_critical"),
        ([1.0, np.nan], 0.3, 1.0, C1_RHO_CRITICAL, "growth_factor"),
    ],
)
def test_response_bad_inputs(
    growth_factor: list[float],
    omega_m: float,
    amplitude: float,
    c1_rho_critical: float,
    match: str,
) -> None:
    """Tests that alignment response rejects invalid inputs."""
    with pytest.raises(ValueError, match=match):
        ia_response(
            growth_factor,
            omega_m,
            amplitude=amplitude,
            c1_rho_critical=c1_rho_critical,
        )


def test_alignment_lf_formula() -> None:
    """Tests that LF alignment matches luminosity and redshift scaling."""
    z = np.array([0.2, 0.5, 1.2])
    luminosity_weighted_average = np.array([1.0, 1.5, 2.0])
    red_frac = np.array([0.4, 0.6, 0.8])

    result = ia_lumfunc_amp(
        z=z,
        luminosity_weighted_average=luminosity_weighted_average,
        a_ia=2.0,
        red_frac=red_frac,
        eta_low_z=1.0,
        eta_high_z=2.0,
        low_z_pivot=0.5,
        high_z_pivot=1.0,
    )

    low_z_term = (1.0 + z) / (1.0 + 0.5)
    high_z_term = np.where(z > 1.0, ((1.0 + z) / (1.0 + 1.0)) ** 2.0, 1.0)
    expected = 2.0 * low_z_term
    expected *= high_z_term * red_frac * luminosity_weighted_average

    np.testing.assert_allclose(result, expected)


def test_alignment_lf_default() -> None:
    """Tests that LF alignment defaults to luminosity weighted amplitude."""
    z = np.array([0.1, 0.5, 1.0])
    luminosity_weighted_average = np.array([0.8, 1.0, 1.2])

    result = ia_lumfunc_amp(
        z=z,
        luminosity_weighted_average=luminosity_weighted_average,
        a_ia=1.5,
    )

    expected = 1.5 * luminosity_weighted_average
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize(
    ("z", "red_frac", "low_z_pivot", "high_z_pivot", "match"),
    [
        ([-1.0], 0.5, 0.3, 1.0, "z"),
        ([0.5], -0.1, 0.3, 1.0, "red_frac"),
        ([0.5], 1.1, 0.3, 1.0, "red_frac"),
        ([0.5], 0.5, -1.0, 1.0, "low_z_pivot"),
        ([0.5], 0.5, 0.3, -1.0, "high_z_pivot"),
    ],
)
def test_alignment_lf_bad_inputs(
    z: list[float],
    red_frac: float,
    low_z_pivot: float,
    high_z_pivot: float,
    match: str,
) -> None:
    """Tests that LF alignment rejects invalid inputs."""
    with pytest.raises(ValueError, match=match):
        ia_lumfunc_amp(
            z=z,
            luminosity_weighted_average=[1.0],
            a_ia=1.0,
            red_frac=red_frac,
            low_z_pivot=low_z_pivot,
            high_z_pivot=high_z_pivot,
        )


class FakeFractions:
    """Small fake LFKit fractions API."""

    def __init__(self) -> None:
        """Tests that fake fraction calls are recorded."""
        self.calls: list[tuple[float, object, float, float, int]] = []

    def red_fraction(
        self,
        z: float,
        all_lf: object,
        *,
        m_bright: float,
        m_faint: float,
        n_m: int,
    ) -> float:
        """Return a deterministic red fraction."""
        self.calls.append((z, all_lf, m_bright, m_faint, n_m))
        return 0.2 + 0.1 * z


class FakeRedLuminosityFunction:
    """Small fake LFKit red luminosity function."""

    def __init__(self) -> None:
        """Tests that fake LFKit fractions are available."""
        self.fractions = FakeFractions()


def test_red_frac_lfkit_api() -> None:
    """Tests that red fraction calls the LFKit style API."""
    red_lf = FakeRedLuminosityFunction()
    all_lf = object()
    z = np.array([0.0, 0.5, 1.0])

    result = red_frac_from_lumfunc(
        z,
        red_lf=red_lf,
        all_lf=all_lf,
        m_bright=-24.0,
        m_faint=-18.0,
        n_m=128,
    )

    expected = np.array([0.2, 0.25, 0.3])
    np.testing.assert_allclose(result, expected)

    assert red_lf.fractions.calls == [
        (0.0, all_lf, -24.0, -18.0, 128),
        (0.5, all_lf, -24.0, -18.0, 128),
        (1.0, all_lf, -24.0, -18.0, 128),
    ]


@pytest.mark.parametrize(
    ("z", "m_bright", "m_faint", "n_m", "match"),
    [
        ([-1.0], -24.0, -18.0, 512, "z"),
        ([0.5], -18.0, -24.0, 512, "m_faint"),
        ([0.5], -24.0, -18.0, 1, "n_m"),
    ],
)
def test_red_frac_bad_inputs(
    z: list[float],
    m_bright: float,
    m_faint: float,
    n_m: int,
    match: str,
) -> None:
    """Tests that red fraction rejects invalid inputs."""
    red_lf = FakeRedLuminosityFunction()

    with pytest.raises(ValueError, match=match):
        red_frac_from_lumfunc(
            z,
            red_lf=red_lf,
            all_lf=object(),
            m_bright=m_bright,
            m_faint=m_faint,
            n_m=n_m,
        )


def test_red_frac_bad_value() -> None:
    """Tests that red fraction rejects values outside the unit interval."""

    class BadFractions:
        """Small fake fractions API with an invalid value."""

        def red_fraction(
            self,
            z: float,
            all_lf: object,
            *,
            m_bright: float,
            m_faint: float,
            n_m: int,
        ) -> float:
            """Return an invalid red fraction."""
            return 1.2

    class BadRedLuminosityFunction:
        """Small fake red luminosity function with bad fractions."""

        fractions = BadFractions()

    with pytest.raises(ValueError, match="red_frac"):
        red_frac_from_lumfunc(
            [0.5],
            red_lf=BadRedLuminosityFunction(),
            all_lf=object(),
            m_bright=-24.0,
            m_faint=-18.0,
        )


def test_registry_unknown() -> None:
    """Tests that unknown registry keys raise a helpful error."""
    with pytest.raises(KeyError, match="Unknown model"):
        get_model("not_a_real_model")


def test_alignment_mass_broadcasting() -> None:
    """Tests that mass alignment broadcasts scalar red fractions."""
    mass = DEFAULT_PIVOT_HALO_MASS * np.array([1.0, 2.0])
    result = ia_mass_amp(a_ia=2.0, red_frac=0.5, halo_mass=mass, beta=1.0)
    np.testing.assert_allclose(result, [1.0, 2.0])


def test_alignment_negative_amplitude() -> None:
    """Tests that alignment responses support negative amplitudes."""
    result = ia_response([1.0, 0.5], 0.3, amplitude=-1.0)
    assert np.all(result > 0)


@pytest.mark.parametrize(
    ("name", "function"),
    [
        ("la", ia_const_amp),
        ("nla", ia_const_amp),
        ("la_z", ia_z_amp),
        ("nla_z", ia_z_amp),
        ("la_z_powlaw", ia_z_powlaw_amp),
        ("nla_z_powlaw", ia_z_powlaw_amp),
        ("la_m", ia_mass_amp),
        ("nla_m", ia_mass_amp),
        ("la_lumfunc", ia_lumfunc_amp),
        ("nla_lumfunc", ia_lumfunc_amp),
        ("la_lum", ia_lum_amp),
        ("nla_lum", ia_lum_amp),
    ],
)
def test_alignment_registration(name, function) -> None:
    """Tests that alignment models are registered correctly."""
    assert name in list_models()
    assert get_model(name) is function


@pytest.mark.parametrize("eta", [-2.0, 0.0, 1.0, 2.0])
@pytest.mark.parametrize("a_ia", [-1.5, 0.0, 1.5])
def test_alignment_z_powlaw_formula(
    eta: float,
    a_ia: float,
) -> None:
    """Tests that redshift power law amplitudes match the formula."""
    z = np.array([0.0, 0.62, 1.0, 2.0])

    actual = ia_z_powlaw_amp(z, a_ia=a_ia, eta=eta)
    expected = a_ia * ((1.0 + z) / 1.62) ** eta

    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("eta", [-3.0, 0.0, 3.0])
def test_alignment_z_powlaw_pivot(eta: float) -> None:
    """Tests that the amplitude equals a_ia at the pivot."""
    actual = ia_z_powlaw_amp([0.5], a_ia=2.0, eta=eta, pivot_redshift=0.5)

    np.testing.assert_allclose(actual, [2.0])


def test_alignment_z_powlaw_constant_limit() -> None:
    """Tests that zero evolution recovers constant alignment."""
    z = np.linspace(0.0, 3.0, 32)

    np.testing.assert_allclose(
        ia_z_powlaw_amp(z, a_ia=1.5),
        ia_const_amp(z, a_ia=1.5),
    )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("z", [-1.0]),
        ("z", [np.nan]),
        ("z", [np.inf]),
        ("pivot_redshift", -1.0),
        ("pivot_redshift", np.nan),
        ("a_ia", np.nan),
        ("a_ia", np.inf),
        ("eta", np.nan),
        ("eta", np.inf),
    ],
)
def test_alignment_z_powlaw_invalid_inputs(
    name: str,
    value: float | list[float],
) -> None:
    """Tests that invalid redshift power law inputs are rejected."""
    parameters = {
        "z": [0.5],
        "a_ia": 1.0,
        "eta": 1.0,
        "pivot_redshift": 0.62,
    }
    parameters[name] = value

    with pytest.raises(ValueError, match=name):
        ia_z_powlaw_amp(**parameters)


@pytest.mark.parametrize("beta", [-2.0, 0.0, 1.0, 2.0])
@pytest.mark.parametrize("eta", [-1.0, 0.0, 1.0])
def test_alignment_lum_formula(
    beta: float,
    eta: float,
) -> None:
    """Tests that luminosity alignment matches the analytical formula."""
    z = np.array([0.0, 0.62, 1.0])
    ratio = np.array([0.5, 1.0, 2.0])

    actual = ia_lum_amp(
        z,
        a_ia=1.5,
        luminosity_ratio=ratio,
        beta=beta,
        eta=eta,
    )

    expected = 1.5 * ratio**beta * ((1.0 + z) / 1.62) ** eta

    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("a_ia", [-2.0, 0.0, 2.0])
def test_alignment_lum_pivot(a_ia: float) -> None:
    """Tests that the amplitude equals a_ia at both pivots."""
    actual = ia_lum_amp(
        [0.62],
        a_ia=a_ia,
        luminosity_ratio=1.0,
        beta=2.0,
        eta=-1.0,
    )

    np.testing.assert_allclose(actual, [a_ia])


def test_alignment_lum_redshift_limit() -> None:
    """Tests that zero luminosity scaling recovers redshift alignment."""
    z = np.linspace(0.0, 2.0, 16)

    actual = ia_lum_amp(
        z,
        a_ia=1.5,
        luminosity_ratio=2.0,
        beta=0.0,
        eta=1.5,
    )

    expected = ia_z_powlaw_amp(z, a_ia=1.5, eta=1.5)

    np.testing.assert_allclose(actual, expected)


def test_alignment_lum_broadcasting() -> None:
    """Tests that luminosity ratios broadcast with redshift."""
    actual = ia_lum_amp(
        [0.0, 0.5, 1.0],
        a_ia=2.0,
        luminosity_ratio=3.0,
        beta=1.0,
    )

    np.testing.assert_allclose(actual, [6.0, 6.0, 6.0])


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("luminosity_ratio", 0.0),
        ("luminosity_ratio", -1.0),
        ("luminosity_ratio", np.nan),
        ("luminosity_ratio", np.inf),
        ("beta", np.nan),
        ("beta", np.inf),
        ("eta", np.nan),
        ("a_ia", np.inf),
        ("pivot_redshift", -1.0),
        ("z", [-1.0]),
    ],
)
def test_alignment_lum_invalid_inputs(
    name: str,
    value: float | list[float],
) -> None:
    """Tests that invalid luminosity alignment inputs are rejected."""
    parameters = {
        "z": [0.5],
        "a_ia": 1.0,
        "luminosity_ratio": 1.0,
        "beta": 1.0,
        "eta": 1.0,
        "pivot_redshift": 0.62,
    }

    parameters[name] = value

    with pytest.raises(ValueError, match=name):
        ia_lum_amp(**parameters)


def test_mass_default_red_frac() -> None:
    """Tests that the default red fraction represents a pure population."""
    actual = ia_mass_amp(
        a_ia=2.0,
        halo_mass=2.0 * DEFAULT_PIVOT_HALO_MASS,
        beta=1.0,
    )

    np.testing.assert_allclose(actual, 4.0)


def test_mass_array_parameters() -> None:
    """Tests that mass amplitudes and slopes support array inputs."""
    actual = ia_mass_amp(
        a_ia=[1.0, 2.0, 3.0],
        halo_mass=2.0 * DEFAULT_PIVOT_HALO_MASS,
        beta=[0.0, 1.0, 2.0],
    )

    np.testing.assert_allclose(actual, [1.0, 4.0, 12.0])


@pytest.mark.parametrize(
    "name,value",
    [
        ("a_ia", np.nan),
        ("a_ia", np.inf),
        ("beta", np.nan),
        ("beta", np.inf),
    ],
)
def test_mass_nonfinite_parameters(
    name: str,
    value: float,
) -> None:
    """Tests that nonfinite mass model parameters are rejected."""
    kwargs = {
        "a_ia": 1.5,
        "halo_mass": DEFAULT_PIVOT_HALO_MASS,
        "beta": 1.0,
    }

    kwargs[name] = value

    with pytest.raises(ValueError, match=name):
        ia_mass_amp(**kwargs)
