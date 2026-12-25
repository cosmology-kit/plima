"""Tests for backend-independent TATT power spectra."""

import numpy as np
import pyccl as ccl
import pyccl.nl_pt as pt
import pytest

from plima.backends.alignment import alignment_power_spectra
from plima.backends.tatt import (
    interpolate_tatt_templates,
    make_tatt_power_spectra,
    tatt_power_spectra,
    tatt_templates,
)
from plima.models.tatt import tatt_normalized_coefficients


@pytest.fixture(scope="module")
def tatt_inputs():
    """Provides cosmological inputs and FAST-PT templates."""
    cosmo = ccl.CosmologyVanillaLCDM(
        transfer_function="bbks",
        matter_power_spectrum="halofit",
    )

    k = np.geomspace(1e-4, 1e2, 120)
    z = np.linspace(0, 3, 32)
    a = 1 / (1 + z[::-1])

    growth = cosmo.growth_factor(a)[::-1]
    matter_power = cosmo.nonlin_matter_power(k, a)[::-1]
    linear_power = cosmo.linear_matter_power(k, 1.0)

    return {
        "z": z,
        "growth": growth,
        "matter_power": matter_power,
        "omega_m": cosmo["Omega_m"],
        "templates": tatt_templates(k, linear_power),
    }


@pytest.mark.parametrize("a1", [-1.5, 0.0, 1.5])
@pytest.mark.parametrize("eta1", [-1.0, 0.0, 1.0])
def test_tatt_reduces_to_nla(tatt_inputs, a1, eta1):
    """Tests that TATT reduces to NLA without quadratic terms."""
    z = tatt_inputs["z"]
    growth = tatt_inputs["growth"]
    matter_power = tatt_inputs["matter_power"]
    omega_m = tatt_inputs["omega_m"]

    z_pivot = 0.62

    coefficients = tatt_normalized_coefficients(
        z,
        growth_factor=growth,
        omega_m=omega_m,
        a1=a1,
        a2=0.0,
        a1delta=0.0,
        eta1=eta1,
        z_pivot=z_pivot,
    )

    tatt = tatt_power_spectra(
        matter_power,
        growth,
        tatt_inputs["templates"],
        **coefficients,
        return_ia_bb=True,
    )

    amplitude = a1 * ((1 + z) / (1 + z_pivot)) ** eta1

    nla = alignment_power_spectra(
        matter_power,
        growth,
        omega_m,
        amplitude=amplitude,
    )

    for name in ("matter_intrinsic", "intrinsic_intrinsic"):
        np.testing.assert_allclose(
            tatt[name],
            nla[name],
            rtol=1e-12,
            atol=0.0,
        )

    np.testing.assert_array_equal(
        tatt["intrinsic_intrinsic_bb"],
        np.zeros_like(matter_power),
    )


@pytest.fixture(scope="module", params=["linear", "nonlinear"])
def ccl_reference(request):
    """Provides native CCL perturbation theory reference calculations."""
    cosmo = ccl.CosmologyVanillaLCDM(
        transfer_function="bbks",
        matter_power_spectrum="halofit",
    )

    a = np.linspace(0.25, 1.0, 32)

    calculator = pt.EulerianPTCalculator(
        cosmo=cosmo,
        with_NC=False,
        with_IA=True,
        with_matter_1loop=False,
        a_arr=a,
        log10k_min=-4,
        log10k_max=2,
        nk_per_decade=20,
        b1_pk_kind=request.param,
        bk2_pk_kind=request.param,
    )

    k = calculator.k_s
    z = 1.0 / a[::-1] - 1.0
    growth = cosmo.growth_factor(a)[::-1]

    power = (
        cosmo.linear_matter_power
        if request.param == "linear"
        else cosmo.nonlin_matter_power
    )

    return {
        "calculator": calculator,
        "k": k,
        "a": a,
        "z": z,
        "growth": growth,
        "omega_m": cosmo["Omega_m"],
        "matter_power": power(k, a)[::-1],
        "templates": tatt_templates(k, cosmo.linear_matter_power(k, 1.0)),
    }


def test_tatt_templates_match_ccl(ccl_reference):
    """Tests that all ten FAST-PT templates agree with CCL."""
    calculator = ccl_reference["calculator"]
    templates = ccl_reference["templates"]

    reference = dict(
        zip(
            ("a00e", "c00e", "a0e0e", "a0b0b"),
            calculator.ia_ta,
        )
    )

    reference.update(
        zip(
            ("ae2e2", "ab2b2"),
            calculator.ia_tt,
        )
    )

    reference.update(
        zip(
            ("a0e2", "b0e2", "d0ee2", "d0bb2"),
            calculator.ia_mix,
        )
    )

    for name, expected in reference.items():
        np.testing.assert_allclose(
            templates[name],
            expected,
            rtol=1e-10,
            atol=1e-12,
        )


@pytest.mark.parametrize(
    ("a1", "a2", "a1delta"),
    [
        (0.0, 0.0, 0.0),
        (1.5, 0.0, 0.0),
        (0.0, 0.8, 0.0),
        (0.0, 0.0, 0.6),
        (1.5, 0.8, 0.6),
        (-1.5, 0.8, -0.6),
    ],
    ids=[
        "zero",
        "alignment",
        "torquing",
        "density_weighting",
        "mixed",
        "mixed_signed",
    ],
)
def test_tatt_spectra_match_ccl(ccl_reference, a1, a2, a1delta):
    """Tests that shared TATT spectra agree with native CCL."""
    ref = ccl_reference

    coefficients = tatt_normalized_coefficients(
        ref["z"],
        growth_factor=ref["growth"],
        omega_m=ref["omega_m"],
        a1=a1,
        a2=a2,
        a1delta=a1delta,
        eta1=0.7,
        eta2=-0.4,
        eta1delta=1.2,
    )

    actual = tatt_power_spectra(
        ref["matter_power"],
        ref["growth"],
        ref["templates"],
        **coefficients,
        return_ia_bb=True,
    )

    tracer = pt.PTIntrinsicAlignmentTracer(
        **{name: (ref["z"], values) for name, values in coefficients.items()}
    )

    matter = pt.PTMatterTracer()
    calculator = ref["calculator"]

    expected = {
        "matter_intrinsic": calculator.get_biased_pk2d(matter, tracer2=tracer),
        "intrinsic_intrinsic": calculator.get_biased_pk2d(
            tracer, tracer2=tracer
        ),
        "intrinsic_intrinsic_bb": calculator.get_biased_pk2d(
            tracer, tracer2=tracer, return_ia_bb=True
        ),
    }

    for name, spectrum in expected.items():
        values = spectrum(ref["k"], ref["a"])[::-1]
        scale = max(np.max(np.abs(values)), 1e-30)

        np.testing.assert_allclose(
            actual[name],
            values,
            rtol=1e-9,
            atol=1e-10 * scale,
        )


@pytest.mark.parametrize("factor", [-2.0, -1.0, 0.0, 0.5, 2.0])
def test_tatt_amplitude_scaling(tatt_inputs, factor):
    """Tests that TATT spectra obey linear and quadratic scaling."""
    inputs = tatt_inputs

    coefficients = tatt_normalized_coefficients(
        inputs["z"],
        growth_factor=inputs["growth"],
        omega_m=inputs["omega_m"],
        a1=1.5,
        a2=0.8,
        a1delta=0.6,
        eta1=0.7,
        eta2=-0.4,
        eta1delta=1.2,
    )

    args = (
        inputs["matter_power"],
        inputs["growth"],
        inputs["templates"],
    )

    reference = tatt_power_spectra(
        *args,
        **coefficients,
        return_ia_bb=True,
    )

    scaled = tatt_power_spectra(
        *args,
        **{name: factor * values for name, values in coefficients.items()},
        return_ia_bb=True,
    )

    for name, expected in reference.items():
        exponent = 1 if name == "matter_intrinsic" else 2

        np.testing.assert_allclose(
            scaled[name],
            factor**exponent * expected,
            rtol=1e-12,
            atol=1e-14,
        )


@pytest.mark.parametrize("return_ia_bb", [False, True])
def test_tatt_output_keys(tatt_inputs, return_ia_bb):
    """Tests that TATT returns only the requested spectra."""
    inputs = tatt_inputs

    spectra = tatt_power_spectra(
        inputs["matter_power"],
        inputs["growth"],
        inputs["templates"],
        c1=-0.01,
        c2=0.02,
        cdelta=-0.005,
        return_ia_bb=return_ia_bb,
    )

    expected = {"matter_intrinsic", "intrinsic_intrinsic"}

    if return_ia_bb:
        expected.add("intrinsic_intrinsic_bb")

    assert set(spectra) == expected

    for values in spectra.values():
        assert values.shape == inputs["matter_power"].shape
        assert np.all(np.isfinite(values))


@pytest.mark.parametrize(
    "k",
    [
        [],
        [0.1],
        [0.1, 0.2, 0.4],
        [0.0, 0.1, 0.2, 0.4],
        [-0.1, 0.1, 0.2, 0.4],
        [0.1, 0.2, 0.2, 0.4],
        [0.4, 0.2, 0.1, 0.05],
        [0.1, 0.2, 0.3, 0.4],
        [0.1, 0.2, 0.4, np.nan],
        [0.1, 0.2, 0.4, np.inf],
        [[0.1, 0.2], [0.4, 0.8]],
    ],
)
def test_tatt_invalid_wavenumbers(k):
    """Tests that invalid FAST-PT wavenumber grids are rejected."""
    with pytest.raises(ValueError):
        tatt_templates(k, np.ones_like(k))


@pytest.mark.parametrize(
    "power",
    [
        [],
        [1.0, 2.0],
        [1.0, 0.0, 2.0, 3.0],
        [1.0, -1.0, 2.0, 3.0],
        [1.0, np.nan, 2.0, 3.0],
        [1.0, np.inf, 2.0, 3.0],
        [[1.0, 2.0], [3.0, 4.0]],
    ],
)
def test_tatt_invalid_linear_power(power):
    """Tests that invalid linear matter power inputs are rejected."""
    k = np.geomspace(0.01, 1.0, 4)

    with pytest.raises(ValueError):
        tatt_templates(k, power)


@pytest.mark.parametrize(
    "options",
    [
        {"pad_factor": -1.0},
        {"pad_factor": np.nan},
        {"pad_factor": np.inf},
        {"low_extrap": -1.0},
        {"low_extrap": np.nan},
        {"high_extrap": -1.0},
        {"high_extrap": np.inf},
        {"c_window": -0.1},
        {"c_window": 1.1},
        {"c_window": np.nan},
        {"p_window": (-0.1, 0.2)},
        {"p_window": (0.1,)},
        {"p_window": (np.nan, 0.2)},
    ],
)
def test_tatt_invalid_numerical_options(options):
    """Tests that invalid FAST-PT numerical options are rejected."""
    k = np.geomspace(0.01, 1.0, 4)

    with pytest.raises(ValueError):
        tatt_templates(k, np.ones_like(k), **options)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("matter_power", np.ones(120)),
        ("matter_power", np.ones((31, 120))),
        ("matter_power", np.full((32, 120), -1.0)),
        ("matter_power", np.full((32, 120), np.nan)),
        ("growth_factor", np.ones((32, 1))),
        ("growth_factor", np.zeros(32)),
        ("growth_factor", np.full(32, -1.0)),
        ("growth_factor", np.full(32, np.inf)),
        ("c1", np.ones(31)),
        ("c2", np.nan),
        ("cdelta", np.inf),
    ],
)
def test_tatt_invalid_spectrum_inputs(tatt_inputs, name, value):
    """Tests that invalid spectrum assembly inputs are rejected."""
    kwargs = {
        "matter_power": tatt_inputs["matter_power"],
        "growth_factor": tatt_inputs["growth"],
        "templates": tatt_inputs["templates"],
        "c1": -0.01,
        "c2": 0.02,
        "cdelta": -0.005,
    }

    kwargs[name] = value

    with pytest.raises(ValueError):
        tatt_power_spectra(**kwargs)


@pytest.mark.parametrize(
    "case",
    ["missing", "extra", "shape", "nan", "inf"],
)
def test_tatt_invalid_templates(tatt_inputs, case):
    """Tests that invalid perturbation theory templates are rejected."""
    templates = tatt_inputs["templates"].copy()

    if case == "missing":
        templates.pop("a00e")
    elif case == "extra":
        templates["unknown"] = np.ones(120)
    elif case == "shape":
        templates["a00e"] = np.ones(119)
    elif case == "nan":
        templates["a00e"] = np.full(120, np.nan)
    elif case == "inf":
        templates["a00e"] = np.full(120, np.inf)

    with pytest.raises(ValueError):
        tatt_power_spectra(
            tatt_inputs["matter_power"],
            tatt_inputs["growth"],
            templates,
            c1=-0.01,
            c2=0.02,
            cdelta=-0.005,
        )


def test_tatt_template_interpolation() -> None:
    """Tests that cubic interpolation preserves signed cubic templates."""
    k_pt = np.geomspace(1e-4, 100.0, 40)
    k = np.geomspace(1e-4, 100.0, 257)

    def polynomial(x: np.ndarray) -> np.ndarray:
        return x**3 - 2.0 * x + 0.5

    templates = {
        "signed": polynomial(np.log(k_pt)),
    }

    result = interpolate_tatt_templates(k, k_pt, templates)

    np.testing.assert_allclose(
        result["signed"],
        polynomial(np.log(k)),
        rtol=1e-12,
        atol=1e-12,
    )

    assert np.any(result["signed"] < 0.0)
    assert np.any(result["signed"] > 0.0)


@pytest.mark.parametrize("outside", [1e-5, 1e3])
def test_tatt_template_interpolation_bounds(outside: float) -> None:
    """Tests that interpolation outside the internal grid is rejected."""
    k_pt = np.geomspace(1e-4, 100.0, 40)
    k = np.sort([0.01, 0.1, outside])

    with pytest.raises(ValueError, match="outside"):
        interpolate_tatt_templates(
            k,
            k_pt,
            {"template": np.ones_like(k_pt)},
        )


def test_tatt_template_interpolation_native_grid() -> None:
    """Tests that interpolation reproduces native template samples."""
    k = np.geomspace(1e-4, 100.0, 40)

    templates = {
        "positive": np.exp(-k),
        "signed": np.sin(np.log(k)),
        "zero": np.zeros_like(k),
    }

    result = interpolate_tatt_templates(k, k, templates)

    assert set(result) == set(templates)

    for name, expected in templates.items():
        np.testing.assert_allclose(
            result[name],
            expected,
            rtol=1e-12,
            atol=1e-14,
        )


@pytest.mark.parametrize(
    ("a1", "a2", "a1delta"),
    [
        (0.0, 0.8, 0.0),
        (0.0, 0.0, 0.6),
        (1.5, 0.8, 0.6),
        (-1.5, 0.8, -0.6),
    ],
)
def test_tatt_grid_convergence(
    a1: float,
    a2: float,
    a1delta: float,
) -> None:
    """Tests that default TATT spectra converge with grid resolution."""
    cosmo = ccl.CosmologyVanillaLCDM(
        transfer_function="bbks",
        matter_power_spectrum="halofit",
    )

    options = {
        "k": np.geomspace(1e-3, 5.0, 257),
        "z": np.linspace(0.0, 3.0, 37),
        "a1": a1,
        "a2": a2,
        "a1delta": a1delta,
        "return_ia_bb": True,
    }

    actual = make_tatt_power_spectra(cosmo, **options)

    reference = make_tatt_power_spectra(
        cosmo,
        nk_per_decade=320,
        **options,
    )

    for name, expected in reference.items():
        scale = np.max(np.abs(expected))

        np.testing.assert_allclose(
            actual[name],
            expected,
            rtol=0.0,
            atol=1e-5 * scale,
            err_msg=name,
        )


@pytest.mark.parametrize("k_cutoff", [None, 1.0])
@pytest.mark.parametrize(
    ("a1", "a2", "a1delta"),
    [
        (0.0, 0.0, 0.0),
        (1.5, 0.0, 0.0),
        (0.0, 0.8, 0.0),
        (0.0, 0.0, 0.6),
        (1.5, 0.8, 0.6),
        (-1.5, 0.8, -0.6),
    ],
)
def test_tatt_one_loop_matches_ccl(
    k_cutoff: float | None,
    a1: float,
    a2: float,
    a1delta: float,
) -> None:
    """Tests that one-loop TATT spectra and cutoffs match native CCL."""
    cosmo = ccl.CosmologyVanillaLCDM(
        transfer_function="bbks",
        matter_power_spectrum="halofit",
    )

    a = np.linspace(0.25, 1.0, 32)
    z = (1.0 / a - 1.0)[::-1]
    growth = cosmo.growth_factor(a)[::-1]

    calculator = pt.EulerianPTCalculator(
        with_NC=False,
        with_IA=True,
        with_matter_1loop=True,
        a_arr=a,
        log10k_min=-4.0,
        log10k_max=2.0,
        nk_per_decade=40,
        b1_pk_kind="pt",
        bk2_pk_kind="pt",
        k_cutoff=k_cutoff,
        n_exp_cutoff=4,
    )

    calculator.update_ingredients(cosmo)
    k = calculator.k_s

    params = {
        "a1": a1,
        "a2": a2,
        "a1delta": a1delta,
        "eta1": 0.7,
        "eta2": -0.4,
        "eta1delta": 1.2,
    }

    coefficients = tatt_normalized_coefficients(
        z,
        growth_factor=growth,
        omega_m=cosmo["Omega_m"],
        **params,
    )

    tracer = pt.PTIntrinsicAlignmentTracer(
        **{name: (z, values) for name, values in coefficients.items()}
    )

    matter = pt.PTMatterTracer()

    reference = {
        "matter_intrinsic": calculator.get_biased_pk2d(matter, tracer2=tracer),
        "intrinsic_intrinsic": calculator.get_biased_pk2d(
            tracer, tracer2=tracer
        ),
        "intrinsic_intrinsic_bb": calculator.get_biased_pk2d(
            tracer, tracer2=tracer, return_ia_bb=True
        ),
    }

    actual = make_tatt_power_spectra(
        cosmo,
        k=k,
        z=z,
        matter_power_kind="pt",
        nk_per_decade=40,
        k_cutoff=k_cutoff,
        return_ia_bb=True,
        **params,
    )

    assert set(actual) == set(reference)

    for name, spectrum in reference.items():
        expected = spectrum(k, a)[::-1]
        scale = np.max(np.abs(expected))

        np.testing.assert_allclose(
            actual[name],
            expected,
            rtol=1e-9,
            atol=1e-10 * scale,
            err_msg=name,
        )


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"matter_power_kind": "invalid"}, "matter_power_kind"),
        ({"k_cutoff": 0.0}, "k_cutoff"),
        ({"k_cutoff": -1.0}, "k_cutoff"),
        ({"k_cutoff": np.nan}, "k_cutoff"),
        ({"k_cutoff": np.inf}, "k_cutoff"),
        ({"n_exp_cutoff": 0.0}, "n_exp_cutoff"),
        ({"n_exp_cutoff": -1.0}, "n_exp_cutoff"),
        ({"n_exp_cutoff": np.nan}, "n_exp_cutoff"),
        ({"n_exp_cutoff": np.inf}, "n_exp_cutoff"),
    ],
)
def test_tatt_invalid_spectrum_options(
    options: dict[str, str | float],
    match: str,
) -> None:
    """Tests that invalid TATT spectrum options are rejected."""
    with pytest.raises(ValueError, match=match):
        make_tatt_power_spectra(
            None,
            k=np.geomspace(1e-3, 1.0, 32),
            z=np.linspace(0.0, 2.0, 16),
            **options,
        )


def test_make_tatt_power_spectra_rejects_invalid_redshift() -> None:
    """Tests that the high level TATT helper rejects invalid redshifts."""
    cosmo = {"Omega_m": 0.3}

    with pytest.raises(ValueError, match="z"):
        make_tatt_power_spectra(
            cosmo,
            k=np.geomspace(1e-3, 10, 32),
            z=[-1.0, 0.0, 0.5, 1.0],
        )
