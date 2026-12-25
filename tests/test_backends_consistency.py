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


@pytest.mark.parametrize("backend", ["camb", "class"])
@pytest.mark.parametrize("matter_power_kind", ["linear", "nonlinear", "pt"])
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
def test_tatt_backend_consistency(
    cosmologies: dict[str, Any],
    backend: str,
    matter_power_kind: str,
    a1: float,
    a2: float,
    a1delta: float,
) -> None:
    """Tests that TATT spectra agree across cosmological backends."""
    k = np.geomspace(1e-3, 5.0, 137)
    z = np.linspace(0.0, 3.0, 37)
    a = 1.0 / (1.0 + z[::-1])

    options = {
        "k": k,
        "z": z,
        "matter_power_kind": matter_power_kind,
        "log10k_max": 1.0,
        "a1": a1,
        "a2": a2,
        "a1delta": a1delta,
        "return_ia_bb": True,
    }

    reference = ia_power_spectra(
        cosmologies["ccl"],
        "tatt",
        **options,
    )

    actual = ia_power_spectra(
        cosmologies[backend],
        "tatt",
        backend=backend,
        **options,
    )

    assert (
        set(actual)
        == set(reference)
        == {
            "matter_intrinsic",
            "intrinsic_intrinsic",
            "intrinsic_intrinsic_bb",
        }
    )

    for name, spectrum in reference.items():
        expected = spectrum(k, a)[::-1]
        values = actual[name]

        assert values.shape == (z.size, k.size)
        assert np.all(np.isfinite(values))

        scale = np.max(np.abs(expected))

        if scale == 0.0:
            np.testing.assert_array_equal(values, 0.0)
            continue

        tolerance = 3e-3 if matter_power_kind == "nonlinear" else 1e-3

        if name == "intrinsic_intrinsic_bb":
            tolerance = 3e-4

        np.testing.assert_allclose(
            values,
            expected,
            rtol=0.0,
            atol=tolerance * scale,
            err_msg=f"{backend}: TATT: {name}",
        )


@pytest.mark.parametrize("backend", ["ccl", "camb", "class"])
@pytest.mark.parametrize("nonlinear", [False, True])
@pytest.mark.parametrize("amplitude", [-1.5, 0.0, 1.5])
def test_tatt_alignment_limit(
    cosmologies: dict[str, Any],
    backend: str,
    nonlinear: bool,
    amplitude: float,
) -> None:
    """Tests that TATT reduces to LA or NLA for every backend."""
    k = np.geomspace(1e-3, 5.0, 137)
    z = np.linspace(0.0, 3.0, 37)
    a = 1.0 / (1.0 + z[::-1])

    cosmo = cosmologies[backend]

    tatt = ia_power_spectra(
        cosmo,
        "tatt",
        backend=backend,
        k=k,
        z=z,
        matter_power_kind="nonlinear" if nonlinear else "linear",
        log10k_max=1.0,
        a1=amplitude,
        a2=0.0,
        a1delta=0.0,
        return_ia_bb=True,
    )

    alignment = ia_power_spectra(
        cosmo,
        "nla" if nonlinear else "la",
        backend=backend,
        k=k,
        z=z,
        a_ia=amplitude,
    )

    for name, expected in alignment.items():
        actual = tatt[name]

        if backend == "ccl":
            actual = actual(k, a)
            expected = expected(k, a)

        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-12,
            atol=1e-14,
        )

    bb = tatt["intrinsic_intrinsic_bb"]

    if backend == "ccl":
        bb = bb(k, a)

    np.testing.assert_array_equal(bb, 0.0)


@pytest.mark.parametrize("backend", ["ccl", "camb", "class"])
@pytest.mark.parametrize("matter_power_kind", ["linear", "nonlinear", "pt"])
@pytest.mark.parametrize("model", ["ta", "tt"])
def test_restricted_tatt_spectra(
    cosmologies: dict[str, Any],
    backend: str,
    matter_power_kind: str,
    model: str,
) -> None:
    """Tests that TA and TT reproduce the corresponding TATT limits."""
    k = np.geomspace(1e-3, 5.0, 137)
    z = np.linspace(0.0, 3.0, 37)
    a = 1.0 / (1.0 + z[::-1])

    options = {
        "backend": backend,
        "k": k,
        "z": z,
        "matter_power_kind": matter_power_kind,
        "log10k_max": 1.0,
        "return_ia_bb": True,
    }

    if model == "ta":
        params = {
            "a1": -1.5,
            "a1delta": 0.6,
            "eta1": 0.7,
            "eta1delta": -0.4,
        }
        reference_params = {**params, "a2": 0.0}
    else:
        params = {"a2": 0.8, "eta2": -0.4}
        reference_params = {
            **params,
            "a1": 0.0,
            "a1delta": 0.0,
        }

    actual = ia_power_spectra(
        cosmologies[backend],
        model,
        **options,
        **params,
    )

    expected = ia_power_spectra(
        cosmologies[backend],
        "tatt",
        **options,
        **reference_params,
    )

    assert set(actual) == set(expected)

    for name in expected:
        values = actual[name]
        reference = expected[name]

        if backend == "ccl":
            values = values(k, a)
            reference = reference(k, a)

        np.testing.assert_array_equal(values, reference)


@pytest.mark.parametrize("backend", ["camb", "class"])
@pytest.mark.parametrize(
    "prescription,use_linear_2h",
    [
        ("full", True),
        ("full", False),
        ("windowed", True),
    ],
)
def test_halo_model_backend_consistency(
    cosmologies,
    backend,
    prescription,
    use_linear_2h,
):
    """Tests that halo model spectra agree across cosmological backends."""
    k = np.geomspace(1e-3, 5.0, 128)
    z = np.linspace(0.0, 3.0, 32)
    a = 1.0 / (1.0 + z[::-1])

    options = {
        "prescription": prescription,
        "use_linear_2h": use_linear_2h,
    }

    reference = ia_power_spectra(
        cosmologies["ccl"],
        "halo_model",
        k=k,
        z=z,
        **options,
    )

    actual = ia_power_spectra(
        cosmologies[backend],
        "halo_model",
        backend=backend,
        k=k,
        z=z,
        **options,
    )

    assert set(actual) == set(reference)

    tolerance = 1e-3 if prescription == "full" and use_linear_2h else 3e-3

    for name, power in actual.items():
        expected = reference[name](k, a)[::-1]

        assert power.shape == (z.size, k.size)
        assert np.all(np.isfinite(power))

        np.testing.assert_allclose(
            power,
            expected,
            rtol=0.0,
            atol=tolerance * np.max(np.abs(expected)),
        )
