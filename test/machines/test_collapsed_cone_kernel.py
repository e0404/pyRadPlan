"""Collapsed cone kernel database, combination for a spectrum, and fit into polar bins."""

import os

import numpy as np
import pytest
import scipy.io
from pydantic import ValidationError

from pyRadPlan.machines import PhotonCollapsedConeKernel, load_from_name
from pyRadPlan.machines.photons import (
    CollapsedConeFitSettings,
    PhotonEnergySpectrum,
    PhotonKernelDatabase,
    clear_collapsed_cone_kernel_cache,
    combine_collapsed_cone_kernels,
    fit_collapsed_cone_kernel,
    get_collapsed_cone_kernel,
    load_kernel_database,
)
from pyRadPlan.machines.photons import _collapsed_cone_fit


def _synthetic_edk():
    """Angle and radius edges of a synthetic conical kernel and its inner and outer radii."""
    radius_edges = 10 * np.array(
        [
            0,
            0.05,
            0.1,
            0.15,
            0.2,
            0.3,
            0.4,
            0.5,
            0.6,
            0.8,
            1,
            1.5,
            2,
            3,
            4,
            5,
            6,
            8,
            10,
            15,
            20,
            30,
            40,
            50,
            60,
        ]
    )
    return np.arange(0, 180.01, 3.75), radius_edges, radius_edges[:-1], radius_edges[1:]


def _synthetic_cones(att_primary=0.3, att_scatter=0.02):
    angle_edges, radius_edges, r1, r2 = _synthetic_edk()
    theta = 0.5 * (angle_edges[:-1] + angle_edges[1:])
    cone_a = 0.02 * np.cos(np.deg2rad(theta / 2)) ** 4
    cone_b = 0.01 * np.ones_like(theta)
    return {
        "angleEdges": angle_edges,
        "radiusEdges": radius_edges,
        "primary": np.outer(cone_a, np.exp(-att_primary * r1) - np.exp(-att_primary * r2)),
        "scatter": np.outer(cone_b, np.exp(-att_scatter * r1) - np.exp(-att_scatter * r2)),
    }


def _write_database(path, energies):
    """Write a small database file (struct array of kernels) in matRad's layout."""
    edk = _synthetic_cones()
    n = len(energies)
    kernels = {
        "energy": np.asarray(energies, dtype=float),
        "angleEdges": np.tile(edk["angleEdges"], (n, 1)),
        "radiusEdges": np.tile(edk["radiusEdges"], (n, 1)),
        "primary": np.stack([(i + 1) * edk["primary"] for i in range(n)]),
        "scatter": np.stack([(i + 1) * edk["scatter"] for i in range(n)]),
    }
    # MATLAB struct arrays store each field element-wise
    struct_array = np.zeros((1, n), dtype=[(name, "O") for name in kernels])
    for i in range(n):
        for name, value in kernels.items():
            struct_array[name][0, i] = value[i]
    scipy.io.savemat(
        path,
        {
            "edkDatabase": {
                "meta": {"description": "synthetic", "material": "water"},
                "kernels": struct_array,
                "attenuation": {
                    "energy": [0.1, 10.0, 30.0],
                    "muRho": [0.17, 0.022, 0.02],
                    "unit": "cm^2/g",
                    "source": "synthetic",
                },
            }
        },
    )
    return path


def test_fit_kernel_synthetic():
    """The fit recovers the attenuation coefficients and energies of a synthetic kernel."""
    edk = _synthetic_cones()
    kernel = fit_collapsed_cone_kernel(edk, {"num_polar_angles": 12})
    assert kernel.num_polar_angles == 12
    np.testing.assert_allclose(kernel.polar_edges, np.arange(0, 181, 15))
    np.testing.assert_allclose(kernel.primary_weights.sum(), edk["primary"].sum(), rtol=1e-12)
    np.testing.assert_allclose(kernel.scatter_weights.sum(), edk["scatter"].sum(), rtol=1e-12)
    np.testing.assert_allclose(kernel.primary_attenuations, 0.3, rtol=1e-4)
    np.testing.assert_allclose(kernel.scatter_attenuations, 0.02, rtol=1e-3)
    assert np.all(kernel.residual["primaryCum"] < 1e-4)

    settings = CollapsedConeFitSettings(
        num_polar_angles=12, min_radius=1.5, scatter_fit_radius=200
    )
    kernel = fit_collapsed_cone_kernel(edk, settings)
    assert kernel.min_radius == 1.5
    assert kernel.scatter_fit_radius == 200
    np.testing.assert_allclose(kernel.scatter_attenuations, 0.02, rtol=1e-3)


def test_fit_kernel_two_scatter_terms():
    """The two-term fit recovers the faster scatter coefficient."""
    angle_edges, radius_edges, r1, r2 = _synthetic_edk()

    def shell(a):
        return np.exp(-a * r1) - np.exp(-a * r2)

    edk = {
        "angleEdges": angle_edges,
        "radiusEdges": radius_edges,
        "primary": 0.02 * np.outer(np.ones(48), shell(0.3)),
        "scatter": np.outer(np.ones(48), 0.006 * shell(0.1) + 0.004 * shell(0.02)),
    }
    kernel = fit_collapsed_cone_kernel(
        edk, {"num_polar_angles": 12, "num_scatter_exponentials": 2}
    )
    assert kernel.scatter_weights.shape == (2, 12)
    np.testing.assert_allclose(kernel.scatter_weights.sum(), edk["scatter"].sum(), rtol=1e-10)
    np.testing.assert_allclose(kernel.scatter_attenuations[0], 0.1, rtol=0.02)


def test_fit_settings_defaults_and_unknown_entries():
    """Missing entries take their default, empty ones too; unknown entries warn."""
    settings = CollapsedConeFitSettings.model_validate({"num_polar_angles": 6})
    assert settings.min_radius == 0
    assert settings.num_scatter_exponentials == 1
    assert settings.scatter_fit_radius == np.inf
    with pytest.warns(UserWarning, match="numPolarAngle"):
        settings = CollapsedConeFitSettings.model_validate(
            {"num_polar_angles": 6, "numPolarAngle": 3, "min_radius": None}
        )
    assert settings.min_radius == 0
    # matRad's camelCase names are accepted
    settings = CollapsedConeFitSettings.model_validate(
        {"numPolarAngles": 4, "scatterFitRadius": 100, "numScatterExponentials": 2}
    )
    assert (settings.num_polar_angles, settings.scatter_fit_radius) == (4, 100)


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"num_polar_angles": 0},
        {"num_polar_angles": 2.5},
        {"num_polar_angles": 12, "min_radius": -1.0},
        {"num_polar_angles": 12, "min_radius": np.inf},
        {"num_polar_angles": 12, "num_scatter_exponentials": 3},
        {"num_polar_angles": 12, "min_radius": 20.0, "scatter_fit_radius": 10.0},
    ],
)
def test_fit_settings_are_validated(settings):
    """Invalid settings are rejected when the settings are validated."""
    with pytest.raises(ValidationError):
        CollapsedConeFitSettings.model_validate(settings)


def test_fit_rejects_settings_the_kernel_cannot_satisfy():
    """The polar bins have to divide the cones and the fit range needs enough shells."""
    edk = _synthetic_cones()
    with pytest.raises(ValueError, match="divides the 48 kernel cones"):
        fit_collapsed_cone_kernel(edk, {"num_polar_angles": 7})
    # The outer radii are 0.5, 1, 1.5, 2, 3 ... 600 mm
    with pytest.raises(ValueError, match="scatter fit needs at least 1 kernel shells"):
        fit_collapsed_cone_kernel(edk, {"num_polar_angles": 12, "scatter_fit_radius": 0.1})
    with pytest.raises(ValueError, match="scatter fit needs at least 3 kernel shells"):
        fit_collapsed_cone_kernel(
            edk,
            {"num_polar_angles": 12, "num_scatter_exponentials": 2, "scatter_fit_radius": 1.2},
        )
    with pytest.raises(ValueError, match="primary fit needs at least 1 kernel shells"):
        fit_collapsed_cone_kernel(edk, {"num_polar_angles": 12, "min_radius": 1000.0})


def test_default_database():
    """The shipped database holds the water kernels and the attenuation of water."""
    database = load_kernel_database()
    assert isinstance(database, PhotonKernelDatabase)
    assert database.meta.material == "water"
    np.testing.assert_allclose(database.energies[[0, -1]], [0.1, 25.0])
    assert len(database.kernels) == 18
    kernel = database.kernels[0]
    assert kernel.primary.shape == (48, 24) and kernel.scatter.shape == (48, 24)
    assert kernel.angle_edges.size == 49 and kernel.radius_edges.size == 25
    assert kernel.primary_rel_unc.shape == (48, 24)
    assert database.attenuation.unit == "cm^2/g"
    assert np.all(np.diff(database.attenuation.energy) > 0)
    assert load_kernel_database() is database


def test_database_file_is_reloaded_when_it_changes(tmp_path):
    """A file is read again when it changes on disk."""
    path = _write_database(tmp_path / "database.mat", [1.0, 2.0])
    first = load_kernel_database(path)
    assert load_kernel_database(str(path)) is first
    _write_database(path, [1.0, 2.0, 4.0])
    stat = os.stat(path)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000_000))
    second = load_kernel_database(path)
    assert second is not first
    assert len(first.kernels) == 2 and len(second.kernels) == 3
    assert second.digest != first.digest


def test_database_with_a_single_kernel(tmp_path):
    """A database of one kernel (a scalar struct) is read like a struct array."""
    path = _write_database(tmp_path / "single.mat", [1.0])
    database = load_kernel_database(path)
    assert len(database.kernels) == 1
    assert database.kernels[0].primary.shape == (48, 24)
    assert database.meta.description == "synthetic"


def test_database_errors(tmp_path):
    """A missing or foreign file and an inconsistent database are reported."""
    with pytest.raises(FileNotFoundError, match="not found"):
        load_kernel_database(tmp_path / "does_not_exist.mat")
    foreign = tmp_path / "foreign.mat"
    scipy.io.savemat(foreign, {"other": 1.0})
    with pytest.raises(ValueError, match="foreign.mat does not contain"):
        load_kernel_database(foreign)

    database = load_kernel_database()
    data = database.model_dump()
    data["kernels"][1]["radius_edges"] = 2 * data["kernels"][1]["radius_edges"]
    with pytest.raises(ValidationError, match="share the same geometry"):
        PhotonKernelDatabase.model_validate(data)
    data = database.model_dump()
    data["kernels"][1]["primary"] = data["kernels"][1]["primary"][:-1]
    with pytest.raises(ValidationError, match="one row per cone"):
        PhotonKernelDatabase.model_validate(data)


def test_combine_a_bin_between_two_kernel_energies():
    """The weight of a bin between two kernel energies is distributed linearly."""
    database = load_kernel_database()
    energies = database.energies
    poly, info = combine_collapsed_cone_kernels(database, {"energy": 0.75, "fluence": 1})
    np.testing.assert_array_equal(info.kernel_energies, energies)
    expected = np.zeros(energies.size)
    expected[(energies == 0.5) | (energies == 1.0)] = 0.5
    np.testing.assert_allclose(info.kernel_weights, expected, atol=1e-14)
    low, high = (database.kernels[i] for i in np.flatnonzero(expected))
    np.testing.assert_allclose(poly.primary, 0.5 * (low.primary + high.primary), atol=1e-15)
    np.testing.assert_allclose(poly.total, poly.primary + poly.scatter)
    assert poly.energy == pytest.approx(0.75)
    assert info.terma_above_range == 0 and info.terma_below_range == 0


def test_combine_a_kernel_energy_returns_that_kernel():
    """A single bin at a kernel energy gives that monoenergetic kernel."""
    database = load_kernel_database()
    for kernel in (database.kernels[3], database.kernels[8], database.kernels[-1]):
        poly, info = combine_collapsed_cone_kernels(
            database, PhotonEnergySpectrum(energy=[kernel.energy], fluence=[5.0])
        )
        np.testing.assert_array_equal(poly.primary, kernel.primary)
        np.testing.assert_array_equal(poly.scatter, kernel.scatter)
        assert poly.energy == kernel.energy
        np.testing.assert_array_equal(info.kernel_weights, database.energies == kernel.energy)


def test_combine_bins_outside_the_database_range():
    """Bins outside the energy range use the closest kernel and are reported."""
    database = load_kernel_database()
    _, info = combine_collapsed_cone_kernels(database, {"energy": [3.0, 30.0], "fluence": [1, 1]})
    np.testing.assert_allclose(info.terma_above_range, info.terma_weight[1], rtol=1e-14)
    assert info.kernel_weights[-1] > info.terma_weight[1] - 1e-14
    np.testing.assert_allclose(info.kernel_weights.sum(), 1, rtol=1e-14)
    _, info = combine_collapsed_cone_kernels(database, {"energy": [0.05, 3.0], "fluence": [1, 1]})
    np.testing.assert_allclose(info.terma_below_range, info.terma_weight[0], rtol=1e-14)
    assert info.terma_above_range == 0


def test_combine_terma_weights():
    """The bins are weighted with the TERMA, mu/rho is interpolated log-log and extrapolated."""
    database = load_kernel_database()
    att = database.attenuation
    energy = np.array([att.energy[3], np.sqrt(att.energy[3] * att.energy[4]), 40.0])
    _, info = combine_collapsed_cone_kernels(
        database, {"energy": energy, "fluence": [1.0, 2.0, 3.0]}
    )
    assert info.mu_rho[0] == pytest.approx(att.mu_rho[3], rel=1e-14)
    assert info.mu_rho[1] == pytest.approx(np.sqrt(att.mu_rho[3] * att.mu_rho[4]), rel=1e-14)
    slope = np.log(att.mu_rho[-1] / att.mu_rho[-2]) / np.log(att.energy[-1] / att.energy[-2])
    assert info.mu_rho[2] == pytest.approx(att.mu_rho[-1] * (40 / att.energy[-1]) ** slope)
    weight = info.fluence * info.energy * info.mu_rho
    np.testing.assert_allclose(info.terma_weight, weight / weight.sum(), rtol=1e-14)
    np.testing.assert_allclose(info.fluence, np.array([1.0, 2.0, 3.0]) / 6, rtol=1e-14)


def test_combine_rejects_invalid_spectra():
    """Spectra need positive energies, non-negative fluences and one fluence per energy."""
    database = load_kernel_database()
    for spectrum in (
        {"energy": [1, 2], "fluence": [1, -1]},
        {"energy": [1, 2], "fluence": 1},
        {"energy": [1, 2], "fluence": [0, 0]},
        {"energy": [0, 2], "fluence": [1, 1]},
        {"energy": [1, np.nan], "fluence": [1, 1]},
        {"energy": [1, 2], "fluence": [1, np.inf]},
        {"energy": [], "fluence": []},
    ):
        with pytest.raises(ValueError):
            combine_collapsed_cone_kernels(database, spectrum)


def _generic_spectrum():
    return load_from_name("photons", "Generic").get_energy_spectrum(6.0)


def test_kernel_from_the_database():
    """The kernel of the machine spectrum is valid and its energy does not change with refits."""
    spectrum = _generic_spectrum()
    kernel, info = get_collapsed_cone_kernel(
        None, spectrum, {"num_polar_angles": 12, "min_radius": 1.5}
    )
    assert kernel.primary_weights.shape == (12,)
    assert np.all(
        (kernel.primary_weights >= 0)
        & (kernel.scatter_weights >= 0)
        & (kernel.primary_attenuations > 0)
        & (kernel.scatter_attenuations > 0)
    )
    total = kernel.primary_weights.sum() + kernel.scatter_weights.sum()
    assert 0.9 < total < 1
    assert 1.0 < info.mean_energy < 3.0
    kernel6, _ = get_collapsed_cone_kernel(
        None, spectrum, {"num_polar_angles": 6, "min_radius": 1.5}
    )
    np.testing.assert_allclose(
        kernel6.primary_weights.sum() + kernel6.scatter_weights.sum(), total, rtol=1e-10
    )
    kernel2, _ = get_collapsed_cone_kernel(
        None, spectrum, {"num_polar_angles": 12, "min_radius": 1.5, "num_scatter_exponentials": 2}
    )
    assert kernel2.scatter_weights.shape == (2, 12)
    np.testing.assert_allclose(
        kernel2.primary_weights.sum() + kernel2.scatter_weights.sum(), total, rtol=1e-10
    )


def _count_fits(monkeypatch):
    fits = []
    real_fit = _collapsed_cone_fit.fit_collapsed_cone_kernel

    def counting_fit(*args, **kwargs):
        fits.append(1)
        return real_fit(*args, **kwargs)

    monkeypatch.setattr(_collapsed_cone_fit, "fit_collapsed_cone_kernel", counting_fit)
    return fits


def test_kernel_cache(monkeypatch):
    """The fit is cached for identical database, spectrum and fit settings."""
    clear_collapsed_cone_kernel_cache()
    fits = _count_fits(monkeypatch)
    spectrum = _generic_spectrum()
    settings = {"num_polar_angles": 12, "min_radius": 1.5, "scatter_fit_radius": 200}
    database = load_kernel_database()

    kernel, info = get_collapsed_cone_kernel(None, spectrum, settings)
    assert len(fits) == 1
    again, info_again = get_collapsed_cone_kernel(
        None, spectrum, CollapsedConeFitSettings(**settings)
    )
    assert len(fits) == 1
    assert again == kernel and info_again == info
    # The database object gives the same kernel as its file
    by_model, _ = get_collapsed_cone_kernel(database, spectrum, settings)
    assert len(fits) == 1 and by_model == kernel
    assert kernel.min_radius == 1.5 and kernel.scatter_fit_radius == 200

    # The cache returns copies, so a change of a result does not reach the next one
    again.primary_weights[:] = 0.0
    third, _ = get_collapsed_cone_kernel(None, spectrum, settings)
    np.testing.assert_array_equal(third.primary_weights, kernel.primary_weights)
    assert np.any(third.primary_weights > 0)

    # Another spectrum, other fit settings and another database are other entries
    harder = PhotonEnergySpectrum(
        energy=spectrum.energy, fluence=spectrum.fluence * spectrum.energy
    )
    kernel_hard, info_hard = get_collapsed_cone_kernel(None, harder, settings)
    assert len(fits) == 2
    assert not np.array_equal(kernel_hard.scatter_attenuations, kernel.scatter_attenuations)
    assert info_hard.mean_energy > info.mean_energy
    get_collapsed_cone_kernel(None, spectrum, {**settings, "min_radius": 2.5})
    assert len(fits) == 3
    altered = database.model_copy(deep=True)
    altered.kernels[0].primary[0, 0] += 1e-3
    get_collapsed_cone_kernel(altered, spectrum, settings)
    assert len(fits) == 4


def test_kernel_cache_is_limited(monkeypatch):
    """The cache keeps the last 10 kernels."""
    clear_collapsed_cone_kernel_cache()
    fits = _count_fits(monkeypatch)
    settings = {"num_polar_angles": 4}
    energies = np.linspace(0.5, 5.0, 11)
    for energy in energies:
        get_collapsed_cone_kernel(None, {"energy": [energy], "fluence": [1.0]}, settings)
    assert len(fits) == 11
    get_collapsed_cone_kernel(None, {"energy": [energies[-1]], "fluence": [1.0]}, settings)
    assert len(fits) == 11
    get_collapsed_cone_kernel(None, {"energy": [energies[0]], "fluence": [1.0]}, settings)
    assert len(fits) == 12
    clear_collapsed_cone_kernel_cache()
    get_collapsed_cone_kernel(None, {"energy": [energies[-1]], "fluence": [1.0]}, settings)
    assert len(fits) == 13


def test_kernel_model_round_trip():
    """The kernel validates its own dump with matRad's field names (A, a, B, b)."""
    kernel, _ = get_collapsed_cone_kernel(
        None, _generic_spectrum(), {"num_polar_angles": 6, "num_scatter_exponentials": 2}
    )
    data = kernel.model_dump(by_alias=True)
    assert {"A", "a", "B", "b", "polarAngles", "polarEdges", "scatterFitRadius"} <= set(data)
    copy = PhotonCollapsedConeKernel.model_validate(data)
    np.testing.assert_array_equal(copy.weights, kernel.weights)
    np.testing.assert_array_equal(copy.attenuations, kernel.attenuations)
    assert copy.num_polar_angles == 6 and copy.num_scatter_exponentials == 2


def test_kernel_model_rejects_inconsistent_shapes():
    """Bins, edges and components have to match."""
    kernel, _ = get_collapsed_cone_kernel(None, _generic_spectrum(), {"num_polar_angles": 12})
    data = kernel.model_dump(by_alias=True)
    with pytest.raises(ValidationError, match="one entry more"):
        PhotonCollapsedConeKernel.model_validate({**data, "polarEdges": data["polarEdges"][:-1]})
    with pytest.raises(ValidationError, match="one entry per polar bin"):
        PhotonCollapsedConeKernel.model_validate({**data, "A": data["A"][:-1]})
    with pytest.raises(ValidationError, match="do not match"):
        PhotonCollapsedConeKernel.model_validate({**data, "b": np.vstack([data["b"], data["b"]])})
