"""Photon collapsed cone engine: TERMA, hardening fit and dose calculation."""

import logging
from pathlib import Path

import array_api_compat
import numpy as np
import pytest
import scipy.io
import SimpleITK as sitk
from scipy import sparse

from pyRadPlan import PhotonPlan, generate_stf, settings
from pyRadPlan.core.xp_utils import cupy_available, to_numpy
from pyRadPlan.ct import CT, create_ct
from pyRadPlan.cst import create_cst
from pyRadPlan.dose import calc_dose_forward, calc_dose_influence
from pyRadPlan.dose.engines import (
    CollapsedConeKernelSettings,
    PhotonCollapsedConeEngine,
    get_available_engines,
    get_engine,
)
from pyRadPlan.dose.engines._collapsed_cone import (
    analytical_depth_dose,
    broad_field_depth_dose,
    calc_terma,
    fit_hardening,
    terma_depth_factor,
)
from pyRadPlan.machines import PhotonEnergySpectrum, load_from_name
from pyRadPlan.machines.photons import (
    clear_collapsed_cone_kernel_cache,
    get_collapsed_cone_kernel,
)
from pyRadPlan.machines.photons import _collapsed_cone_fit
from pyRadPlan.scenarios import CTPhaseUncertainty, RangeUncertainty, ScenarioSet, SetupUncertainty


def _skip_unavailable(name):
    """Skip the test if the backend (or its GPU) is not available."""
    modules = {"torch_cuda": "torch", "jax": "jax.numpy"}
    module = pytest.importorskip(modules.get(name, name))
    if name == "cupy" and not cupy_available():
        pytest.skip("no CuPy with a CUDA device")
    if name == "torch_cuda" and not module.cuda.is_available():
        pytest.skip("no CUDA device for torch")
    return module


@pytest.fixture(params=["numpy", "array_api_strict", "torch", "jax", "cupy", "torch_cuda"])
def backend_name(request):
    _skip_unavailable(request.param)
    if request.param == "jax":
        config = pytest.importorskip("jax").config
        previous = config.jax_enable_x64
        config.update("jax_enable_x64", True)
        yield request.param
        config.update("jax_enable_x64", previous)
    else:
        yield request.param


@pytest.fixture
def xp(backend_name):
    module = _skip_unavailable(backend_name)
    return array_api_compat.array_namespace(module.asarray([0.0]))


@pytest.fixture
def device(backend_name):
    return "cuda" if backend_name == "torch_cuda" else None


def test_calc_terma_matches_numpy(xp, device):
    """The TERMA is the same on every backend, and zero on voxels without a valid depth."""
    rng = np.random.default_rng(2)
    n = 500
    rad_depths = 300 * rng.random(n)
    geo_dists = 900 + 200 * rng.random(n)
    lat = 60 * (rng.random((n, 2)) - 0.5)
    rad_depths[:3] = [np.nan, np.inf, 10.0]
    geo_dists[2] = 0.0
    fluence = np.column_stack([np.linspace(0, 200, 50), np.linspace(1.0, 0.8, 50)])
    args = (1000.0, 0.005, 2.0, 7.0, fluence, np.array([5.0, 0.0, -3.0]))
    ref = calc_terma(*args, rad_depths, geo_dists, lat, 1e-3)
    terma = calc_terma(
        *args,
        xp.asarray(rad_depths, device=device),
        xp.asarray(geo_dists, device=device),
        xp.asarray(lat, device=device),
        1e-3,
    )
    assert np.all(ref[:3] == 0) and np.any(ref > 0)
    # The far penumbra tail is a difference of two erf values close to 1, which the native erf
    # of each backend resolves differently below about 1e-16 of the maximum
    np.testing.assert_allclose(to_numpy(terma), ref, rtol=1e-13, atol=1e-14 * ref.max())


def test_hardening_fit():
    """The hardening correction matches the machine depth dose better than a constant mu."""
    machine = load_from_name("photons", "Generic")
    svd = machine.get_kernel_by_energy(6.0)
    ix = int(np.argmin(np.abs(svd.kernel_ssds - machine.sad)))

    def reference(d):
        return analytical_depth_dose(
            svd.kernel_data[ix], svd.kernel_pos, svd.kernel_betas, svd.m, d
        )

    kernel, _ = get_collapsed_cone_kernel(
        None, machine.get_energy_spectrum(6.0), {"num_polar_angles": 12, "min_radius": 2.5}
    )
    mu0, beta = fit_hardening(kernel, reference, svd.m, 5, 100)
    assert mu0 > 0 and beta > 0
    depths = np.array([30.0, 100.0, 200.0, 300.0])
    ref = reference(depths) / reference(depths)[1]
    corrected = broad_field_depth_dose(kernel, mu0, depths, 5, beta)
    corrected = corrected / corrected[1]
    mono = broad_field_depth_dose(kernel, svd.m, depths, 5, 0)
    mono = mono / mono[1]
    assert np.max(np.abs(corrected / ref - 1)) < 0.02
    assert np.max(np.abs(corrected / ref - 1)) < np.max(np.abs(mono / ref - 1))
    np.testing.assert_allclose(
        terma_depth_factor(0.005, 0, depths), 0.005 * np.exp(-0.005 * depths), rtol=1e-14
    )


def test_engine_from_pln():
    """The plan selects the engine and sets its properties."""
    pln = PhotonPlan(machine="Generic")
    pln.prop_dose_calc = {
        "engine": "CCC",
        "kernel_settings": {"num_azimuthal_angles": 6},
        "scatter_cutoff": 80.0,
    }
    engine = get_engine(pln)
    assert isinstance(engine, PhotonCollapsedConeEngine)
    assert engine.scatter_cutoff == 80
    assert engine.energy_spectrum is None
    # A partial kernel_settings dictionary keeps the defaults of the other fields
    assert engine.kernel_settings == CollapsedConeKernelSettings(num_azimuthal_angles=6)
    assert engine.kernel_settings.num_polar_angles == 12
    assert engine.kernel_settings.num_scatter_exponentials == 1
    assert engine.kernel_settings.scatter_fit_radius == 200
    assert engine.kernel_settings.tilt == "beam"
    assert engine.kernel_settings.database is None
    # The defaults are not shared between engines
    other = get_engine(PhotonPlan(machine="Generic", prop_dose_calc={"engine": "CCC"}))
    assert other.kernel_settings.num_azimuthal_angles == 8
    other.kernel_settings.tilt = "ray"
    assert PhotonCollapsedConeEngine().kernel_settings.tilt == "beam"


def test_kernel_settings_from_matrad_names_and_paths(tmp_path):
    """camelCase names of matRad's kernelSettings are accepted and a database path is kept."""
    pln = PhotonPlan(machine="Generic")
    path = _short_range_database(tmp_path / "database.mat")
    pln.prop_dose_calc = {
        "engine": "CCC",
        "kernelSettings": {"numPolarAngles": 6, "tilt": "ray", "database": Path(path)},
    }
    settings = get_engine(pln).kernel_settings
    assert (settings.num_polar_angles, settings.tilt) == (6, "ray")
    assert settings.database == path


def test_unknown_kernel_settings_warn():
    """A misspelled field of kernel_settings is not silently ignored."""
    pln = PhotonPlan(machine="Generic")
    pln.prop_dose_calc = {"engine": "CCC", "kernel_settings": {"num_polar_angle": 6}}
    with pytest.warns(UserWarning, match="num_polar_angle"):
        engine = get_engine(pln)
    assert engine.kernel_settings == CollapsedConeKernelSettings()
    assert not hasattr(engine.kernel_settings, "num_polar_angle")


@pytest.mark.parametrize(
    "settings",
    [
        {"tilt": "voxel"},
        {"num_azimuthal_angles": 0},
        {"num_polar_angles": 0},
        {"num_scatter_exponentials": 3},
        {"scatter_fit_radius": -1.0},
    ],
)
def test_invalid_kernel_settings_raise(water_box, settings):
    """Invalid kernel settings are refused when the dose is calculated."""
    ct, cst = water_box
    pln = _plan(6.0, 12.0, [0.0])
    stf = generate_stf(ct, cst, pln)
    engine = get_engine(pln)
    with pytest.warns(UserWarning, match="failed validation"):
        engine.apply_config({"kernel_settings": settings})
    with pytest.raises(ValueError):
        engine.calc_dose_influence(ct, cst, stf)


def test_polar_angles_have_to_divide_the_cones(water_box):
    ct, cst = water_box
    pln = _plan(6.0, 12.0, [0.0], kernel_settings={"num_polar_angles": 7})
    stf = generate_stf(ct, cst, pln)
    with pytest.raises(ValueError, match="divides the 48 kernel cones"):
        calc_dose_forward(ct, cst, stf, pln)


def test_is_available():
    """The engine is available with the default database, not with a missing one."""
    machine = load_from_name("photons", "Generic")
    pln = PhotonPlan(machine="Generic")
    available, _ = PhotonCollapsedConeEngine.is_available(pln, machine)
    assert available
    pln.prop_dose_calc = {"kernel_settings": {"database": "does_not_exist.mat"}}
    available, msg = PhotonCollapsedConeEngine.is_available(pln, machine)
    assert not available and "not found" in msg
    assert not PhotonCollapsedConeEngine.is_available(pln, None)[0]


def test_engine_factory_offers_the_engine():
    """The factory, which checks the availability without a machine, selects the engine."""
    assert "CCC" in get_available_engines("photons")
    assert PhotonCollapsedConeEngine.is_available(PhotonPlan(machine="Generic"), None) == (
        True,
        "",
    )
    pln = PhotonPlan(machine="Generic", prop_dose_calc={"engine": "CCC"})
    assert isinstance(get_engine(pln), PhotonCollapsedConeEngine)


def _water_box(num_vox, res, target_size, low_density_rows=None):
    """Water cube in air of num_vox^3 voxels with a centered cubic target."""
    hu = np.full((num_vox, num_vox, num_vox), -1000, dtype=np.int16)
    hu[2:-2, 2:-2, 2:-2] = 0
    if low_density_rows is not None:
        hu[2:-2, low_density_rows, 2:-2] = -700
    img = sitk.GetImageFromArray(hu)
    img.SetSpacing((res, res, res))
    ct = create_ct(cube_hu=img)
    c = num_vox // 2
    half = target_size // 2
    target = np.zeros((num_vox,) * 3, dtype=bool)
    target[c - half : c + half, c - half : c + half, c - half : c + half] = True
    body = np.zeros_like(target)
    body[2:-2, 2:-2, 2:-2] = True
    cst = create_cst(
        [
            [
                0,
                "Water",
                "OAR",
                np.flatnonzero(body.transpose(1, 2, 0).ravel(order="F")) + 1.0,
                2,
                [],
            ],
            [
                1,
                "Target",
                "TARGET",
                np.flatnonzero(target.transpose(1, 2, 0).ravel(order="F")) + 1.0,
                1,
                [],
            ],
        ],
        ct=ct,
    )
    return ct, cst


@pytest.fixture(scope="module")
def water_box():
    return _water_box(16, 6.0, 4)


@pytest.fixture(scope="module")
def heterogeneous_water_box():
    return _water_box(16, 6.0, 4, low_density_rows=slice(6, 9))


def _plan(res, bixel_width, gantry_angles, **dose_calc):
    """Single-energy CCC photon plan with a reduced number of cones."""
    pln = PhotonPlan(machine="Generic")
    pln.prop_stf = {
        "gantry_angles": list(gantry_angles),
        "couch_angles": [0.0] * len(gantry_angles),
        "bixel_width": bixel_width,
    }
    pln.prop_dose_calc = {
        "engine": "CCC",
        "dose_grid": {"resolution": {"x": res, "y": res, "z": res}},
        "scatter_cutoff": 50.0,
        "enable_dij_sampling": False,
        **dose_calc,
    }
    pln.prop_dose_calc["kernel_settings"] = {
        "num_polar_angles": 4,
        "num_azimuthal_angles": 4,
        **dose_calc.get("kernel_settings", {}),
    }
    return pln


def _dij_times_weights(dij, w, shape):
    """Dose of the weights from the first dose influence matrix."""
    return np.asarray(dij.physical_dose.flat[0] @ w).reshape(shape)


def test_forward_equals_dij_times_weights(water_box):
    """The bixel-wise forward dose equals the dose influence matrix times the weights."""
    ct, cst = water_box
    pln = _plan(6.0, 12.0, [0.0], beam_forward=False)
    stf = generate_stf(ct, cst, pln)
    dij = calc_dose_influence(ct, cst, stf, pln)
    w = np.linspace(0.5, 1.5, dij.total_num_of_bixels)
    dose = sitk.GetArrayFromImage(calc_dose_forward(ct, cst, stf, pln, w).physical_dose.values)
    ref = _dij_times_weights(dij, w, dose.shape)
    np.testing.assert_allclose(dose, ref, rtol=0, atol=1e-5 * ref.max())
    assert np.all(dose >= 0) and np.all(np.isfinite(dose))
    assert dose.max() > 0


def test_beam_forward_equals_dij_times_weights(heterogeneous_water_box):
    """Without cut-offs the beam forward dose equals the dij times the weights."""
    ct, cst = heterogeneous_water_box
    pln = _plan(6.0, 12.0, [0.0, 120.0], scatter_cutoff=1000.0, geometric_lateral_cutoff=1000.0)
    stf = generate_stf(ct, cst, pln)
    dij = calc_dose_influence(ct, cst, stf, pln)
    w = np.linspace(0.5, 1.5, dij.total_num_of_bixels)
    dose = sitk.GetArrayFromImage(calc_dose_forward(ct, cst, stf, pln, w).physical_dose.values)
    ref = _dij_times_weights(dij, w, dose.shape)
    np.testing.assert_allclose(dose, ref, rtol=0, atol=1e-5 * ref.max())
    assert np.all(dose >= 0) and np.all(np.isfinite(dose))


def _short_range_database(path):
    """Database of one 1 MeV kernel with exponential primary and scatter of short range.

    The primary and scatter energy fractions (0.6 and 0.3) are distributed over the cones
    proportionally to their solid angle and over the shells as exponentials of 2 and 1 1/mm.
    """
    angle_edges = np.arange(0, 180.01, 3.75)
    radius_edges = np.concatenate(
        [np.arange(0, 5.01, 0.25), np.arange(6, 21), np.arange(25, 101, 5)]
    )
    solid_angle = (np.cos(np.deg2rad(angle_edges[:-1])) - np.cos(np.deg2rad(angle_edges[1:]))) / 2

    def shell(att):
        return np.exp(-att * radius_edges[:-1]) - np.exp(-att * radius_edges[1:])

    scipy.io.savemat(
        path,
        {
            "edkDatabase": {
                "meta": {"description": "synthetic short range kernel"},
                "kernels": {
                    "energy": 1.0,
                    "angleEdges": angle_edges,
                    "radiusEdges": radius_edges,
                    "primary": 0.6 * np.outer(solid_angle, shell(2.0)),
                    "scatter": 0.3 * np.outer(solid_angle, shell(1.0)),
                },
                "attenuation": {"energy": [0.1, 10.0], "muRho": [0.17, 0.022]},
            }
        },
    )
    return str(path)


def test_short_range_kernel_central_axis(tmp_path):
    """With a kernel depositing locally the dose follows the TERMA along the central axis."""
    database = _short_range_database(tmp_path / "short_range_database.mat")
    ct, cst = _water_box(30, 6.0, 10)
    pln = _plan(
        6.0,
        20.0,
        [0.0],
        kernel_settings={"database": database},
        energy_spectrum={"energy": [1.0], "fluence": [1.0]},
        scatter_cutoff=20.0,
    )
    stf = generate_stf(ct, cst, pln)
    engine = get_engine(pln)
    image = engine.calc_dose_forward(
        ct, cst, stf, np.ones(stf.total_number_of_bixels)
    ).physical_dose.values
    dose = sitk.GetArrayFromImage(image)
    assert np.all(dose >= 0) and np.all(np.isfinite(dose))

    params = next(iter(engine._energy_params.values()))
    machine = load_from_name("photons", "Generic")
    source = np.asarray(stf.beams[0].iso_center) + np.asarray(stf.beams[0].source_point)
    # Gantry 0: the beam runs along the world y axis, i.e. numpy axis 1
    c = dose.shape[0] // 2
    column = dose[c, :, c]
    if source[1] > 0:
        column = column[::-1]
    first = int(np.flatnonzero(column > 0)[0])
    rows = np.arange(first + 3, first + 21)
    depth = (rows - first + 0.5) * 6.0
    idx = rows if source[1] < 0 else dose.shape[1] - 1 - rows
    world = np.array([image.TransformIndexToPhysicalPoint((int(c), int(i), int(c))) for i in idx])
    inv_square = (machine.sad / np.linalg.norm(world - source, axis=1)) ** 2
    terma = terma_depth_factor(params["mu0"], params["beta"], depth) * inv_square
    expected = params["normalization"] * (0.6 + 0.3) * terma
    np.testing.assert_allclose(column[rows], expected, rtol=0.01)

    # The single monoenergetic bin selects the kernel of the database and the fit starts at
    # half the voxel size
    info = params["spectrum_info"]
    np.testing.assert_array_equal(info.kernel_weights, [1.0])
    assert params["kernel"].min_radius == 3.0 and params["kernel"].num_polar_angles == 4


@pytest.mark.parametrize("gantry_angle", [0.0, 90.0])
def test_depth_dose_matches_svd(gantry_angle):
    """In water the central axis depth dose of a broad beam agrees with the SVD engine."""
    ct, cst = _water_box(40, 5.0, 16)
    doses = {}
    for engine in ("SVDPB", "CCC"):
        pln = _plan(5.0, 10.0, [gantry_angle], engine=engine, scatter_cutoff=100.0)
        stf = generate_stf(ct, cst, pln)
        doses[engine] = sitk.GetArrayFromImage(
            calc_dose_forward(ct, cst, stf, pln).physical_dose.values
        )
    c = 20
    axis = (slice(None), c) if gantry_angle == 0.0 else (c, slice(None))
    svd = doses["SVDPB"][c][axis]
    ccc = doses["CCC"][c][axis]
    mask = svd > 0.5 * svd.max()
    assert mask.sum() > 10
    np.testing.assert_allclose(ccc[mask] / svd[mask], 1.0, atol=0.08)


def _machine_with_spectrum(spectrum_6=None, *, energy=6.0):
    """Generic machine with the given spectrum (or none) for its energy."""
    machine = load_from_name("photons", "Generic")
    machine.energy_spectra = None if spectrum_6 is None else {energy: spectrum_6}
    return machine


def test_is_available_needs_a_spectrum():
    """The machine needs a spectrum for the plan energy, unless the plan gives one."""
    pln = PhotonPlan(machine="Generic")
    spectrum = PhotonEnergySpectrum(energy=[1.0, 2.0], fluence=[1.0, 1.0])
    machine = _machine_with_spectrum()
    available, msg = PhotonCollapsedConeEngine.is_available(pln, machine)
    assert not available and "No photon energy spectrum given for 6 MV" in msg
    # The engine factory, which knows no machine, still offers the engine
    assert PhotonCollapsedConeEngine.is_available(pln, None) == (True, "")

    assert PhotonCollapsedConeEngine.is_available(pln, _machine_with_spectrum(spectrum))[0]
    pln.prop_dose_calc = {"energy_spectrum": {"energy": [1.0, 2.0], "fluence": [1.0, 1.0]}}
    assert PhotonCollapsedConeEngine.is_available(pln, machine)[0]
    pln.prop_dose_calc = {"energySpectrum": spectrum}
    assert PhotonCollapsedConeEngine.is_available(pln, machine)[0]

    pln.prop_dose_calc = {"energy_spectrum": "does_not_exist.spectrum"}
    available, msg = PhotonCollapsedConeEngine.is_available(pln, machine)
    assert not available and "does_not_exist.spectrum not found" in msg
    assert not PhotonCollapsedConeEngine.is_available(pln, None)[0]
    pln.prop_dose_calc = {"energy_spectrum": {"energy": [1.0, 2.0], "fluence": [1.0, -1.0]}}
    assert not PhotonCollapsedConeEngine.is_available(pln, machine)[0]


def test_is_available_checks_the_plan_energy():
    """Only the machine energy closest to the plan energy needs a spectrum."""
    machine = load_from_name("photons", "Generic")
    kernel_6mv = next(iter(machine.pb_kernels.values()))
    machine.pb_kernels[18.0] = kernel_6mv.model_copy(update={"energy": 18.0})
    machine.energies = np.array([6.0, 18.0])
    pln = PhotonPlan(machine="Generic")
    assert PhotonCollapsedConeEngine.is_available(pln, machine)[0]
    pln.prop_stf = {"energy": 6.0}
    assert PhotonCollapsedConeEngine.is_available(pln, machine)[0]
    pln.prop_stf = {"energy": 15.0}
    available, msg = PhotonCollapsedConeEngine.is_available(pln, machine)
    assert not available and "18 MV" in msg


def test_machine_without_a_spectrum_raises(water_box):
    """Without a spectrum in the machine or the plan the calculation stops with an error."""
    ct, cst = water_box
    pln = _plan(6.0, 12.0, [0.0])
    pln.machine = _machine_with_spectrum()
    stf = generate_stf(ct, cst, pln)
    with pytest.raises(ValueError, match="No photon energy spectrum given for 6 MV"):
        calc_dose_forward(ct, cst, stf, pln)


def test_spectrum_of_the_plan_overrules_the_machine(water_box, tmp_path):
    """A plan spectrum (dictionary, model or EGSnrc file) replaces the spectrum of the machine."""
    ct, cst = water_box
    pln = _plan(6.0, 12.0, [0.0])
    stf = generate_stf(ct, cst, pln)

    def mean_energy(**dose_calc):
        engine = get_engine(_plan(6.0, 12.0, [0.0], **dose_calc))
        engine.calc_dose_influence(ct, cst, stf)
        return next(iter(engine._energy_params.values()))["spectrum_info"].mean_energy

    machine_energy = mean_energy()
    assert 1.0 < machine_energy < 3.0
    assert mean_energy(energy_spectrum={"energy": [2.0], "fluence": [1.0]}) == pytest.approx(2.0)
    spectrum = PhotonEnergySpectrum(energy=[2.0, 4.0], fluence=[1.0, 1.0])
    assert 2.0 < mean_energy(energy_spectrum=spectrum) < 4.0

    path = tmp_path / "two_bins.spectrum"
    path.write_text("two bins\n2, 2, 0\n3, 1\n5, 1\n")
    from_file = mean_energy(energy_spectrum=str(path))
    centers = {"energy": [2.5, 4.0], "fluence": [1.0, 1.0]}
    assert from_file == pytest.approx(mean_energy(energy_spectrum=centers))

    # The plan spectrum is used with a machine that has none
    pln.machine = _machine_with_spectrum()
    pln.prop_dose_calc["energy_spectrum"] = {"energy": [2.0], "fluence": [1.0]}
    assert calc_dose_forward(ct, cst, stf, pln).physical_dose.values is not None


def test_missing_spectrum_file_raises(water_box):
    ct, cst = water_box
    pln = _plan(6.0, 12.0, [0.0], energy_spectrum="does_not_exist.spectrum")
    stf = generate_stf(ct, cst, pln)
    with pytest.raises(FileNotFoundError, match="does_not_exist.spectrum not found"):
        PhotonCollapsedConeEngine(pln).calc_dose_influence(ct, cst, stf)


def test_invalid_spectrum_raises(water_box):
    ct, cst = water_box
    pln = _plan(6.0, 12.0, [0.0])
    stf = generate_stf(ct, cst, pln)
    engine = get_engine(pln)
    engine.energy_spectrum = {"energy": [1.0, 2.0], "fluence": [1.0]}
    with pytest.raises(ValueError, match="one fluence per bin"):
        engine.calc_dose_influence(ct, cst, stf)


def test_database_energy_range_warning(water_box, caplog):
    """A spectrum with more than 1 % of its TERMA outside of the database range is reported."""
    ct, cst = water_box
    stf = generate_stf(ct, cst, _plan(6.0, 12.0, [0.0]))

    def warnings_of(**dose_calc):
        caplog.clear()
        pln = _plan(6.0, 12.0, [0.0], **dose_calc)
        with caplog.at_level(logging.WARNING):
            get_engine(pln).calc_dose_influence(ct, cst, stf)
        return [r.getMessage() for r in caplog.records if "energy range" in r.getMessage()]

    assert warnings_of() == []
    messages = warnings_of(energy_spectrum={"energy": [2.0, 40.0], "fluence": [1.0, 1.0]})
    assert len(messages) == 1
    assert "0.0 % / " in messages[0] and "of the kernel database (0.1 to 25 MeV)" in messages[0]
    assert len(warnings_of(energy_spectrum={"energy": [0.05, 2.0], "fluence": [1.0, 1.0]})) == 1


def test_fit_is_cached_between_dose_calculations(water_box, monkeypatch):
    """Repeated dose calculations do not repeat the kernel fit."""
    clear_collapsed_cone_kernel_cache()
    fits = []
    real_fit = _collapsed_cone_fit.fit_collapsed_cone_kernel
    monkeypatch.setattr(
        _collapsed_cone_fit,
        "fit_collapsed_cone_kernel",
        lambda *args, **kwargs: fits.append(1) or real_fit(*args, **kwargs),
    )
    ct, cst = water_box
    pln = _plan(6.0, 12.0, [0.0])
    stf = generate_stf(ct, cst, pln)
    first = calc_dose_forward(ct, cst, stf, pln).physical_dose.values
    assert len(fits) == 1
    second = calc_dose_forward(ct, cst, stf, pln).physical_dose.values
    assert len(fits) == 1
    np.testing.assert_array_equal(sitk.GetArrayFromImage(first), sitk.GetArrayFromImage(second))
    # Another number of cones, scatter terms or dose grid resolution is another fit
    calc_dose_forward(
        ct, cst, stf, _plan(6.0, 12.0, [0.0], kernel_settings={"num_polar_angles": 6})
    )
    assert len(fits) == 2
    calc_dose_forward(
        ct, cst, stf, _plan(6.0, 12.0, [0.0], kernel_settings={"num_scatter_exponentials": 2})
    )
    assert len(fits) == 3
    calc_dose_forward(ct, cst, stf, _plan(3.0, 12.0, [0.0]))
    assert len(fits) == 4


def _engine_dose(monkeypatch, backend_name, ct, cst, **dose_calc):
    """Forward dose of a small two-beam plan computed in the namespace of a backend."""
    gpu = backend_name in ("cupy", "torch_cuda")
    monkeypatch.setattr(settings.xp, "prefer_gpu", gpu)
    monkeypatch.setattr(
        settings.xp, "preferred_cpu_array_backend", "numpy" if gpu else backend_name
    )
    monkeypatch.setattr(
        settings.xp,
        "preferred_gpu_array_backend",
        "torch" if backend_name == "torch_cuda" else "cupy",
    )
    pln = _plan(6.0, 12.0, [0.0, 120.0], **dose_calc)
    stf = generate_stf(ct, cst, pln)
    w = np.linspace(0.5, 1.5, stf.total_number_of_bixels)
    return sitk.GetArrayFromImage(calc_dose_forward(ct, cst, stf, pln, w).physical_dose.values)


@pytest.mark.parametrize("beam_forward", [True, False])
@pytest.mark.parametrize("engine_backend", ["array_api_strict", "torch", "cupy", "torch_cuda"])
def test_engine_backend_matches_numpy(
    monkeypatch, heterogeneous_water_box, engine_backend, beam_forward
):
    """The engine gives the same dose in every namespace and on the GPU as with NumPy."""
    _skip_unavailable(engine_backend)
    dose = _engine_dose(
        monkeypatch, engine_backend, *heterogeneous_water_box, beam_forward=beam_forward
    )
    ref = _engine_dose(monkeypatch, "numpy", *heterogeneous_water_box, beam_forward=beam_forward)
    assert ref.max() > 0
    assert np.all(np.isfinite(dose)) and np.all(dose >= 0)
    np.testing.assert_allclose(dose, ref, rtol=0, atol=1e-5 * ref.max())


def _scenario_set(*, setup=None, range_=None, ct_phase=None, phases=(0,)):
    """Scenario set of the given setup shifts, range shifts and CT phases."""
    dims = (
        CTPhaseUncertainty(phases=list(phases), probabilities=[1.0 / len(phases)] * len(phases)),
        SetupUncertainty(),
        RangeUncertainty(),
    )
    points = {}
    if setup is not None:
        points["setup"] = np.asarray(setup, dtype=float)
    if range_ is not None:
        points["range"] = np.asarray(range_, dtype=float)
    if ct_phase is not None:
        points["ct_phase"] = np.asarray(ct_phase, dtype=float)
    return ScenarioSet.from_points(dims, points)


def _dij_slots(ct, cst, pln, scenarios=None):
    """Dose influence matrices of all scenario slots, as dense arrays."""
    stf = generate_stf(ct, cst, pln)
    dij = calc_dose_influence(ct, cst, stf, pln, scenarios=scenarios)
    return stf, dij, [sparse.csc_array(d).toarray() for d in dij.physical_dose]


def test_dij_small_box(water_box):
    """The dose influence matrix is non-negative, finite and non-empty for every bixel."""
    ct, cst = water_box
    pln = _plan(6.0, 12.0, [0.0])
    stf = generate_stf(ct, cst, pln)
    dij = calc_dose_influence(ct, cst, stf, pln)
    d = sparse.csc_array(dij.physical_dose.flat[0])
    assert d.shape == (np.prod(ct.size), stf.total_number_of_bixels)
    assert d.nnz > 0 and np.all(np.isfinite(d.data)) and np.all(d.data >= 0)
    assert np.all(np.asarray(d.sum(axis=0)).ravel() > 0)


def test_hardening_correction_disabled(water_box):
    """Without the hardening correction the TERMA uses the machine attenuation and no beta."""
    ct, cst = water_box
    pln = _plan(6.0, 12.0, [0.0], hardening_correction=False)
    stf = generate_stf(ct, cst, pln)
    engine = get_engine(pln)
    engine.calc_dose_influence(ct, cst, stf)
    machine = load_from_name("photons", "Generic")
    params = next(iter(engine._energy_params.values()))
    assert params["beta"] == 0
    assert params["mu0"] == machine.get_kernel_by_energy(6.0).m

    enabled = get_engine(_plan(6.0, 12.0, [0.0]))
    enabled.calc_dose_influence(ct, cst, stf)
    assert next(iter(enabled._energy_params.values()))["beta"] > 0


def test_multi_scenario_dij_matches_single_scenarios(heterogeneous_water_box):
    """Each setup and range scenario of a dij equals the same scenario computed alone."""
    ct, cst = heterogeneous_water_box
    pln = _plan(6.0, 24.0, [0.0])
    setup = [(0.0, 0.0, 0.0), (6.0, 0.0, 6.0), (0.0, 0.0, 0.0)]
    range_ = [(0.0, 0.0), (0.0, 0.0), (3.0, 5.0)]
    _, _, slots = _dij_slots(ct, cst, pln, _scenario_set(setup=setup, range_=range_))
    assert len(slots) == 3

    for s, (shift, rng) in enumerate(zip(setup, range_)):
        _, _, ref = _dij_slots(ct, cst, pln, _scenario_set(setup=[shift], range_=[rng]))
        assert slots[s].max() > 0
        np.testing.assert_allclose(slots[s], ref[0], rtol=0, atol=1e-6 * ref[0].max())
        if s > 0:
            assert np.abs(slots[s] - slots[0]).max() > 1e-3 * slots[0].max()


@pytest.mark.parametrize("beam_forward", [True, False])
def test_multi_ct_scenario_forward(beam_forward):
    """Forward doses of a two-phase CT follow each phase and equal the single-phase calculation."""
    ct0, cst = _water_box(16, 6.0, 4)
    ct1, _ = _water_box(16, 6.0, 4, low_density_rows=slice(6, 9))
    ct2 = CT(cube_hu=sitk.JoinSeries([ct0.cube_hu, ct1.cube_hu]))
    assert ct2.num_of_ct_scen == 2
    pln = _plan(6.0, 24.0, [0.0], beam_forward=beam_forward)
    stf = generate_stf(ct0, cst, pln)
    w = np.linspace(0.5, 1.5, stf.total_number_of_bixels)
    scen_set = _scenario_set(ct_phase=[0, 1], phases=(0, 1))

    result = calc_dose_forward(ct2, cst, stf, pln, w, scenarios=scen_set)
    doses = [sitk.GetArrayFromImage(q.values) for q in result.scenario.physical_dose]
    assert len(doses) == 2
    for phase, ct in enumerate((ct0, ct1)):
        ref = sitk.GetArrayFromImage(calc_dose_forward(ct, cst, stf, pln, w).physical_dose.values)
        np.testing.assert_allclose(doses[phase], ref, rtol=0, atol=1e-6 * ref.max())
    assert np.abs(doses[1] - doses[0]).max() > 1e-3 * doses[0].max()
