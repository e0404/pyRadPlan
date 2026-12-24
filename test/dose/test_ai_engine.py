import importlib.util
import json
import logging
import shutil
from pathlib import Path

import SimpleITK as sitk
import numpy as np
import pytest

from pyRadPlan import IonPlan, generate_stf, load_tg119, xp_utils
from pyRadPlan.ai.modelhub import UntrustedModelError, _resolve, trust_model
from pyRadPlan.core.xp_utils import to_namespace, to_numpy
from pyRadPlan.dose import calc_dose_forward, calc_dose_influence
from pyRadPlan.dose.engines import AIBeamletEngine, DoseEngineBase
from pyRadPlan.dose.engines._base_ai_beamlet import DoseCalcModelConfig
from pyRadPlan.machines import load_from_name
from pyRadPlan.scenarios import CTPhaseUncertainty, RangeUncertainty, ScenarioSet, SetupUncertainty


torch = pytest.importorskip("torch", reason="torch is required for AI engine tests.")
pytest.importorskip("safetensors", reason="safetensors is required for AI engine tests.")

from pyRadPlan._settings import get_settings  # noqa: E402

DUMMY_MODEL = "DKFZ-RadOpt/dummy_dosecalc_model"


@pytest.fixture(autouse=True)
def _local_ai_models_dir(monkeypatch):
    """Resolve models from the committed test-fixture folder, without hitting HuggingFace.

    The committed dummy model is a folder pyRadPlan did not download, so it runs
    without any trust setting and is never refreshed from the Hub. Offline mode
    keeps every other model these tests name off the network.
    """
    models_dir = Path(__file__).resolve().parents[1] / "data" / "ai_models"
    monkeypatch.setattr(get_settings().ai, "modelhub_local_models_dir", models_dir)
    monkeypatch.setattr(get_settings().ai, "modelhub_offline", True)


def _model_config(**fields) -> DoseCalcModelConfig:
    grid = {"spacing": 1.0, "lateral_range": 10.0, "depth_offset_start": 0.0, "depth_range": 10.0}
    return DoseCalcModelConfig(grid_parameters=grid, **fields)


def test_model_energy_is_the_spectrum_mean():
    """By default the model gets the mean of the machine's energy spectrum."""
    engine = AIBeamletEngine()
    engine.model_cfg = _model_config()
    engine._machine = load_from_name("protons", "Generic")
    energy = float(engine._machine.energies[10])

    assert engine._model_energy(energy) == engine._machine.spectra[energy].mean
    assert engine._model_energy(energy) != energy
    assert engine._model_energy(energy + 0.123) == energy + 0.123

    engine._machine.spectra = None
    assert engine._model_energy(energy) == energy


def test_model_energy_is_nominal_when_the_model_declares_it():
    """A model declaring energy_input="nominal" gets the stf energy despite a spectrum."""
    engine = AIBeamletEngine()
    engine.model_cfg = _model_config(energy_input="nominal")
    engine._machine = load_from_name("protons", "Generic")
    energy = float(engine._machine.energies[10])

    assert engine._machine.spectra[energy].mean != energy
    assert engine._model_energy(energy) == energy


def test_model_config_refuses_an_unknown_energy_input():
    """An energy_input other than spectrum_mean or nominal fails validation."""
    with pytest.raises(ValueError):
        _model_config(energy_input="mean")


def test_AIBeamletEngine_init(test_data_protons):
    pln = test_data_protons[0]
    pln.prop_dose_calc["engine"] = "AIBeamlet"
    pln.prop_dose_calc["model"] = DUMMY_MODEL

    engine = AIBeamletEngine(pln)
    assert engine
    assert engine.short_name == "AIBeamlet"
    assert isinstance(engine, AIBeamletEngine)
    assert isinstance(engine, DoseEngineBase)


def test_protons_cd_forward(test_data_protons):
    """A forward calculation with the dummy model deposits finite dose."""
    pln, ct, cst, stf, dij, _result = test_data_protons

    pln.prop_dose_calc["engine"] = "AIBeamlet"
    pln.prop_dose_calc["model"] = DUMMY_MODEL

    if hasattr(dij, "dose_grid") and dij.dose_grid is not None:
        pln.prop_dose_calc["dose_grid"] = dij.dose_grid

    result_py = calc_dose_forward(ct, cst, stf, pln, weights=None)
    result_py = sitk.GetArrayFromImage(result_py.physical_dose.values)

    assert np.all(np.isfinite(result_py))
    assert result_py.max() > 0.0


def test_protons_cd_influence(test_data_protons):
    """The dummy model exercises all three declared quantities (dose + physical_dose_var + LET)."""
    pln, ct, cst, stf, dij, _result = test_data_protons

    pln.prop_dose_calc["engine"] = "AIBeamlet"
    pln.prop_dose_calc["model"] = DUMMY_MODEL

    if hasattr(dij, "dose_grid") and dij.dose_grid is not None:
        pln.prop_dose_calc["dose_grid"] = dij.dose_grid

    dij_py = calc_dose_influence(ct, cst, stf, pln)

    assert dij_py.physical_dose is not None
    assert dij_py.physical_dose_var is not None
    assert dij_py.let_dose is not None

    physical_dose_dense = dij_py.physical_dose.flat[0].toarray()
    physical_dose_var_dense = dij_py.physical_dose_var.flat[0].toarray()
    let_dose_dense = dij_py.let_dose.flat[0].toarray()

    assert physical_dose_dense.shape == physical_dose_var_dense.shape == let_dose_dense.shape
    assert np.all(np.isfinite(physical_dose_dense))
    assert np.all(np.isfinite(physical_dose_var_dense))
    assert np.all(np.isfinite(let_dose_dense))
    assert np.all(physical_dose_var_dense >= 0)


def test_forward_matches_influence_matrix(test_data_protons):
    """A forward calculation must equal the influence matrix applied to the same weights."""
    pln, ct, cst, stf, dij, _result = test_data_protons
    pln.prop_dose_calc["engine"] = "AIBeamlet"
    pln.prop_dose_calc["model"] = DUMMY_MODEL

    dij_py = calc_dose_influence(ct, cst, stf, pln)
    weights = np.linspace(0.1, 1.0, dij_py.total_num_of_bixels, dtype=np.float32)

    forward = calc_dose_forward(ct, cst, stf, pln, weights=weights)
    expected = dij_py.compute_result_ct_grid(weights)

    assert np.allclose(
        sitk.GetArrayFromImage(forward.physical_dose.values),
        sitk.GetArrayFromImage(expected.physical_dose.values),
        rtol=1e-5,
        atol=1e-8,
    )


def test_construct_grid_matches_model_config(test_data_protons):
    """The beamlet-local sampling cuboid must follow the dummy model's grid_parameters.

    ``lateral_range`` is the *total* lateral width (see ``GridParametersConfig``), so a
    20 mm width with 4 mm spacing gives 5 lateral samples centered on 0 (-8..8). The
    depth axis uses a left-edge convention starting at ``depth_offset_start``.
    """
    pln, ct, cst, stf, dij, _result = test_data_protons
    pln.prop_dose_calc["engine"] = "AIBeamlet"
    pln.prop_dose_calc["model"] = DUMMY_MODEL

    engine = AIBeamletEngine(pln)
    engine._init_dose_calc(ct, cst, stf)

    lateral = np.asarray(engine.grid_information["lateral_range"])
    depth = np.asarray(engine.grid_information["depth_range"])

    assert np.allclose(lateral, [-8.0, -4.0, 0.0, 4.0, 8.0])
    assert np.allclose(depth, np.arange(-20.0, 20.0, 4.0))


def test_extract_ct_cuboid_shape_matches_grid(test_data_protons):
    """The CT cuboid sampled per-ray must match the (depth, lateral, lateral) grid shape."""
    pln, ct, cst, stf, dij, _result = test_data_protons
    pln.prop_dose_calc["engine"] = "AIBeamlet"
    pln.prop_dose_calc["model"] = DUMMY_MODEL

    engine = AIBeamletEngine(pln)

    captured_shapes = []
    orig_extract = engine._extract_ct_cuboid

    def _spy_extract(ray):
        orig_extract(ray)
        captured_shapes.append(tuple(ray["ct_cuboid"].shape))

    engine._extract_ct_cuboid = _spy_extract

    engine.calc_dose_influence(ct, cst, stf)

    grid_params = engine.model_cfg.grid_parameters
    n_depth = int(grid_params.depth_range / grid_params.spacing)
    n_lateral = int(grid_params.lateral_range / grid_params.spacing)

    assert captured_shapes, "No rays were processed."
    assert all(shape == (n_depth, n_lateral, n_lateral) for shape in captured_shapes)


def test_quantities_match_model_config(test_data_protons):
    """Only the quantities declared in the model config end up populated in the dij."""
    pln, ct, cst, stf, dij, _result = test_data_protons
    pln.prop_dose_calc["engine"] = "AIBeamlet"
    pln.prop_dose_calc["model"] = DUMMY_MODEL

    engine = AIBeamletEngine(pln)
    dij_py = engine.calc_dose_influence(ct, cst, stf)

    assert engine.model_cfg.quantities == ["physical_dose", "physical_dose_var", "let_dose"]

    # Declared quantities are populated...
    assert dij_py.physical_dose is not None
    assert dij_py.physical_dose_var is not None
    assert dij_py.let_dose is not None

    # ...and quantities the dummy model does not declare stay unset.
    assert dij_py.alpha_dose is None
    assert dij_py.sqrt_beta_dose is None


# --- backends and devices --------------------------------------------------
#
# The engine's arrays follow settings.xp, while the model runs in its own
# framework: xp_utils.device_string bridges the two (a cupy device is not a device
# string torch understands). Each backend must therefore place the network on
# the device its arrays live on, and complete a dose calculation.

_BACKENDS = [
    pytest.param("numpy", None, "cpu", id="numpy"),
    pytest.param("array_api_strict", None, "cpu", id="array_api_strict"),
    pytest.param("numpy", "torch", "cuda", id="torch-gpu"),
    pytest.param("numpy", "cupy", "cuda", id="cupy-gpu"),
]


def _use_backend(monkeypatch, cpu_backend, gpu_backend):
    """Point settings.xp at one backend; a gpu_backend also switches the device on."""
    if gpu_backend == "torch" and not xp_utils.pytorch_gpu_available():
        pytest.skip("no CUDA-capable torch build available")
    if gpu_backend == "cupy" and not xp_utils.cupy_available():
        pytest.skip("cupy is not available")

    xp_settings = get_settings().xp
    monkeypatch.setattr(xp_settings, "prefer_gpu", gpu_backend is not None)
    monkeypatch.setattr(xp_settings, "preferred_cpu_array_backend", cpu_backend)
    monkeypatch.setattr(xp_settings, "preferred_gpu_array_backend", gpu_backend)


def _ai_pln(pln, dij):
    pln.prop_dose_calc["engine"] = "AIBeamlet"
    pln.prop_dose_calc["model"] = DUMMY_MODEL
    if getattr(dij, "dose_grid", None) is not None:
        pln.prop_dose_calc["dose_grid"] = dij.dose_grid
    return pln


@pytest.mark.parametrize("cpu_backend,gpu_backend,expected_device", _BACKENDS)
def test_network_follows_the_array_backend_device(
    test_data_protons, monkeypatch, cpu_backend, gpu_backend, expected_device
):
    """The model must be loaded onto the device the engine's arrays live on."""
    _use_backend(monkeypatch, cpu_backend, gpu_backend)
    pln, ct, cst, stf, dij, _result = test_data_protons

    engine = AIBeamletEngine(_ai_pln(pln, dij))
    engine._init_dose_calc(ct, cst, stf)

    assert next(engine.network.parameters()).device.type == expected_device


@pytest.mark.parametrize("cpu_backend,gpu_backend,expected_device", _BACKENDS)
def test_dose_influence_runs_on_every_backend(
    test_data_protons, monkeypatch, cpu_backend, gpu_backend, expected_device
):
    """A full influence calculation must complete on each backend/device combination."""
    _use_backend(monkeypatch, cpu_backend, gpu_backend)
    pln, ct, cst, stf, dij, _result = test_data_protons

    dij_py = calc_dose_influence(ct, cst, stf, _ai_pln(pln, dij))
    dose = dij_py.physical_dose.flat[0].toarray()

    assert dose.shape[0] == dij_py.dose_grid.num_voxels
    assert np.all(np.isfinite(dose))
    assert dose.max() > 0.0


def test_dose_is_the_same_on_numpy_and_torch(test_data_protons, monkeypatch):
    """Switching the array backend must not change the dose (both run the model on the CPU)."""
    pln, ct, cst, stf, dij, _result = test_data_protons

    _use_backend(monkeypatch, "numpy", None)
    reference = calc_dose_influence(ct, cst, stf, _ai_pln(pln, dij)).physical_dose.flat[0]

    _use_backend(monkeypatch, "torch", None)
    torch_dose = calc_dose_influence(ct, cst, stf, _ai_pln(pln, dij)).physical_dose.flat[0]

    assert np.allclose(reference.toarray(), torch_dose.toarray(), rtol=1e-4, atol=1e-8)


def test_cutoff_compensation_scales_the_dose(test_data_protons, monkeypatch):
    """The compensation scales the dose and what is weighted with it, so the LET stays the same."""
    pln, ct, cst, stf, dij, _result = test_data_protons
    _use_backend(monkeypatch, "numpy", None)
    pln = _ai_pln(pln, dij)
    pln.prop_dose_calc["dose_threshold"] = 0.0
    reference = calc_dose_influence(ct, cst, stf, pln)

    pln.prop_dose_calc["cutoff_compensation"] = 1.5
    compensated = calc_dose_influence(ct, cst, stf, pln)

    assert reference.physical_dose.flat[0].nnz > 0
    for quantity, factor in (
        ("physical_dose", 1.5),
        ("let_dose", 1.5),
        ("physical_dose_var", 2.25),
    ):
        _assert_sparse_close(
            getattr(compensated, quantity).flat[0],
            factor * getattr(reference, quantity).flat[0],
            rtol=1e-5,
            atol=0.0,
        )


# --- geometry --------------------------------------------------------------
#
# The dummy model predicts a near-constant cuboid, so it cannot reveal transposed or
# mirrored axes. Here the prediction is replaced by Gaussian blobs at known positions in
# the beamlet-local frame (depth, lateral x, lateral z), and their dose centroids are
# compared with world points derived from the steering information alone.

_GEO_MODEL = "DKFZ-RadOpt/geometry_model"
_BLOB_DEPTH = 10.0  # mm beyond the isocenter plane, along the ray
_BLOB_SIGMA = 4.0
_MARKER_OFFSET = (8.0, -4.0)  # mm along the cuboid's lateral axes 1 and 2
_MARKER_SIGMA = 3.0


@pytest.fixture
def geometry_model(tmp_path, monkeypatch):
    """Provide the dummy model with a sampling cuboid large enough for the blobs."""
    model_dir = tmp_path / "models" / _GEO_MODEL
    shutil.copytree(
        Path(__file__).resolve().parents[1] / "data" / "ai_models" / DUMMY_MODEL, model_dir
    )
    config_file = model_dir / "model_config.json"
    config = json.loads(config_file.read_text())
    config["metadata"]["dose_calc"]["grid_parameters"] = {
        "spacing": 2,
        "lateral_range": 40,
        "depth_offset_start": -40,
        "depth_range": 80,
    }
    config["metadata"]["dose_calc"]["quantities"] = ["physical_dose"]
    config_file.write_text(json.dumps(config))
    monkeypatch.setattr(get_settings().ai, "modelhub_local_models_dir", tmp_path / "models")
    return _GEO_MODEL


def _blob_predictor(with_marker):
    """Replace ``_predict`` by a blob on the beamlet axis, optionally plus a marker.

    The amplitude follows the bixel energy, so a mix-up of bixels within a ray shows.
    """

    def predict(self, ct_cuboid, energies):
        depth = to_numpy(self.grid_information["depth_range"]).astype(np.float64)
        lateral = to_numpy(self.grid_information["lateral_range"]).astype(np.float64)
        d, x, z = np.meshgrid(depth, lateral, lateral, indexing="ij")
        cuboid = np.exp(-((d - _BLOB_DEPTH) ** 2 + x**2 + z**2) / (2 * _BLOB_SIGMA**2))
        if with_marker:
            dx, dz = _MARKER_OFFSET
            r2 = (d - _BLOB_DEPTH) ** 2 + (x - dx) ** 2 + (z - dz) ** 2
            cuboid = cuboid + 0.5 * np.exp(-r2 / (2 * _MARKER_SIGMA**2))
        scale = to_numpy(energies).astype(np.float64) / 100.0
        batch = (scale[:, None, None, None] * cuboid[None]).astype(np.float32)
        return {"physical_dose": to_namespace(self.xp, batch, device=self.device)}

    return predict


def _geometry_case(model, max_batch_size=32):
    ct, cst = load_tg119()
    pln = IonPlan(radiation_mode="protons", machine="Generic")
    pln.prop_stf = {"gantry_angles": [40.0], "couch_angles": [25.0], "bixel_width": 20.0}
    pln.prop_dose_calc = {
        "engine": "AIBeamlet",
        "model": model,
        "dose_grid": {"resolution": [3.0, 4.0, 5.0]},
        "max_batch_size": max_batch_size,
    }
    return pln, ct, cst, generate_stf(ct, cst, pln)


def _dose_centroid(image):
    """Dose-weighted centroid in world coordinates, from the image's own geometry."""
    dose = sitk.GetArrayFromImage(image).astype(np.float64)
    assert dose.sum() > 0, "no dose deposited"
    k, j, i = np.nonzero(dose)
    weights = dose[k, j, i]
    index = weights @ np.stack((i, j, k), axis=1) / weights.sum()
    return np.asarray(image.TransformContinuousIndexToPhysicalPoint(index.tolist()))


def _bev_to_world(beam):
    """Linear map from BEV to world (relative to the isocenter), fitted to the stf."""
    bev = [np.ravel(beam.source_point_bev)] + [np.ravel(r.ray_pos_bev) for r in beam.rays]
    world = [np.ravel(beam.source_point)] + [np.ravel(r.ray_pos) for r in beam.rays]
    transposed, *_ = np.linalg.lstsq(np.asarray(bev, float), np.asarray(world, float), rcond=None)
    return transposed.T


def _unit(v):
    return v / np.linalg.norm(v)


def _assert_sparse_close(actual, expected, rtol, atol):
    """Elementwise ``np.allclose`` for sparse matrices too large to densify."""
    excess = abs(actual - expected) - rtol * abs(expected)
    assert excess.max() <= atol


_OTHER_CPU_BACKENDS = [
    pytest.param("array_api_strict", id="array_api_strict"),
    pytest.param("torch", id="torch"),
    pytest.param(
        "jax",
        id="jax",
        marks=pytest.mark.skipif(
            importlib.util.find_spec("jax") is None, reason="jax is not installed"
        ),
    ),
]
_CPU_BACKENDS = [pytest.param("numpy", id="numpy"), *_OTHER_CPU_BACKENDS]


@pytest.mark.parametrize("cpu_backend", _CPU_BACKENDS)
def test_dose_lands_where_the_beam_geometry_puts_it(geometry_model, monkeypatch, cpu_backend):
    """Blob and marker centroids match the oblique beam geometry on an anisotropic grid.

    The blob checks depth and the ray direction; the marker, offset unequally along both
    lateral axes, checks that cuboid axis 1 follows BEV x and axis 2 BEV z (no swap or
    mirror). The marker is isolated as the difference of two calculations, since the
    engine is linear in the predicted cuboid.
    """
    _use_backend(monkeypatch, cpu_backend, None)
    pln, ct, cst, stf = _geometry_case(geometry_model)
    beam = stf.beams[0]

    monkeypatch.setattr(AIBeamletEngine, "_predict", _blob_predictor(with_marker=False))
    blob_dij = calc_dose_influence(ct, cst, stf, pln)
    monkeypatch.setattr(AIBeamletEngine, "_predict", _blob_predictor(with_marker=True))
    both_dij = calc_dose_influence(ct, cst, stf, pln)

    iso = np.ravel(beam.iso_center).astype(float)
    source = np.ravel(beam.source_point).astype(float)
    bev_to_world = _bev_to_world(beam)

    lateral = [np.linalg.norm(np.ravel(r.ray_pos_bev)) for r in beam.rays]
    assert min(lateral) < 5.0 and max(lateral) > 30.0
    first_bixel = np.cumsum([0] + [len(r.beamlets) for r in beam.rays])

    for j in range(len(beam.rays)):
        direction = _unit(np.ravel(beam.rays[j].ray_pos).astype(float) - source)
        expected_blob = iso + source + (beam.sad + _BLOB_DEPTH) * direction
        # BEV lateral axes as seen from the source, perpendicular to this ray
        axis_x, axis_z = (
            _unit(a - (a @ direction) * direction)
            for a in (bev_to_world[:, 0], bev_to_world[:, 2])
        )
        expected_marker = expected_blob + _MARKER_OFFSET[0] * axis_x + _MARKER_OFFSET[1] * axis_z

        weights = np.zeros(blob_dij.total_num_of_bixels)
        weights[first_bixel[j]] = 1.0
        blob = blob_dij.compute_result_dose_grid(weights).physical_dose.values
        both = both_dij.compute_result_dose_grid(weights).physical_dose.values
        marker = sitk.Subtract(both, blob)

        assert np.linalg.norm(_dose_centroid(blob) - expected_blob) < 0.5, f"ray {j}"
        assert np.linalg.norm(_dose_centroid(marker) - expected_marker) < 0.5, f"ray {j}"


def test_beamlet_batches_do_not_change_the_dose(geometry_model, monkeypatch):
    """Predicting a ray in batches of four beamlets gives the same matrix as all at once."""
    _use_backend(monkeypatch, "numpy", None)
    monkeypatch.setattr(AIBeamletEngine, "_predict", _blob_predictor(with_marker=True))

    pln, ct, cst, stf = _geometry_case(geometry_model, max_batch_size=None)
    assert max(len(r.beamlets) for r in stf.beams[0].rays) > 4
    whole = calc_dose_influence(ct, cst, stf, pln).physical_dose.flat[0]

    pln.prop_dose_calc["max_batch_size"] = 4
    batched = calc_dose_influence(ct, cst, stf, pln).physical_dose.flat[0]

    assert whole.nnz > 0
    _assert_sparse_close(batched, whole, rtol=1e-6, atol=0.0)


@pytest.mark.parametrize("cpu_backend", _OTHER_CPU_BACKENDS)
def test_dose_near_the_cuboid_edge_is_the_same_on_every_backend(monkeypatch, cpu_backend):
    """Dose-grid voxels just outside a beamlet's cuboid get no dose on any backend.

    Unlike the matRad test data, the oblique TG119 beam puts voxels of the cuboid's
    bounding box outside the sampled cuboid, where the predicted dose must not be
    extrapolated or blended towards zero. JAX runs in float32 here, as by default.
    """
    pln, ct, cst, stf = _geometry_case(DUMMY_MODEL)

    _use_backend(monkeypatch, "numpy", None)
    reference = calc_dose_influence(ct, cst, stf, pln).physical_dose.flat[0]
    _use_backend(monkeypatch, cpu_backend, None)
    other = calc_dose_influence(ct, cst, stf, pln).physical_dose.flat[0]

    assert reference.nnz > 0
    _assert_sparse_close(other, reference, rtol=1e-4, atol=1e-8)


def _sampled_ct_cuboids(pln, ct, cst, stf):
    engine = AIBeamletEngine(pln)
    cuboids = []
    extract = engine._extract_ct_cuboid

    def spy(ray):
        extract(ray)
        cuboids.append(np.array(to_numpy(ray["ct_cuboid"])))

    engine._extract_ct_cuboid = spy
    engine.calc_dose_influence(ct, cst, stf)
    return cuboids


@pytest.mark.parametrize(
    "reorient",
    [
        pytest.param(lambda image: sitk.Flip(image, [True, True, False]), id="flipped"),
        pytest.param(lambda image: sitk.PermuteAxes(image, [1, 0, 2]), id="permuted"),
    ],
)
def test_ct_is_sampled_where_it_lies_whatever_the_image_direction(monkeypatch, reorient):
    """The model sees the same CT cuboids when the image is stored flipped or permuted.

    Both keep every voxel at its world position and only change the image's origin and
    direction matrix.
    """
    _use_backend(monkeypatch, "numpy", None)
    pln, ct, cst, stf = _geometry_case(DUMMY_MODEL)
    reoriented = ct.model_copy(update={"cube_hu": reorient(ct.cube_hu)})
    assert not np.allclose(reoriented.cube_hu.GetDirection(), ct.cube_hu.GetDirection())

    reference = _sampled_ct_cuboids(pln, ct, cst, stf)
    sampled = _sampled_ct_cuboids(pln, reoriented, cst, stf)

    assert len(reference) == len(sampled) > 0
    assert np.ptp(reference[0]) > 1.0
    for expected, actual in zip(reference, sampled):
        assert np.allclose(actual, expected, rtol=0.0, atol=0.05)


# --- scenarios -------------------------------------------------------------


def _scenario_set(*, setup=None, range_=None):
    dims = (
        CTPhaseUncertainty(phases=[0], probabilities=[1.0]),
        SetupUncertainty(),
        RangeUncertainty(),
    )
    points = {}
    if setup is not None:
        points["setup"] = np.asarray(setup, dtype=float)
    if range_ is not None:
        points["range"] = np.asarray(range_, dtype=float)
    return ScenarioSet.from_points(dims, points)


def test_setup_scenarios_are_computed(test_data_protons):
    """Each setup shift moves the beamlets, so its matrix differs from the nominal one."""
    pln, ct, cst, stf, dij, _result = test_data_protons
    engine = AIBeamletEngine(_ai_pln(pln, dij))

    dij_py = engine.calc_dose_influence(
        ct, cst, stf, scenarios=_scenario_set(setup=[(0.0, 0.0, 0.0), (5.0, 0.0, 0.0)])
    )
    nominal, shifted = dij_py.physical_dose.flat[0], dij_py.physical_dose.flat[1]

    assert nominal.shape == shifted.shape
    assert nominal.nnz > 0 and shifted.nnz > 0
    assert (nominal != shifted).nnz > 0


def test_range_scenarios_are_rejected(test_data_protons):
    """The model predicts from the CT alone, so a range error cannot be applied."""
    pln, ct, cst, stf, dij, _result = test_data_protons
    engine = AIBeamletEngine(_ai_pln(pln, dij))

    with pytest.raises(ValueError, match=r"\['range'\] which are not supported"):
        engine.calc_dose_influence(
            ct, cst, stf, scenarios=_scenario_set(range_=[(0.0, 0.0), (3.5, 0.0)])
        )


# --- model checks ----------------------------------------------------------


@pytest.fixture
def model_variant(tmp_path, monkeypatch):
    """Make copies of the dummy model with a changed config, whose import leaves a file."""
    models_dir = tmp_path / "models"
    monkeypatch.setattr(get_settings().ai, "modelhub_local_models_dir", models_dir)
    sentinel = tmp_path / "model-code-ran"
    source = Path(__file__).resolve().parents[1] / "data" / "ai_models" / DUMMY_MODEL

    def make(change_metadata):
        model_dir = models_dir / "DKFZ-RadOpt" / "variant"
        shutil.copytree(source, model_dir)
        config_file = model_dir / "model_config.json"
        config = json.loads(config_file.read_text(encoding="utf-8"))
        change_metadata(config["metadata"])
        config_file.write_text(json.dumps(config), encoding="utf-8")
        model_py = model_dir / "model.py"
        model_py.write_text(
            f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('ran')\n"
            + model_py.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        return "DKFZ-RadOpt/variant", sentinel

    return make


def _set_modality(metadata):
    metadata["dose_calc"]["radiation_mode"] = "VHEE"


def _drop_dose_calc(metadata):
    del metadata["dose_calc"]


def _quantities_without_dose_first(metadata):
    metadata["dose_calc"]["quantities"] = ["let_dose", "physical_dose"]


def _require_missing_package(metadata):
    metadata["requirements"] = ["no_such_package_for_pyradplan"]


@pytest.mark.parametrize(
    "change_metadata,error,match",
    [
        pytest.param(
            _set_modality, ValueError, "trained for radiation mode 'VHEE'", id="modality"
        ),
        pytest.param(_drop_dose_calc, ValueError, "no 'metadata.dose_calc'", id="no-dose-calc"),
        pytest.param(
            _quantities_without_dose_first, ValueError, "start with 'physical_dose'", id="order"
        ),
        pytest.param(
            _require_missing_package, ImportError, "no_such_package_for_pyradplan", id="package"
        ),
    ],
)
def test_model_config_is_checked_before_model_code_runs(
    test_data_protons, model_variant, change_metadata, error, match
):
    """What model_config.json tells is judged before the model's code is imported.

    The engine is built from a plan dict, which carries the radiation mode as a key.
    """
    pln, ct, cst, stf, _dij, _result = test_data_protons
    model, sentinel = model_variant(change_metadata)
    pln_dict = {
        "radiation_mode": "protons",
        "machine": "Generic",
        "prop_dose_calc": {"engine": "AIBeamlet", "model": model},
    }

    with pytest.raises(error, match=match):
        AIBeamletEngine(pln_dict).calc_dose_influence(ct, cst, stf)
    assert not sentinel.exists()


def test_preprocessor_without_predict_is_refused(test_data_protons, model_variant):
    """A preprocessor following only BasePreprocessor misses the dose-calc predict()."""
    pln, ct, cst, stf, _dij, _result = test_data_protons
    model, _sentinel = model_variant(lambda metadata: None)
    preprocessor_py = get_settings().ai.modelhub_local_models_dir / model / "preprocessor.py"
    code = preprocessor_py.read_text(encoding="utf-8")
    preprocessor_py.write_text(code.replace("def predict(", "def run("), encoding="utf-8")

    pln.prop_dose_calc["engine"] = "AIBeamlet"
    pln.prop_dose_calc["model"] = model
    with pytest.raises(TypeError, match=r"defines no predict\(model, model_input\)"):
        AIBeamletEngine(pln).calc_dose_influence(ct, cst, stf)


@pytest.mark.parametrize("energy_input", [None, "spectrum_mean", "nominal"])
def test_undeclared_energy_input_is_warned_about(
    test_data_protons, model_variant, caplog, energy_input
):
    """A model that does not say which energy it was trained with runs, with a warning."""

    def declare(metadata):
        metadata["dose_calc"].pop("energy_input", None)
        if energy_input is not None:
            metadata["dose_calc"]["energy_input"] = energy_input

    pln, ct, cst, stf, dij, _result = test_data_protons
    pln = _ai_pln(pln, dij)
    pln.prop_dose_calc["model"], _sentinel = model_variant(declare)

    with caplog.at_level(logging.WARNING):
        engine = AIBeamletEngine(pln)
        engine._init_dose_calc(ct, cst, stf)

    assert engine.model_cfg.energy_input == (energy_input or "spectrum_mean")
    assert ("metadata.dose_calc.energy_input" in caplog.text) == (energy_input is None)


def _engine_ready(test_data_protons):
    pln, ct, cst, stf, dij, _result = test_data_protons
    engine = AIBeamletEngine(_ai_pln(pln, dij))
    engine._init_dose_calc(ct, cst, stf)
    xp = engine.xp
    depth = engine.grid_information["depth_range"].shape[0]
    lateral = engine.grid_information["lateral_range"].shape[0]
    ct_cuboid = xp.zeros((depth, lateral, lateral), dtype=xp.float32)
    energies = xp.asarray([100.0, 120.0])
    return engine, ct_cuboid, energies


def test_prediction_must_hold_every_declared_quantity(test_data_protons):
    """A prediction lacking a declared quantity, or no dict at all, is refused clearly."""
    engine, ct_cuboid, energies = _engine_ready(test_data_protons)
    predict = engine.preprocessor.predict

    def without_let(model, model_input):
        result = predict(model, model_input)
        del result["let_dose"]
        return result

    engine.preprocessor.predict = without_let
    with pytest.raises(ValueError, match=r"lacks \['let_dose'\]"):
        engine._predict(ct_cuboid, energies)

    engine.preprocessor.predict = lambda model, model_input: predict(model, model_input)[
        "physical_dose"
    ]
    with pytest.raises(ValueError, match="must return a dict"):
        engine._predict(ct_cuboid, energies)


def test_prediction_must_match_the_sampling_grid(test_data_protons):
    """A cuboid batch in another shape than the sampling grid's is refused clearly."""
    engine, ct_cuboid, energies = _engine_ready(test_data_protons)
    predict = engine.preprocessor.predict

    def transposed(model, model_input):
        return {q: v.transpose(1, 2) for q, v in predict(model, model_input).items()}

    engine.preprocessor.predict = transposed
    with pytest.raises(ValueError, match="predicted 'physical_dose' with shape"):
        engine._predict(ct_cuboid, energies)


# --- remote code -----------------------------------------------------------


@pytest.fixture
def downloaded_model(tmp_path, monkeypatch):
    """Fake a Hub serving a copy of the dummy model whose import leaves a file behind."""
    sentinel = tmp_path / "model-code-ran"
    source = Path(__file__).resolve().parents[1] / "data" / "ai_models" / DUMMY_MODEL

    def fake_snapshot_download(*, repo_id, local_dir, local_files_only, **kwargs):
        target = Path(local_dir)
        if local_files_only:
            if target.is_dir() and any(target.iterdir()):
                return str(target)
            raise FileNotFoundError(repo_id)
        shutil.copytree(source, target, dirs_exist_ok=True)
        model_py = target / "model.py"
        model_py.write_text(
            f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('ran')\n"
            + model_py.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        return str(target)

    monkeypatch.setenv("PYRADPLAN_DATA_DIR", str(tmp_path / "data_root"))
    monkeypatch.setattr(get_settings().ai, "modelhub_local_models_dir", tmp_path / "models")
    monkeypatch.setattr(get_settings().ai, "modelhub_offline", False)
    monkeypatch.setattr(get_settings().ai, "modelhub_trust_remote_code", False)
    monkeypatch.setattr(_resolve, "_import_snapshot_download", lambda: fake_snapshot_download)
    return sentinel


def test_user_placed_model_needs_no_trust(test_data_protons, monkeypatch, tmp_path):
    """The committed dummy model runs online without any trust setting and is not refreshed."""
    pln, ct, cst, stf, dij, _result = test_data_protons

    def _no_hub():
        raise AssertionError("a user-placed model must not be fetched from the Hub")

    monkeypatch.setenv("PYRADPLAN_DATA_DIR", str(tmp_path / "data_root"))
    monkeypatch.setattr(get_settings().ai, "modelhub_offline", False)
    monkeypatch.setattr(get_settings().ai, "modelhub_trust_remote_code", False)
    monkeypatch.setattr(_resolve, "_import_snapshot_download", _no_hub)

    dij = AIBeamletEngine(_ai_pln(pln, dij)).calc_dose_influence(ct, cst, stf)
    assert dij.physical_dose.flat[0].nnz > 0
    assert not (tmp_path / "data_root").exists()


def test_downloaded_model_code_needs_trust(test_data_protons, downloaded_model):
    """The engine refuses a downloaded model nobody trusted, before any of its code runs."""
    pln, ct, cst, stf, dij, _result = test_data_protons
    pln = _ai_pln(pln, dij)
    pln.prop_dose_calc["model"] = "SomeOrg/hub-only-model"

    with pytest.raises(UntrustedModelError) as excinfo:
        AIBeamletEngine(pln).calc_dose_influence(ct, cst, stf)
    message = str(excinfo.value)
    assert 'pyRadPlan.ai.modelhub.trust_model("SomeOrg/hub-only-model")' in message
    assert "modelhub_trust_remote_code = True" in message
    assert "PYRADPLAN_AI_MODELHUB_TRUST_REMOTE_CODE=1" in message
    assert not downloaded_model.exists()

    trust_model("SomeOrg/hub-only-model")
    assert not downloaded_model.exists()
    dij = AIBeamletEngine(pln).calc_dose_influence(ct, cst, stf)
    assert downloaded_model.exists()
    assert dij.physical_dose.flat[0].nnz > 0
