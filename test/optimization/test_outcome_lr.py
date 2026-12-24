"""Tests for the OutcomeLR objective and the pyanno4rt outcome-model loader.

No repository model is required: the tests build a tiny two-segment geometry and a
LogisticRegression whose coefficients are set by hand, so every expected value can be
computed in closed form.
"""

from __future__ import annotations

import copy
import json
import logging
import pickle

import numpy as np
import pytest
import SimpleITK as sitk

from pydantic import ValidationError

from pyRadPlan.ai.modelhub import OutcomeFeature, OutcomeModelSpec, load_pyanno4rt_model
from pyRadPlan.ai.modelhub._pyanno4rt_loader import STATIC_FEATURE
from pyRadPlan import settings
from pyRadPlan.core import Grid
from pyRadPlan.optimization.objectives import OutcomeLR, OutcomeSklearn
from pyRadPlan.optimization.objectives.outcome._features import (
    DOSE_FEATURES,
    FeatureExtractor,
    segment_area,
    segment_eccentricity,
    segment_sphericity,
    segment_volume,
)

sklearn = pytest.importorskip("sklearn")
from sklearn.linear_model import LogisticRegression  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

GRID_SIZE = (6, 6, 4)  # sitk (x, y, z)
SPACING = (2.0, 2.0, 3.0)


def _image(array: np.ndarray) -> sitk.Image:
    """Wrap a (z, y, x) numpy array in an sitk image on the test grid."""
    image = sitk.GetImageFromArray(array.astype(np.uint8))
    image.SetSpacing(SPACING)
    image.SetOrigin((0.0, 0.0, 0.0))
    return image


class FakeVOI:
    def __init__(self, name, mask):
        self.name = name
        self.mask = mask


class FakeCST:
    def __init__(self, vois):
        self.vois = vois


class FakeCT:
    def __init__(self, grid):
        self.grid = grid


def _make_geometry():
    """Two disjoint segments: the left and right half of a small cube."""
    shape = GRID_SIZE[::-1]  # numpy (z, y, x)
    left = np.zeros(shape, dtype=np.uint8)
    right = np.zeros(shape, dtype=np.uint8)
    left[:, :, :3] = 1
    right[:, :, 3:] = 1

    reference = _image(np.zeros(shape))
    grid = Grid.from_sitk_image(reference)
    cst = FakeCST([FakeVOI("PAROTID_LT", _image(left)), FakeVOI("PAROTID_RT", _image(right))])
    return FakeCT(grid), cst, grid


def _features(functions=("Dose Mean", "Segment Volume")):
    """Feature list alternating over the two segments, mirroring the real model."""
    features = []
    for segment, prefix in (("PAROTID_LT", "left"), ("PAROTID_RT", "right")):
        for function in functions:
            features.append(
                OutcomeFeature(
                    name=f"{prefix}_{function.replace(' ', '')}",
                    segment=segment,
                    function=function,
                )
            )
    return features


def _logistic(coefficients, intercept=0.05):
    estimator = LogisticRegression()
    estimator.coef_ = np.asarray([coefficients], dtype=np.float64)
    estimator.intercept_ = np.asarray([intercept], dtype=np.float64)
    estimator.classes_ = np.asarray([0, 1])
    estimator.n_features_in_ = len(coefficients)
    return estimator


def _objective(estimator, features, **kwargs):
    ct, cst, grid = _make_geometry()
    spec = OutcomeModelSpec(label="test", outcome_type="NTCP", features=features)
    objective = OutcomeLR(model=(estimator, spec), **kwargs)
    objective.setup(ct, cst)
    objective.preprocess_image_reference_parameters(grid, index_list=None)
    return objective, grid


def _dose(grid, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(5.0, 60.0, size=grid.num_voxels)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


def _write_snapshot(tmp_path, estimator, columns, data_path, model_path="lrNTCP"):
    model_dir = tmp_path / "lrNTCP"
    model_dir.mkdir(exist_ok=True)
    with (model_dir / "predictor.save").open("wb") as handle:
        pickle.dump(estimator, handle)

    config = {
        "optimization": {
            "components": [
                {"Squared Overdosing": {"segment": "PAROTID_LT", "maximum_dose": 25}},
                {
                    "Logistic Regression Outcome": {
                        "segment": ["PAROTID_LT", "PAROTID_RT"],
                        "outcome_type": "NTCP",
                        "weight": 1000,
                        "model": {
                            "label": "lrNTCP",
                            "model_path": model_path,
                            "dataset": {
                                "data_path": data_path,
                                "columns": [
                                    {
                                        "Dynamic Feature": {
                                            "column": name,
                                            "segment": segment,
                                            "function": function,
                                            "argument": None,
                                        }
                                    }
                                    for name, segment, function in columns
                                ]
                                + [{"Label": {"column": "grade"}}],
                            },
                        },
                    }
                },
            ]
        }
    }
    path = tmp_path / "input.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path, model_dir


JSON_COLUMNS = [
    ("left_volume", "PAROTID_LT", "Segment Volume"),
    ("right_volume", "PAROTID_RT", "Segment Volume"),
    ("left_dose", "PAROTID_LT", "Dose Mean"),
    ("right_dose", "PAROTID_RT", "Dose Mean"),
]


def test_loader_orders_features_by_training_table(tmp_path):
    """The estimator's coefficients bind to CSV column order, not JSON order."""
    csv_path = tmp_path / "train.csv"
    csv_path.write_text("left_dose,left_volume,right_dose,right_volume,grade\n", encoding="utf-8")

    config, model_dir = _write_snapshot(
        tmp_path, _logistic([0.1, 0.2, 0.3, 0.4]), JSON_COLUMNS, str(csv_path)
    )

    estimator, spec = load_pyanno4rt_model(config.parent)

    assert isinstance(estimator, LogisticRegression)
    assert [feature.name for feature in spec.features] == [
        "left_dose",
        "left_volume",
        "right_dose",
        "right_volume",
    ]
    assert spec.model_dir == model_dir


def test_loader_needs_a_snapshot_folder(tmp_path):
    config, _ = _write_snapshot(tmp_path, _logistic([0.1, 0.2, 0.3, 0.4]), JSON_COLUMNS, None)

    with pytest.raises(FileNotFoundError, match="input.json"):
        load_pyanno4rt_model(config)


def test_loader_falls_back_to_json_order_with_warning(tmp_path, caplog):
    """A missing training table must be loud: the failure is otherwise silent."""
    config, _ = _write_snapshot(
        tmp_path, _logistic([0.1, 0.2, 0.3, 0.4]), JSON_COLUMNS, str(tmp_path / "absent.csv")
    )

    with caplog.at_level(logging.WARNING):
        _, spec = load_pyanno4rt_model(config.parent)

    assert [feature.name for feature in spec.features] == [name for name, _, _ in JSON_COLUMNS]
    assert "feature order" in caplog.text


def test_loader_resolves_stale_model_path(tmp_path):
    """model_path is relative to pyanno4rt's old CWD; the snapshot layout must still work."""
    csv_path = tmp_path / "train.csv"
    csv_path.write_text("left_dose,left_volume,right_dose,right_volume\n", encoding="utf-8")
    config, model_dir = _write_snapshot(
        tmp_path,
        _logistic([0.1, 0.2, 0.3, 0.4]),
        JSON_COLUMNS,
        str(csv_path),
        model_path="../gone/somewhere/lrNTCP",
    )

    _, spec = load_pyanno4rt_model(config.parent)
    assert spec.model_dir == model_dir


def test_loader_rejects_feature_count_mismatch(tmp_path):
    config, _ = _write_snapshot(tmp_path, _logistic([0.1, 0.2]), JSON_COLUMNS, None)

    with pytest.raises(ValueError, match="expects 2 features"):
        load_pyanno4rt_model(config.parent)


@pytest.mark.parametrize(
    "recorded, expected",
    [
        (None, ["left_dose", "age", "right_dose"]),
        (["age", "right_dose", "left_dose"], ["age", "right_dose", "left_dose"]),
    ],
)
def test_loader_reads_static_features(tmp_path, recorded, expected):
    """Clinical covariates ('Static Feature') are model inputs too, ordered like the others."""
    config, model_dir = _write_snapshot(
        tmp_path, _logistic([0.1, 0.2, 0.3]), JSON_COLUMNS[2:], None
    )
    cfg = json.loads(config.read_text(encoding="utf-8"))
    columns = cfg["optimization"]["components"][1]["Logistic Regression Outcome"]["model"][
        "dataset"
    ]["columns"]
    columns.insert(1, {"Static Feature": {"column": "age", "value": 65, "scale": "metric"}})
    config.write_text(json.dumps(cfg), encoding="utf-8")
    if recorded:
        (model_dir / "configuration.json").write_text(
            json.dumps({"feature_names": recorded}), encoding="utf-8"
        )

    _, spec = load_pyanno4rt_model(config.parent)

    assert [feature.name for feature in spec.features] == expected
    age = spec.features[expected.index("age")]
    assert age.segment is None and age.value == 65.0


def test_loader_rejects_a_fitted_preprocessor(tmp_path):
    config, model_dir = _write_snapshot(
        tmp_path, _logistic([0.1, 0.2, 0.3, 0.4]), JSON_COLUMNS, None
    )
    (model_dir / "preprocessor.save").write_bytes(b"")

    with pytest.raises(NotImplementedError, match="feature preprocessor"):
        load_pyanno4rt_model(config.parent)


def test_loader_requires_component_selection_when_ambiguous(tmp_path):
    csv_path = tmp_path / "train.csv"
    csv_path.write_text("left_dose,left_volume,right_dose,right_volume\n", encoding="utf-8")
    config, _ = _write_snapshot(
        tmp_path, _logistic([0.1, 0.2, 0.3, 0.4]), JSON_COLUMNS, str(csv_path)
    )

    payload = json.loads(config.read_text(encoding="utf-8"))
    payload["optimization"]["components"].append(payload["optimization"]["components"][1])
    config.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="2 outcome components"):
        load_pyanno4rt_model(config.parent)

    _, spec = load_pyanno4rt_model(config.parent, component="lrNTCP")
    assert spec.label == "lrNTCP"


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------


def test_dose_mean_value_and_gradient():
    values = np.array([1.0, 2.0, 3.0, 6.0])
    value_fn, gradient_fn = DOSE_FEATURES["Dose Mean"]

    assert value_fn(values, np, None) == pytest.approx(3.0)
    assert gradient_fn(values, np, None) == pytest.approx(np.full(4, 0.25))


def test_dose_order_statistics():
    values = np.array([10.0, 40.0, 20.0, 30.0])

    assert DOSE_FEATURES["Dose Maximum"][0](values, np, None) == pytest.approx(40.0)
    assert DOSE_FEATURES["Dose Minimum"][0](values, np, None) == pytest.approx(10.0)
    assert DOSE_FEATURES["Dose Maximum"][1](values, np, None) == pytest.approx([0, 1, 0, 0])
    # D50 of four voxels -> sorted index round(4 * 0.5) = 2 -> the value 30.
    assert DOSE_FEATURES["Dose Dx"][0](values, np, 50.0) == pytest.approx(30.0)
    assert DOSE_FEATURES["Dose Dx"][1](values, np, 50.0) == pytest.approx([0, 0, 0, 1])
    assert DOSE_FEATURES["Dose Vx"][0](values, np, 25.0) == pytest.approx(0.5)


def test_dose_deviation_gradient_matches_finite_differences():
    values = np.array([10.0, 25.0, 33.0, 47.0, 12.0])
    value_fn, gradient_fn = DOSE_FEATURES["Dose Deviation"]

    analytic = gradient_fn(values, np, None)
    numeric = np.empty_like(values)
    step = 1e-6
    for i in range(values.size):
        forward, backward = values.copy(), values.copy()
        forward[i] += step
        backward[i] -= step
        numeric[i] = (value_fn(forward, np, None) - value_fn(backward, np, None)) / (2 * step)

    assert analytic == pytest.approx(numeric, abs=1e-6)


def test_geometry_features_of_a_cube():
    """A 4x4x4 cube of 1 mm voxels has V=64, A=96 and the textbook sphericity 0.806."""
    mask = np.zeros((8, 8, 8), dtype=bool)
    mask[2:6, 2:6, 2:6] = True
    resolution = np.array([1.0, 1.0, 1.0])

    assert segment_volume(mask, resolution) == pytest.approx(64.0)
    assert segment_area(mask, resolution) == pytest.approx(96.0)
    assert segment_sphericity(mask, resolution) == pytest.approx(0.8060, abs=1e-3)
    # Isotropic extent -> equal principal moments -> zero eccentricity.
    assert segment_eccentricity(mask, resolution) == pytest.approx(0.0, abs=1e-9)


def test_segment_volume_scales_with_voxel_size():
    mask = np.zeros((4, 4, 4), dtype=bool)
    mask[1:3, 1:3, 1:3] = True

    assert segment_volume(mask, np.array([2.0, 2.0, 3.0])) == pytest.approx(8 * 12.0)


def test_elongated_segment_has_non_zero_eccentricity():
    mask = np.zeros((10, 4, 4), dtype=bool)
    mask[1:9, 1:3, 1:3] = True

    assert segment_eccentricity(mask, np.array([1.0, 1.0, 1.0])) > 0.5


def test_extractor_reports_segment_means_and_geometry():
    ct, cst, grid = _make_geometry()
    extractor = FeatureExtractor(_features(), ct, cst)
    extractor.set_dose_grid(grid)

    dose = np.zeros(grid.num_voxels)
    volume = np.zeros(GRID_SIZE[::-1])
    volume[:, :, :3] = 10.0  # left segment
    volume[:, :, 3:] = 20.0  # right segment
    dose[:] = volume.reshape(-1)

    values = extractor.compute_values(dose, np)

    assert values.shape == (4,)
    assert values[0] == pytest.approx(10.0)  # left mean dose
    assert values[2] == pytest.approx(20.0)  # right mean dose
    # Each half holds 3 * 6 * 4 voxels of 2 x 2 x 3 mm.
    assert values[1] == pytest.approx(72 * 12.0)
    assert extractor.dose_feature_indices == (0, 2)


def test_extractor_rejects_unknown_segment():
    ct, cst, _ = _make_geometry()
    features = [OutcomeFeature(name="x", segment="PAROTID_XX", function="Dose Mean")]

    with pytest.raises(ValueError, match="not in the structure set"):
        FeatureExtractor(features, ct, cst)


def test_extractor_maps_segment_names():
    ct, cst, grid = _make_geometry()
    features = [OutcomeFeature(name="x", segment="parotid_lt_alias", function="Dose Mean")]
    extractor = FeatureExtractor(features, ct, cst, segment_map={"parotid_lt_alias": "PAROTID_LT"})
    extractor.set_dose_grid(grid)

    assert extractor.compute_values(np.full(grid.num_voxels, 7.0), np)[0] == pytest.approx(7.0)


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------


def test_objective_matches_the_hand_computed_probability():
    coefficients = [0.03, -1e-4, 0.06, -1e-4]
    objective, grid = _objective(_logistic(coefficients), _features())
    dose = _dose(grid)

    probability = objective.compute_objective(dose)

    features = objective.extractor.compute_values(dose, np)
    logit = float(features @ np.asarray(coefficients) + 0.05)
    assert probability == pytest.approx(1.0 / (1.0 + np.exp(-logit)))
    assert objective.history == [pytest.approx(probability)]
    assert objective.report_info()["history"] == [pytest.approx(probability)]


def test_gradient_matches_finite_differences_on_the_dose_vector():
    """The key correctness check: the analytic chain rule against a numeric derivative."""
    objective, grid = _objective(_logistic([0.03, -1e-4, 0.06, -1e-4]), _features())
    dose = _dose(grid, seed=1)

    analytic = objective.compute_gradient(dose)

    step = 1e-4
    probed = np.flatnonzero(analytic)[::7]
    assert probed.size > 3
    for index in probed:
        forward, backward = dose.copy(), dose.copy()
        forward[index] += step
        backward[index] -= step
        numeric = (
            objective.compute_objective(forward) - objective.compute_objective(backward)
        ) / (2 * step)
        assert analytic[index] == pytest.approx(numeric, rel=1e-4, abs=1e-12)


def test_gradient_is_supported_only_on_the_segments():
    objective, grid = _objective(_logistic([0.03, -1e-4, 0.06, -1e-4]), _features())
    gradient = objective.compute_gradient(_dose(grid))

    # Every voxel belongs to one of the two halves, so the gradient is dense and,
    # with positive dose coefficients, everywhere positive.
    assert gradient.shape == (grid.num_voxels,)
    assert np.all(gradient > 0.0)


def test_geometry_features_do_not_contribute_to_the_gradient():
    """Doubling the geometry coefficients must leave the dose gradient untouched."""
    objective_a, grid = _objective(_logistic([0.03, 0.0, 0.06, 0.0]), _features())
    dose = _dose(grid, seed=2)
    gradient_a = objective_a.compute_gradient(dose)

    objective_b, _ = _objective(_logistic([0.03, 0.0, 0.06, 0.0]), _features())
    objective_b.extractor._static = {1: 0.0, 3: 0.0}
    gradient_b = objective_b.compute_gradient(dose)

    assert gradient_a == pytest.approx(gradient_b)


def test_static_features_shift_the_logit_like_an_intercept():
    features = _features(("Dose Mean",))
    static = OutcomeFeature(name="age", segment=None, function=STATIC_FEATURE, value=65.0)
    with_age, grid = _objective(_logistic([0.03, 0.02, 0.06]), [features[0], static, features[1]])
    without_age, _ = _objective(_logistic([0.03, 0.06], intercept=0.05 + 0.02 * 65.0), features)
    dose = _dose(grid, seed=3)

    assert with_age.extractor.compute_values(dose, np)[1] == 65.0
    assert with_age.compute_objective(dose) == pytest.approx(without_age.compute_objective(dose))
    assert with_age.compute_gradient(dose) == pytest.approx(without_age.compute_gradient(dose))


def test_monitor_only_reports_but_does_not_steer():
    objective, grid = _objective(
        _logistic([0.03, -1e-4, 0.06, -1e-4]), _features(), monitor_only=True
    )
    dose = _dose(grid)

    assert objective.compute_objective(dose) == 0.0
    assert objective.history  # still recorded
    assert np.all(objective.compute_gradient(dose) == 0.0)


def test_uninitialised_objective_raises():
    spec = OutcomeModelSpec(label="test", features=_features())
    objective = OutcomeLR(model=(_logistic([0.1] * 4), spec))

    with pytest.raises(RuntimeError, match="not set up"):
        objective.compute_objective(np.zeros(4))


def test_deepcopy_shares_the_extractor():
    """The optimizer deep-copies the whole cst; the runtime handles must survive that."""
    import copy

    segment_map = {"PAROTID_LT": "PAROTID_LT"}
    objective, grid = _objective(
        _logistic([0.03, -1e-4, 0.06, -1e-4]), _features(), segment_map=segment_map
    )
    clone = copy.deepcopy(objective)

    assert clone.extractor is objective.extractor
    assert clone.estimator is objective.estimator
    assert clone.spec is objective.spec
    assert clone.history is not objective.history
    assert clone.segment_map == objective.segment_map
    assert clone.segment_map is not objective.segment_map

    dose = _dose(grid, seed=5)
    assert clone.compute_objective(dose) == pytest.approx(objective.compute_objective(dose))


def test_objective_serialises_without_runtime_handles():
    objective, _ = _objective(_logistic([0.03, -1e-4, 0.06, -1e-4]), _features())
    dumped = objective.model_dump()

    assert dumped["model"] == "<preloaded>"
    assert "coef" not in dumped
    assert "estimator" not in dumped
    assert "extractor" not in dumped

    with pytest.raises(ValueError, match="Cannot load outcome model"):
        OutcomeLR.model_validate(dumped)


def test_loader_needs_no_trust_setting_for_a_direct_path(tmp_path, monkeypatch):
    monkeypatch.setattr(settings.ai, "modelhub_trust_remote_code", False)
    config, _ = _write_snapshot(tmp_path, _logistic([0.1] * 4), JSON_COLUMNS, None)

    estimator, _ = load_pyanno4rt_model(config.parent)
    assert estimator.n_features_in_ == 4


def test_loader_reminds_to_install_scikit_learn(tmp_path, monkeypatch):
    from pyRadPlan.ai.modelhub import _pyanno4rt_loader  # noqa: PLC0415

    config, _ = _write_snapshot(tmp_path, _logistic([0.1] * 4), JSON_COLUMNS, None)
    monkeypatch.setattr(_pyanno4rt_loader, "find_spec", lambda name: None)

    with pytest.raises(ImportError, match="pip install scikit-learn"):
        load_pyanno4rt_model(config.parent)


def test_loader_accepts_a_sav_predictor(tmp_path):
    config, model_dir = _write_snapshot(tmp_path, _logistic([0.1] * 4), JSON_COLUMNS, None)
    (model_dir / "predictor.save").rename(model_dir / "predictor.sav")

    estimator, _ = load_pyanno4rt_model(config.parent)
    assert estimator.n_features_in_ == 4


def test_model_sees_total_dose():
    """Per-fraction dose times the fraction count must give the same result as total dose."""
    coefficients = [0.03, -1e-4, 0.06, -1e-4]
    single, grid = _objective(_logistic(coefficients), _features())
    fractionated, _ = _objective(_logistic(coefficients), _features(), num_of_fractions=30)
    total = _dose(grid, seed=6)

    assert fractionated.compute_objective(total / 30) == pytest.approx(
        single.compute_objective(total)
    )
    assert fractionated.compute_gradient(total / 30) == pytest.approx(
        30 * single.compute_gradient(total)
    )


def test_fractionated_gradient_matches_finite_differences():
    objective, grid = _objective(
        _logistic([0.03, -1e-4, 0.06, -1e-4]), _features(), num_of_fractions=30
    )
    dose = _dose(grid, seed=7) / 30

    analytic = objective.compute_gradient(dose)
    step = 1e-5
    for index in np.flatnonzero(analytic)[::11]:
        forward, backward = dose.copy(), dose.copy()
        forward[index] += step
        backward[index] -= step
        numeric = (
            objective.compute_objective(forward) - objective.compute_objective(backward)
        ) / (2 * step)
        assert analytic[index] == pytest.approx(numeric, rel=1e-4, abs=1e-12)


def test_validation_keeps_defaults_and_input():
    spec = OutcomeModelSpec(label="test", features=_features())
    data = {"model": (_logistic([0.1] * 4), spec)}

    objective = OutcomeLR.model_validate(data)

    assert objective.num_of_fractions is None
    assert sorted(data) == ["model"]


def test_rejects_models_that_are_not_a_logistic_regression():
    spec = OutcomeModelSpec(label="test", features=_features())

    with pytest.raises(ValidationError, match="binary LogisticRegression"):
        OutcomeLR(model=(object(), spec))


def test_rejects_tcp_models():
    spec = OutcomeModelSpec(label="test", outcome_type="TCP", features=_features())

    with pytest.raises(ValueError, match="minimises NTCP"):
        OutcomeLR(model=(_logistic([0.1] * 4), spec))


def test_objective_value_is_an_array_like_the_dose():
    """The optimizer stacks objective values, which fails on plain floats with cupy."""
    objective, grid = _objective(_logistic([0.03, -1e-4, 0.06, -1e-4]), _features())
    dose = _dose(grid).astype(np.float32)

    value = objective.compute_objective(dose)

    assert isinstance(value, np.ndarray)
    assert value.shape == ()
    assert value.dtype == np.float32


def test_rejects_a_voi_that_misses_part_of_a_segment():
    ct, cst, grid = _make_geometry()
    spec = OutcomeModelSpec(label="test", features=_features())
    objective = OutcomeLR(model=(_logistic([0.1] * 4), spec))
    objective.setup(ct, cst)

    with pytest.raises(ValueError, match="misses"):
        objective.preprocess_image_reference_parameters(grid, index_list=np.arange(10))


def _namespaces():
    import array_api_strict  # noqa: PLC0415

    namespaces = [np, array_api_strict]
    try:
        import array_api_compat.torch as torch_xp  # noqa: PLC0415
    except ImportError:
        pass
    else:
        namespaces.append(torch_xp)
    try:
        import jax.numpy as jnp  # noqa: PLC0415
    except ImportError:
        pass
    else:
        namespaces.append(jnp)
    return namespaces


_LEFT_FEATURES = [
    OutcomeFeature(name="mean", segment="PAROTID_LT", function="Dose Mean"),
    OutcomeFeature(name="max", segment="PAROTID_LT", function="Dose Maximum"),
    OutcomeFeature(name="min", segment="PAROTID_LT", function="Dose Minimum"),
    OutcomeFeature(name="d50", segment="PAROTID_LT", function="Dose Dx", argument=50.0),
    OutcomeFeature(name="std", segment="PAROTID_LT", function="Dose Deviation"),
    OutcomeFeature(name="volume", segment="PAROTID_LT", function="Segment Volume"),
]
_LEFT_COEFFICIENTS = [0.03, 0.02, 0.01, 0.015, 0.005, -1e-4]


@pytest.mark.parametrize("xp", _namespaces(), ids=lambda xp: xp.__name__)
@pytest.mark.parametrize("partial", [True, False], ids=["partial_voi", "full_grid"])
def test_value_and_gradient_on_other_backends(xp, partial):
    """Features sharing one segment accumulate, also when the VOI is only part of the grid."""
    reference, grid = _objective(_logistic(_LEFT_COEFFICIENTS), _LEFT_FEATURES)
    dose = _dose(grid, seed=3).astype(np.float32)
    expected_value = float(reference.compute_objective(dose))
    expected_gradient = reference.compute_gradient(dose)
    assert np.count_nonzero(expected_gradient) == grid.num_voxels // 2

    objective, _ = _objective(_logistic(_LEFT_COEFFICIENTS), _LEFT_FEATURES)
    index = np.arange(grid.num_voxels)
    if partial:
        left = objective.extractor.segment_indices["PAROTID_LT"]
        index = np.union1d(left, np.arange(3, grid.num_voxels, 12))
        assert left.size < index.size < grid.num_voxels
        objective.preprocess_image_reference_parameters(grid, index_list=index)
    values = xp.asarray(dose[index])

    value = objective.compute_objective(values)
    gradient = objective.compute_gradient(values)

    assert float(value) == pytest.approx(expected_value, rel=1e-5)
    assert gradient.dtype == values.dtype
    np.testing.assert_allclose(np.asarray(gradient), expected_gradient[index], rtol=1e-4)


def test_overlapping_segments_accumulate_their_gradients():
    import array_api_strict as xps  # noqa: PLC0415

    ct, cst, grid = _make_geometry()
    cst.vois.append(FakeVOI("BODY", _image(np.ones(GRID_SIZE[::-1]))))
    features = [
        OutcomeFeature(name="left", segment="PAROTID_LT", function="Dose Mean"),
        OutcomeFeature(name="body", segment="BODY", function="Dose Mean"),
    ]
    extractor = FeatureExtractor(features, ct, cst)
    extractor.set_dose_grid(grid)

    dose = xps.asarray(_dose(grid))
    gradient = np.asarray(extractor.dose_gradient(dose, xps, np.array([2.0, 3.0])))

    n = grid.num_voxels
    expected = np.full(n, 3.0 / n)
    expected[extractor.segment_indices["PAROTID_LT"]] += 2.0 / (n // 2)
    assert gradient == pytest.approx(expected)


def test_segment_indices_are_cached_until_the_dose_grid_is_set_again():
    ct, cst, grid = _make_geometry()
    extractor = FeatureExtractor(_features(), ct, cst)
    extractor.set_dose_grid(grid)
    dose = _dose(grid)

    first, _ = extractor._segment_dose(dose, np, "PAROTID_LT")
    second, _ = extractor._segment_dose(dose, np, "PAROTID_LT")
    assert second is first

    extractor.set_dose_grid(grid)
    third, _ = extractor._segment_dose(dose, np, "PAROTID_LT")
    assert third is not first


@pytest.mark.parametrize("objective_class", [OutcomeLR, OutcomeSklearn])
def test_missing_or_mistyped_model_is_a_validation_error(objective_class):
    with pytest.raises(ValidationError, match="Field required"):
        objective_class()
    with pytest.raises(ValidationError, match="snapshot folder"):
        objective_class(model=5)
    with pytest.raises(ValidationError, match="snapshot folder"):
        objective_class(model=(_logistic([0.1] * 4), "not a spec"))


# ---------------------------------------------------------------------------
# scikit-learn objective
# ---------------------------------------------------------------------------


def _sklearn_objective(estimator, **kwargs):
    ct, cst, grid = _make_geometry()
    spec = OutcomeModelSpec(label="test", outcome_type="NTCP", features=_features())
    objective = OutcomeSklearn(model=(estimator, spec), **kwargs)
    objective.setup(ct, cst)
    objective.preprocess_image_reference_parameters(grid, index_list=None)
    return objective, grid


def test_feature_names_are_available_before_setup():
    spec = OutcomeModelSpec(label="test", features=_features())
    objective = OutcomeLR(model=(_logistic([0.1] * 4), spec))
    assert objective.feature_names == [feature.name for feature in _features()]


def test_sklearn_objective_matches_the_analytic_logistic_regression():
    """Finite differences over the features reproduce the analytic LR gradient."""
    estimator = _logistic([0.03, -1e-4, 0.06, -1e-4])
    analytic, grid = _objective(estimator, _features(), num_of_fractions=30)
    generic, _ = _sklearn_objective(estimator, num_of_fractions=30)
    dose = _dose(grid, seed=8) / 30

    assert generic.compute_objective(dose) == pytest.approx(analytic.compute_objective(dose))
    np.testing.assert_allclose(
        generic.compute_gradient(dose), analytic.compute_gradient(dose), rtol=1e-5
    )


def test_sklearn_objective_steers_a_nonlinear_model():
    from sklearn.neural_network import MLPClassifier  # noqa: PLC0415

    rng = np.random.default_rng(0)
    mean_dose = rng.uniform(0, 60, size=(200, 2))
    volume = rng.uniform(0, 1e3, size=(200, 2))
    x = np.column_stack([mean_dose[:, 0], volume[:, 0], mean_dose[:, 1], volume[:, 1]]) / 100
    y = (mean_dose.sum(axis=1) + rng.normal(0, 10, 200) > 60).astype(int)
    estimator = MLPClassifier(hidden_layer_sizes=(8,), max_iter=3000, random_state=0).fit(x, y)

    objective, grid = _sklearn_objective(estimator)
    dose = _dose(grid, seed=9)
    gradient = objective.compute_gradient(dose)

    step = 1e-3
    for index in np.flatnonzero(gradient)[::13]:
        forward, backward = dose.copy(), dose.copy()
        forward[index] += step
        backward[index] -= step
        numeric = (
            objective.compute_objective(forward) - objective.compute_objective(backward)
        ) / (2 * step)
        assert gradient[index] == pytest.approx(numeric, rel=1e-2, abs=1e-8)


def test_sklearn_objective_rejects_models_without_probabilities():
    spec = OutcomeModelSpec(label="test", features=_features())
    with pytest.raises(ValidationError, match="predict_proba"):
        OutcomeSklearn(model=(object(), spec))


@pytest.fixture
def described_model(tmp_path):
    """Description of an objective as a file holds it, and the folder of its model."""
    config, _ = _write_snapshot(tmp_path, _logistic([0.1] * 4), JSON_COLUMNS, None)
    return {"name": "Outcome LR", "model": str(config.parent), "priority": 3.0}


def test_description_from_data_does_not_load_the_model(described_model, monkeypatch):
    """Reading a file must not unpickle an estimator from a path the file names."""
    from pyRadPlan.optimization.objectives import get_objective
    from pyRadPlan.optimization.objectives.outcome import _feature_outcome

    def _boom(*args, **kwargs):
        raise AssertionError("the model must not be loaded")

    monkeypatch.setattr(_feature_outcome, "load_pyanno4rt_model", _boom)
    objective = get_objective(described_model)
    objective.num_of_fractions = 30
    copied = copy.deepcopy(objective)

    for obj in (objective, copied):
        assert not obj.is_loaded
        assert obj.model == described_model["model"] and obj.num_of_fractions == 30
        with pytest.raises(RuntimeError, match="load_model"):
            obj.setup(None, None)


def test_load_model_loads_a_described_model(described_model):
    from pyRadPlan.optimization.objectives import get_objective

    objective = get_objective(described_model)
    objective.load_model()

    assert objective.is_loaded
    assert objective.coef == pytest.approx([0.1] * 4)
    assert objective.priority == 3.0
    assert OutcomeLR(model=described_model["model"]).is_loaded


@pytest.mark.parametrize("model", ["preloaded", "moved"])
def test_workspace_with_an_unavailable_model_loads(tmp_path, described_model, model):
    from pyRadPlan import load_tg119
    from pyRadPlan.io import load_data, save_data

    preloaded = _objective(_logistic([0.1] * 4), _features())[0]
    objective = preloaded if model == "preloaded" else OutcomeLR(**described_model)
    ct, cst = load_tg119()
    cst.vois[0].objectives = [objective]
    file = tmp_path / "workspace.h5"
    save_data(file_name=file, ct=ct, cst=cst)
    if model == "moved":
        for path in sorted(tmp_path.rglob("*"), reverse=True):
            if path.is_file() and path != file:
                path.unlink()

    data = load_data(file)
    (loaded,) = data["cst"].vois[0].objectives
    assert loaded.model == objective.model and not loaded.is_loaded
    with pytest.raises(ValueError):
        loaded.load_model()
