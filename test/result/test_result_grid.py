"""Plan results on the dose grid, on the CT grid or both (the ``result_grid`` setting)."""

import copy
import pickle

import numpy as np
import pytest
import scipy.sparse as sp
import SimpleITK as sitk

from pyRadPlan.core import Grid, grid_of_image, same_grid
from pyRadPlan.dij import Dij
from pyRadPlan.io import load_data, save_data
from pyRadPlan.result import PlanResult, QuantityDistribution, create_result
from pyRadPlan.scenarios import (
    CTPhaseUncertainty,
    RangeUncertainty,
    ScenarioSet,
    SetupUncertainty,
)

CT_GRID = Grid(
    resolution={"x": 2.0, "y": 2.0, "z": 3.0},
    dimensions=(18, 16, 12),
    origin=(-5.0, 4.0, 1.0),
)
DOSE_GRID = CT_GRID.resample({"x": 5.0, "y": 5.0, "z": 6.0})
NUM_BIXELS = 10


def make_dij(num_scenarios: int = 1) -> Dij:
    rng = np.random.default_rng(1)

    def matrix():
        return sp.csc_matrix(
            sp.random(DOSE_GRID.num_voxels, NUM_BIXELS, density=0.5, random_state=rng)
        )

    kwargs = {}
    physical_dose = matrix()
    if num_scenarios > 1:
        shifts = np.zeros((num_scenarios, 3))
        shifts[1:, 0] = 2.0
        scenarios = ScenarioSet.from_points(
            [CTPhaseUncertainty(), SetupUncertainty(), RangeUncertainty()],
            {"setup": shifts, "range": np.zeros((num_scenarios, 2))},
        )
        physical_dose = np.empty((num_scenarios,), dtype=object)
        for i in range(num_scenarios):
            physical_dose[i] = matrix()
        kwargs["scenarios"] = scenarios
    return Dij(
        ct_grid=CT_GRID,
        dose_grid=DOSE_GRID,
        physical_dose=physical_dose,
        num_of_beams=2,
        bixel_num=np.arange(NUM_BIXELS),
        ray_num=np.arange(NUM_BIXELS),
        beam_num=np.repeat([0, 1], NUM_BIXELS // 2),
        **kwargs,
    )


@pytest.fixture(scope="module")
def dij():
    return make_dij()


@pytest.fixture(scope="module")
def weights():
    return np.linspace(0.5, 1.5, NUM_BIXELS)


def _array(distribution: QuantityDistribution) -> np.ndarray:
    return sitk.GetArrayFromImage(distribution.values)


def _components(result: PlanResult):
    """Every stored component with a label."""
    for name, entry in result.quantities.items():
        yield (name, None, None), entry
    for name, entries in result.beam_quantities.items():
        for i, entry in enumerate(entries):
            yield (name, i, None), entry
    for name, entries in result.scenario_quantities.items():
        for i, entry in enumerate(entries):
            if entry is not None:
                yield (name, None, i), entry


def _ct_quantity(result: PlanResult, key):
    name, beam, scenario = key
    return result.ct_quantity(name, beam=beam, scenario=scenario)


def test_dose_grid_result_is_stored_on_the_dose_grid(dij, weights):
    result = dij.compute_result(weights, grid="dose_grid")

    assert same_grid(result.grid, DOSE_GRID)
    assert result.ct_grid == CT_GRID
    assert not result.is_on_ct_grid
    assert result.grid_mode == "dose_grid"
    assert result.ct_quantities == {} and result.ct_beam_quantities == {}
    for _, entry in _components(result):
        assert same_grid(entry.values, DOSE_GRID)
    assert len(result.beam_quantities["physical_dose"]) == 2
    assert result.physical_dose.values.GetSize() == DOSE_GRID.dimensions


def test_ct_grid_result_is_stored_on_the_ct_grid(dij, weights):
    result = dij.compute_result(weights, grid="ct_grid")

    assert same_grid(result.grid, CT_GRID)
    assert result.ct_grid == CT_GRID
    assert result.is_on_ct_grid and result.grid_mode == "ct_grid"
    assert result.ct_quantities == {}
    reference = dij.compute_result_ct_grid(weights)
    for key, entry in _components(result):
        np.testing.assert_array_equal(_array(entry), _array(_ct_quantity(reference, key)))
        assert _ct_quantity(result, key) is entry


def test_both_result_keeps_copies_on_the_ct_grid(dij, weights):
    result = dij.compute_result(weights, grid="both")

    assert same_grid(result.grid, DOSE_GRID)
    assert result.grid_mode == "both"
    assert set(result.ct_quantities) == set(result.quantities)
    assert set(result.ct_beam_quantities) == set(result.beam_quantities)
    reference = dij.compute_result_ct_grid(weights)
    for key, entry in _components(result):
        copy_ = _ct_quantity(result, key)
        assert copy_ is not entry
        assert same_grid(copy_.values, CT_GRID)
        np.testing.assert_array_equal(_array(copy_), _array(_ct_quantity(reference, key)))
        assert _ct_quantity(result, key) is copy_


@pytest.mark.parametrize("mode", ["dose_grid", "both", "ct_grid"])
def test_compute_result_follows_the_setting(dij, weights, set_result_grid, mode):
    set_result_grid(mode)
    result = dij.compute_result(weights)
    assert result.grid_mode == mode
    assert result.ct_grid == CT_GRID


def test_compute_result_defaults_to_the_dose_grid(dij, weights):
    assert dij.compute_result(weights).grid_mode == "dose_grid"


def test_compute_result_rejects_unknown_grids(dij, weights):
    with pytest.raises(ValueError, match="grid"):
        dij.compute_result(weights, grid="ct")


def test_compute_result_without_a_separate_dose_grid(weights):
    dij = make_dij()
    dij.dose_grid = dij.ct_grid
    dij.physical_dose = sp.csc_matrix(
        sp.random(CT_GRID.num_voxels, NUM_BIXELS, density=0.2, random_state=1)
    )
    for mode in ("dose_grid", "both", "ct_grid"):
        result = dij.compute_result(weights, grid=mode)
        assert result.grid_mode == "ct_grid"
        assert result.ct_quantities == {}


def test_forward_and_ct_result_functions_set_the_ct_grid(dij, weights):
    assert dij.compute_result_dose_grid(weights).ct_grid == CT_GRID
    assert dij.compute_result_ct_grid(weights).ct_grid == CT_GRID


def test_ct_quantity_is_the_resampled_stored_quantity(dij, weights):
    result = dij.compute_result(weights, grid="dose_grid")
    for key, entry in _components(result):
        expected = entry.resample_to_grid(CT_GRID)
        actual = _ct_quantity(result, key)
        assert same_grid(actual.values, CT_GRID)
        np.testing.assert_array_equal(_array(actual), _array(expected))


def test_ct_quantity_is_cached_and_does_not_replace_the_stored_quantity(dij, weights):
    result = dij.compute_result(weights, grid="dose_grid")
    stored = result.quantities["physical_dose"]
    image = stored.values
    beams = list(result.beam_quantities["physical_dose"])

    first = result.ct_quantity("physical_dose")
    assert result.ct_quantity("physical_dose") is first
    assert result.quantities["physical_dose"] is stored
    assert stored.values is image
    assert result.beam_quantities["physical_dose"] == beams
    assert all(a is b for a, b in zip(result.beam_quantities["physical_dose"], beams))
    assert result.ct_quantities == {}
    assert result.grid_mode == "dose_grid"
    assert result.ct_quantity("physical_dose", beam=1) is result.ct_quantity(
        "physical_dose", beam=1
    )
    assert result.ct_quantity("physical_dose", beam=1) is not result.ct_quantity(
        "physical_dose", beam=0
    )


def test_cache_does_not_affect_equality_or_the_dump(dij, weights):
    result = dij.compute_result(weights, grid="dose_grid")
    twin = result.model_copy()
    result.ct_quantity("physical_dose")
    assert result == twin
    assert result.fingerprint() == twin.fingerprint()
    assert set(result.model_dump()["quantities"]) == {"physical_dose"}


def test_cache_follows_replaced_quantities(dij, weights):
    result = dij.compute_result(weights, grid="dose_grid")
    before = result.ct_quantity("physical_dose")
    replacement = result.physical_dose.values + 1.0
    result.add_quantity(physical_dose=replacement)
    after = result.ct_quantity("physical_dose")
    assert after is not before
    np.testing.assert_allclose(_array(after), _array(before) + 1.0, rtol=1e-5, atol=1e-5)


def test_replacing_a_quantity_drops_its_ct_copy(dij, weights):
    result = dij.compute_result(weights, grid="both")
    name = next(iter(result.beam_quantities))
    for other in set(result.beam_quantities) - {name}:
        del result.beam_quantities[other], result.ct_beam_quantities[other]

    result.add_beam_quantity(name, result.beam_quantities[name][:1])

    assert len(result.beam_quantities[name]) == 1
    assert name not in result.ct_beam_quantities


def test_rejected_replacement_keeps_the_ct_copy(dij, weights):
    result = dij.compute_result(weights, grid="both")
    stored, copy_ = result.quantities["physical_dose"], result.ct_quantities["physical_dose"]

    with pytest.raises(ValueError, match="share one grid"):
        result.add_quantity("physical_dose", copy_)

    assert result.quantities["physical_dose"] is stored
    assert result.ct_quantities["physical_dose"] is copy_


def test_cache_is_bounded(dij, weights, monkeypatch):
    result = dij.compute_result(weights, grid="dose_grid")
    nbytes = CT_GRID.num_voxels * 4
    monkeypatch.setattr(PlanResult, "ct_cache_bytes", int(1.5 * nbytes))
    first = result.ct_quantity("physical_dose", beam=0)
    result.ct_quantity("physical_dose", beam=1)
    assert len(result._ct_cache) == 1
    assert result.ct_quantity("physical_dose", beam=0) is not first
    np.testing.assert_array_equal(
        _array(result.ct_quantity("physical_dose", beam=0)), _array(first)
    )


def test_ct_quantity_for_a_result_on_the_ct_grid_returns_the_stored_one(dij, weights):
    result = dij.compute_result(weights, grid="ct_grid")
    assert result.ct_quantity("physical_dose") is result.quantities["physical_dose"]
    assert result._ct_cache == {}


def test_ct_quantity_errors(dij, weights):
    result = dij.compute_result(weights, grid="dose_grid")
    with pytest.raises(KeyError):
        result.ct_quantity("let")
    with pytest.raises(IndexError):
        result.ct_quantity("physical_dose", beam=2)
    with pytest.raises(ValueError, match="either"):
        result.ct_quantity("physical_dose", beam=0, scenario=0)
    assert result.ct_quantity("physical_dose", beam=-1) is result.ct_quantity(
        "physical_dose", beam=1
    )


def test_per_scenario_results(weights):
    dij = make_dij(num_scenarios=3)
    stored = dij.compute_result(weights, scenarios=[0, 2], grid="dose_grid")
    both = dij.compute_result(weights, scenarios=[0, 2], grid="both")
    reference = dij.compute_result_ct_grid(weights, scenarios=[0, 2])

    assert stored.scenario_quantities["physical_dose"][1] is None
    assert stored.ct_quantity("physical_dose", scenario=1) is None
    assert both.ct_quantity("physical_dose", scenario=1) is None
    for index in (0, 2):
        on_demand = stored.ct_quantity("physical_dose", scenario=index)
        np.testing.assert_array_equal(
            _array(on_demand), _array(reference.ct_quantity("physical_dose", scenario=index))
        )
        np.testing.assert_array_equal(
            _array(both.ct_quantity("physical_dose", scenario=index)), _array(on_demand)
        )
    assert stored.scenario_labels == reference.scenario_labels
    assert both.ct_scenario_quantities["physical_dose"][1] is None


def test_to_grid_defaults_to_the_ct_grid(dij, weights):
    result = dij.compute_result(weights, grid="dose_grid")
    on_ct = result.to_grid()
    assert result._ct_cache == {}

    assert same_grid(on_ct.grid, CT_GRID) and on_ct.is_on_ct_grid
    assert on_ct.ct_quantities == {}
    np.testing.assert_array_equal(
        _array(on_ct.physical_dose), _array(result.ct_quantity("physical_dose"))
    )
    assert same_grid(result.grid, DOSE_GRID)
    back = on_ct.to_grid(DOSE_GRID)
    assert same_grid(back.grid, DOSE_GRID)
    assert on_ct.to_grid() is not on_ct

    unknown = create_result(physical_dose=result.physical_dose.values)
    with pytest.raises(ValueError, match="CT grid"):
        unknown.to_grid()


def test_to_grid_uses_the_copies_of_both(dij, weights):
    result = dij.compute_result(weights, grid="both")
    on_ct = result.to_grid()
    assert on_ct.physical_dose.values is result.ct_quantities["physical_dose"].values


def test_results_without_a_known_ct_grid_count_as_on_the_ct_grid():
    image = sitk.GetImageFromArray(np.ones((3, 4, 5), dtype=np.float32))
    result = create_result(physical_dose=image)
    assert result.ct_grid is None and result.is_on_ct_grid
    assert result.grid_mode == "ct_grid"
    assert result.ct_quantity("physical_dose") is result.physical_dose
    assert result.grid == grid_of_image(image)


def test_grid_fields_are_no_quantities(dij, weights):
    result = dij.compute_result(weights, grid="both")
    assert result.stored_quantities == ["physical_dose"]
    assert "ct_grid" not in result.quantities and "ct_quantities" not in result.quantities
    assert "ct_grid" in PlanResult._static_keys()
    assert "ct_quantities" in PlanResult._static_keys()


def test_one_grid_is_enforced_for_the_stored_quantities(dij, weights):
    result = dij.compute_result(weights, grid="dose_grid")
    other = result.ct_quantity("physical_dose")
    with pytest.raises(ValueError):
        result.add_quantity(let=other)
    assert "let" not in result.quantities


def test_ct_copies_must_lie_on_the_ct_grid(dij, weights):
    result = dij.compute_result(weights, grid="dose_grid")
    with pytest.raises(ValueError, match="ct_grid"):
        PlanResult(quantities=result.quantities, ct_grid=CT_GRID, ct_quantities=result.quantities)
    on_ct = result.to_grid()
    with pytest.raises(ValueError, match="does not"):
        PlanResult(
            quantities=result.quantities,
            ct_grid=CT_GRID,
            ct_quantities={"let": on_ct.physical_dose},
        )


@pytest.mark.parametrize("mode", ["dose_grid", "both", "ct_grid"])
def test_pickle_round_trip(dij, weights, mode):
    result = dij.compute_result(weights, grid=mode)
    result.ct_quantity("physical_dose")
    loaded = pickle.loads(pickle.dumps(result))

    assert loaded == result
    assert loaded.grid_mode == mode
    assert loaded.ct_grid == result.ct_grid
    assert loaded._ct_cache == {}
    np.testing.assert_array_equal(
        _array(loaded.ct_quantity("physical_dose")), _array(result.ct_quantity("physical_dose"))
    )


@pytest.mark.parametrize("mode", ["dose_grid", "both"])
def test_deepcopy_does_not_copy_the_cache(dij, weights, mode):
    result = dij.compute_result(weights, grid=mode)
    cached = result.ct_quantity("physical_dose")
    duplicate = copy.deepcopy(result)
    assert duplicate == result
    assert duplicate._ct_cache == {}
    assert duplicate.ct_quantity("physical_dose") is not cached
    assert result.ct_quantity("physical_dose") is cached


def test_model_copy_shares_the_images_but_not_the_containers(dij, weights):
    result = dij.compute_result(weights, grid="both")
    duplicate = result.model_copy()
    assert duplicate.quantities is not result.quantities
    assert duplicate.ct_quantities is not result.ct_quantities
    assert duplicate.ct_beam_quantities is not result.ct_beam_quantities
    assert duplicate.physical_dose is result.physical_dose
    duplicate.ct_quantities.clear()
    assert result.ct_quantities


@pytest.mark.parametrize("mode", ["dose_grid", "both", "ct_grid"])
def test_model_dump_round_trip(dij, weights, mode):
    result = dij.compute_result(weights, grid=mode)
    loaded = PlanResult.model_validate(result.model_dump())
    assert loaded == result
    assert loaded.grid_mode == mode
    assert loaded.ct_grid == CT_GRID


@pytest.mark.parametrize("mode", ["dose_grid", "both", "ct_grid"])
@pytest.mark.parametrize("suffix", [".h5", ".pkl"])
def test_workspace_file_round_trip(dij, weights, mode, suffix, tmp_path):
    result = dij.compute_result(weights, grid=mode)
    path = tmp_path / f"result{suffix}"
    save_data(file_name=path, result=result)
    loaded = load_data(path)["result"]

    assert loaded.grid_mode == mode
    assert loaded.ct_grid == CT_GRID
    assert same_grid(loaded.grid, result.grid)
    np.testing.assert_array_equal(_array(loaded.physical_dose), _array(result.physical_dose))
    np.testing.assert_array_equal(
        _array(loaded.ct_quantity("physical_dose")), _array(result.ct_quantity("physical_dose"))
    )
    assert len(loaded.beam_quantities["physical_dose"]) == 2


def test_results_saved_before_the_grid_fields_still_load(dij, weights):
    result = dij.compute_result(weights, grid="ct_grid")
    state = result.__getstate__()
    for name in ("ct_grid", "ct_quantities", "ct_beam_quantities", "ct_scenario_quantities"):
        state["__dict__"].pop(name, None)
    legacy = PlanResult.__new__(PlanResult)
    legacy.__setstate__(state)
    assert legacy.ct_grid is None and legacy.ct_quantities == {}
    assert legacy.is_on_ct_grid
    assert legacy.ct_quantity("physical_dose") is legacy.physical_dose


def test_matrad_export_leaves_the_grid_fields_out(dij, weights):
    result = dij.compute_result(weights, grid="both")
    exported = result.to_matrad(context="mat-file")
    assert not any(key.lower().startswith("ct") for key in exported)
    assert "physicalDose" in exported


def test_matrad_export_resamples_onto_the_ct_grid(dij, weights):
    result = dij.compute_result(weights, grid="dose_grid")
    exported = result.to_matrad(context="mat-file")
    assert exported["physicalDose"].shape == (16, 18, 12)
    reference = result.ct_quantity("physical_dose")
    np.testing.assert_array_equal(
        np.transpose(exported["physicalDose"], (2, 0, 1)),
        _array(reference),
    )

    explicit = result.to_matrad(context="mat-file", grid=DOSE_GRID)
    assert explicit["physicalDose"].size == DOSE_GRID.num_voxels


def test_matrad_export_does_not_resample_the_scenarios(weights, monkeypatch):
    dij = make_dij(num_scenarios=3)
    result = dij.compute_result(weights, scenarios=[0, 2], grid="dose_grid")
    nominal = result.model_copy(update={"scenario_quantities": {}, "scenario_labels": None})
    num_exported = len(result.quantities) + sum(len(v) for v in result.beam_quantities.values())
    assert result.scenario_quantities
    expected = nominal.to_matrad(context="mat-file")

    resampled = []
    real = QuantityDistribution.resample_to_grid

    def spy(self, *args, **kwargs):
        resampled.append(self)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(QuantityDistribution, "resample_to_grid", spy)
    exported = result.to_matrad(context="mat-file")

    assert len(resampled) == num_exported
    assert exported.keys() == expected.keys()
    np.testing.assert_array_equal(exported["physicalDose"], expected["physicalDose"])
    assert result.scenario_quantities and result.scenario_labels is not None
