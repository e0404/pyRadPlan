"""The optimization takes the structures on the dose grid from the Dij where they are valid."""

import numpy as np
import pytest
import scipy.sparse as sp
import SimpleITK as sitk

from pyRadPlan.core import Grid, same_grid
from pyRadPlan.cst import StructureSet, StructuresOnGrid, create_voi, recreate_voi
from pyRadPlan.ct import CT
from pyRadPlan.dij import Dij
from pyRadPlan.optimization.objectives import SquaredMimicking
from pyRadPlan.optimization.problems import NonLinearFluencePlanningProblem

SHAPE = (14, 16, 18)  # z, y, x
NUM_BIXELS = 12


def _blob(center, radius) -> np.ndarray:
    z, y, x = np.ogrid[: SHAPE[0], : SHAPE[1], : SHAPE[2]]
    inside = (z - center[0]) ** 2 + (y - center[1]) ** 2 + (x - center[2]) ** 2 < radius**2
    return inside.astype(np.uint8)


def _structure_set(mimicking: bool = False) -> StructureSet:
    cube = sitk.GetImageFromArray(np.zeros(SHAPE, dtype=np.float32))
    cube.SetSpacing((2.0, 2.0, 3.0))
    cube.SetOrigin((-5.0, 4.0, 1.0))
    ct = CT(cube_hu=cube)

    target_objective = {"name": "Squared Deviation", "d_ref": 60.0}
    if mimicking:
        reference = sitk.GetImageFromArray(
            np.random.default_rng(3).uniform(40.0, 60.0, SHAPE).astype(np.float32)
        )
        reference.CopyInformation(cube)
        target_objective = SquaredMimicking(d_ref=reference)

    def voi(name, voi_type, center, radius, priority, objective, **kwargs):
        return create_voi(
            name=name,
            voi_type=voi_type,
            mask=_blob(center, radius),
            ct_image=ct,
            overlap_priority=priority,
            objectives=[objective],
            **kwargs,
        )

    return StructureSet(
        ct_image=ct,
        vois=[
            voi("PTV", "TARGET", (7, 8, 9), 4, 1, target_objective),
            voi("OAR", "OAR", (7, 8, 13), 5, 2, {"name": "Squared Overdosing", "d_max": 20.0}),
            voi("BODY", "OAR", (7, 8, 9), 9, 3, {"name": "Squared Overdosing", "d_max": 30.0}),
        ],
    )


def _dij(cst: StructureSet, with_record: bool = True) -> Dij:
    grid = Grid.from_sitk_image(cst.ct_image.cube_hu)
    dose_grid = grid.resample({"x": 5.0, "y": 5.0, "z": 5.0})
    matrix = sp.random(dose_grid.num_voxels, NUM_BIXELS, density=0.4, random_state=0)
    return Dij(
        ct_grid=grid,
        dose_grid=dose_grid,
        physical_dose=sp.csc_matrix(matrix),
        num_of_beams=2,
        bixel_num=np.arange(NUM_BIXELS),
        ray_num=np.arange(NUM_BIXELS),
        beam_num=np.repeat([0, 1], NUM_BIXELS // 2),
        dose_grid_structures=(
            StructuresOnGrid.from_structure_set(cst, dose_grid) if with_record else None
        ),
    )


@pytest.fixture
def case(small_proton_case):
    """Structures, a Dij with and one without the record, and the plan and steering."""
    pln, _, _, stf, _ = small_proton_case
    pln.prop_opt = {"solver": "scipy", "display": False, "max_iter": 5}
    cst = _structure_set()
    return pln, stf, cst, _dij(cst), _dij(cst, with_record=False)


def _solve(pln, stf, cst, dij, **properties):
    problem = NonLinearFluencePlanningProblem(pln)
    for name, value in properties.items():
        setattr(problem, name, value)
    x, _ = problem.solve(cst.ct_image, cst, stf, dij)
    return x, problem


def _counting_resampling(monkeypatch) -> list[str]:
    resampled = []
    original = StructureSet._voi_on_ct
    monkeypatch.setattr(
        StructureSet,
        "_voi_on_ct",
        staticmethod(lambda voi, new_ct: resampled.append(voi.name) or original(voi, new_ct)),
    )
    return resampled


def _masks(problem) -> list[np.ndarray]:
    return [mask for mask, _ in problem._objective_list]


def test_optimization_gives_the_same_with_and_without_the_record(case):
    pln, stf, cst, dij, dij_without = case

    x, problem = _solve(pln, stf, cst, dij)
    x_without, problem_without = _solve(pln, stf, cst, dij_without)

    assert problem._cst == problem_without._cst
    assert problem._ct == problem_without._ct
    for mask, mask_without in zip(_masks(problem), _masks(problem_without)):
        np.testing.assert_array_equal(mask, mask_without)
    np.testing.assert_array_equal(x, x_without)
    assert x.any()


def test_optimization_with_a_mimicking_reference_image_is_unchanged(small_proton_case):
    pln, _, _, stf, _ = small_proton_case
    pln.prop_opt = {"solver": "scipy", "display": False, "max_iter": 5}
    cst = _structure_set(mimicking=True)
    dij, dij_without = _dij(cst), _dij(cst, with_record=False)

    x, problem = _solve(pln, stf, cst, dij)
    x_without, problem_without = _solve(pln, stf, cst, dij_without)

    cached = problem._objective_list[0][1][0]._resampled_image_reference_cache["d_ref"]
    cached_without = problem_without._objective_list[0][1][0]._resampled_image_reference_cache[
        "d_ref"
    ]
    assert cached.shape == (int(problem._cst.vois[0].indices_numpy.size),)
    np.testing.assert_array_equal(cached, cached_without)
    np.testing.assert_array_equal(x, x_without)


def test_valid_structures_are_not_resampled(case, monkeypatch):
    pln, stf, cst, dij, dij_without = case
    resampled = _counting_resampling(monkeypatch)

    _solve(pln, stf, cst, dij_without)
    assert sorted(resampled) == ["BODY", "OAR", "PTV"]

    resampled.clear()
    _solve(pln, stf, cst, dij)
    assert resampled == []


def test_changed_objectives_keep_the_structures_valid(case, monkeypatch):
    pln, stf, cst, dij, _ = case
    changed = cst
    for name in ("PTV", "OAR", "BODY"):
        objective = {"name": "Squared Deviation", "d_ref": 12.0, "penalty": 7.0}
        vois = [
            recreate_voi(v, objectives=[objective]) if v.name == name else v for v in changed.vois
        ]
        changed = changed.model_copy(update={"vois": vois})
    resampled = _counting_resampling(monkeypatch)

    x, problem = _solve(pln, stf, changed, dij)

    assert resampled == []
    x_without, _ = _solve(pln, stf, changed, _dij(changed, with_record=False))
    np.testing.assert_array_equal(x, x_without)
    assert problem._cst.vois[0].objectives == changed.vois[0].objectives


def test_changed_structure_is_recomputed_with_those_it_cuts(case, monkeypatch):
    pln, stf, cst, dij, _ = case
    mask = sitk.GetArrayFromImage(cst.vois[1].mask)
    mask[3, 3, 3] = 1 - mask[3, 3, 3]
    vois = [recreate_voi(v, mask=mask) if v.name == "OAR" else v for v in cst.vois]
    changed = cst.model_copy(update={"vois": vois})
    resampled = _counting_resampling(monkeypatch)

    x, problem = _solve(pln, stf, changed, dij)

    assert sorted(resampled) == ["BODY", "OAR"]
    x_without, problem_without = _solve(pln, stf, changed, _dij(changed, with_record=False))
    assert problem._cst == problem_without._cst
    np.testing.assert_array_equal(x, x_without)


def test_record_without_overlap_priorities_is_not_used_with_them(case, monkeypatch):
    pln, stf, cst, dij, _ = case
    plain = dij.model_copy(
        update={
            "dose_grid_structures": StructuresOnGrid.from_structure_set(
                cst, dij.dose_grid, apply_overlap=False
            )
        }
    )
    resampled = _counting_resampling(monkeypatch)

    x, problem = _solve(pln, stf, cst, plain)

    assert sorted(resampled) == ["BODY", "OAR", "PTV"]
    x_without, _ = _solve(pln, stf, cst, _dij(cst, with_record=False))
    np.testing.assert_array_equal(x, x_without)


def test_optimization_without_overlap_priorities_ignores_the_record(case, monkeypatch):
    pln, stf, cst, dij, _ = case
    resampled = _counting_resampling(monkeypatch)

    x, problem = _solve(pln, stf, cst, dij, apply_overlap=False)

    assert sorted(resampled) == ["BODY", "OAR", "PTV"]
    expected = cst.resample_on_new_ct(cst.ct_image.resample_to_grid(dij.dose_grid))
    assert problem._cst == expected
    x_without, _ = _solve(pln, stf, cst, _dij(cst, with_record=False), apply_overlap=False)
    np.testing.assert_array_equal(x, x_without)


def test_record_of_another_grid_is_not_used(case, monkeypatch):
    pln, stf, cst, dij, _ = case
    other = Grid.from_sitk_image(cst.ct_image.cube_hu).resample({"x": 7.0, "y": 7.0, "z": 7.0})
    stale = dij.model_copy(
        update={"dose_grid_structures": StructuresOnGrid.from_structure_set(cst, other)}
    )
    resampled = _counting_resampling(monkeypatch)

    x, _ = _solve(pln, stf, cst, stale)

    assert sorted(resampled) == ["BODY", "OAR", "PTV"]
    np.testing.assert_array_equal(x, _solve(pln, stf, cst, _dij(cst, with_record=False))[0])


def test_optimization_leaves_the_dij_and_the_structures_alone(case):
    pln, stf, cst, dij, _ = case
    record = dij.dose_grid_structures
    before = (cst.fingerprint(), record.fingerprint(), dij.physical_dose.flat[0].data.sum())

    _solve(pln, stf, cst, dij)

    assert dij.dose_grid_structures is record
    assert (
        cst.fingerprint(),
        record.fingerprint(),
        dij.physical_dose.flat[0].data.sum(),
    ) == before


def test_optimization_without_a_record_still_works(small_proton_case):
    pln, ct, cst, stf, dij = small_proton_case
    pln.prop_opt = {"solver": "scipy", "display": False, "max_iter": 5}
    assert dij.dose_grid_structures is None

    x, _ = NonLinearFluencePlanningProblem(pln).solve(ct, cst, stf, dij)

    with_record = dij.model_copy(
        update={"dose_grid_structures": StructuresOnGrid.from_structure_set(cst, dij.dose_grid)}
    )
    x_with, _ = NonLinearFluencePlanningProblem(pln).solve(ct, cst, stf, with_record)
    assert x.any()
    np.testing.assert_array_equal(x, x_with)


@pytest.fixture
def optimized(case, set_result_grid):
    from pyRadPlan import fluence_optimization

    pln, stf, cst, dij, _ = case

    def run(mode, **kwargs):
        set_result_grid(mode)
        return fluence_optimization(cst.ct_image, cst, stf, dij, pln, **kwargs)

    return dij, run


@pytest.mark.parametrize("mode", ["dose_grid", "both", "ct_grid"])
def test_optimization_result_follows_the_result_grid_setting(optimized, mode):
    dij, run = optimized

    result = run(mode, scenarios=[0])

    assert result.grid_mode == mode
    assert result.ct_grid == dij.ct_grid
    stored = dij.dose_grid if mode != "ct_grid" else dij.ct_grid
    assert same_grid(result.grid, stored)
    assert same_grid(result.scenario.physical_dose[0].values, stored)
    assert same_grid(result.ct_quantity("physical_dose").values, dij.ct_grid)


def test_optimization_gives_the_same_fluence_and_dose_on_every_grid(optimized):
    _, run = optimized

    on_dose_grid, both, on_ct_grid = (run(mode) for mode in ("dose_grid", "both", "ct_grid"))

    np.testing.assert_array_equal(on_dose_grid.fluence, on_ct_grid.fluence)
    np.testing.assert_array_equal(both.fluence, on_ct_grid.fluence)
    expected = sitk.GetArrayFromImage(on_ct_grid.physical_dose.values)
    for result in (on_dose_grid, both):
        np.testing.assert_array_equal(
            sitk.GetArrayFromImage(result.ct_quantity("physical_dose").values), expected
        )
