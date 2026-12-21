"""The structures on the dose grid that a Dij keeps (``Dij.dose_grid_structures``)."""

import pickle

import array_api_strict
import numpy as np
import pytest
import scipy.sparse as sp
import SimpleITK as sitk

from pyRadPlan.core import Grid
from pyRadPlan.cst import StructureSet, StructuresOnGrid, create_voi
from pyRadPlan.ct import CT
from pyRadPlan.dij import Dij, compose_beam_dijs, validate_dij
from pyRadPlan.io.matlab import _matfile
from pyRadPlan.scenarios import CTPhaseUncertainty, ScenarioSet, SetupUncertainty

SHAPE = (6, 8, 10)  # z, y, x
NUM_BIXELS = 4


@pytest.fixture(scope="module")
def structures() -> tuple[StructureSet, Grid]:
    cube = sitk.GetImageFromArray(np.zeros(SHAPE, dtype=np.float32))
    cube.SetSpacing((2.0, 2.0, 2.0))
    ct = CT(cube_hu=cube)
    masks = []
    for z0 in (0, 3):
        mask = np.zeros(SHAPE, dtype=np.uint8)
        mask[z0 : z0 + 3, 1:6, 2:8] = 1
        masks.append(mask)
    objective = {"name": "Squared Deviation", "d_ref": 60.0}
    vois = [
        create_voi(name=name, voi_type=kind, mask=mask, ct_image=ct, objectives=[objective])
        for name, kind, mask in zip(("PTV", "OAR"), ("TARGET", "OAR"), masks)
    ]
    cst = StructureSet(vois=vois, ct_image=ct)
    return cst, Grid.from_sitk_image(cube).resample({"x": 4.0, "y": 4.0, "z": 4.0})


def _dij(structures, with_record: bool = True, scenarios=None) -> Dij:
    cst, dose_grid = structures
    num_scenarios = 1 if scenarios is None else len(scenarios)
    rng = np.random.default_rng(0)
    container = np.empty((num_scenarios,), dtype=object)
    for i in range(num_scenarios):
        container[i] = sp.csc_matrix(
            sp.random(dose_grid.num_voxels, NUM_BIXELS, density=0.5, random_state=rng)
        )
    return Dij(
        ct_grid=Grid.from_sitk_image(cst.ct_image.cube_hu),
        dose_grid=dose_grid,
        physical_dose=container,
        num_of_beams=1,
        bixel_num=np.arange(NUM_BIXELS),
        ray_num=np.arange(NUM_BIXELS),
        beam_num=np.zeros(NUM_BIXELS, dtype=int),
        scenarios=scenarios,
        dose_grid_structures=(
            StructuresOnGrid.from_structure_set(cst, dose_grid) if with_record else None
        ),
    )


def test_a_dij_has_no_structures_unless_they_are_given(structures):
    assert _dij(structures, with_record=False).dose_grid_structures is None
    assert isinstance(_dij(structures).dose_grid_structures, StructuresOnGrid)


def test_the_structures_take_part_in_comparing_dijs(structures):
    dij, same, without = _dij(structures), _dij(structures), _dij(structures, with_record=False)

    assert dij == same
    assert dij != without
    assert dij.fingerprint() == same.fingerprint() != without.fingerprint()


def test_the_structures_survive_pickling(structures):
    dij = _dij(structures)

    restored = pickle.loads(pickle.dumps(dij))

    assert restored.dose_grid_structures == dij.dose_grid_structures
    assert restored.dose_grid_structures.valid_vois(structures[0]) == [True, True]


def test_the_structures_survive_a_dump_and_a_validation(structures):
    dij = _dij(structures)

    restored = validate_dij(dij.model_dump())

    assert restored.dose_grid_structures == dij.dose_grid_structures


def test_the_structures_are_not_exported_to_matrad(structures, tmp_path):
    dij = _dij(structures)

    exported = dij.to_matrad()
    assert not [key for key in exported if "structures" in key.lower()]

    path = tmp_path / "dij.mat"
    _matfile.save(path, {"dij": exported})
    loaded = validate_dij(_matfile.load(path)["dij"])
    assert loaded.dose_grid_structures is None
    assert loaded.total_num_of_bixels == NUM_BIXELS


def test_a_dij_without_structures_exports_and_composes(structures):
    dij = _dij(structures, with_record=False)

    assert "doseGridStructures" not in dij.to_matrad()
    assert compose_beam_dijs([dij, dij]).dose_grid_structures is None


def test_composed_and_converted_dijs_keep_the_structures(structures):
    dij = _dij(structures)

    assert compose_beam_dijs([dij, dij]).dose_grid_structures == dij.dose_grid_structures
    assert dij.to_namespace(array_api_strict).dose_grid_structures is dij.dose_grid_structures
    assert dij.share_scenario_structure().dose_grid_structures is dij.dose_grid_structures


def test_extended_scenarios_keep_the_structures(structures):
    dimensions = [CTPhaseUncertainty(), SetupUncertainty()]
    first = ScenarioSet.from_points(dimensions, {"setup": np.zeros((1, 3))})
    second = ScenarioSet.from_points(dimensions, {"setup": np.array([[2.0, 0.0, 0.0]])})
    dij, other = _dij(structures, scenarios=first), _dij(structures, scenarios=second)

    extended = dij.extend_scenarios(other)

    assert extended.num_of_scenarios == 2
    assert extended.dose_grid_structures == dij.dose_grid_structures
