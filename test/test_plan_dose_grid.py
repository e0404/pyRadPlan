"""The dose grid of a plan taken from an imported dose."""

import numpy as np
import pytest
import SimpleITK as sitk

from pyRadPlan.core import Grid, grid_of_image
from pyRadPlan.cst import validate_cst, validate_voi
from pyRadPlan.ct import validate_ct
from pyRadPlan.io import load_data, save_data
from pyRadPlan.optimization.objectives import SquaredDeviation
from pyRadPlan.plan import (
    PhotonPlan,
    PlanDoseGrid,
    dose_grid_coverage,
    dose_grid_resolution,
    is_full_grid,
    plan_dose_grid,
    set_plan_dose_grid,
    validate_pln,
)

CT_SIZE = (20, 18, 16)  # (x, y, z)
CT_ORIGIN = (-30.0, -27.0, -24.0)


@pytest.fixture(scope="module")
def ct():
    image = sitk.Image(list(CT_SIZE), sitk.sitkFloat32)
    image.SetSpacing((3.0, 3.0, 3.0))
    image.SetOrigin(CT_ORIGIN)
    return validate_ct(cube_hu=image)


def _box(ct, x, y, z):
    mask = np.zeros(CT_SIZE[::-1], dtype=np.uint8)
    mask[z[0] : z[1], y[0] : y[1], x[0] : x[1]] = 1
    return mask


def _cst(ct, target_objectives=True, oar_objectives=False, body_objectives=False):
    objective = [SquaredDeviation(priority=100.0, d_ref=60.0)]
    vois = [
        validate_voi(
            name="PTV",
            voi_type="TARGET",
            mask=_box(ct, (8, 12), (7, 11), (6, 10)),
            ct_image=ct,
            objectives=objective if target_objectives else [],
        ),
        validate_voi(
            name="Rectum",
            voi_type="OAR",
            mask=_box(ct, (6, 14), (11, 16), (4, 12)),
            ct_image=ct,
            objectives=objective if oar_objectives else [],
        ),
        validate_voi(
            name="Body",
            voi_type="EXTERNAL",
            mask=_box(ct, (1, 19), (1, 17), (1, 15)),
            ct_image=ct,
            objectives=objective if body_objectives else [],
        ),
    ]
    return validate_cst(vois, ct)


def _dose(size, spacing, origin, direction=None):
    image = sitk.Image(list(size), sitk.sitkFloat32)
    image.SetSpacing(spacing)
    image.SetOrigin(origin)
    if direction is not None:
        image.SetDirection(direction)
    return image


#: Voxel centers from (-28.5, -25.5, -22.5) in steps of 3: the dose box around the target.
COVERING = ((6, 6, 6), (4.0, 4.0, 4.0), (-12.0, -12.0, -12.0))


def test_a_dose_grid_that_covers_the_structures_is_taken_whole(ct):
    cst = _cst(ct)
    dose = _dose(*COVERING)
    choice = plan_dose_grid(dose, ct, cst)

    assert isinstance(choice, PlanDoseGrid) and choice.kind == "grid"
    assert isinstance(choice.dose_grid, Grid) and choice.dose_grid == grid_of_image(dose)
    assert choice.resolution == {"x": 4.0, "y": 4.0, "z": 4.0}
    assert any("grid of the imported dose" in note for note in choice.notes)
    assert not any("Beware" in note for note in choice.notes)


def test_the_body_without_objectives_only_adds_a_note(ct):
    cst = _cst(ct)
    coverage = dose_grid_coverage(_dose(*COVERING), ct, cst)
    assert coverage.aligned and coverage.within_ct and coverage.uncovered == []
    assert coverage.body_uncovered == ["Body"]

    choice = plan_dose_grid(_dose(*COVERING), ct, cst)
    assert choice.kind == "grid"
    assert any("Body" in note and "not calculated" in note for note in choice.notes)


def test_the_body_can_be_required(ct):
    choice = plan_dose_grid(_dose(*COVERING), ct, _cst(ct), require_body=True)
    assert choice.kind == "resolution"
    assert any("Body" in note for note in choice.notes)


def test_a_body_with_objectives_must_be_covered(ct):
    cst = _cst(ct, body_objectives=True)
    choice = plan_dose_grid(_dose(*COVERING), ct, cst)
    assert choice.kind == "resolution"
    assert any("Body" in note for note in choice.notes)


def test_a_cropped_dose_falls_back_to_its_resolution_with_a_note(ct):
    cst = _cst(ct, oar_objectives=True)
    choice = plan_dose_grid(_dose(*COVERING), ct, cst)

    assert choice.kind == "resolution"
    assert choice.dose_grid == {"resolution": {"x": 4.0, "y": 4.0, "z": 4.0}}
    (note,) = choice.notes
    assert "Rectum" in note and "voxel size (4 x 4 x 4 mm)" in note
    assert "does not lie on the voxels" in note


def test_a_dose_beyond_the_ct_falls_back_to_its_resolution(ct):
    dose = _dose((12, 12, 12), (4.0, 4.0, 4.0), (-40.0, -30.0, -26.0))
    coverage = dose_grid_coverage(dose, ct, _cst(ct))
    assert not coverage.within_ct
    choice = plan_dose_grid(dose, ct, _cst(ct))
    assert choice.kind == "resolution"
    assert "reaches beyond the CT" in choice.notes[0]


def test_a_rotated_dose_falls_back_to_its_resolution(ct):
    dose = _dose(*COVERING, direction=(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    assert not dose_grid_coverage(dose, ct, _cst(ct)).aligned
    choice = plan_dose_grid(dose, ct, _cst(ct))
    assert choice.kind == "resolution" and "rotated against the CT" in choice.notes[0]
    with pytest.raises(ValueError, match="rotated against the CT"):
        plan_dose_grid(dose, ct, _cst(ct), mode="grid")


def test_without_structures_nothing_is_checked(ct):
    assert plan_dose_grid(_dose(*COVERING), ct).kind == "grid"


def test_the_modes(ct):
    cst = _cst(ct, oar_objectives=True)
    forced = plan_dose_grid(_dose(*COVERING), ct, cst, mode="grid")
    assert forced.kind == "grid" and any(
        "Beware" in note and "Rectum" in note for note in forced.notes
    )

    resolution = plan_dose_grid(_dose(*COVERING), ct, _cst(ct), mode="resolution")
    assert resolution.kind == "resolution"
    assert resolution.dose_grid == {"resolution": {"x": 4.0, "y": 4.0, "z": 4.0}}

    with pytest.raises(ValueError, match="mode must be one of"):
        plan_dose_grid(_dose(*COVERING), ct, cst, mode="crop")


def test_a_grid_can_be_given_instead_of_an_image(ct):
    grid = grid_of_image(_dose(*COVERING))
    assert plan_dose_grid(grid, ct, _cst(ct)).dose_grid == grid


def test_full_grids_and_resolutions():
    grid = grid_of_image(_dose(*COVERING))
    assert is_full_grid(grid)
    assert is_full_grid(grid.model_dump())
    assert not is_full_grid({"resolution": {"x": 4.0, "y": 4.0, "z": 4.0}})
    assert not is_full_grid(None) and not is_full_grid([4.0, 4.0, 4.0])

    assert dose_grid_resolution(grid) == [4.0, 4.0, 4.0]
    assert dose_grid_resolution({"resolution": {"x": 5, "y": 6, "z": 7}}) == [5.0, 6.0, 7.0]
    assert dose_grid_resolution(None) is None
    assert dose_grid_resolution({"resolution": 5.0}) is None


# --------------------------------------------------------------------------
# The plan
# --------------------------------------------------------------------------


@pytest.fixture
def pln():
    return validate_pln(
        {
            "radiation_mode": "photons",
            "machine": "Generic",
            "bio_model": "none",
            "num_of_fractions": 30,
            "prop_stf": {"gantry_angles": [0.0, 120.0], "couch_angles": [0.0, 0.0]},
            "prop_dose_calc": {"dose_grid": {"resolution": {"x": 6.0, "y": 6.0, "z": 6.0}}},
        }
    )


def test_setting_the_dose_grid_makes_a_new_plan(pln, ct):
    choice = plan_dose_grid(_dose(*COVERING), ct, _cst(ct))
    adopted = set_plan_dose_grid(pln, choice)

    assert isinstance(adopted, PhotonPlan) and adopted is not pln
    assert adopted.prop_dose_calc["dose_grid"] == choice.grid
    assert pln.prop_dose_calc["dose_grid"] == {"resolution": {"x": 6.0, "y": 6.0, "z": 6.0}}
    assert adopted.prop_stf == pln.prop_stf and adopted.machine == pln.machine
    assert adopted != pln


def test_setting_only_the_resolution(pln, ct):
    choice = plan_dose_grid(_dose(*COVERING), ct, _cst(ct), mode="resolution")
    adopted = set_plan_dose_grid(pln, choice)
    assert adopted.prop_dose_calc["dose_grid"] == {"resolution": {"x": 4.0, "y": 4.0, "z": 4.0}}


def test_the_other_dose_calculation_properties_stay(pln, ct):
    pln.prop_dose_calc["dosimetric_lateral_cutoff"] = 0.99
    adopted = set_plan_dose_grid(pln, plan_dose_grid(_dose(*COVERING), ct))
    assert adopted.prop_dose_calc["dosimetric_lateral_cutoff"] == 0.99


@pytest.mark.parametrize("extension", [".pkl", ".h5", ".mat"])
def test_the_grid_survives_saving_the_plan(pln, ct, tmp_path, extension):
    dose = _dose(*COVERING)
    adopted = set_plan_dose_grid(pln, plan_dose_grid(dose, ct, _cst(ct)))
    path = tmp_path / f"plan{extension}"
    save_data(file_name=str(path), pln=adopted)
    loaded = load_data(str(path))["pln"].prop_dose_calc["dose_grid"]

    assert is_full_grid(loaded)
    grid = Grid.model_validate(loaded)
    assert grid == grid_of_image(dose)


def test_matrad_export_of_a_plan_with_an_adopted_grid(pln, ct):
    adopted = set_plan_dose_grid(pln, plan_dose_grid(_dose(*COVERING), ct, _cst(ct)))
    dose_grid = adopted.to_matrad()["propDoseCalc"]["doseGrid"]
    assert [float(dose_grid["resolution"][axis]) for axis in "xyz"] == [4.0, 4.0, 4.0]
