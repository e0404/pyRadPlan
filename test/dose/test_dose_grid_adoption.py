"""A recalculation on the dose grid of a plan taken from an imported dose."""

import numpy as np
import SimpleITK as sitk

from pyRadPlan.core import grid_of_image
from pyRadPlan.dose.engines import get_engine
from pyRadPlan.plan import plan_dose_grid, set_plan_dose_grid


def _imported_dose():
    """A dose cube of a planning system: coarser than the CT, offset and covering all of it."""
    image = sitk.Image([19, 38, 18], sitk.sitkFloat32)
    image.SetSpacing((5.0, 5.0, 5.0))
    image.SetOrigin((-52.0, -92.0, -42.0))
    return image


def test_a_recalculation_lands_on_the_voxels_of_the_imported_dose(test_data_photons):
    pln, ct, cst, stf, _, _ = test_data_photons
    dose = _imported_dose()

    choice = plan_dose_grid(dose, ct, cst)
    assert choice.kind == "grid"
    dij = get_engine(set_plan_dose_grid(pln, choice)).calc_dose_influence(ct, cst, stf)

    expected = grid_of_image(dose)
    assert dij.dose_grid == expected
    assert tuple(dij.dose_grid.dimensions) == (19, 38, 18)
    assert dij.physical_dose[0].shape[0] == 19 * 38 * 18

    forward = get_engine(set_plan_dose_grid(pln, choice)).calc_dose_forward(
        ct, cst, stf, np.ones(stf.total_number_of_bixels)
    )
    on_grid = forward["physical_dose"].values
    assert on_grid.GetSize() == dose.GetSize()
    assert np.allclose(on_grid.GetOrigin(), dose.GetOrigin())
    assert np.allclose(on_grid.GetSpacing(), dose.GetSpacing())


def test_a_cropped_dose_calculates_on_its_resolution_only(test_data_photons):
    pln, ct, cst, stf, _, _ = test_data_photons
    cropped = sitk.Image([8, 8, 8], sitk.sitkFloat32)
    cropped.SetSpacing((5.0, 5.0, 5.0))
    cropped.SetOrigin((-22.0, -22.0, -22.0))

    choice = plan_dose_grid(cropped, ct, cst)
    assert choice.kind == "resolution" and choice.notes

    dij = get_engine(set_plan_dose_grid(pln, choice)).calc_dose_influence(ct, cst, stf)
    ct_grid = grid_of_image(ct.cube_hu)
    assert dij.dose_grid == ct_grid.resample({"x": 5.0, "y": 5.0, "z": 5.0})
    assert dij.dose_grid != grid_of_image(cropped)
