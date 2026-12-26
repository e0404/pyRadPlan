"""The nominal masks of 4D structures are temporary images, which array views do not keep alive."""

from types import SimpleNamespace

import numpy as np
import pytest
import SimpleITK as sitk

from pyRadPlan.analysis import DVH
from pyRadPlan.app._session_editors import SessionEditorsMixin
from pyRadPlan.app._views import ViewCache
from pyRadPlan.core import grid_of_image
from pyRadPlan.cst import create_voi, validate_cst
from pyRadPlan.ct import CT
from pyRadPlan.result import PlanResult

SHAPE = (60, 120, 120)  # large enough for its memory to be given back when an image is dropped


@pytest.fixture(scope="module")
def case():
    phases = [sitk.GetImageFromArray(np.zeros(SHAPE, dtype=np.float32)) for _ in range(2)]
    ct = CT(cube_hu=sitk.JoinSeries(phases))
    mask = np.zeros((2, *SHAPE), dtype=np.uint8)
    mask[0, 20:40, 30:60, 40:80] = 1
    mask[1, 10:20] = 1
    voi = create_voi(name="A", voi_type="TARGET", mask=mask, ct_image=ct)
    return ct, validate_cst([voi], ct=ct), mask


def test_dose_grid_mask_of_a_4d_structure(case):
    ct, cst, mask = case
    dose = sitk.GetImageFromArray(np.ones(tuple(n // 2 for n in SHAPE), dtype=np.float32))
    dose.SetSpacing((2.0, 2.0, 2.0))
    result = PlanResult(physical_dose=dose, ct_grid=grid_of_image(ct.cube_hu[:, :, :, 0]))
    views = ViewCache({"ct": ct, "cst": cst, "results": result}.get)
    np.testing.assert_array_equal(
        views.stored_mask_array("physical_dose", 0), mask[0, ::2, ::2, ::2]
    )


def test_voxel_count_of_a_4d_structure(case):
    _, cst, mask = case
    editor = SimpleNamespace(_voxel_counts={})
    assert SessionEditorsMixin._num_voxels(editor, 0, cst.vois[0]) == mask[0].sum()


def test_dvh_with_a_temporary_mask_image(case):
    _, cst, mask = case
    dose = np.arange(mask[0].size, dtype=np.float64).reshape(SHAPE)
    dvh = DVH.compute(dose, cst.vois[0].mask[:, :, :, 0])
    np.testing.assert_array_equal(dvh.cum_volume, DVH.compute(dose, mask[0]).cum_volume)
