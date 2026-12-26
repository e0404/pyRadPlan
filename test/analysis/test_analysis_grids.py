"""Analyses of quantities on the dose grid against structures on the CT grid."""

import numpy as np
import pytest
import SimpleITK as sitk

from pyRadPlan import load_tg119
from pyRadPlan.analysis import DVH, DVHCollection, QICollection, gamma_index
from pyRadPlan.analysis._grids import structures_and_quantity_on_grid
from pyRadPlan.core import same_grid
from pyRadPlan.result import QuantityDistribution


@pytest.fixture(scope="module")
def case():
    ct, cst = load_tg119()
    grid = ct.grid.resample({"x": 6.0, "y": 6.0, "z": 6.0})
    x, y, z = np.meshgrid(grid.x, grid.y, grid.z, indexing="ij")
    centre = np.asarray(ct.cube_hu.GetOrigin()) + 0.5 * np.asarray(ct.cube_hu.GetSize()) * (
        np.asarray(ct.cube_hu.GetSpacing())
    )
    r2 = (x - centre[0]) ** 2 + (y - centre[1]) ** 2 + (z - centre[2]) ** 2
    dose = sitk.GetImageFromArray(np.transpose(60.0 * np.exp(-r2 / (2 * 40.0**2)), (2, 1, 0)))
    dose.SetSpacing(tuple(grid.resolution_vector))
    dose.SetOrigin(tuple(grid.origin))
    return ct, cst, grid, dose


def _nearest_masks(cst, dose):
    """Full structures sampled by nearest neighbor at the voxel centres of the dose."""
    return {
        voi.name: sitk.Resample(voi.mask, dose, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
        for voi in cst.vois
    }


def test_structures_follow_the_dose_grid(case):
    _, cst, grid, dose = case

    on_dose, quantity = structures_and_quantity_on_grid(cst, dose)

    assert quantity is dose
    for voi in on_dose.vois:
        assert same_grid(voi.mask, dose)
    manual = _nearest_masks(cst, dose)
    for voi in on_dose.vois:
        np.testing.assert_array_equal(
            sitk.GetArrayFromImage(voi.mask), sitk.GetArrayFromImage(manual[voi.name])
        )


def test_the_overlap_cut_is_not_applied_to_the_analysis(case):
    _, cst, grid, dose = case
    full = structures_and_quantity_on_grid(cst, dose)[0]
    cut = cst.on_grid(grid, apply_overlap=True)
    counts = {
        voi.name: (
            int(sitk.GetArrayFromImage(voi.mask).sum()),
            int(sitk.GetArrayFromImage(cut_voi.mask).sum()),
        )
        for voi, cut_voi in zip(full.vois, cut.vois)
    }
    assert counts["BODY"][1] < counts["BODY"][0]


def test_ct_grid_resamples_the_quantity(case):
    ct, cst, _, dose = case

    same, quantity = structures_and_quantity_on_grid(cst, dose, grid="ct")

    assert same is cst
    expected = QuantityDistribution.model_validate({"values": dose}).resample_to_grid(ct.grid)
    assert isinstance(quantity, sitk.Image)
    assert same_grid(quantity, ct.cube_hu)
    np.testing.assert_allclose(
        sitk.GetArrayFromImage(quantity), sitk.GetArrayFromImage(expected.values), rtol=1e-6
    )

    _, distribution = structures_and_quantity_on_grid(
        cst, QuantityDistribution.model_validate({"values": dose}), grid="ct"
    )
    assert isinstance(distribution, QuantityDistribution)
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(distribution.values), sitk.GetArrayFromImage(expected.values)
    )


def test_quantities_on_the_ct_grid_and_arrays_are_left_alone(case):
    ct, cst, _, dose = case
    on_ct = QuantityDistribution.model_validate({"values": dose}).resample_to_grid(ct.grid).values
    array = sitk.GetArrayFromImage(on_ct)
    for grid in ("dose", "ct"):
        assert structures_and_quantity_on_grid(cst, on_ct, grid) == (cst, on_ct)
        same_cst, same_array = structures_and_quantity_on_grid(cst, array, grid)
        assert same_cst is cst and same_array is array


def test_unknown_grids_are_rejected(case):
    _, cst, _, dose = case
    with pytest.raises(ValueError, match="grid"):
        structures_and_quantity_on_grid(cst, dose, grid="both")
    with pytest.raises(ValueError, match="grid"):
        DVHCollection.from_structure_set(cst, dose, grid="dose_grid")


def test_dvh_on_the_dose_grid_uses_the_full_structures(case):
    _, cst, _, dose = case
    manual = _nearest_masks(cst, dose)

    collection = DVHCollection.from_structure_set(cst, dose)

    assert [dvh.name for dvh in collection.dvhs] == [voi.name for voi in cst.vois]
    for dvh in collection.dvhs:
        expected = DVH.compute(quantity=dose, mask=manual[dvh.name], name=dvh.name)
        np.testing.assert_array_equal(dvh.cumulative, expected.cumulative)
        np.testing.assert_array_equal(dvh.bin_edges, expected.bin_edges)


def test_dvh_on_the_ct_grid_equals_the_analysis_of_the_resampled_dose(case):
    ct, cst, _, dose = case
    on_ct = QuantityDistribution.model_validate({"values": dose}).resample_to_grid(ct.grid)

    collection = DVHCollection.from_structure_set(cst, dose, grid="ct")

    for voi, dvh in zip(cst.vois, collection.dvhs):
        expected = DVH.compute(quantity=on_ct, mask=voi.mask, name=voi.name)
        np.testing.assert_array_equal(dvh.cumulative, expected.cumulative)


def test_dvh_of_a_dose_on_the_ct_grid_is_unchanged(case):
    ct, cst, _, dose = case
    on_ct = QuantityDistribution.model_validate({"values": dose}).resample_to_grid(ct.grid)
    old = [DVH.compute(quantity=on_ct, mask=voi.mask, name=voi.name) for voi in cst.vois]
    for grid in ("dose", "ct"):
        collection = DVHCollection.from_structure_set(cst, on_ct, grid=grid)
        for dvh, expected in zip(collection.dvhs, old):
            np.testing.assert_array_equal(dvh.cumulative, expected.cumulative)


def _metrics(collection):
    return {
        name: {key: (qi.value if hasattr(qi, "value") else qi) for key, qi in qis.items()}
        for name, qis in ((s, collection[s]) for s in collection.structures)
    }


def test_qi_on_the_dose_grid_uses_the_full_structures(case):
    _, cst, _, dose = case
    manual = _nearest_masks(cst, dose)
    ref_doses = [10.0, 30.0]

    collection = QICollection.from_structure_set(cst, dose, ref_doses=ref_doses)
    expected = QICollection.from_masks(manual, dose, ref_doses=ref_doses)

    assert list(collection.structures) == [voi.name for voi in cst.vois]
    assert _metrics(collection) == _metrics(expected)
    assert collection["BODY"]["mean"].value > 0


def test_qi_on_the_ct_grid_equals_the_analysis_of_the_resampled_dose(case):
    ct, cst, _, dose = case
    on_ct = QuantityDistribution.model_validate({"values": dose}).resample_to_grid(ct.grid)
    ref_doses = [10.0, 30.0]

    collection = QICollection.from_structure_set(cst, dose, ref_doses=ref_doses, grid="ct")
    expected = QICollection.from_masks(
        {voi.name: voi.mask for voi in cst.vois}, on_ct, ref_doses=ref_doses
    )

    assert _metrics(collection) == _metrics(expected)


def test_gamma_resamples_structures_onto_the_reference_grid(case):
    _, cst, _, dose = case
    evaluated = dose * 1.02

    result = gamma_index(dose, evaluated, cst=cst, dta=3.0, dose_diff=3.0)

    manual = _nearest_masks(cst, dose)
    assert list(result.voi_masks) == [voi.name for voi in cst.vois]
    for name, mask in result.voi_masks.items():
        np.testing.assert_array_equal(mask, sitk.GetArrayFromImage(manual[name]).astype(bool))
    assert set(result.voi_pass_rates()) == set(manual)


@pytest.mark.filterwarnings("ignore:Resampling created an empty structure")
def test_structure_outside_the_dose_grid_gets_no_dvh(caplog):
    ct, cst = load_tg119()
    dose = sitk.Cast(ct.cube_hu, sitk.sitkFloat64) * 0.0 + 1.0
    body = sitk.GetArrayFromImage(next(v for v in cst.vois if v.name == "BODY").mask)
    _, y, x = (int(i) for i in np.argwhere(body)[0])
    corner = dose[max(x - 5, 0) : x + 5, max(y - 5, 0) : y + 5, :]

    with caplog.at_level("WARNING", logger="pyRadPlan.analysis._dvh"):
        collection = DVHCollection.from_structure_set(cst, corner)

    assert [dvh.name for dvh in collection.dvhs] == ["BODY"]
    assert "OuterTarget" in caplog.text
