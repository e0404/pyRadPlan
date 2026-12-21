"""The forward dose calculation stores its result on the grid of the ``result_grid`` setting."""

import numpy as np
import pytest
import SimpleITK as sitk

from pyRadPlan import PhotonPlan, calc_dose_forward, generate_stf, load_tg119
from pyRadPlan.core import same_grid


@pytest.fixture(scope="module")
def case():
    ct, cst = load_tg119()
    pln = PhotonPlan(machine="Generic", radiation_mode="photons", num_of_fractions=30)
    pln.prop_stf = {"gantry_angles": [0, 180], "couch_angles": [0, 0], "bixel_width": 20}
    pln.prop_dose_calc["dose_grid"] = {"resolution": {"x": 6.0, "y": 6.0, "z": 6.0}}
    stf = generate_stf(ct, cst, pln)
    return ct, cst, stf, pln


@pytest.fixture(scope="module")
def results(case):
    from pyRadPlan import settings

    saved = settings.result_grid
    try:
        out = {}
        for mode in ("dose_grid", "both", "ct_grid"):
            settings.result_grid = mode
            out[mode] = calc_dose_forward(*case)
    finally:
        settings.result_grid = saved
    return out


def _array(image):
    return sitk.GetArrayFromImage(image)


def test_results_follow_the_setting(case, results):
    ct, _, _, _ = case
    for mode, result in results.items():
        assert result.grid_mode == mode
        assert result.ct_grid == ct.grid

    assert same_grid(results["dose_grid"].grid, results["dose_grid"].ct_grid) is False
    assert results["dose_grid"].physical_dose.values.GetSize() == (84, 84, 54)
    assert results["ct_grid"].physical_dose.values.GetSize() == ct.cube_hu.GetSize()
    assert len(results["dose_grid"].beam_quantities["physical_dose"]) == 2


def test_default_is_the_dose_grid(case):
    result = calc_dose_forward(*case)
    assert result.grid_mode == "dose_grid"


def test_all_modes_hold_the_same_dose(results):
    reference = results["ct_grid"]
    for mode in ("dose_grid", "both"):
        result = results[mode]
        np.testing.assert_array_equal(
            _array(result.ct_quantity("physical_dose").values),
            _array(reference.physical_dose.values),
        )
        for beam in range(2):
            np.testing.assert_array_equal(
                _array(result.ct_quantity("physical_dose", beam=beam).values),
                _array(reference.beam_quantities["physical_dose"][beam].values),
            )
        np.testing.assert_array_equal(result.fluence, reference.fluence)


def test_dose_grid_values_are_those_of_the_dose_calculation(case, results):
    ct, cst, stf, pln = case
    from pyRadPlan import calc_dose_influence

    dij = calc_dose_influence(ct, cst, stf, pln)
    weights = results["dose_grid"].fluence
    expected = dij.get_result_arrays_from_intensity(
        weights, num_of_fractions=pln.result_dose_factor
    )["physical_dose"]
    np.testing.assert_allclose(
        _array(results["dose_grid"].physical_dose.values).ravel(),
        np.asarray(expected).ravel(),
        rtol=1e-5,
        atol=1e-8,
    )
