"""The photon machine calibration does not depend on the grid a result is stored on."""

import pytest

from pyRadPlan.machines.photons._calculate_machine_scale import calculate_machine_scale


def test_machine_scale_is_the_same_for_every_result_grid(set_result_grid):
    scales = {}
    for mode in ("dose_grid", "both", "ct_grid"):
        set_result_grid(mode)
        scales[mode] = calculate_machine_scale("Generic", (40, 40, 40), (4.0, 4.0, 4.0), 1)

    assert scales["dose_grid"] == pytest.approx(scales["ct_grid"], rel=1e-6)
    assert scales["both"] == pytest.approx(scales["ct_grid"], rel=1e-6)
    assert scales["ct_grid"] > 0
