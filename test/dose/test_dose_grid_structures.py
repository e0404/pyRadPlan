"""The dose engines keep the structures on the dose grid in the Dij."""

import logging

import numpy as np

from pyRadPlan.cst import StructuresOnGrid
from pyRadPlan.dose.engines import DoseEngineBase, get_engine


def test_influence_calculation_stores_the_structures_on_the_dose_grid(test_data_photons):
    pln, ct, cst, stf, _, _ = test_data_photons

    dij = get_engine(pln).calc_dose_influence(ct, cst, stf)

    record = dij.dose_grid_structures
    assert isinstance(record, StructuresOnGrid)
    assert record.grid == dij.dose_grid
    assert record.apply_overlap is True
    assert record.valid_vois(cst) == [True] * len(cst.vois)
    assert record.structure_set(cst) == cst.on_grid(dij.dose_grid)
    assert [v.name for v in record.vois] == [v.name for v in cst.vois]


def test_storing_the_structures_leaves_the_dij_unchanged(test_data_photons, monkeypatch):
    pln, ct, cst, stf, _, _ = test_data_photons

    with_record = get_engine(pln).calc_dose_influence(ct, cst, stf)
    monkeypatch.setattr(DoseEngineBase, "_structures_on_dose_grid", lambda self, cst: None)
    without_record = get_engine(pln).calc_dose_influence(ct, cst, stf)

    assert with_record.dose_grid_structures is not None
    assert without_record.dose_grid_structures is None
    stripped = with_record.model_copy(update={"dose_grid_structures": None})
    assert stripped == without_record


def test_forward_calculation_does_not_compute_them(test_data_photons, monkeypatch):
    pln, ct, cst, stf, _, _ = test_data_photons
    calls = []
    original = StructuresOnGrid.from_structure_set.__func__
    monkeypatch.setattr(
        StructuresOnGrid,
        "from_structure_set",
        classmethod(lambda cls, *a, **k: calls.append(1) or original(cls, *a, **k)),
    )
    weights = np.ones(stf.total_number_of_bixels)

    get_engine(pln).calc_dose_forward(ct, cst, stf, weights)
    assert calls == []

    get_engine(pln).calc_dose_influence(ct, cst, stf)
    assert calls == [1]


def test_a_failure_to_store_the_structures_does_not_fail_the_calculation(
    test_data_photons, monkeypatch, caplog
):
    pln, ct, cst, stf, _, _ = test_data_photons

    def fail(*args, **kwargs):
        raise ValueError("no structures today")

    monkeypatch.setattr(StructuresOnGrid, "from_structure_set", classmethod(fail))
    with caplog.at_level(logging.WARNING, logger="pyRadPlan.dose.engines._base"):
        dij = get_engine(pln).calc_dose_influence(ct, cst, stf)

    assert dij.dose_grid_structures is None
    assert "no structures today" in caplog.text
    assert dij.physical_dose.flat[0] is not None
