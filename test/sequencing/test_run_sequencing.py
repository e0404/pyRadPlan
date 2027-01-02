import logging
from types import SimpleNamespace

import numpy as np
import pytest
import SimpleITK as sitk

from pyRadPlan.sequencing import run_sequencing
from pyRadPlan.sequencing.sequencer import get_sequencer_from_pln


def test_run_sequencing_stamps_sequencer_short_name(test_data_xia):
    pln_mat, stf_mat, dij_mat, _ct_mat, _cst_mat, result_mat, _result_seq_mat = test_data_xia

    result_seq = run_sequencing(result_mat, pln_mat, stf_mat, dij=dij_mat)

    assert result_seq.sequence.sequencer == "xia"


def test_sequencing_keeps_optimized_dose_and_adds_sequenced_one(test_data_xia):
    pln_mat, stf_mat, dij_mat, _ct_mat, _cst_mat, result_mat, _result_seq_mat = test_data_xia
    optimized = result_mat.quantities["physical_dose"]

    result_seq = run_sequencing(result_mat, pln_mat, stf_mat, dij=dij_mat)

    assert "physical_dose" in result_seq.quantities
    assert "physical_dose_sequenced" in result_seq.quantities
    # The optimized dose is carried through untouched...
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(result_seq.quantities["physical_dose"].values),
        sitk.GetArrayFromImage(optimized.values),
    )
    # ...and the delivered one actually differs from it (sequencing changed the fluence).
    assert not np.array_equal(
        sitk.GetArrayFromImage(result_seq.quantities["physical_dose_sequenced"].values),
        sitk.GetArrayFromImage(optimized.values),
    )


def test_run_sequencing_without_dij_sequences_and_warns(test_data_xia, caplog):
    pln_mat, stf_mat, _dij_mat, _ct_mat, _cst_mat, result_mat, _result_seq_mat = test_data_xia

    with caplog.at_level(logging.WARNING):
        result_seq = run_sequencing(result_mat, pln_mat, stf_mat)

    assert result_seq.sequence is not None
    assert "no delivered dose" in caplog.text
    assert "physical_dose" in result_seq.quantities
    assert "physical_dose_sequenced" not in result_seq.quantities


def test_run_sequencing_stamps_the_level_count(test_data_xia):
    pln_mat, stf_mat, dij_mat, _ct_mat, _cst_mat, result_mat, _result_seq_mat = test_data_xia

    result_seq = run_sequencing(result_mat, pln_mat, stf_mat, dij=dij_mat)

    assert result_seq.sequence.num_of_levels == get_sequencer_from_pln(pln_mat).num_of_levels


def _dose(result, name="physical_dose_sequenced"):
    return sitk.GetArrayFromImage(result.quantities[name].values)


def test_sequenced_dose_follows_the_dose_convention_of_the_plan(test_data_xia):
    pln_mat, stf_mat, dij_mat, _ct_mat, _cst_mat, result_mat, _result_seq_mat = test_data_xia
    per_fraction = pln_mat.model_copy(update={"dose_convention": "per_fraction"})
    total = pln_mat.model_copy(update={"dose_convention": "total", "num_of_fractions": 30})

    one = run_sequencing(result_mat.model_copy(), per_fraction, stf_mat, dij=dij_mat)
    course = run_sequencing(result_mat.model_copy(), total, stf_mat, dij=dij_mat)

    np.testing.assert_allclose(_dose(course), 30 * _dose(one), rtol=1e-5)
    np.testing.assert_allclose(
        sitk.GetArrayFromImage(course.beam_quantities["physical_dose_sequenced"][0].values),
        30 * sitk.GetArrayFromImage(one.beam_quantities["physical_dose_sequenced"][0].values),
        rtol=1e-5,
    )


def test_resequencing_without_dij_drops_the_doses_of_the_previous_sequence(test_data_xia):
    pln_mat, stf_mat, dij_mat, _ct_mat, _cst_mat, result_mat, _result_seq_mat = test_data_xia

    first = run_sequencing(result_mat, pln_mat, stf_mat, dij=dij_mat)
    assert "physical_dose_sequenced" in first.beam_quantities
    levels = first.sequence.num_of_levels
    pln_other = pln_mat.model_copy(
        update={"prop_seq": {**pln_mat.prop_seq, "num_of_levels": levels + 2}}
    )
    second = run_sequencing(first, pln_other, stf_mat)

    assert second.sequence.num_of_levels == levels + 2
    assert "physical_dose" in second.quantities
    assert "physical_dose_sequenced" not in second.quantities
    assert "physical_dose_sequenced" not in second.beam_quantities

    # With the dose influence, the doses are those of the new sequence
    third = run_sequencing(first, pln_other, stf_mat, dij=dij_mat)
    assert not np.array_equal(_dose(third), _dose(first))


def test_sequencing_leaves_the_sequencing_settings_of_the_plan(test_data_xia):
    pln_mat, stf_mat, dij_mat, _ct_mat, _cst_mat, result_mat, _result_seq_mat = test_data_xia
    pln = pln_mat.model_copy(update={"prop_seq": {"sequencer": "xia", "num_of_levels": 4}})

    run_sequencing(result_mat, pln, stf_mat, dij=dij_mat)

    assert pln.prop_seq == {"sequencer": "xia", "num_of_levels": 4}


def test_sequenced_result_survives_a_dump(test_data_xia):
    from pyRadPlan.machines import Jaw
    from pyRadPlan.result import validate_result

    pln_mat, stf_mat, dij_mat, _ct_mat, _cst_mat, result_mat, _result_seq_mat = test_data_xia
    result_seq = run_sequencing(result_mat, pln_mat, stf_mat, dij=dij_mat)

    dumped = result_seq.model_dump()
    jaw = dumped["sequence"]["beams"][0]["segments"][0]["start"]["jaws"][0]
    assert jaw["positions"] == result_seq.sequence.beams[0].segments[0].start.jaws[0].positions
    restored = validate_result(dumped)

    for beam, original in zip(restored.sequence.beams, result_seq.sequence.beams, strict=True):
        for segment, original_segment in zip(beam.segments, original.segments, strict=True):
            assert all(isinstance(jaw, Jaw) for jaw in segment.start.jaws)
            assert segment.start.jaws == original_segment.start.jaws
            assert segment.start.mlc == original_segment.start.mlc
            assert segment.weight == original_segment.weight
            assert segment.stf_beam == original_segment.stf_beam


def test_sequenced_result_survives_a_mat_file(test_data_xia, tmp_path):
    from pyRadPlan.io import load_data, save_data

    pln_mat, stf_mat, dij_mat, ct_mat, _cst_mat, result_mat, _result_seq_mat = test_data_xia
    result_seq = run_sequencing(result_mat, pln_mat, stf_mat, dij=dij_mat)

    save_data(file_name=tmp_path / "sequenced.mat", result=result_seq, ct=ct_mat, stf=stf_mat)
    loaded = load_data(str(tmp_path / "sequenced.mat"))["result"]

    assert len(loaded.sequence.beams) == len(result_seq.sequence.beams)
    grids = loaded.sequence.aperture_info(stf_mat).grids
    original_grids = result_seq.sequence.aperture_info(stf_mat).grids
    for beam, original, grid, original_grid in zip(
        loaded.sequence.beams, result_seq.sequence.beams, grids, original_grids, strict=True
    ):
        assert grid.bixel_offset == original_grid.bixel_offset
        assert grid.num_of_bixels == original_grid.num_of_bixels
        np.testing.assert_allclose(beam.weights, original.weights)
        for segment, original_segment in zip(beam.segments, original.segments, strict=True):
            assert segment.start.jaws == original_segment.start.jaws
            assert segment.stf_beam == original_segment.stf_beam
            np.testing.assert_allclose(
                segment.start.mlc.leaf_positions, original_segment.start.mlc.leaf_positions
            )


def test_sequenced_result_keeps_its_segments_in_a_mat_file_without_stf(test_data_xia, tmp_path):
    from pyRadPlan.io import load_data, save_data

    pln_mat, stf_mat, dij_mat, ct_mat, _cst_mat, result_mat, _result_seq_mat = test_data_xia
    result_seq = run_sequencing(result_mat, pln_mat, stf_mat, dij=dij_mat)

    save_data(file_name=tmp_path / "sequenced.mat", result=result_seq, ct=ct_mat)
    loaded = load_data(str(tmp_path / "sequenced.mat"))["result"]

    np.testing.assert_allclose(loaded.sequence.fluence, result_seq.sequence.fluence)
    for beam, original in zip(loaded.sequence.beams, result_seq.sequence.beams, strict=True):
        np.testing.assert_allclose(beam.weights, original.weights)
        for segment, original_segment in zip(beam.segments, original.segments, strict=True):
            assert segment.stf_beam == original_segment.stf_beam
            np.testing.assert_allclose(
                segment.start.mlc.leaf_positions, original_segment.start.mlc.leaf_positions
            )


def test_sequencing_warns_for_a_uniform_fluence_dij(test_data_xia, caplog):
    """A dij without the primary fluence has no machine weights to sequence."""
    pln_mat, stf_mat, dij_mat, _ct_mat, _cst_mat, result_mat, _result_seq_mat = test_data_xia

    dij_mat.primary_fluence = "weighted"
    with caplog.at_level(logging.WARNING):
        run_sequencing(result_mat, pln_mat, stf_mat, dij=dij_mat)
    assert "uniform primary fluence" not in caplog.text

    dij_mat.primary_fluence = "uniform"
    with caplog.at_level(logging.WARNING):
        result_seq = run_sequencing(result_mat, pln_mat, stf_mat, dij=dij_mat)
    assert "uniform primary fluence" in caplog.text
    assert result_seq.sequence is not None


def _with_coarser_dose_grid(dij_mat):
    """The dose influence matrix read as if its voxels were twice as wide in x and y."""
    from pyRadPlan.core import Grid

    grid = dij_mat.dose_grid
    resolution = {**grid.resolution, "x": 2 * grid.resolution["x"], "y": 2 * grid.resolution["y"]}
    coarser = Grid(
        resolution=resolution,
        dimensions=grid.dimensions,
        origin=grid.origin,
        direction=grid.direction,
    )
    return dij_mat.model_copy(update={"dose_grid": coarser})


def _result_in_mode(result_mat, dij, mode):
    result = dij.compute_result(result_mat.fluence, grid=mode)
    return result.model_copy(update={"fluence": result_mat.fluence})


@pytest.mark.parametrize("mode", ["dose_grid", "both", "ct_grid"])
def test_sequencing_keeps_the_grid_of_the_result(test_data_xia, mode, set_result_grid):
    from pyRadPlan.core import same_grid

    pln_mat, stf_mat, dij_mat, _ct_mat, _cst_mat, result_mat, _result_seq_mat = test_data_xia
    dij = _with_coarser_dose_grid(dij_mat)
    result = _result_in_mode(result_mat, dij, mode)
    assert result.grid_mode == mode
    set_result_grid({"dose_grid": "ct_grid", "both": "dose_grid", "ct_grid": "both"}[mode])

    result_seq = run_sequencing(result, pln_mat, stf_mat, dij=dij)

    assert result_seq.grid_mode == mode
    assert result_seq.ct_grid == result.ct_grid
    assert same_grid(result_seq.grid, result.grid)
    assert same_grid(result_seq.quantities["physical_dose_sequenced"].values, result.grid)
    assert same_grid(result_seq.beam_quantities["physical_dose_sequenced"][0].values, result.grid)
    if mode == "both":
        assert set(result_seq.ct_quantities) == set(result_seq.quantities)
        assert set(result_seq.ct_beam_quantities) == set(result_seq.beam_quantities)
        sequenced = result_seq.ct_quantities["physical_dose_sequenced"]
        assert same_grid(sequenced.values, result.ct_grid)


def test_sequenced_dose_on_the_dose_grid_matches_that_on_the_ct_grid(test_data_xia):
    pln_mat, stf_mat, dij_mat, _ct_mat, _cst_mat, result_mat, _result_seq_mat = test_data_xia
    dij = _with_coarser_dose_grid(dij_mat)
    on_dose = run_sequencing(
        _result_in_mode(result_mat, dij, "dose_grid"), pln_mat, stf_mat, dij=dij
    )
    on_ct = run_sequencing(_result_in_mode(result_mat, dij, "ct_grid"), pln_mat, stf_mat, dij=dij)

    assert not on_dose.is_on_ct_grid and on_ct.is_on_ct_grid
    np.testing.assert_allclose(
        sitk.GetArrayFromImage(on_dose.ct_quantity("physical_dose_sequenced").values),
        _dose(on_ct),
        rtol=1e-5,
        atol=1e-6,
    )


def test_sequencing_a_dose_grid_result_with_a_dij_on_the_ct_grid_follows_the_result(
    test_data_xia,
):
    from pyRadPlan.core import same_grid

    pln_mat, stf_mat, dij_mat, _ct_mat, _cst_mat, result_mat, _result_seq_mat = test_data_xia
    dij = _with_coarser_dose_grid(dij_mat)
    result = _result_in_mode(result_mat, dij, "dose_grid")

    result_seq = run_sequencing(result, pln_mat, stf_mat, dij=dij_mat)

    assert same_grid(result_seq.grid, result.grid)
    assert same_grid(result_seq.quantities["physical_dose_sequenced"].values, result.grid)


@pytest.mark.parametrize("bixel_width", [1.1, 3.3, 4.4, 5.0, 7.7])
def test_every_ray_gets_its_own_fluence_cell(bixel_width):
    """Widths without an exact float representation must not merge neighbouring rays."""
    from pyRadPlan.sequencing._bev import native_fluence_map

    n = 12
    steps = (np.arange(n) - n // 2) * bixel_width
    rays = [
        SimpleNamespace(ray_pos_bev=np.array([x, 0.0, z]), beamlets=[None])
        for z in steps
        for x in steps
    ]
    beam = SimpleNamespace(rays=rays, bixel_width=bixel_width)
    weights = np.arange(1.0, n * n + 1)

    grid, _ = native_fluence_map(beam, weights, "X")
    np.testing.assert_array_equal(grid, weights.reshape(n, n))


@pytest.mark.parametrize("bixel_width", [3.3, 5.0])
def test_sequenced_fluence_follows_the_optimized_one(bixel_width):
    from pyRadPlan import PhotonPlan, generate_stf, load_tg119
    from pyRadPlan.result import PlanResult

    ct, cst = load_tg119()
    pln = PhotonPlan(machine="Generic")
    pln.prop_stf = {"gantry_angles": [0.0], "couch_angles": [0.0], "bixel_width": bixel_width}
    pln.prop_seq = {"sequencer": "siochi", "num_of_levels": 20}
    stf = generate_stf(ct, cst, pln)
    pos = np.array([ray.ray_pos_bev for ray in stf.beams[0].rays])
    fluence = 1.0 + np.cos(pos[:, 0] / 20.0) * np.cos(pos[:, 2] / 20.0)

    sequenced = run_sequencing(PlanResult(fluence=fluence), pln, stf)
    np.testing.assert_allclose(sequenced.sequence.fluence, fluence, atol=0.06 * fluence.max())
