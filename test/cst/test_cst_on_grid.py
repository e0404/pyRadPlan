"""Structures on another grid: ``StructureSet.on_grid`` and the ``StructuresOnGrid`` record."""

import logging
import pickle
import warnings

import numpy as np
import pytest
import SimpleITK as sitk

from pyRadPlan.core import Grid
from pyRadPlan.cst import StructureSet, StructuresOnGrid, create_voi, recreate_voi, validate_cst
from pyRadPlan.cst._on_grid import _voi_keys
from pyRadPlan.ct import CT
from pyRadPlan.optimization.objectives import SquaredMimicking

SHAPE = (14, 16, 18)  # z, y, x
SPACING = (2.0, 2.0, 3.0)
DOSE_RESOLUTION = {"x": 5.0, "y": 5.0, "z": 5.0}
OBJECTIVE = {"name": "Squared Deviation", "d_ref": 60.0}


def _ct(num_phases: int = 1) -> CT:
    phases = []
    for phase in range(num_phases):
        cube = sitk.GetImageFromArray(np.full(SHAPE, 10.0 * phase, dtype=np.float32))
        cube.SetSpacing(SPACING)
        cube.SetOrigin((-5.0, 4.0, 1.0))
        phases.append(cube)
    return CT(cube_hu=phases[0] if num_phases == 1 else sitk.JoinSeries(phases))


def _blob(center, radius, num_phases: int = 1, shift: int = 0) -> np.ndarray:
    z, y, x = np.ogrid[: SHAPE[0], : SHAPE[1], : SHAPE[2]]
    mask = ((z - center[0]) ** 2 + (y - center[1]) ** 2 + (x - center[2]) ** 2) < radius**2
    mask = mask.astype(np.uint8)
    if num_phases == 1:
        return mask
    return np.stack([np.roll(mask, p * shift, axis=2) for p in range(num_phases)])


def _structure_set(num_phases: int = 1, shift: int = 0) -> StructureSet:
    ct = _ct(num_phases)

    def voi(name, voi_type, center, radius, **kwargs):
        mask = _blob(center, radius, num_phases, shift)
        return create_voi(name=name, voi_type=voi_type, mask=mask, ct_image=ct, **kwargs)

    # priorities: PTV 1; A and B 2 (they overlap, same priority); D 3 keeps its voxels;
    # C 3 has no objectives; BODY 4; E 5 ignores overlaps
    vois = [
        voi("PTV", "TARGET", (7, 8, 9), 4, objectives=[OBJECTIVE], overlap_priority=1),
        voi("A", "OAR", (7, 8, 13), 5, objectives=[OBJECTIVE], overlap_priority=2),
        voi("B", "OAR", (7, 12, 9), 5, objectives=[OBJECTIVE], overlap_priority=2),
        voi("C", "OAR", (5, 8, 9), 6, overlap_priority=3),
        voi(
            "D",
            "OAR",
            (9, 8, 9),
            5,
            objectives=[OBJECTIVE],
            overlap_priority=3,
            overlap_handling="keep",
        ),
        voi("BODY", "OAR", (7, 8, 9), 9, objectives=[OBJECTIVE], overlap_priority=4),
        voi(
            "E",
            "OAR",
            (7, 8, 9),
            7,
            objectives=[OBJECTIVE],
            overlap_priority=5,
            overlap_handling="ignore",
        ),
    ]
    return StructureSet(vois=vois, ct_image=ct)


def _dose_grid(cst: StructureSet) -> Grid:
    cube = cst.ct_image.cube_hu
    phase = cube[:, :, :, 0] if cube.GetDimension() == 4 else cube
    return Grid.from_sitk_image(phase).resample(DOSE_RESOLUTION)


def _old_path(cst: StructureSet, grid: Grid, apply_overlap: bool) -> StructureSet:
    """The three steps the optimization took before ``on_grid`` existed."""
    new_ct = cst.ct_image.resample_to_grid(grid)
    if apply_overlap:
        cst = cst.apply_overlap_priorities()
    return cst.resample_on_new_ct(new_ct)


def _change(cst: StructureSet, target: str, **changes) -> StructureSet:
    """Copy of ``cst`` with the structure called ``target`` recreated with ``changes``."""
    vois = [recreate_voi(v, **changes) if v.name == target else v for v in cst.vois]
    return cst.model_copy(update={"vois": vois})


def _valid(cst: StructureSet, record: StructuresOnGrid, **kwargs) -> dict[str, bool]:
    return dict(zip([v.name for v in cst.vois], record.valid_vois(cst, **kwargs)))


@pytest.fixture(params=[1, 3], ids=["3D", "4D"])
def cst_and_grid(request):
    """A structure set on a 3D CT and on a 4D CT with a structure moving between the phases."""
    cst = _structure_set(request.param, shift=1)
    return cst, _dose_grid(cst)


@pytest.fixture
def cst():
    return _structure_set()


@pytest.fixture
def grid(cst):
    return _dose_grid(cst)


@pytest.fixture
def record(cst, grid):
    return StructuresOnGrid.from_structure_set(cst, grid)


@pytest.mark.parametrize("apply_overlap", [True, False])
def test_on_grid_equals_overlap_then_resampling(cst_and_grid, apply_overlap):
    cst, grid = cst_and_grid
    original = cst.fingerprint()

    result = cst.on_grid(grid, apply_overlap=apply_overlap)

    assert result == _old_path(cst, grid, apply_overlap)
    assert cst.fingerprint() == original
    assert Grid.from_sitk_image(result.ct_image.cube_hu).dimensions[:3] == grid.dimensions
    for voi in result.vois:
        assert voi.mask.GetSize()[:3] == tuple(grid.dimensions)


def test_overlap_is_applied_by_default_and_changes_the_structures(cst, grid):
    default = cst.on_grid(grid)
    assert default == cst.on_grid(grid, apply_overlap=True)
    assert default != cst.on_grid(grid, apply_overlap=False)


def test_voi_handling_decides_what_is_cut(cst, grid):
    """Cut structures lose the voxels of lower priority numbers, the others keep theirs."""
    cst_dg = cst.on_grid(grid)
    plain = cst.on_grid(grid, apply_overlap=False)
    indices = {v.name: set(v.indices_numpy) for v in cst_dg.vois}
    full = {v.name: set(v.indices_numpy) for v in plain.vois}

    assert indices["PTV"] == full["PTV"]
    assert indices["A"] == full["A"] - full["PTV"]
    assert indices["B"] == full["B"] - full["PTV"]
    assert indices["D"] == full["D"]
    assert indices["BODY"] == full["BODY"] - full["PTV"] - full["A"] - full["B"] - full["D"]
    # no objectives, or ignoring the overlap handling: the full mask
    assert indices["C"] == full["C"]
    assert indices["E"] == full["E"]


def test_on_grid_of_a_structure_set_without_structures(cst, grid):
    empty = StructureSet(vois=[], ct_image=cst.ct_image)

    assert empty.on_grid(grid).vois == []
    assert StructuresOnGrid.from_structure_set(empty, grid).valid_vois(empty) == []


def test_on_grid_takes_the_given_ct(cst, grid):
    new_ct = cst.ct_image.resample_to_grid(grid)
    assert cst.on_grid(grid, ct=new_ct).ct_image is new_ct

    other = CT(cube_hu=new_ct.cube_hu + 5.0)
    assert cst.on_grid(grid, ct=other).ct_image is other


def test_on_grid_refuses_a_ct_on_another_grid(cst, grid):
    with pytest.raises(ValueError, match="not on the target grid"):
        cst.on_grid(grid, ct=cst.ct_image)

    # the same size is not enough: a shifted origin or another spacing is another grid
    cube = cst.ct_image.resample_to_grid(grid).cube_hu
    shifted, scaled = sitk.Image(cube), sitk.Image(cube)
    shifted.SetOrigin([o + 1.0 for o in cube.GetOrigin()])
    scaled.SetSpacing([1.1 * s for s in cube.GetSpacing()])
    for other in (shifted, scaled):
        with pytest.raises(ValueError, match="not on the target grid"):
            cst.on_grid(grid, ct=CT(cube_hu=other))


@pytest.mark.parametrize("apply_overlap", [True, False])
def test_record_gives_the_structures_of_on_grid(cst_and_grid, apply_overlap):
    cst, grid = cst_and_grid
    record = StructuresOnGrid.from_structure_set(cst, grid, apply_overlap=apply_overlap)
    expected = cst.on_grid(grid, apply_overlap=apply_overlap)

    assert record.valid_vois(cst) == [True] * len(cst.vois)
    assert record.structure_set(cst) == expected
    assert cst.on_grid(grid, apply_overlap=apply_overlap, reuse=record) == expected
    assert record.apply_overlap is apply_overlap
    assert [v.name for v in record.vois] == [v.name for v in cst.vois]
    assert [v.index for v in record.vois] == list(range(len(cst.vois)))


def test_record_holds_compact_voxel_indices(cst, grid, record):
    dose_cst = cst.on_grid(grid)
    for entry, voi in zip(record.vois, dose_cst.vois):
        assert len(entry.voxels) == 1
        assert entry.voxels[0].dtype == np.int32
        np.testing.assert_array_equal(entry.voxels[0], voi.indices_numpy)


def test_record_keeps_one_voxel_list_per_phase_only_where_the_phases_differ():
    cst = _structure_set(num_phases=3, shift=1)
    grid = _dose_grid(cst)
    record = StructuresOnGrid.from_structure_set(cst, grid)
    assert record.num_phases == 3
    assert all(len(entry.voxels) == 3 for entry in record.vois)

    still = _structure_set(num_phases=3, shift=0)
    record = StructuresOnGrid.from_structure_set(still, grid)
    assert all(len(entry.voxels) == 1 for entry in record.vois)
    # a 3D structure on a 4D CT is repeated for every phase, with the same stored voxels
    cst3d = _structure_set()
    cst4d = validate_cst(cst3d, ct=_ct(3))
    from_3d = StructuresOnGrid.from_structure_set(cst4d, grid)
    assert from_3d.structure_set(cst4d) == cst4d.on_grid(grid)


def test_valid_for_the_structure_set_it_was_built_from_and_for_copies(cst, record):
    assert _valid(cst, record) == dict.fromkeys(("PTV", "A", "B", "C", "D", "BODY", "E"), True)
    assert record.valid_vois(StructureSet.model_validate(cst.model_dump())) == [True] * 7


def test_geometry_key_does_not_depend_on_objective_parameters(cst, record):
    changed = cst
    for name in ("PTV", "A", "BODY"):
        objectives = [
            {"name": "Squared Deviation", "d_ref": 12.0, "penalty": 7.0, "robustness": "COWC"},
            {"name": "Mean Dose", "d_ref": 3.0},
        ]
        changed = _change(changed, name, objectives=objectives)

    assert record.valid_vois(changed) == [True] * 7
    taken = {v.name: v for v in record.structure_set(changed).vois}
    assert taken["PTV"].objectives == changed.vois[0].objectives


def test_geometry_key_does_not_depend_on_a_mimicking_reference_image(cst, record):
    reference = sitk.Image(list(SHAPE[::-1]), sitk.sitkFloat32)
    reference.SetSpacing(SPACING)
    mimic = SquaredMimicking(d_ref=reference)
    other = SquaredMimicking(d_ref=sitk.Image([1, 1, 1], sitk.sitkFloat32))

    for objective in (mimic, other):
        changed = _change(cst, "PTV", objectives=[objective])
        assert record.valid_vois(changed) == [True] * 7


def test_geometry_key_does_not_depend_on_names_colors_or_types(cst, record):
    changed = _change(cst, "A", name="renamed", color=(1, 2, 3), voi_type="HELPER")

    assert record.valid_vois(changed) == [True] * 7
    assert record.structure_set(changed).vois[1].name == "renamed"


def test_changed_mask_invalidates_the_structure_and_those_it_cuts(cst, record):
    mask = sitk.GetArrayFromImage(cst.vois[1].mask)
    mask[3, 3, 3] = 1 - mask[3, 3, 3]

    valid = _valid(_change(cst, "A", mask=mask), record)

    # A (priority 2) takes voxels from BODY (4) only; B is of the same priority, D keeps its
    # voxels, C and E take no part, PTV has a lower number
    assert valid == {
        "PTV": True,
        "A": False,
        "B": True,
        "C": True,
        "D": True,
        "BODY": False,
        "E": True,
    }


def test_changed_target_invalidates_exactly_the_structures_it_cuts(cst, record):
    mask = sitk.GetArrayFromImage(cst.vois[0].mask)
    mask[2, 2, 2] = 1 - mask[2, 2, 2]

    valid = _valid(_change(cst, "PTV", mask=mask), record)

    # C has no objectives and E ignores overlaps: both keep their full masks, D keeps its voxels
    assert valid == {
        "PTV": False,
        "A": False,
        "B": False,
        "C": True,
        "D": True,
        "BODY": False,
        "E": True,
    }


def test_changed_mask_of_a_structure_that_cuts_nothing_invalidates_only_itself(cst, record):
    for name in ("BODY", "C", "E"):
        mask = sitk.GetArrayFromImage(cst.vois[[v.name for v in cst.vois].index(name)].mask)
        mask[1, 1, 1] = 1 - mask[1, 1, 1]
        valid = _valid(_change(cst, name, mask=mask), record)
        assert [n for n, ok in valid.items() if not ok] == [name]


def test_changed_priority_handling_or_objective_presence_invalidates(cst, record):
    changed = _change(cst, "A", overlap_priority=3)
    assert _valid(changed, record)["A"] is False
    assert _valid(changed, record)["PTV"] is True

    # B ignores overlaps now: it no longer cuts BODY, and keeps all its voxels
    valid = _valid(_change(cst, "B", overlap_handling="ignore"), record)
    assert valid["B"] is False and valid["BODY"] is False and valid["A"] is True

    # C gets objectives: it cuts BODY and is cut itself
    valid = _valid(_change(cst, "C", objectives=[OBJECTIVE]), record)
    assert valid["C"] is False and valid["BODY"] is False and valid["A"] is True

    # PTV loses its objectives: it no longer cuts A, B and BODY
    valid = _valid(_change(cst, "PTV", objectives=[]), record)
    assert [n for n, ok in valid.items() if not ok] == ["PTV", "A", "B", "BODY"]


def test_without_overlap_priorities_only_the_own_mask_counts(cst, grid):
    record = StructuresOnGrid.from_structure_set(cst, grid, apply_overlap=False)
    mask = sitk.GetArrayFromImage(cst.vois[0].mask)
    mask[2, 2, 2] = 1 - mask[2, 2, 2]

    assert _valid(_change(cst, "PTV", mask=mask), record) == {
        "PTV": False,
        **dict.fromkeys(("A", "B", "C", "D", "BODY", "E"), True),
    }
    # priorities, handling and objectives do not matter without overlap handling
    changed = _change(cst, "PTV", overlap_priority=9, overlap_handling="keep", objectives=[])
    assert record.valid_vois(changed) == [True] * 7


def test_nothing_is_valid_for_another_grid_flag_or_ct(cst, grid, record):
    other_grid = Grid.from_sitk_image(cst.ct_image.cube_hu).resample(
        {"x": 6.0, "y": 6.0, "z": 6.0}
    )
    assert record.valid_vois(cst, other_grid) == [False] * 7
    assert record.valid_vois(cst, apply_overlap=False) == [False] * 7
    assert record.valid_vois(cst, grid, apply_overlap=True) == [True] * 7

    moved = _structure_set()
    cube = moved.ct_image.cube_hu
    cube.SetOrigin((-4.0, 4.0, 1.0))
    shifted_ct = CT(cube_hu=cube)
    shifted = StructureSet(
        vois=[recreate_voi(v, grid=Grid.from_sitk_image(cube)) for v in moved.vois],
        ct_image=shifted_ct,
    )
    assert record.valid_vois(shifted) == [False] * 7

    four_d = validate_cst(cst, ct=_ct(2))
    assert record.valid_vois(four_d) == [False] * 7


def test_phases_of_the_target_ct_are_part_of_the_key(cst, grid):
    ct4d = _ct(2)
    record = StructuresOnGrid.from_structure_set(cst, grid)

    assert record.valid_vois(cst, ct=ct4d.resample_to_grid(grid)) == [False] * 7
    four_d = StructuresOnGrid.from_structure_set(cst, grid, ct=ct4d.resample_to_grid(grid))
    assert four_d.num_phases == 2
    assert four_d.valid_vois(cst, ct=ct4d.resample_to_grid(grid)) == [True] * 7
    assert four_d.valid_vois(cst) == [False] * 7


def test_masks_with_the_same_voxels_have_the_same_key(cst, record):
    mask = sitk.GetArrayFromImage(cst.vois[3].mask) * 2

    assert _valid(_change(cst, "C", mask=mask.astype(np.uint8)), record)["C"] is True


def test_keys_are_independent_of_the_order_of_the_structures(cst, record):
    reordered = cst.model_copy(update={"vois": cst.vois[::-1]})

    assert record.valid_vois(reordered) == [True] * 7
    assert record.structure_set(reordered) == reordered.on_grid(_dose_grid(cst))


def _random_structure_set(seed: int) -> StructureSet:
    rng = np.random.default_rng(seed)
    ct = _ct()
    vois = []
    for i in range(6):
        mask = (rng.random(SHAPE) < rng.uniform(0.2, 0.8)).astype(np.uint8)
        kwargs = {
            "overlap_priority": int(rng.integers(1, 4)),
            "overlap_handling": str(rng.choice(["cut", "cut", "keep", "ignore"])),
            "objectives": [OBJECTIVE] if rng.random() < 0.7 else [],
        }
        vois.append(create_voi(name=f"V{i}", voi_type="OAR", mask=mask, ct_image=ct, **kwargs))
    return StructureSet(vois=vois, ct_image=ct)


def _perturbed(cst: StructureSet, rng: np.random.Generator) -> StructureSet:
    name = f"V{rng.integers(len(cst.vois))}"
    voi = next(v for v in cst.vois if v.name == name)
    kind = rng.choice(["mask", "priority", "handling", "objectives"])
    if kind == "mask":
        mask = sitk.GetArrayFromImage(voi.mask)
        flat = mask.reshape(-1)
        flat[rng.choice(flat.size, 400, replace=False)] ^= 1
        return _change(cst, name, mask=mask)
    if kind == "priority":
        return _change(cst, name, overlap_priority=int(rng.integers(1, 4)))
    if kind == "handling":
        return _change(cst, name, overlap_handling=str(rng.choice(["cut", "keep", "ignore"])))
    return _change(cst, name, objectives=[] if voi.objectives else [OBJECTIVE])


@pytest.mark.parametrize("seed", range(30))
def test_an_unchanged_key_means_unchanged_voxels(seed):
    """Soundness of the key: a structure that stays valid has the same voxels on the grid."""
    rng = np.random.default_rng(1000 + seed)
    cst = _random_structure_set(seed)
    grid = _dose_grid(cst)
    record = StructuresOnGrid.from_structure_set(cst, grid)
    changed = _perturbed(cst, rng)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        before = cst.on_grid(grid)
        after = changed.on_grid(grid)
        valid = record.valid_vois(changed)
        reused = record.structure_set(changed)

    for i, ok in enumerate(valid):
        if ok:
            np.testing.assert_array_equal(
                before.vois[i].indices_numpy, after.vois[i].indices_numpy, err_msg=f"VOI {i}"
            )
    assert reused == after


def test_only_invalid_structures_are_resampled(cst, record, monkeypatch):
    mask = sitk.GetArrayFromImage(cst.vois[1].mask)
    mask[3, 3, 3] = 1 - mask[3, 3, 3]
    changed = _change(cst, "A", mask=mask)

    resampled = []
    original = StructureSet._voi_on_ct
    monkeypatch.setattr(
        StructureSet,
        "_voi_on_ct",
        staticmethod(lambda voi, new_ct: resampled.append(voi.name) or original(voi, new_ct)),
    )

    reused = record.structure_set(changed)
    assert sorted(resampled) == ["A", "BODY"]
    assert reused == changed.on_grid(record.grid)

    resampled.clear()
    record.structure_set(cst)
    assert resampled == []

    resampled.clear()
    changed.on_grid(record.grid)
    assert len(resampled) == 7


def test_nothing_is_resampled_for_another_grid_but_everything_is_computed(cst, grid, record):
    other = Grid.from_sitk_image(cst.ct_image.cube_hu).resample({"x": 6.0, "y": 6.0, "z": 6.0})

    assert record.structure_set(cst, other) == cst.on_grid(other)
    assert cst.on_grid(other, reuse=record) == cst.on_grid(other)
    assert cst.on_grid(grid, apply_overlap=False, reuse=record) == cst.on_grid(
        grid, apply_overlap=False
    )


def test_reusing_does_not_modify_the_inputs(cst, record):
    mask = sitk.GetArrayFromImage(cst.vois[0].mask)
    mask[2, 2, 2] = 1 - mask[2, 2, 2]
    changed = _change(cst, "PTV", mask=mask)
    before = (changed.fingerprint(), record.fingerprint())

    result = record.structure_set(changed)
    result.vois[0].mask[0, 0, 0] = 1

    assert (changed.fingerprint(), record.fingerprint()) == before


def test_overlap_is_resolved_only_for_invalid_structures(cst, record, monkeypatch):
    calls = []
    original = StructureSet._overlap_vois
    monkeypatch.setattr(
        StructureSet,
        "_overlap_vois",
        lambda self, only=None, emptied=None: calls.append(only) or original(self, only, emptied),
    )

    record.structure_set(cst)
    assert calls == []

    record.structure_set(_change(cst, "BODY", objectives=[]))
    assert calls == [[5]]


def test_only_the_cutting_structures_are_looked_at(cst):
    """Resolving a structure does not touch the structures of a higher priority number."""
    first = cst._overlap_vois(only=[1])
    full = cst._overlap_vois()

    assert first[1].mask == full[1].mask
    # the ones that were not asked for are returned as they are
    assert first[5] is cst.vois[5]
    assert cst._overlap_vois(only=[]) == list(cst.vois)


@pytest.mark.filterwarnings("ignore:Resampling created an empty structure")
def test_fully_overlapped_structure_warns_when_reused_as_it_does_when_computed(caplog):
    cst = _structure_set()
    inside = cst.vois[0]
    # A lies within the PTV: all its voxels go to the PTV
    cst = _change(cst, "A", mask=sitk.GetArrayFromImage(inside.mask))
    grid = _dose_grid(cst)
    message = "fully overlapped"

    with caplog.at_level(logging.WARNING, logger="pyRadPlan.cst._cst"):
        record = StructuresOnGrid.from_structure_set(cst, grid)
        assert message not in caplog.text
        assert next(v for v in record.vois if v.name == "A").fully_overlapped
        record.structure_set(cst)
    assert caplog.messages.count(next(m for m in caplog.messages if message in m)) == 1
    assert "A: objectives defined" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="pyRadPlan.cst._cst"):
        cst.on_grid(grid)
    assert "A: objectives defined" in caplog.text


def test_empty_structure_warns_when_reused(cst):
    tiny = np.zeros(SHAPE, dtype=np.uint8)
    tiny[1, 1, 1] = 1
    cst = _change(cst, "C", mask=tiny)
    grid = _dose_grid(cst).resample({"x": 9.0, "y": 9.0, "z": 9.0})

    with pytest.warns(UserWarning, match="empty structure"):
        record = StructuresOnGrid.from_structure_set(cst, grid)
    assert next(v for v in record.vois if v.name == "C").voxels[0].size == 0
    with pytest.warns(UserWarning, match="empty structure"):
        record.structure_set(cst)


def test_record_survives_serialization(cst, record):
    from_dump = StructuresOnGrid.model_validate(record.model_dump())
    from_json = StructuresOnGrid.model_validate_json(record.model_dump_json())
    unpickled = pickle.loads(pickle.dumps(record))

    for copy in (from_dump, from_json, unpickled):
        assert copy == record
        assert copy.fingerprint() == record.fingerprint()
        assert copy.valid_vois(cst) == [True] * 7
        assert copy.structure_set(cst) == record.structure_set(cst)


def test_voxel_indices_are_validated(record):
    entry = record.vois[0]

    with pytest.raises(ValueError, match="at least one"):
        type(entry)(name="x", index=0, key="k", voxels=[])
    with pytest.raises(ValueError, match="1D integer"):
        type(entry)(name="x", index=0, key="k", voxels=[np.zeros((2, 2), dtype=np.int32)])
    with pytest.raises(ValueError, match="1D integer"):
        type(entry)(name="x", index=0, key="k", voxels=[np.zeros(3)])


def test_keys_are_reproducible_and_tell_the_structures_apart(cst, grid):
    ct_grid = Grid.from_sitk_image(cst.ct_image.cube_hu)
    keys = _voi_keys(cst, grid, ct_grid, True, 1)

    assert keys == _voi_keys(cst, grid, ct_grid, True, 1)
    assert len(set(keys)) == len(cst.vois)
    assert keys != _voi_keys(cst, grid, ct_grid, False, 1)
    assert keys != _voi_keys(cst, grid, ct_grid, True, 2)
