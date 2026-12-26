"""Browser selection and preallocation checks, without reading full source files."""

from pathlib import Path
import io

import h5py
import numpy as np
import pytest
from voxelplan_synthetic import write_dataset, write_dose_pair

from pyRadPlan.app import Session
from pyRadPlan.app._dispatch import _scan_voxelplan, _import_voxelplan, _discard_voxelplan
from pyRadPlan.app._io import voxelplan_catalog
from pyRadPlan.app._voxelplan_browser import (
    browser_files,
    check_memory,
    check_scan,
    estimate_memory,
    import_memory_budget,
)
from pyRadPlan.io.voxelplan import VoxelplanImporter, _readers


def _prune(folder):
    """Drop the files the browser would not offer."""
    for path in folder.iterdir():
        if not browser_files([{"name": path.name, "size": path.stat().st_size}])["files"]:
            path.unlink()
    return folder


def test_filter_before_reading_and_large_defaults():
    """Only readable immediate children are offered, with expensive files unchecked."""
    result = browser_files(
        [
            {"name": name, "size": size}
            for name, size in (
                ("folder/synth000.hed", 100),
                ("folder/synth000.ctx", 128 * 2**20),
                ("folder/synth105_1.dij", 10),
                ("folder/synth105_1.dij.info", 10),
                ("folder/synth105_ct.h5", 10),
                ("folder/synth105.dvh", 10),
                ("folder/notes.txt", 10),
                ("folder/sub/synth000.ctx", 10),
                ("folder/synth105.pln.bak", 10),
                ("folder/synth105.pln", 9 * 2**20),
            )
        ]
    )
    assert result["ignored"] == 4
    assert [r["index"] for r in result["files"] if r["default"]] == [0, 4]
    assert result["files"][-1]["blocked"]
    assert result["nested_voxelplan"] == ["sub"]


def test_nested_voxelplan_directories_are_reported_but_not_offered():
    """Files below the folder are not rows; their directories are named, capped, no noise."""
    names = [
        "top/a/synth000.hed",
        "top/a/synth000.ctx",
        "top/a/deeper/synth105.pln",
        "top/b/readme.txt",
        "top/b/mine.dos",
        "top/c/notes/IM0001.dcm",
        "top/synth000.hed",
        "top/../x/synth000.hed",
    ]
    result = browser_files([{"name": name, "size": 10} for name in names])
    assert [row["name"] for row in result["files"]] == ["synth000.hed"]
    assert result["ignored"] == len(names) - 1
    # Only patient-named files count: not a lone mine.dos, a text file or a DICOM slice.
    assert result["nested_voxelplan"] == ["a", "a/deeper"]

    nothing = browser_files([{"name": "top/sub/IM0001.dcm", "size": 10}])
    assert nothing["files"] == [] and nothing["nested_voxelplan"] == []
    assert browser_files([{"name": "synth000.hed", "size": 10}])["nested_voxelplan"] == []

    many = browser_files(
        [{"name": f"top/p{i}/synth000.hed", "size": 10} for i in (9, 3, 7, 1, 8, 2, 5)]
    )
    assert many["nested_voxelplan"] == ["p1", "p2", "p3", "p5", "p7"]
    windows = browser_files([{"name": "top\\sub\\synth000.hed", "size": 10}])
    assert windows["nested_voxelplan"] == ["sub"]


def test_hdf_decompressed_shape_refused_without_loading(tmp_path):
    """A tiny HDF5 file may describe a dataset too large to materialize."""
    with h5py.File(tmp_path / "synth105_ct.h5", "w") as f:
        f.create_dataset("cube", shape=(1024, 1024, 1024), dtype="int16", chunks=True)
    assert (tmp_path / "synth105_ct.h5").stat().st_size < 10000
    with pytest.raises(ValueError, match="working memory"):
        check_memory(str(tmp_path), {"structures": None}, Session())


def test_gzip_decoded_dimensions_refused(tmp_path):
    """Use header dimensions rather than compressed byte counts."""
    (tmp_path / "synth000.hed").write_text("dimx 1024 dimy 1024 dimz 1024\n")
    (tmp_path / "synth000.ctx.gz").write_bytes(b"not opened by preflight")
    with pytest.raises(ValueError, match="working memory"):
        check_memory(str(tmp_path), {}, Session())


def test_scan_rejects_unrecognized_files_before_opening(tmp_path):
    """The Python boundary validates the selection independently of the frontend."""
    (tmp_path / "unrelated.bin").write_bytes(b"")
    with pytest.raises(ValueError, match="unsupported"):
        check_scan(str(tmp_path))


def test_selected_subset_import_and_cleanup(tmp_path):
    """The default subset can import CT and structures and releases session references."""
    folder = write_dataset(tmp_path)
    descriptors = [{"name": p.name, "size": p.stat().st_size} for p in folder.iterdir()]
    allowed = {r["name"] for r in browser_files(descriptors)["files"] if r["default"]}
    for path in folder.iterdir():
        if path.name not in allowed:
            path.unlink()
    session = Session(auto_plan=False)
    catalog = _scan_voxelplan(session, str(folder))
    patient = catalog["patients"][0]
    _import_voxelplan(
        session,
        {
            "patient": patient["patient"],
            "series": "000",
            "structures": patient["structures"][0]["path"],
            "plan": None,
            "load_dij": False,
        },
    )
    assert session.workspace.ct is not None
    assert session.workspace.cst is not None
    _discard_voxelplan(session)
    assert session._browser_voxelplan is None
    assert Path(folder).exists()  # The worker owns the mount, never delete local inputs.


def test_unknown_selection_refused(tmp_path):
    """A structure selection cannot name a path outside the catalog."""
    folder = write_dataset(tmp_path)
    for path in folder.iterdir():
        if not browser_files([{"name": path.name, "size": path.stat().st_size}])["files"]:
            path.unlink()
    session = Session()
    _scan_voxelplan(session, str(folder))
    with pytest.raises(ValueError, match="Unknown structures"):
        _import_voxelplan(session, {"patient": "synth", "structures": "../other.vdx"})


def test_cube_read_bounded_by_declared_size(monkeypatch):
    """A compressed stream cannot expand beyond its header before a size error."""
    sizes = []

    class ObservedStream(io.BytesIO):
        def read(self, size=-1):
            sizes.append(size)
            return super().read(size)

    monkeypatch.setattr(_readers, "_open_binary", lambda path: ObservedStream(b"x" * 100))
    with pytest.raises(ValueError, match="expected 2"):
        _readers.read_raw_cube("small.ctx.gz", {"dimx": 1, "dimy": 1, "dimz": 1})
    assert sizes == [3]


def test_raw_plan_grid_checked_before_structure_expansion(tmp_path):
    """Plan CTs described by .dif receive the same grid-size check as .hed/HDF5."""
    (tmp_path / "synth105.dif").write_text(
        "Dimension-CT-X 1024\nDimension-CT-Y 1024\nDimension-CT-Z 1024\n"
    )
    (tmp_path / "synth105.ct").touch()
    with pytest.raises(ValueError, match="working memory"):
        check_memory(str(tmp_path), {"structures": "auto"}, Session())


def test_unused_images_and_matrices_do_not_inflate_estimate(tmp_path):
    """Making files available must not charge for datasets the import will never read."""
    folder = write_dataset(tmp_path)
    selection = {"patient": "synth", "series": "000", "structures": None}
    baseline = estimate_memory(str(folder), selection, Session())
    # These can be selected in the first dialog, but are unused by this CT-only import.
    (folder / "synth105_dc.h5").write_bytes(b"not opened")
    (folder / "synth105_1.dij").write_bytes(b"not opened")
    with h5py.File(folder / "synth999_ct.h5", "w") as f:
        f.create_dataset("cube", shape=(1024, 1024, 1024), dtype="float32", chunks=True)
    assert estimate_memory(str(folder), selection, Session()) == baseline


def test_200_mib_decoded_ct_fits_without_duplicate_file_accounting(tmp_path):
    """A 200 MiB float32 CT needs allowances for copies, not a second file/header tally."""
    with h5py.File(tmp_path / "synth105_ct.h5", "w") as f:
        f.create_dataset("cube", shape=(200, 512, 512), dtype="float32", chunks=True)
    estimate = check_memory(str(tmp_path), {"structures": None}, Session())
    assert estimate == 600 * 2**20


def test_labelmap_counts_present_organs_instead_of_reserving_128(tmp_path):
    """A two-organ labelmap only budgets two masks (plus transient resampling buffers)."""
    folder = write_dataset(tmp_path)
    path = folder / "synth.voi"
    labels = np.zeros(16 * 12 * 6, dtype=np.uint8)
    labels[0], labels[1] = 2, 127
    path.write_bytes(labels.tobytes())
    parts = estimate_memory(str(folder), {"structures": str(path)}, Session())
    assert parts["structures"] == labels.size * (3 + 2 * 3 + 8)


def test_dose_choice_controls_estimate(tmp_path):
    """Only a requested dose contributes, and its own source grid determines decoded size."""
    folder = write_dataset(tmp_path)
    selection = {"plan": "105", "structures": None}
    nominal, worst = str(folder / "synth105_dc.h5"), str(folder / "synth105_wc_dc.h5")
    base = estimate_memory(str(folder), selection, Session())
    with_dose = estimate_memory(str(folder), {**selection, "doses": [nominal]}, Session())
    assert base["doses"] == 0
    assert with_dose["doses"] == 8 * 5 * 8 * (4 + 8) + 16 * 12 * 6 * 8
    # An unselected large compressed dose has no effect, even when a different dose is read.
    with h5py.File(folder / "synth105_wc_dc.h5", "w") as f:
        f.create_dataset("cube", shape=(1024, 1024, 1024), dtype="float32", chunks=True)
    assert estimate_memory(str(folder), {**selection, "doses": [nominal]}, Session()) == with_dose
    with pytest.raises(ValueError, match="doses:"):
        check_memory(str(folder), {**selection, "doses": [worst]}, Session())


def test_doses_are_estimated_without_a_plan(tmp_path):
    """Dose files are independent of the plan; unreadable ones are left to the import."""
    folder = write_dataset(tmp_path)
    nominal = str(folder / "synth105_dc.h5")
    parts = estimate_memory(str(folder), {"structures": None, "doses": [nominal]}, Session())
    assert parts["doses"] == 8 * 5 * 8 * (4 + 8) + 16 * 12 * 6 * 8
    parts = estimate_memory(
        str(folder),
        {"structures": None, "doses": [nominal, nominal, str(folder / "none.dos")]},
        Session(),
    )
    assert parts["doses"] == 8 * 5 * 8 * (4 + 8) + 16 * 12 * 6 * 8


def test_dos_dose_next_to_hdf5_dose_is_estimated(tmp_path):
    """The catalog offers a .dos beside an HDF5 dose; its .hed grid must be charged."""
    folder = write_dataset(tmp_path)
    (folder / "synth105.hed").write_text(
        "modality dose\ndata_type float\nnum_bytes 4\ndimx 8\ndimy 8\ndimz 4\n"
    )
    (folder / "synth105.dos").write_bytes(b"not opened")
    catalog = voxelplan_catalog(VoxelplanImporter(folder))
    path = str(folder / "synth105.dos")
    assert path in [dose["path"] for dose in catalog["patients"][0]["doses"]]
    parts = estimate_memory(str(folder), {"plan": "105", "doses": [path]}, Session())
    assert parts["doses"] == 8 * 8 * 4 * (4 + 8) + 16 * 12 * 6 * 8


def test_keep_ct_estimates_only_the_doses_on_the_workspace_ct(tmp_path):
    """Importing doses onto the current CT charges neither a CT nor structures."""
    folder = write_dataset(tmp_path)
    mine = write_dose_pair(folder, "mine")
    _prune(folder)
    session = Session(auto_plan=False)
    _scan_voxelplan(session, str(folder))
    _import_voxelplan(session, {"patient": "synth", "structures": None})
    selection = {"patient": "synth", "keep_ct": True, "doses": [str(mine)]}
    parts = estimate_memory(str(folder), selection, session)
    assert parts["CT"] == 0 and parts["structures"] == 0 and parts["plan / matrix"] == 0
    assert parts["doses"] == 16 * 12 * 6 * 4 + 16 * 12 * 6 * 8 + 16 * 12 * 6 * 8
    with pytest.raises(ValueError, match="needs a CT"):
        estimate_memory(str(folder), selection, Session())


def test_keep_ct_estimates_structures_plan_and_matrix_without_a_ct(tmp_path):
    """Onto the current CT the CT is free, but structures, plan and matrix are charged."""
    folder = write_dataset(tmp_path)
    _prune(folder)
    session = Session(auto_plan=False)
    _scan_voxelplan(session, str(folder))
    _import_voxelplan(session, {"patient": "synth", "structures": None})
    base = {"patient": "synth", "series": "000", "keep_ct": True, "structures": None}
    nothing = estimate_memory(str(folder), base, session)
    assert nothing["CT"] == nothing["structures"] == nothing["plan / matrix"] == 0

    labelmap = str(folder / "synth.voi")
    structures = estimate_memory(str(folder), {**base, "structures": labelmap}, session)
    assert structures["CT"] == 0 and structures["structures"] > 0
    assert (
        structures["structures"]
        == estimate_memory(
            str(folder), {"patient": "synth", "series": "000", "structures": labelmap}, Session()
        )["structures"]
    )

    plan = estimate_memory(str(folder), {**base, "plan": "105", "load_plan": True}, session)
    assert plan["CT"] == 0 and plan["plan / matrix"] > 0
    without_plan = estimate_memory(str(folder), {**base, "plan": "105"}, session)
    assert without_plan["plan / matrix"] == 0
    matrix = estimate_memory(
        str(folder), {**base, "plan": "107", "load_plan": True, "load_dij": True}, session
    )
    header_only = estimate_memory(str(folder), {**base, "plan": "107", "load_plan": True}, session)
    assert matrix["plan / matrix"] > header_only["plan / matrix"] > 0


def test_browser_keep_ct_imports_plan_structures_and_dij_of_a_matching_series(tmp_path):
    """Scanning with a loaded CT marks the series that matches it; the import uses it."""
    folder = write_dataset(tmp_path)
    _prune(folder)
    session = Session(auto_plan=False)
    catalog = _scan_voxelplan(session, str(folder))
    assert catalog["patients"][0]["series"][0]["matches_ct"] is False
    _import_voxelplan(session, {"patient": "synth", "structures": None})
    ct, ws = session.workspace.ct, session.workspace
    catalog = _scan_voxelplan(session, str(folder))
    assert catalog["patients"][0]["series"][0]["matches_ct"] is True
    _import_voxelplan(
        session,
        {
            "patient": "synth",
            "series": "000",
            "keep_ct": True,
            "plan": "107",
            "load_plan": True,
            "load_dij": True,
            "structures": catalog["patients"][0]["structures"][0]["path"],
        },
    )
    assert ws.ct is ct and ws.has("cst", "stf", "pln", "dij", "result")
    assert list(ws.results) == ["synth107"] and ws.active_result == "synth107"
    assert ws.dij.total_num_of_bixels == len(ws.result.fluence)


def test_browser_keep_ct_refuses_structures_and_plan_for_another_grid(tmp_path):
    """Structures and a plan onto a CT of another grid raise grid_mismatch, doses do not."""
    import SimpleITK as sitk

    from pyRadPlan.app import PreconditionError
    from pyRadPlan.ct import validate_ct

    folder = write_dataset(tmp_path)
    _prune(folder)
    session = Session(auto_plan=False)
    _scan_voxelplan(session, str(folder))
    _import_voxelplan(session, {"patient": "synth", "structures": None})
    image = sitk.Image(session.workspace.ct.cube_hu)
    image.SetSpacing((1.0, 1.0, 3.0))
    ct = validate_ct(cube_hu=image)
    session.workspace.ct = ct
    catalog = _scan_voxelplan(session, str(folder))
    assert catalog["patients"][0]["series"][0]["matches_ct"] is False
    for extra in ({"plan": "105", "load_plan": True}, {"structures": "auto"}):
        with pytest.raises(PreconditionError) as error:
            _import_voxelplan(
                session, {"patient": "synth", "series": "000", "keep_ct": True, **extra}
            )
        assert error.value.code == "grid_mismatch"
    assert session.workspace.ct is ct and session.workspace.cst is None
    _import_voxelplan(
        session,
        {
            "patient": "synth",
            "series": "000",
            "keep_ct": True,
            "doses": [str(folder / "synth105_dc.h5")],
        },
    )
    assert list(session.workspace.results) == ["synth105_dc"]


def test_browser_keep_ct_selection_is_validated_like_the_normal_import(tmp_path):
    """A keep_ct selection may only name series, plan, structures and doses of the catalog."""
    folder = _prune(write_dataset(tmp_path))
    session = Session(auto_plan=False)
    _scan_voxelplan(session, str(folder))
    _import_voxelplan(session, {"patient": "synth", "structures": None})
    keep = {"patient": "synth", "keep_ct": True}
    for field, value in (("series", "042"), ("plan", "999"), ("structures", "../x.vdx")):
        with pytest.raises(ValueError, match=f"Unknown {field}"):
            _import_voxelplan(session, {**keep, field: value})
    assert not session.workspace.has("cst", "stf")


def test_browser_import_of_doses_and_keep_ct(tmp_path):
    """Doses are chosen by path from the catalog, also onto the current CT."""
    folder = write_dataset(tmp_path)
    mine = write_dose_pair(folder, "mine", peak=2.0)
    _prune(folder)
    session = Session(auto_plan=False)
    catalog = _scan_voxelplan(session, str(folder))
    offered = {dose["label"]: dose["path"] for dose in catalog["patients"][0]["doses"]}
    assert {"synth105_dc.h5", "mine.dos"} <= set(offered)
    _import_voxelplan(
        session,
        {"patient": "synth", "structures": None, "doses": [offered["synth105_dc.h5"]]},
    )
    ct = session.workspace.ct
    assert list(session.workspace.results) == ["synth105_dc"]
    _import_voxelplan(
        session, {"patient": "synth", "keep_ct": True, "doses": [offered["mine.dos"]]}
    )
    assert session.workspace.ct is ct
    assert list(session.workspace.results) == ["synth105_dc", "mine"]
    assert not Path(str(mine)).samefile(offered["synth105_dc.h5"])


def test_unknown_dose_refused(tmp_path):
    """A dose selection cannot name a path outside the catalog of the patient."""
    (tmp_path / "scanned").mkdir()
    folder = _prune(write_dataset(tmp_path / "scanned"))
    outside = write_dose_pair(tmp_path, "outside")
    session = Session()
    _scan_voxelplan(session, str(folder))
    for path in (str(outside), "../outside.dos", "synth105_dc.h5"):
        with pytest.raises(ValueError, match="Unknown dose"):
            _import_voxelplan(session, {"patient": "synth", "doses": [path]})
    assert session.workspace.ct is None


def test_keep_ct_needs_a_ct_in_the_browser(tmp_path):
    """Importing onto the current CT needs a CT in the workspace."""
    folder = _prune(write_dataset(tmp_path))
    session = Session()
    _scan_voxelplan(session, str(folder))
    with pytest.raises(ValueError, match="needs a CT"):
        _import_voxelplan(
            session,
            {"patient": "synth", "keep_ct": True, "doses": [str(folder / "synth105_dc.h5")]},
        )


def test_extra_and_unclassified_headers_and_doses_are_rows():
    """Extra headers/doses and hand-named .hed/.dos files are offered; extra reports are not."""
    result = browser_files(
        [
            {"name": name, "size": size}
            for name, size in (
                ("f/synth101_phys.dos", 10),
                ("f/synth101_phys.hed", 10),
                ("f/synth101_phys.dvh", 10),
                ("f/mine.dos", 10 * 2**20),
                ("f/MINE.HED", 10),
                ("f/SYNTH000_F01.HED", 10),
                ("f/mine.hed.bak", 10),
                ("f/mine.txt", 10),
                ("f/synth000.hed.xml", 10),
            )
        ]
    )
    rows = {row["name"]: row for row in result["files"]}
    assert set(rows) == {
        "synth101_phys.dos",
        "synth101_phys.hed",
        "mine.dos",
        "MINE.HED",
        "SYNTH000_F01.HED",
        "synth000.hed.xml",
    }
    assert result["ignored"] == 3
    assert (rows["synth101_phys.dos"]["kind"], rows["synth101_phys.dos"]["patient"]) == (
        "dos",
        "synth",
    )
    assert (rows["mine.dos"]["kind"], rows["mine.dos"]["patient"]) == ("dos", "")
    assert (rows["MINE.HED"]["kind"], rows["MINE.HED"]["patient"]) == ("hed", "")
    assert rows["MINE.HED"]["default"] and rows["mine.dos"]["default"]
    assert rows["SYNTH000_F01.HED"]["kind"] == "hed"


def test_scan_accepts_the_files_the_browser_offers(tmp_path):
    """check_scan accepts hand-named doses, their headers and extra doses of a plan."""
    folder = write_dataset(tmp_path)
    write_dose_pair(folder, "mine")
    write_dose_pair(folder, "synth105_phys")
    for path in list(folder.iterdir()):
        if not browser_files([{"name": path.name, "size": path.stat().st_size}])["files"]:
            path.unlink()
    assert (folder / "mine.dos").exists() and (folder / "synth105_phys.hed").exists()
    check_scan(str(folder))


def test_header_metadata_not_counted_as_an_additional_image(tmp_path):
    """The raw source and its .hed describe one CT, including gzip's decoded size."""
    folder = write_dataset(tmp_path)
    parts = estimate_memory(str(folder), {"series": "000"}, Session())
    assert parts["CT"] == 16 * 12 * 6 * 12


def test_live_budget_replaces_fixed_one_gib_limit(tmp_path):
    """A 1.5 GiB working estimate fits on a lightly used 4 GiB runtime."""
    with h5py.File(tmp_path / "synth105_ct.h5", "w") as f:
        f.create_dataset("cube", shape=(512, 512, 512), dtype="float32", chunks=True)
    context = {
        "heap_used_bytes": 200 * 2**20,
        "heap_limit_bytes": 2**32 - 65536,
        "probe_bytes": 2**32,
        "device_bytes": 8 * 2**30,
        "allocator_measured": True,
    }
    budget = import_memory_budget(context)
    assert 3 * 2**30 < budget["budget_bytes"] < 4 * 2**30
    assert budget["basis"] == "allocator"
    assert check_memory(str(tmp_path), {}, Session(), context) == 1536 * 2**20
    with pytest.raises(ValueError, match="estimated import budget"):
        check_memory(str(tmp_path), {}, Session(), {**context, "heap_used_bytes": 3 * 2**30})


def test_budget_uses_small_device_or_low_probe():
    """Large virtual-memory reservations are not evidence of physical RAM."""
    context = {"heap_used_bytes": 128 * 2**20, "heap_limit_bytes": 2**32 - 65536}
    small = import_memory_budget({**context, "device_bytes": 2 * 2**30})
    assert small["budget_bytes"] == (1024 - 128 - 256) * 2**20
    low = import_memory_budget({**context, "probe_bytes": 512 * 2**20})
    assert low["budget_bytes"] == 128 * 2**20
    assert import_memory_budget({**context, "probe_bytes": 0})["budget_bytes"] == 0


def test_missing_memory_information_has_explicit_fallback():
    """Missing or non-finite counters cannot produce an unbounded budget."""
    for context in (None, {}, {"heap_used_bytes": float("nan"), "heap_limit_bytes": 2**32}):
        result = import_memory_budget(context)
        assert result["basis"] == "fallback"
        assert result["budget_bytes"] == 2**30


def test_existing_data_not_charged_twice_with_allocator_budget(tmp_path, monkeypatch):
    """Live usage includes existing arrays; compare only incremental import work."""
    from pyRadPlan.app import _voxelplan_browser  # noqa: PLC0415

    monkeypatch.setattr(
        _voxelplan_browser,
        "estimate_memory",
        lambda *a: {
            "CT": 800 * 2**20,
            "existing CT / structures / matrices": 1500 * 2**20,
        },
    )
    context = {"heap_used_bytes": 2**30, "heap_limit_bytes": 2**32 - 65536}
    assert check_memory(str(tmp_path), {}, Session(), context) == 800 * 2**20
