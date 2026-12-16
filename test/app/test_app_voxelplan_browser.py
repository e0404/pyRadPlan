"""Browser selection and preallocation checks, without reading full source files."""

from pathlib import Path
import io

import h5py
import numpy as np
import pytest
from voxelplan_synthetic import write_dataset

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
    base = estimate_memory(str(folder), selection, Session())
    with_dose = estimate_memory(str(folder), {**selection, "doses": ["dc"]}, Session())
    assert base["doses"] == 0
    assert with_dose["doses"] > 0
    # An unselected large compressed dose has no effect, even when a different dose is read.
    with h5py.File(folder / "synth105_wc_dc.h5", "w") as f:
        f.create_dataset("cube", shape=(1024, 1024, 1024), dtype="float32", chunks=True)
    assert estimate_memory(str(folder), {**selection, "doses": ["dc"]}, Session()) == with_dose
    with pytest.raises(ValueError, match="doses:"):
        check_memory(str(folder), {**selection, "doses": ["wc_dc"]}, Session())


def test_dos_dose_next_to_hdf5_dose_is_estimated(tmp_path):
    """The catalog offers "dos" beside an HDF5 dose; its .hed grid must be charged."""
    folder = write_dataset(tmp_path)
    (folder / "synth105.hed").write_text(
        "modality dose\ndata_type float\nnum_bytes 4\ndimx 8\ndimy 8\ndimz 4\n"
    )
    (folder / "synth105.dos").write_bytes(b"not opened")
    catalog = voxelplan_catalog(VoxelplanImporter(folder))
    plan = next(p for p in catalog["patients"][0]["plans"] if p["plan"] == "105")
    assert "dos" in plan["doses"]
    parts = estimate_memory(str(folder), {"plan": "105", "doses": ["dos"]}, Session())
    assert parts["doses"] == 8 * 8 * 4 * (4 + 8) + 16 * 12 * 6 * 8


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
