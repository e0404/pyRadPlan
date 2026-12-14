"""App layer of the Voxelplan / KonRad import (folder kinds, catalog, session operations)."""

import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
from voxelplan_synthetic import write_dataset, write_dij_only_plan, write_second_series

from pyRadPlan.app import Session
from pyRadPlan.app import _io
from pyRadPlan.app._io import (
    FOLDER_KINDS,
    collect_load_notes,
    folder_kind,
    import_formats,
    is_voxelplan_file,
    load_filter,
    load_path_data,
    summarize_notes,
    voxelplan_catalog,
    voxelplan_file_choice,
)
from pyRadPlan.app._results import loaded_results
from pyRadPlan.io._factory import detect_format
from pyRadPlan.io.voxelplan import VoxelplanImporter

DICOM_DIR = Path(__file__).parents[1] / "data" / "dicom"


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    return write_dataset(tmp_path_factory.mktemp("voxelplan_app"))


@pytest.fixture(scope="module")
def dij_only(tmp_path_factory):
    folder = write_dataset(tmp_path_factory.mktemp("voxelplan_app_dij"))
    return write_dij_only_plan(folder, np.array([-10.0, -33.0, -1.0]))


@pytest.fixture
def session():
    return Session(auto_plan=False)


def _scan(session, folder, patient=None):
    return session.execute(session.prepare("scan_voxelplan", directory=folder, patient=patient))


def _import(session, folder, **selection):
    scan = _scan(session, folder)
    return session.execute(
        session.prepare("import_voxelplan", importer=scan["importer"], selection=selection)
    )


class TestFolderKind:
    def test_priority_order(self):
        assert [kind for kind, _ in FOLDER_KINDS] == ["dicom", "voxelplan", "images"]

    def test_voxelplan(self, dataset):
        assert folder_kind(dataset) == "voxelplan"
        assert detect_format(dataset) == "voxelplan"

    def test_dicom_wins_over_voxelplan(self, dataset, tmp_path):
        folder = tmp_path / "both"
        shutil.copytree(dataset, folder)
        for path in DICOM_DIR.glob("**/*.dcm"):
            shutil.copy(path, folder / path.name)
        assert VoxelplanImporter.handles_directory(folder)
        assert folder_kind(folder) == "dicom"
        assert detect_format(folder) == "dcm"

    def test_images(self, tmp_path):
        image = sitk.Image(4, 4, 2, sitk.sitkInt16)
        sitk.WriteImage(image, str(tmp_path / "ct.nii.gz"))
        assert folder_kind(tmp_path) == "images"

    def test_voxelplan_wins_over_images(self, dataset, tmp_path):
        folder = tmp_path / "mixed"
        shutil.copytree(dataset, folder)
        sitk.WriteImage(sitk.Image(4, 4, 2, sitk.sitkInt16), str(folder / "extra.nii.gz"))
        assert folder_kind(folder) == "voxelplan"

    def test_none(self, tmp_path):
        assert folder_kind(tmp_path) is None


class TestCatalog:
    def test_patient_series_and_plans(self, dataset):
        catalog = voxelplan_catalog(VoxelplanImporter(dataset))
        assert catalog["patient"] == "synth"
        (patient,) = catalog["patients"]
        assert [s["series"] for s in patient["series"]] == ["000"]
        assert patient["series"][0]["size"] == [16, 12, 6]
        plans = {p["plan"]: p for p in patient["plans"]}
        assert set(plans) == {"105", "106", "107", "108", "109", "110"}
        p105 = plans["105"]
        assert p105["has_pln"] and p105["stf"] == 2 and p105["bwf"] == 2
        assert p105["machines"] == ["siemens"]
        assert p105["doses"] == ["dc", "bc_dc"]
        assert p105["has_dvh"] and p105["has_cst"] and p105["has_voi"] and p105["complete"]
        assert plans["107"]["machines"] == ["hcl"] and plans["107"]["doses"] == []
        assert plans["108"]["stf"] == 0 and plans["108"]["bwf"] == 2
        assert not plans["109"]["has_pln"] and not plans["109"]["complete"]

    def test_structure_and_constraint_files(self, dataset):
        (patient,) = voxelplan_catalog(VoxelplanImporter(dataset))["patients"]
        names = {s["label"]: s for s in patient["structures"]}
        assert {"synth000.vdx", "synth.voibits", "synth.voi", "synth105.voi"} <= set(names)
        assert names["synth000.vdx"]["kind"] == "vdx"
        assert names["synth105.voi"]["origin"] == "plan 105"
        assert {c["label"] for c in patient["constraints"]} == {"synth000.cst", "synth105.cst"}

    def test_preselected_patient(self, dataset):
        importer = VoxelplanImporter(dataset)
        assert voxelplan_catalog(importer, "synth")["patient"] == "synth"
        assert voxelplan_catalog(importer, "unknown")["patient"] == "synth"

    def test_file_choice(self, dataset):
        choice = voxelplan_file_choice(dataset / "synth105.pln")
        assert choice == {
            "directory": str(dataset.resolve()),
            "patient": "synth",
            "plan": "105",
            "series": None,
        }
        assert is_voxelplan_file(dataset / "synth105.pln")
        assert is_voxelplan_file(dataset / "synth000.hed")
        assert not is_voxelplan_file(dataset / "notes.pln")
        assert not is_voxelplan_file(dataset / "synth105.cst")

    def test_scanned_file_choice_distinguishes_series_and_plan_headers(self, tmp_path):
        folder = write_dataset(tmp_path)
        header = write_second_series(folder)
        # A plan can have a header claiming modality ct, without a corresponding .ctx.
        (folder / "synth105.hed").write_bytes(header.read_bytes())
        catalog = voxelplan_catalog(VoxelplanImporter(folder))
        choice = voxelplan_file_choice(header, catalog)
        assert choice["series"] == "001" and choice["plan"] is None
        for suffix in (".pln", ".hed"):
            choice = voxelplan_file_choice(folder / f"synth105{suffix}", catalog)
            assert choice["plan"] == "105" and choice["series"] is None

    def test_scan_operation_returns_importer_and_catalog(self, session, dataset):
        scan = _scan(session, dataset, "synth")
        assert isinstance(scan["importer"], VoxelplanImporter)
        assert scan["catalog"]["patients"][0]["plans"]


class TestImport:
    def test_ct_and_structures_only(self, session, dataset):
        warnings_ = _import(session, dataset, patient="synth", plan=None, structures="auto")
        assert warnings_ == []
        assert session.workspace.present() == {"ct", "cst"}

    def test_no_structures(self, session, dataset):
        _import(session, dataset, structures=None)
        assert session.workspace.present() == {"ct"}

    def test_explicit_structure_file(self, session, dataset):
        _import(session, dataset, structures=str(dataset / "synth.voibits"))
        assert session.workspace.has("ct", "cst")

    def test_plan_and_weights(self, session, dataset):
        _import(session, dataset, plan="105", structures="auto", load_plan=True, doses=[])
        assert session.workspace.has("ct", "cst", "stf", "pln", "result")
        assert list(session.workspace.results) == ["current"]

    def test_plan_files_are_accepted(self, session, dataset):
        _import(session, dataset, plan=str(dataset / "synth105.pln"), load_plan=True)
        assert session.workspace.has("stf", "pln")

    def test_catalog_describes_the_dij(self, dataset):
        catalog = voxelplan_catalog(VoxelplanImporter(dataset))
        plans = {p["plan"]: p for p in catalog["patients"][0]["plans"]}
        assert plans["107"]["dij"] == 1 and plans["107"]["has_dij"]
        assert plans["105"]["dij"] == 1 and not plans["105"]["has_dij"]
        assert plans["108"]["dij"] == 0 and plans["108"]["dij_mb"] == 0
        size = (dataset / "synth107_1.dij").stat().st_size
        assert plans["107"]["dij_mb"] == round(size / 2**20)

    def test_dij_import_reaches_the_workspace(self, session, dataset):
        warnings.simplefilter("ignore")
        _import(session, dataset, plan="107", load_plan=True, load_dij=True, structures=None)
        ws = session.workspace
        assert ws.has("ct", "stf", "pln", "dij", "result")
        assert ws.dij.total_num_of_bixels == len(ws.result.fluence)

    def test_dij_is_not_imported_by_default(self, session, dataset):
        warnings.simplefilter("ignore")
        _import(session, dataset, plan="107", load_plan=True)
        assert not session.workspace.has("dij")

    def test_catalog_counts_dij_only_plans_as_steered(self, dij_only):
        catalog = voxelplan_catalog(VoxelplanImporter(dij_only))
        plan = next(p for p in catalog["patients"][0]["plans"] if p["plan"] == "111")
        assert plan["has_steering"] and plan["complete"] and plan["has_dij"]
        assert plan["stf"] == 0 and plan["bwf"] == 0 and plan["dij"] == 2

    def test_dij_only_plan_import_has_no_weights(self, session, dij_only):
        warnings.simplefilter("ignore")
        _import(session, dij_only, plan="111", load_plan=True, load_dij=True)
        ws = session.workspace
        assert ws.has("ct", "stf", "pln", "dij") and not ws.has("result")
        assert ws.dij.total_num_of_bixels == 7

    def test_isocenter_choice_is_passed_on(self, session, dij_only):
        warnings.simplefilter("ignore")
        _import(session, dij_only, plan="111", load_plan=True, isocenter="pln")
        iso = session.workspace.stf.beams[0].iso_center
        np.testing.assert_allclose(iso, [-15.0, -29.0, -9.0])

    def test_failing_dij_keeps_the_plan(self, session, dataset):
        warnings.simplefilter("ignore")
        _import(session, dataset, plan="105", load_plan=True, load_dij=True)
        ws = session.workspace
        assert ws.has("stf", "pln", "result") and not ws.has("dij")

    def test_doses_are_results_of_their_own(self, session, dataset):
        _import(
            session,
            dataset,
            plan="105",
            structures="auto",
            load_plan=True,
            doses=["dc", "bc_dc"],
        )
        assert list(session.workspace.results) == ["current", "KonRad_dose", "KonRad_best_case"]
        assert session.workspace.active_result == "current"
        dose = session.workspace.results["KonRad_dose"]["physical_dose"].values
        assert dose.GetSize() == session.workspace.ct.cube_hu.GetSize()

    def test_doses_without_plan_import(self, session, dataset):
        _import(session, dataset, plan="105", load_plan=False, doses=["dc"])
        assert not session.workspace.has("stf")
        assert list(session.workspace.results) == ["KonRad_dose"]
        assert session.workspace.active_result == "KonRad_dose"

    def test_missing_dose_is_reported(self, session, dataset):
        messages = _import(session, dataset, plan="105", load_plan=False, doses=["wc_dc"])
        assert any("worst case" in message for message in messages)

    def test_failing_plan_keeps_ct_and_structures(self, session, dataset):
        events = []
        session.add_listener(events.append)
        messages = _import(
            session,
            dataset,
            plan="107",
            structures="auto",
            load_plan=True,
            machine="NoSuchMachine",
        )
        assert session.workspace.has("ct", "cst")
        assert not session.workspace.has("stf", "pln")
        assert len(messages) == 1 and "plan 107 was not imported" in messages[0]
        warned = [e["message"] for e in events if e["event"] == "log" and e.get("report")]
        assert warned == messages

    def test_machine_name_and_tolerance_are_used(self, session, dataset):
        _import(
            session,
            dataset,
            plan="107",
            load_plan=True,
            radiation_mode="protons",
            machine="Generic",
            energy_tolerance=0.5,
        )
        assert session.workspace.pln.radiation_mode == "protons"

    @pytest.mark.parametrize("given, used", [(0.0, 0.0), (None, 1.0), (0.5, 0.5)])
    def test_zero_energy_tolerance_is_kept(self, session, dataset, monkeypatch, given, used):
        seen = []
        load_plan = VoxelplanImporter.load_plan

        def spy(self, *args, **kwargs):
            seen.append(kwargs["energy_tolerance"])
            return load_plan(self, *args, **kwargs)

        monkeypatch.setattr(VoxelplanImporter, "load_plan", spy)
        _import(session, dataset, plan="107", load_plan=True, energy_tolerance=given)
        assert seen == [used]

    def test_new_import_replaces_the_patient(self, session, dataset):
        _import(session, dataset, plan="105", load_plan=True, doses=["dc"])
        _import(session, dataset, plan=None)
        assert session.workspace.present() == {"ct", "cst"}
        assert not session.workspace.results


class TestLoadNotes:
    def test_summarize_collapses_numbers_and_repeats(self):
        notes = summarize_notes(
            ["Field 1: odd column", "Field 2: odd column", "Field 2: odd column", "Other"]
        )
        assert notes == ["Field 1: odd column (and 1 similar)", "Other"]

    def test_only_package_user_warnings_are_collected(self):
        def compute():
            warnings.warn_explicit("third party", UserWarning, "site-packages/lib.py", 1)
            warnings.warn("deprecated", DeprecationWarning, stacklevel=1)
            from pyRadPlan.app import _io as module

            warnings.warn_explicit("ours", UserWarning, module.__file__, 1)
            return {"ct": None}

        assert collect_load_notes(compute)["load_notes"] == ["ours"]

    def test_load_path_surfaces_importer_warnings(self, session, dataset, tmp_path):
        folder = tmp_path / "single"
        folder.mkdir()
        for name in ("synth000.hed", "synth000.hed.xml", "synth000.ctx", "synth105.pln"):
            shutil.copy(dataset / name, folder / name)
        for name in ("synth105_1.stf", "synth105_2.stf", "synth105_1.bwf", "synth105_2.bwf"):
            shutil.copy(dataset / name, folder / name)
        assert any("No structures" in n for n in load_path_data(folder)["load_notes"])
        messages = session.execute(session.prepare("load_path", path=folder))
        assert any("No structures" in message for message in messages)
        assert session.workspace.has("ct", "stf")

    def test_plain_loads_have_no_notes(self, dataset):
        assert "load_notes" not in load_path_data(dataset)


class TestFormats:
    def test_row(self):
        (row,) = [r for r in import_formats() if r["format"] == "voxelplan"]
        assert row["label"].startswith("Voxelplan / KonRad")
        assert row["extensions"] == [".pln", ".hed"]
        assert set(row["objects"]) == {"ct", "cst", "stf", "pln", "result", "dose"}
        assert row["available"] and "dialog" in row["note"]

    def test_load_filter_lists_it(self):
        assert "*.pln" in load_filter()

    def test_available_in_the_browser_without_sitk_file_io(self, monkeypatch):
        """The browser uses Voxelplan readers, not SimpleITK file IO."""
        monkeypatch.setattr(_io, "running_in_pyodide", lambda: True)
        monkeypatch.setattr(_io, "sitk_missing", lambda *args: "No file IO")
        (row,) = [r for r in import_formats() if r["format"] == "voxelplan"]
        assert row["available"] and "Load Folder" in row["note"]


class TestLoadedResults:
    def test_dose_next_to_a_plan_result(self):
        from pyRadPlan.result import PlanResult

        image = sitk.Image(2, 2, 2, sitk.sitkFloat32)
        results, active = loaded_results({"result": PlanResult(fluence=np.ones(3)), "dose": image})
        assert list(results) == ["current", "imported"] and active is None

    def test_doses_mapping(self):
        image = sitk.Image(2, 2, 2, sitk.sitkFloat32)
        results, active = loaded_results({"doses": {"A": image, "B": image}})
        assert list(results) == ["A", "B"] and active == "A"

    def test_a_bare_dose_is_unchanged(self):
        image = sitk.Image(2, 2, 2, sitk.sitkFloat32)
        results, active = loaded_results({"dose": image})
        assert list(results) == ["imported"] and active is None
