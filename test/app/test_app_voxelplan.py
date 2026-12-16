"""App layer of the Voxelplan / KonRad import (folder kinds, catalog, session operations)."""

import shutil
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
from voxelplan_synthetic import (
    write_dataset,
    write_dij_only_plan,
    write_dose_pair,
    write_second_series,
)

from pyRadPlan.app import PreconditionError, Session
from pyRadPlan.app import _io
from pyRadPlan.app._io import (
    FOLDER_KINDS,
    collect_load_notes,
    folder_kind,
    folder_kinds,
    import_formats,
    is_voxelplan_file,
    load_filter,
    load_path_data,
    summarize_notes,
    voxelplan_catalog,
    voxelplan_dose_entry,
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
        assert folder_kinds(folder)[:2] == ["dicom", "voxelplan"]
        assert detect_format(folder) == "dcm"

    def test_kinds_lists_every_match_in_priority_order(self, dataset, tmp_path):
        assert folder_kinds(dataset) == ["voxelplan"]
        assert folder_kinds(tmp_path) == []
        folder = tmp_path / "mixed"
        shutil.copytree(dataset, folder)
        sitk.WriteImage(sitk.Image(4, 4, 2, sitk.sitkInt16), str(folder / "extra.nii.gz"))
        assert folder_kinds(folder) == ["voxelplan", "images"]
        (folder / "stray.dcm").write_bytes(b"\0" * 128 + b"DICM")
        assert folder_kinds(folder) == ["dicom", "voxelplan", "images"]
        assert folder_kind(folder) == "dicom"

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
        assert p105["has_dose"] and "doses" not in p105
        assert p105["has_dvh"] and p105["has_cst"] and p105["has_voi"] and p105["complete"]
        assert plans["107"]["machines"] == ["hcl"] and not plans["107"]["has_dose"]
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
            "dose": None,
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

    def test_doses_of_the_dataset(self, dataset):
        (patient,) = voxelplan_catalog(VoxelplanImporter(dataset))["patients"]
        assert [
            (d["plan"], d["label"], d["kind"], d["name"], d["primary"]) for d in patient["doses"]
        ] == [
            ("105", "synth105_bc_dc.h5", "bc_dc", "synth105_bc_dc", False),
            ("105", "synth105_dc.h5", "dc", "synth105_dc", True),
        ]
        assert patient["doses"][0]["path"] == str(dataset / "synth105_bc_dc.h5")

    def test_dose_files_of_plans_series_and_the_folder(self, dataset, tmp_path):
        folder = tmp_path / "doses"
        shutil.copytree(dataset, folder)
        write_dose_pair(folder, "synth105")
        write_dose_pair(folder, "synth105_phys")
        write_dose_pair(folder, "synth106")
        write_dose_pair(folder, "synth107", modality="ct")
        (folder / "synth108.dos").write_bytes(b"no header")
        write_dose_pair(folder, "synth000_ser")
        write_dose_pair(folder, "mine")
        (folder / "orphan.dos").write_bytes(b"no header")
        catalog = voxelplan_catalog(VoxelplanImporter(folder))
        (patient,) = catalog["patients"]
        assert [
            (d["plan"], d["label"], d["kind"], d["name"], d["primary"]) for d in patient["doses"]
        ] == [
            (None, "mine.dos", "dos", "mine", False),
            (None, "synth000_ser.dos", "dos", "synth000_ser", False),
            ("105", "synth105.dos", "dos", "synth105", False),
            ("105", "synth105_bc_dc.h5", "bc_dc", "synth105_bc_dc", False),
            ("105", "synth105_dc.h5", "dc", "synth105_dc", True),
            ("105", "synth105_phys.dos", "dos", "synth105_phys", False),
            ("106", "synth106.dos", "dos", "synth106", True),
        ]
        plans = {p["plan"]: p for p in patient["plans"]}
        assert plans["105"]["has_dose"] and plans["106"]["has_dose"]
        assert not plans["107"]["has_dose"] and not plans["108"]["has_dose"]

    def test_unclaimed_dose_files_are_offered_to_every_patient(self, dataset, tmp_path):
        folder = tmp_path / "two"
        folder.mkdir()
        for name in ("synth000.hed", "synth000.ctx"):
            (folder / name).write_bytes((dataset / name).read_bytes())
            (folder / name.replace("synth", "other")).write_bytes((dataset / name).read_bytes())
        write_dose_pair(folder, "mine")
        write_dose_pair(folder, "other101")
        catalog = voxelplan_catalog(VoxelplanImporter(folder))
        offered = {p["patient"]: [d["label"] for d in p["doses"]] for p in catalog["patients"]}
        assert offered == {"other": ["mine.dos", "other101.dos"], "synth": ["mine.dos"]}

    def test_upper_case_dose_files(self, dataset, tmp_path):
        folder = tmp_path / "vms"
        folder.mkdir()
        for name in ("synth000.hed", "synth000.ctx", "synth105.pln"):
            (folder / name.upper()).write_bytes((dataset / name).read_bytes())
        write_dose_pair(folder, "SYNTH105")
        (patient,) = voxelplan_catalog(VoxelplanImporter(folder))["patients"]
        assert [(d["plan"], d["label"], d["primary"]) for d in patient["doses"]] == [
            ("105", "SYNTH105.dos", True)
        ]

    def test_dose_entry_of_a_hand_picked_file(self, dataset, tmp_path):
        folder = tmp_path / "hand"
        folder.mkdir()
        path = write_dose_pair(folder, "quasimodo101_phys")
        assert voxelplan_dose_entry(path) == {
            "path": str(path),
            "label": "quasimodo101_phys.dos",
            "kind": "dos",
            "plan": None,
            "name": "quasimodo101_phys",
            "primary": False,
        }
        write_dose_pair(folder, "image", modality="ct")
        (folder / "headerless.dos").write_bytes(b"x")
        with pytest.raises(ValueError, match="not a .dos file"):
            voxelplan_dose_entry(dataset / "synth105_dc.h5")
        with pytest.raises(ValueError, match=r"headerless\.hed .* not found"):
            voxelplan_dose_entry(folder / "headerless.dos")
        with pytest.raises(ValueError, match="describes a CT"):
            voxelplan_dose_entry(folder / "image.dos")

    def test_dos_file_choice(self, dataset, tmp_path):
        folder = tmp_path / "choice"
        shutil.copytree(dataset, folder)
        write_dose_pair(folder, "mine")
        catalog = voxelplan_catalog(VoxelplanImporter(folder))
        dos = folder / "synth105.dos"
        assert voxelplan_file_choice(dos) == {
            "directory": str(folder.resolve()),
            "patient": "synth",
            "plan": "105",
            "series": None,
            "dose": str(dos),
        }
        assert voxelplan_file_choice(dos, catalog)["plan"] == "105"
        unplanned = voxelplan_file_choice(folder / "synth999.dos", catalog)
        assert unplanned["patient"] == "synth" and unplanned["plan"] is None
        assert unplanned["dose"] == str(folder / "synth999.dos")
        assert voxelplan_file_choice(folder / "other105.dos", catalog)["plan"] is None
        named = voxelplan_file_choice(folder / "mine.dos", catalog)
        assert (named["patient"], named["plan"], named["series"]) == (None, None, None)
        assert voxelplan_file_choice(folder / "synth105.pln")["dose"] is None

    def test_dos_files_are_routed_to_the_import(self, dataset, tmp_path):
        folder = tmp_path / "routing"
        folder.mkdir()
        write_dose_pair(folder, "quasimodo101")
        write_dose_pair(folder, "mine")
        (folder / "alone.dos").write_bytes(b"no header")
        assert is_voxelplan_file(folder / "quasimodo101.dos")
        assert is_voxelplan_file(folder / "QUASIMODO101.DOS")
        assert is_voxelplan_file(folder / "mine.dos")
        assert not is_voxelplan_file(folder / "alone.dos")
        assert not is_voxelplan_file(folder / "mine.txt")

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
            doses=[str(dataset / "synth105_dc.h5"), str(dataset / "synth105_bc_dc.h5")],
        )
        assert list(session.workspace.results) == ["current", "synth105_dc", "synth105_bc_dc"]
        assert session.workspace.active_result == "current"
        dose = session.workspace.results["synth105_dc"]["physical_dose"].values
        assert dose.GetSize() == session.workspace.ct.cube_hu.GetSize()

    def test_doses_without_plan_import(self, session, dataset):
        _import(
            session, dataset, plan="105", load_plan=False, doses=[str(dataset / "synth105_dc.h5")]
        )
        assert not session.workspace.has("stf")
        assert list(session.workspace.results) == ["synth105_dc"]
        assert session.workspace.active_result == "synth105_dc"

    def test_doses_do_not_need_a_plan(self, session, dataset):
        _import(session, dataset, plan=None, doses=[str(dataset / "synth105_bc_dc.h5")])
        assert not session.workspace.has("pln")
        assert list(session.workspace.results) == ["synth105_bc_dc"]

    def test_dos_files_from_any_folder_become_results(self, session, dataset, tmp_path):
        other = tmp_path / "elsewhere"
        other.mkdir()
        mine = write_dose_pair(other, "mine", peak=2.0)
        _import(session, dataset, doses=[str(mine)])
        image = session.workspace.results["mine"]["physical_dose"].values
        assert image.GetSize() == session.workspace.ct.cube_hu.GetSize()
        assert image[5, 3, 2] == pytest.approx(2.0)

    def test_dose_names_are_unique_within_the_import(self, session, dataset, tmp_path):
        paths = []
        for index in range(3):
            folder = tmp_path / f"f{index}"
            folder.mkdir()
            paths.append(str(write_dose_pair(folder, "dose", peak=float(index + 1))))
        _import(session, dataset, doses=[*paths, paths[0]])
        results = session.workspace.results
        assert list(results) == ["dose", "dose_2", "dose_3"]
        peaks = [results[name]["physical_dose"].values[5, 3, 2] for name in results]
        assert peaks == pytest.approx([1.0, 2.0, 3.0])

    def test_a_dose_named_like_the_plan_result_is_renamed(self, session, dataset, tmp_path):
        path = write_dose_pair(tmp_path, "current")
        _import(session, dataset, doses=[str(path)])
        assert list(session.workspace.results) == ["current_2"]

    def test_missing_dose_is_reported(self, session, dataset, tmp_path):
        messages = _import(
            session,
            dataset,
            doses=[str(dataset / "synth105_wc_dc.h5"), str(tmp_path / "nowhere.dos")],
        )
        assert len(messages) == 2
        assert messages[0].startswith("The dose synth105_wc_dc.h5 was not imported: ")
        assert messages[1].startswith("The dose nowhere.dos was not imported: ")
        assert session.workspace.has("ct") and not session.workspace.results

    def test_a_failing_dose_keeps_the_others(self, session, dataset, tmp_path):
        bad = write_dose_pair(tmp_path, "bad", header_name="elsewhere")
        messages = _import(session, dataset, doses=[str(bad), str(dataset / "synth105_dc.h5")])
        assert len(messages) == 1 and "bad.hed" in messages[0]
        assert list(session.workspace.results) == ["synth105_dc"]

    def test_keep_ct_adds_the_doses_to_the_workspace(self, session, dataset, tmp_path):
        _import(
            session,
            dataset,
            plan="105",
            structures="auto",
            load_plan=True,
            doses=[str(dataset / "synth105_dc.h5")],
        )
        ws = session.workspace
        ct, cst, pln = ws.ct, ws.cst, ws.pln
        mine = write_dose_pair(tmp_path, "mine", peak=3.0)
        messages = _import(
            session,
            dataset,
            keep_ct=True,
            series=None,
            plan=None,
            structures=None,
            doses=[str(mine), str(dataset / "synth105_dc.h5")],
        )
        assert messages == []
        assert ws.ct is ct and ws.cst is cst and ws.pln is pln
        assert list(ws.results) == ["current", "synth105_dc", "mine", "synth105_dc_2"]
        assert ws.active_result == "current"
        assert ws.results["mine"]["physical_dose"].values[5, 3, 2] == pytest.approx(3.0)

    def test_keep_ct_ignores_everything_but_the_doses(self, session, dataset):
        _import(session, dataset, structures=None)
        ct = session.workspace.ct
        _import(
            session,
            dataset,
            keep_ct=True,
            plan="105",
            structures="auto",
            load_plan=True,
            load_dij=True,
            doses=[str(dataset / "synth105_dc.h5")],
        )
        ws = session.workspace
        assert ws.ct is ct
        assert not ws.has("cst", "stf", "pln", "dij")
        assert list(ws.results) == ["synth105_dc"]

    def test_keep_ct_without_doses_changes_nothing(self, session, dataset):
        _import(session, dataset, structures=None)
        messages = _import(session, dataset, keep_ct=True, doses=[])
        assert messages == ["No dose was selected."]
        assert session.workspace.present() == {"ct"} and not session.workspace.results

    def test_keep_ct_needs_a_ct(self, session, dataset):
        scan = _scan(session, dataset)
        with pytest.raises(PreconditionError) as error:
            session.prepare(
                "import_voxelplan",
                importer=scan["importer"],
                selection={"keep_ct": True, "doses": [str(dataset / "synth105_dc.h5")]},
            )
        assert error.value.code == "no_ct"

    @pytest.mark.parametrize(
        "selection, total",
        [
            ({"plan": None, "structures": None}, 1),
            ({"plan": "105", "load_plan": True, "doses": ["dc"]}, 4),
            ({"plan": "107", "load_plan": True, "load_dij": True, "doses": ["dc", "bc"]}, 6),
            ({"plan": "105", "load_plan": True, "machine": "NoSuchMachine", "load_dij": True}, 4),
            ({"keep_ct": True, "doses": ["dc", "bc", "missing"]}, 3),
        ],
    )
    def test_progress_steps_add_up(self, session, dataset, monkeypatch, selection, total):
        warnings.simplefilter("ignore")
        names = {"dc": "synth105_dc.h5", "bc": "synth105_bc_dc.h5", "missing": "none.dos"}
        selection = {
            "structures": "auto",
            **selection,
            "doses": [str(dataset / names[d]) for d in selection.get("doses", [])],
        }
        if selection.get("keep_ct"):
            _import(session, dataset, structures=None)
        seen = []
        original = VoxelplanImporter.progress

        @contextmanager
        def spy(self, name, total=None, **kwargs):
            counter = {"total": total, "advanced": 0}
            seen.append(counter)
            with original(self, name, total, **kwargs) as handle:

                class Handle:
                    def advance(self, n=1):
                        counter["advanced"] += n
                        handle.advance(n)

                yield Handle()

        monkeypatch.setattr(VoxelplanImporter, "progress", spy)
        _import(session, dataset, **selection)
        (counter,) = seen
        assert counter["advanced"] == counter["total"]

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
        _import(
            session, dataset, plan="105", load_plan=True, doses=[str(dataset / "synth105_dc.h5")]
        )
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
        assert row["label"] == "Voxelplan / KonRad plan, CT header or dose (*.pln, *.hed, *.dos)"
        assert row["extensions"] == [".pln", ".hed", ".dos"]
        assert set(row["objects"]) == {"ct", "cst", "stf", "pln", "result", "dose"}
        assert row["available"] and "dialog" in row["note"]

    def test_load_filter_lists_it(self):
        assert "*.pln" in load_filter()
        assert "*.dos" in load_filter() and "*.DOS" in load_filter()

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
