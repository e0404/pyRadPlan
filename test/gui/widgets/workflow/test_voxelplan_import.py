"""Tests for the Voxelplan import dialog and the routing of Load Folder / Load File to it."""

import pytest
from PySide6.QtWidgets import QDialog, QFileDialog
from voxelplan_synthetic import write_dataset, write_dij_only_plan, write_second_series

from pyRadPlan.app._io import voxelplan_catalog
from pyRadPlan.gui.widgets.workflow import WorkflowWidget
from pyRadPlan.gui.widgets.workflow import _workflow_widget as wf
from pyRadPlan.gui.widgets.workflow._voxelplan_import_dialog import (
    VoxelplanImportDialog,
    plan_label,
)
from pyRadPlan.gui.workspace import WorkspaceManager
from pyRadPlan.io.voxelplan import VoxelplanImporter


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    return write_dataset(tmp_path_factory.mktemp("voxelplan_gui"))


@pytest.fixture
def catalog(dataset):
    return voxelplan_catalog(VoxelplanImporter(dataset))


@pytest.fixture
def dialog(qapp, dataset, catalog):
    return VoxelplanImportDialog(VoxelplanImporter(dataset), catalog=catalog)


def _plan_entry(catalog, number):
    return next(p for p in catalog["patients"][0]["plans"] if p["plan"] == number)


class TestDialog:
    def test_plan_label_describes_the_plan(self, catalog):
        assert plan_label(_plan_entry(catalog, "105")) == (
            "105 — 2 fields (stf+bwf, siemens), dose, DVH"
        )
        assert plan_label(_plan_entry(catalog, "108")) == "108 — 2 fields (bwf)"
        assert "no steering" in plan_label({**_plan_entry(catalog, "108"), "stf": 0, "bwf": 0})

    def test_defaults_without_a_single_plan(self, dialog):
        assert dialog._patient_combo.count() == 1
        assert dialog._plan_combo.itemData(0) is None
        assert dialog._plan_combo.count() == 7
        assert dialog.selection() == {
            "patient": "synth",
            "series": "000",
            "plan": None,
            "structures": "auto",
            "constraints": "auto",
            "load_plan": False,
            "radiation_mode": None,
            "machine": None,
            "energy_tolerance": 1.0,
            "load_dij": False,
            "doses": [],
        }
        assert not dialog._import_plan.isEnabled()
        assert not any(check.isEnabled() for check in dialog._dose_checks.values())

    def test_choosing_a_plan_sets_the_defaults(self, dialog):
        dialog._plan_combo.setCurrentIndex(dialog._plan_combo.findData("105"))
        sel = dialog.selection()
        assert sel["plan"] == "105" and sel["load_plan"] is True
        assert sel["doses"] == ["dc"]
        checks = dialog._dose_checks
        assert checks["bc_dc"].isEnabled() and not checks["bc_dc"].isChecked()
        assert not checks["wc_dc"].isEnabled() and not checks["dos"].isEnabled()
        checks["bc_dc"].setChecked(True)
        assert dialog.selection()["doses"] == ["dc", "bc_dc"]

    def test_dij_checkbox(self, dialog):
        box = dialog._import_dij
        dialog._plan_combo.setCurrentIndex(dialog._plan_combo.findData("105"))
        assert not box.isEnabled() and not dialog.selection()["load_dij"]
        dialog._plan_combo.setCurrentIndex(dialog._plan_combo.findData("107"))
        assert box.isEnabled() and not box.isChecked()
        assert "MB)" in box.text() and "~" in box.text()
        assert not dialog.selection()["load_dij"]
        box.setChecked(True)
        assert dialog.selection()["load_dij"] is True
        dialog._import_plan.setChecked(False)
        assert not box.isEnabled() and not dialog.selection()["load_dij"]

    def test_dij_only_plan_can_be_imported(self, qapp, tmp_path):
        folder = write_dij_only_plan(write_dataset(tmp_path), [-10.0, -33.0, -1.0])
        importer = VoxelplanImporter(folder)
        dialog = VoxelplanImportDialog(importer, catalog=voxelplan_catalog(importer))
        dialog._plan_combo.setCurrentIndex(dialog._plan_combo.findData("111"))
        assert dialog._import_plan.isEnabled() and dialog._import_plan.isChecked()
        assert dialog._import_dij.isEnabled()
        dialog._import_dij.setChecked(True)
        selection = dialog.selection()
        assert selection["load_plan"] and selection["load_dij"]

    def test_plan_without_steering_or_doses_imports_no_plan(self, dialog):
        dialog._plan_combo.setCurrentIndex(dialog._plan_combo.findData("107"))
        assert dialog.selection()["doses"] == []
        dialog._import_plan.setChecked(False)
        assert dialog.selection()["load_plan"] is False
        assert not dialog._machine_combo.isEnabled()

    def test_preselected_plan(self, qapp, dataset, catalog):
        dialog = VoxelplanImportDialog(None, catalog=catalog, patient="synth", plan="107")
        assert dialog.selection()["plan"] == "107"

    def test_a_single_complete_plan_is_preselected(self, qapp, catalog):
        single = {
            **catalog,
            "patients": [
                {
                    **catalog["patients"][0],
                    "plans": [_plan_entry(catalog, "105")],
                }
            ],
        }
        assert VoxelplanImportDialog(None, catalog=single).selection()["plan"] == "105"

    def test_structure_and_constraint_choices(self, dialog):
        labels = [
            dialog._structures_combo.itemText(i) for i in range(dialog._structures_combo.count())
        ]
        assert labels[:2] == ["Auto", "None"]
        assert any("synth000.vdx" in label for label in labels) and labels[-1].startswith("Browse")
        dialog._structures_combo.setCurrentIndex(1)
        assert dialog.selection()["structures"] is None
        dialog._constraints_combo.setCurrentIndex(1)
        assert dialog.selection()["constraints"].endswith("synth000.cst")

    def test_browsing_adds_a_file(self, dialog, dataset, monkeypatch):
        path = str(dataset / "synth105.voi")
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (path, ""))
        combo = dialog._structures_combo
        combo.activated.emit(combo.count() - 1)
        assert dialog.selection()["structures"] == path

    def test_cancelled_browse_keeps_the_choice(self, dialog, monkeypatch):
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("", ""))
        combo = dialog._structures_combo
        combo.setCurrentIndex(combo.count() - 1)
        combo.activated.emit(combo.count() - 1)
        assert dialog.selection()["structures"] == "auto"

    def test_mode_lists_its_machines(self, dialog, monkeypatch):
        monkeypatch.setattr(
            "pyRadPlan.machines.get_available_machines",
            lambda mode=None, **kw: {"protons": ["Generic", "HIT"]},
        )
        assert dialog._machine_combo.count() == 2
        dialog._mode_combo.setCurrentIndex(dialog._mode_combo.findData("protons"))
        names = [dialog._machine_combo.itemText(i) for i in range(dialog._machine_combo.count())]
        assert names[0] == "Generic (default)" and names[-1].startswith("Browse")
        assert names[1:] == ["HIT", "Browse .mat…"]
        assert dialog.selection()["radiation_mode"] == "protons"
        assert dialog.selection()["machine"] is None
        dialog._machine_combo.setCurrentIndex(1)
        assert dialog.selection()["machine"] == "HIT"

    def test_browsed_machine_is_a_path(self, dialog, dataset, monkeypatch):
        path = str(dataset / "protons_Mine.mat")
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (path, ""))
        combo = dialog._machine_combo
        combo.activated.emit(combo.count() - 1)
        assert dialog.selection()["machine"] == path

    def test_energy_tolerance_has_a_hint(self, dialog):
        assert "siemens" in dialog._tolerance.toolTip()
        dialog._tolerance.setValue(5.0)
        assert dialog.selection()["energy_tolerance"] == 5.0

    def test_several_patients(self, qapp, catalog):
        other = {**catalog["patients"][0], "patient": "other", "plans": []}
        several = {"patients": [catalog["patients"][0], other], "patient": "synth"}
        dialog = VoxelplanImportDialog(None, catalog=several)
        assert dialog._patient_combo.count() == 2
        dialog._patient_combo.setCurrentIndex(1)
        sel = dialog.selection()
        assert sel["patient"] == "other" and sel["plan"] is None
        assert dialog._plan_combo.count() == 1


@pytest.fixture
def widget(qapp, monkeypatch):
    def synchronous(self, fn, on_success=None, on_error=None, **kwargs):
        try:
            value = fn()
        except BaseException as exc:  # noqa: BLE001
            if on_error is not None:
                on_error(exc)
                return
            raise
        if on_success is not None:
            on_success(value)

    monkeypatch.setattr(wf.WorkflowWidget, "_run_in_thread", synchronous)
    return WorkflowWidget(WorkspaceManager())


class TestRouting:
    def test_load_folder_opens_the_voxelplan_dialog(self, widget, dataset, monkeypatch):
        opened = []
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(dataset))
        monkeypatch.setattr(
            WorkflowWidget,
            "_open_voxelplan_import_dialog",
            lambda self, directory, **kw: opened.append((directory, kw)),
        )
        widget._on_load_folder()
        assert opened == [(str(dataset), {})]

    def test_load_folder_without_data_says_so(self, widget, tmp_path, monkeypatch):
        warned = []
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(tmp_path))
        monkeypatch.setattr(wf.QMessageBox, "warning", lambda *a: warned.append(a))
        widget._on_load_folder()
        assert "Voxelplan" in warned[0][2]

    def test_load_file_opens_the_dialog_of_its_folder(self, widget, dataset, monkeypatch):
        opened = []
        monkeypatch.setattr(
            QFileDialog, "getOpenFileName", lambda *a, **k: (str(dataset / "synth105.pln"), "")
        )
        monkeypatch.setattr(
            WorkflowWidget,
            "_open_voxelplan_import_dialog",
            lambda self, directory, **kw: opened.append((directory, kw)),
        )
        widget._on_load_file()
        assert len(opened) == 1
        assert opened[0][1] == {
            "patient": "synth",
            "file_path": str(dataset / "synth105.pln"),
        }

    @pytest.mark.parametrize(
        "filename, series, plan, hu",
        [("synth001.hed", "001", None, 1234), ("synth105.pln", "000", "105", -100)],
    )
    def test_file_selection_survives_scan_and_import(
        self, widget, tmp_path, monkeypatch, filename, series, plan, hu
    ):
        folder = write_dataset(tmp_path)
        write_second_series(folder)
        monkeypatch.setattr(
            QFileDialog, "getOpenFileName", lambda *a, **k: (str(folder / filename), "")
        )
        shown = []

        def accept(self):
            shown.append(self.selection())
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(VoxelplanImportDialog, "exec", accept)
        warned = []
        monkeypatch.setattr(wf.QMessageBox, "warning", lambda *a: warned.append(a))
        widget._on_load_file()
        assert shown[0]["series"] == series and shown[0]["plan"] == plan
        assert widget.session.workspace.ct.cube_hu[0, 0, 0] == hu
        assert not warned

    def test_import_runs_scan_dialog_and_import(self, widget, dataset, monkeypatch):
        shown = []

        def accept(self):
            shown.append(self.selection())
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(VoxelplanImportDialog, "exec", accept)
        warned = []
        monkeypatch.setattr(wf.QMessageBox, "warning", lambda *a: warned.append(a))
        widget._open_voxelplan_import_dialog(str(dataset), patient="synth", plan="105")
        assert shown[0]["plan"] == "105" and shown[0]["load_plan"] is True
        ws = widget.session.workspace
        assert ws.has("ct", "cst", "stf", "pln", "result")
        assert list(ws.results) == ["current", "KonRad_dose"]
        assert not warned

    def test_a_failing_plan_is_shown_to_the_user(self, widget, dataset, monkeypatch):
        monkeypatch.setattr(
            VoxelplanImportDialog, "exec", lambda self: QDialog.DialogCode.Accepted
        )
        original = VoxelplanImportDialog.selection
        monkeypatch.setattr(
            VoxelplanImportDialog,
            "selection",
            lambda self: {**original(self), "machine": "NoSuchMachine"},
        )
        warned = []
        monkeypatch.setattr(wf.QMessageBox, "warning", lambda *a: warned.append(a))
        widget._open_voxelplan_import_dialog(str(dataset), patient="synth", plan="107")
        assert widget.session.workspace.has("ct", "cst")
        assert not widget.session.workspace.has("stf")
        assert len(warned) == 1 and "plan 107 was not imported" in warned[0][2]

    def test_empty_catalog_warns(self, widget, monkeypatch):
        warned = []
        monkeypatch.setattr(wf.QMessageBox, "warning", lambda *a: warned.append(a))
        widget._start_voxelplan_import(None, {"patients": [], "patient": None})
        assert warned

    def test_cancel_imports_nothing(self, widget, dataset, monkeypatch):
        monkeypatch.setattr(
            VoxelplanImportDialog, "exec", lambda self: QDialog.DialogCode.Rejected
        )
        widget._open_voxelplan_import_dialog(str(dataset))
        assert not widget.session.workspace.has("ct")
