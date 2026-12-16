"""Tests for the Voxelplan import dialog and the routing of Load Folder / Load File to it."""

import shutil

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QAbstractItemView, QApplication, QDialog, QFileDialog, QMessageBox
from voxelplan_synthetic import (
    write_dataset,
    write_dij_only_plan,
    write_dose_pair,
    write_second_series,
)

from pyRadPlan.app._io import voxelplan_catalog
from pyRadPlan.gui.widgets.workflow import WorkflowWidget
from pyRadPlan.gui.widgets.workflow import _workflow_widget as wf
from pyRadPlan.gui.widgets.workflow import _voxelplan_import_dialog as dialog_module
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


def _rows(dialog):
    """The dose table as ``(file, plan, type, checked)`` per row."""
    table = dialog._dose_table
    return [
        (
            table.item(row, 0).text(),
            table.item(row, 1).text(),
            table.item(row, 2).text(),
            table.item(row, 0).checkState() == Qt.CheckState.Checked,
        )
        for row in range(table.rowCount())
    ]


def _checked(dialog):
    return [row[0] for row in _rows(dialog) if row[3]]


def _check(dialog, label, checked=True):
    table = dialog._dose_table
    row = next(r for r in range(table.rowCount()) if table.item(r, 0).text() == label)
    state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
    table.item(row, 0).setCheckState(state)


def _choose_plan(dialog, plan):
    dialog._plan_combo.setCurrentIndex(dialog._plan_combo.findData(plan))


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
            "keep_ct": False,
        }
        assert not dialog._import_plan.isEnabled()
        assert _checked(dialog) == []

    def test_choosing_a_plan_sets_the_defaults(self, dialog, dataset):
        dialog._plan_combo.setCurrentIndex(dialog._plan_combo.findData("105"))
        sel = dialog.selection()
        assert sel["plan"] == "105" and sel["load_plan"] is True
        assert sel["doses"] == [str(dataset / "synth105_dc.h5")]
        _check(dialog, "synth105_bc_dc.h5")
        assert dialog.selection()["doses"] == [
            str(dataset / "synth105_bc_dc.h5"),
            str(dataset / "synth105_dc.h5"),
        ]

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


class TestDoseTable:
    @pytest.fixture
    def folder(self, dataset, tmp_path):
        folder = tmp_path / "doses"
        shutil.copytree(dataset, folder)
        write_dose_pair(folder, "synth106")
        write_dose_pair(folder, "mine")
        return folder

    @pytest.fixture
    def with_doses(self, qapp, folder):
        importer = VoxelplanImporter(folder)
        return VoxelplanImportDialog(importer, catalog=voxelplan_catalog(importer))

    def test_table_layout(self, dialog):
        table = dialog._dose_table
        headers = [table.horizontalHeaderItem(c).text() for c in range(table.columnCount())]
        assert headers == ["File", "Plan", "Type"]
        assert table.editTriggers() == QAbstractItemView.EditTrigger.NoEditTriggers
        assert table.selectionBehavior() == QAbstractItemView.SelectionBehavior.SelectRows
        assert table.horizontalHeader().stretchLastSection()
        assert table.minimumHeight() == table.maximumHeight() > 0
        assert dialog._add_dose_button.text() == "Add .dos files…"

    def test_rows_describe_the_catalog(self, dialog, dataset):
        assert _rows(dialog) == [
            ("synth105_bc_dc.h5", "105", "Best case (_bc_dc.h5)", False),
            ("synth105_dc.h5", "105", "Nominal (_dc.h5)", False),
        ]
        item = dialog._dose_table.item(1, 0)
        assert item.data(Qt.ItemDataRole.UserRole) == str(dataset / "synth105_dc.h5")
        assert "synth105_dc" in item.toolTip()
        assert not item.flags() & Qt.ItemFlag.ItemIsEditable

    def test_unplanned_doses_show_a_dash(self, with_doses):
        rows = {row[0]: row for row in _rows(with_doses)}
        assert rows["mine.dos"][1:3] == ("—", "Dose cube (.dos)")
        assert rows["synth106.dos"][1] == "106"

    def test_the_primary_dose_of_the_plan_is_checked(self, with_doses, folder):
        assert _checked(with_doses) == []
        _choose_plan(with_doses, "105")
        assert _checked(with_doses) == ["synth105_dc.h5"]
        _choose_plan(with_doses, "106")
        assert _checked(with_doses) == ["synth106.dos"]
        assert with_doses.selection()["doses"] == [str(folder / "synth106.dos")]
        _choose_plan(with_doses, "107")
        assert _checked(with_doses) == []
        _choose_plan(with_doses, None)
        assert with_doses.selection()["doses"] == []

    def test_doses_are_independent_of_the_plan(self, with_doses, folder):
        _check(with_doses, "synth105_bc_dc.h5")
        assert with_doses.selection()["plan"] is None
        assert with_doses.selection()["doses"] == [str(folder / "synth105_bc_dc.h5")]

    def test_plan_change_resets_catalog_rows_but_not_added_ones(
        self, with_doses, folder, monkeypatch
    ):
        added = write_dose_pair(folder, "later")
        monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *a, **k: ([str(added)], ""))
        with_doses._add_dose_button.click()
        _choose_plan(with_doses, "105")
        _check(with_doses, "synth105_bc_dc.h5")
        _check(with_doses, "synth106.dos")
        _choose_plan(with_doses, "106")
        assert _checked(with_doses) == ["synth106.dos", "later.dos"]
        _check(with_doses, "later.dos", False)
        _choose_plan(with_doses, "105")
        assert _checked(with_doses) == ["synth105_dc.h5"]

    def test_adding_files(self, with_doses, folder, monkeypatch):
        added = write_dose_pair(folder, "later")
        calls = []

        def pick(*args, **kwargs):
            calls.append((args[1:], kwargs))
            return [str(added), str(folder / "mine.dos"), str(folder / "synth105_dc.h5")], ""

        monkeypatch.setattr(QFileDialog, "getOpenFileNames", pick)
        with_doses._add_dose_button.click()
        assert calls[0][0][0] == "Add KonRad dose files" and "*.dos" in calls[0][0][2]
        rows = _rows(with_doses)
        assert [r[0] for r in rows].count("later.dos") == 1
        assert [r[0] for r in rows].count("mine.dos") == 1
        assert _checked(with_doses) == ["mine.dos", "synth105_dc.h5", "later.dos"]
        later = next(r for r in rows if r[0] == "later.dos")
        assert later[1:3] == ("—", "Dose cube (.dos)")
        count = len(rows)
        with_doses._add_dose_button.click()
        assert len(_rows(with_doses)) == count
        assert with_doses.selection()["doses"][-1] == str(added)

    def test_a_file_without_header_is_refused_with_a_warning(
        self, with_doses, folder, monkeypatch
    ):
        (folder / "headerless.dos").write_bytes(b"x")
        warned = []
        monkeypatch.setattr(dialog_module.QMessageBox, "warning", lambda *a: warned.append(a))
        monkeypatch.setattr(
            QFileDialog, "getOpenFileNames", lambda *a, **k: ([str(folder / "headerless.dos")], "")
        )
        count = len(_rows(with_doses))
        with_doses._add_dose_button.click()
        assert len(_rows(with_doses)) == count
        assert "headerless.hed" in warned[0][2]

    def test_cancelled_add_changes_nothing(self, with_doses, monkeypatch):
        monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *a, **k: ([], ""))
        before = _rows(with_doses)
        with_doses._add_dose_button.click()
        assert _rows(with_doses) == before

    def test_added_rows_survive_a_patient_change(self, qapp, folder, monkeypatch):
        importer = VoxelplanImporter(folder)
        catalog = voxelplan_catalog(importer)
        other = {**catalog["patients"][0], "patient": "other", "plans": [], "doses": []}
        dialog = VoxelplanImportDialog(
            None, catalog={"patients": [catalog["patients"][0], other], "patient": "synth"}
        )
        added = write_dose_pair(folder, "later")
        monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *a, **k: ([str(added)], ""))
        dialog._add_dose_button.click()
        _check(dialog, "mine.dos", False)
        dialog._patient_combo.setCurrentIndex(1)
        assert _rows(dialog) == [("later.dos", "—", "Dose cube (.dos)", True)]
        dialog._patient_combo.setCurrentIndex(0)
        rows = {row[0]: row for row in _rows(dialog)}
        assert rows["later.dos"][3] and not rows["mine.dos"][3]
        assert "synth105_dc.h5" in rows and len(rows) == len(_rows(dialog))

    def test_a_given_dose_is_the_one_checked(self, qapp, folder):
        importer = VoxelplanImporter(folder)
        catalog = voxelplan_catalog(importer)
        dose = str(folder / "mine.dos")
        dialog = VoxelplanImportDialog(None, catalog=catalog, plan="105", dose=dose)
        assert dialog.selection()["doses"] == [dose]
        assert dialog.selection()["plan"] == "105" and not dialog.selection()["keep_ct"]

    def test_a_given_dose_outside_the_catalog_is_added(self, qapp, folder, tmp_path):
        other = tmp_path / "other"
        other.mkdir()
        dose = str(write_dose_pair(other, "elsewhere"))
        importer = VoxelplanImporter(folder)
        dialog = VoxelplanImportDialog(None, catalog=voxelplan_catalog(importer), dose=dose)
        assert dialog.selection()["doses"] == [dose]
        assert _rows(dialog)[-1] == ("elsewhere.dos", "—", "Dose cube (.dos)", True)

    def test_a_given_dose_without_header_warns(self, qapp, folder, monkeypatch):
        (folder / "headerless.dos").write_bytes(b"x")
        warned = []
        monkeypatch.setattr(dialog_module.QMessageBox, "warning", lambda *a: warned.append(a))
        importer = VoxelplanImporter(folder)
        dialog = VoxelplanImportDialog(
            None, catalog=voxelplan_catalog(importer), dose=str(folder / "headerless.dos")
        )
        assert dialog.selection()["doses"] == [] and len(warned) == 1


class TestCurrentCt:
    def test_no_current_ct_without_a_workspace_ct(self, dialog):
        texts = [dialog._series_combo.itemText(i) for i in range(dialog._series_combo.count())]
        assert not any("Current CT" in text for text in texts)
        assert not dialog._keep_ct()

    def test_offered_with_a_workspace_ct(self, qapp, catalog):
        dialog = VoxelplanImportDialog(None, catalog=catalog, has_ct=True)
        assert dialog._series_combo.itemText(0) == "Current CT (import doses only)"
        assert dialog._series_combo.isEnabled()
        assert not dialog._keep_ct() and dialog.selection()["series"] == "000"
        assert dialog.selection()["keep_ct"] is False

    def test_choosing_it_limits_the_import_to_doses(self, qapp, catalog, dataset):
        dialog = VoxelplanImportDialog(None, catalog=catalog, has_ct=True, plan="107")
        assert dialog._import_plan.isEnabled() and dialog._import_plan.isChecked()
        assert dialog._import_dij.isEnabled()
        dialog._import_dij.setChecked(True)
        _check(dialog, "synth105_dc.h5")
        dialog._series_combo.setCurrentIndex(0)
        disabled = (
            dialog._structures_combo,
            dialog._constraints_combo,
            dialog._plan_combo,
            dialog._import_plan,
            dialog._import_dij,
            dialog._mode_combo,
            dialog._machine_combo,
            dialog._tolerance,
        )
        assert not any(widget.isEnabled() for widget in disabled)
        assert dialog._patient_combo.isEnabled() and dialog._dose_table.isEnabled()
        selection = dialog.selection()
        assert selection["keep_ct"] is True
        assert selection["series"] is None and selection["plan"] is None
        assert selection["structures"] is None
        assert selection["load_plan"] is False and selection["load_dij"] is False
        assert selection["doses"] == [str(dataset / "synth105_dc.h5")]
        dialog._series_combo.setCurrentIndex(1)
        assert dialog._structures_combo.isEnabled() and dialog._plan_combo.isEnabled()
        assert dialog._import_plan.isEnabled() and dialog._import_plan.isChecked()
        assert dialog._import_dij.isEnabled() and dialog._machine_combo.isEnabled()
        assert dialog.selection()["plan"] == "107" and dialog.selection()["keep_ct"] is False
        assert dialog.selection()["load_plan"] and dialog.selection()["load_dij"]

    def test_a_given_dose_preselects_it(self, qapp, catalog, dataset):
        dose = str(dataset / "synth105_bc_dc.h5")
        dialog = VoxelplanImportDialog(None, catalog=catalog, has_ct=True, dose=dose)
        selection = dialog.selection()
        assert selection["keep_ct"] is True and selection["doses"] == [dose]
        assert not dialog._plan_combo.isEnabled()

    def test_the_choice_survives_a_patient_change(self, qapp, catalog):
        other = {**catalog["patients"][0], "patient": "other"}
        dialog = VoxelplanImportDialog(
            None,
            catalog={"patients": [catalog["patients"][0], other], "patient": "synth"},
            has_ct=True,
        )
        dialog._series_combo.setCurrentIndex(0)
        dialog._patient_combo.setCurrentIndex(1)
        assert dialog._keep_ct() and not dialog._plan_combo.isEnabled()
        dialog._series_combo.setCurrentIndex(1)
        dialog._patient_combo.setCurrentIndex(0)
        assert not dialog._keep_ct() and dialog._plan_combo.isEnabled()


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
        assert "Voxelplan" in warned[0][2] and "subfolders" in warned[0][2]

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

    @pytest.fixture
    def mixed(self, dataset, tmp_path):
        folder = tmp_path / "mixed"
        shutil.copytree(dataset, folder)
        (folder / "stray.dcm").write_bytes(b"\0" * 128 + b"DICM")
        return folder

    def _record_openers(self, monkeypatch):
        opened = []
        monkeypatch.setattr(
            WorkflowWidget,
            "_open_voxelplan_import_dialog",
            lambda self, directory, **kw: opened.append(("voxelplan", directory)),
        )
        monkeypatch.setattr(
            WorkflowWidget,
            "_open_dicom_import_dialog",
            lambda self, directory: opened.append(("dicom", directory)),
        )
        return opened

    @pytest.mark.parametrize(
        "answer, expected", [("voxelplan", "voxelplan"), ("dicom", "dicom"), (None, None)]
    )
    def test_a_folder_of_both_asks_which_to_import(
        self, widget, mixed, monkeypatch, answer, expected
    ):
        opened = self._record_openers(monkeypatch)
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(mixed))
        asked = []
        monkeypatch.setattr(
            WorkflowWidget, "_ask_folder_kind", lambda self: asked.append(1) or answer
        )
        widget._on_load_folder()
        assert len(asked) == 1
        assert opened == ([] if expected is None else [(expected, str(mixed))])

    def test_a_folder_of_one_kind_is_not_asked_about(self, widget, dataset, monkeypatch):
        opened = self._record_openers(monkeypatch)
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(dataset))
        monkeypatch.setattr(WorkflowWidget, "_ask_folder_kind", lambda self: pytest.fail("asked"))
        widget._on_load_folder()
        assert opened == [("voxelplan", str(dataset))]

    @pytest.mark.parametrize(
        "label, expected",
        [("Voxelplan / KonRad", "voxelplan"), ("DICOM", "dicom"), ("Cancel", None)],
    )
    def test_the_question_offers_both_kinds(self, widget, monkeypatch, label, expected):
        seen, errors = {}, []

        def answer():
            box = QApplication.activeModalWidget()
            try:
                seen.update(
                    text=box.text(),
                    icon=box.icon(),
                    buttons=[b.text().replace("&", "") for b in box.buttons()],
                    default=box.defaultButton().text(),
                )
                button = next(b for b in box.buttons() if b.text().replace("&", "") == label)
                button.click()
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                box.reject()

        QTimer.singleShot(0, answer)
        assert widget._ask_folder_kind() == expected
        assert not errors
        assert seen["text"] == (
            "This folder holds DICOM files and Voxelplan / KonRad data. Which should be imported?"
        )
        assert seen["icon"] == QMessageBox.Icon.Question
        assert seen["buttons"] == ["Voxelplan / KonRad", "DICOM", "Cancel"]
        assert seen["default"] == "Voxelplan / KonRad"

    def test_load_file_opens_the_dialog_with_a_dos_file(self, widget, dataset, monkeypatch):
        opened = []
        dos = str(dataset / "synth105.dos")
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (dos, ""))
        monkeypatch.setattr(
            WorkflowWidget,
            "_open_voxelplan_import_dialog",
            lambda self, directory, **kw: opened.append((directory, kw)),
        )
        widget._on_load_file()
        assert opened == [
            (str(dataset.resolve()), {"patient": "synth", "file_path": dos, "dose": dos})
        ]

    def test_a_dos_file_is_imported_onto_the_current_ct(
        self, widget, dataset, tmp_path, monkeypatch
    ):
        folder = tmp_path / "dos"
        shutil.copytree(dataset, folder)
        mine = write_dose_pair(folder, "mine", peak=3.0)
        widget.session.execute(
            widget.session.prepare(
                "import_voxelplan",
                importer=VoxelplanImporter(folder),
                selection={"patient": "synth", "structures": "auto", "doses": []},
            )
        )
        ws = widget.session.workspace
        ct, cst = ws.ct, ws.cst
        shown = []

        def accept(self):
            shown.append(self.selection())
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(VoxelplanImportDialog, "exec", accept)
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(mine), ""))
        warned = []
        monkeypatch.setattr(wf.QMessageBox, "warning", lambda *a: warned.append(a))
        widget._on_load_file()
        assert shown[0]["keep_ct"] is True and shown[0]["doses"] == [str(mine)]
        assert ws.ct is ct and ws.cst is cst
        assert list(ws.results) == ["mine"]
        assert ws.results["mine"]["physical_dose"].values[5, 3, 2] == pytest.approx(3.0)
        assert not warned

    def test_a_dos_file_without_a_ct_starts_a_new_patient(
        self, widget, dataset, tmp_path, monkeypatch
    ):
        folder = tmp_path / "dos"
        shutil.copytree(dataset, folder)
        mine = write_dose_pair(folder, "synth105")
        shown = []

        def accept(self):
            shown.append(self.selection())
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(VoxelplanImportDialog, "exec", accept)
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(mine), ""))
        widget._on_load_file()
        assert shown[0]["keep_ct"] is False and shown[0]["plan"] == "105"
        assert shown[0]["doses"] == [str(mine)]
        ws = widget.session.workspace
        assert ws.has("ct", "cst", "stf", "pln") and list(ws.results) == ["current", "synth105"]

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
        assert list(ws.results) == ["current", "synth105_dc"]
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
