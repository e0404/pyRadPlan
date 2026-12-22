"""The Export dialogs and the workflow's Export… / File > Export DICOM… flows."""

import pydicom
import pytest
import SimpleITK as sitk
from PySide6.QtWidgets import QDialog, QMessageBox

from pyRadPlan.app._export import export_options
from pyRadPlan.gui.widgets.workflow import WorkflowWidget
from pyRadPlan.gui.widgets.workflow import _export_dialog, _workflow_widget
from pyRadPlan.gui.widgets.workflow._export_dialog import ExportDialog, ExportKindDialog
from pyRadPlan.gui.workspace import WorkspaceManager


@pytest.fixture
def widget(qapp, monkeypatch):
    """A workflow widget with TG119 and a dose; saves run synchronously."""
    ws = WorkspaceManager()
    w = WorkflowWidget(ws)
    w.session.load_phantom("TG119")
    ws.result = {"physical_dose": sitk.Cast(ws.ct.cube_hu, sitk.sitkFloat32) * 0.0 + 2.0}
    monkeypatch.setattr(w, "_run_save", lambda operation, title: w.session.execute(operation))
    return w


def _spec(session, kind):
    return next(k for k in export_options(session)["kinds"] if k["kind"] == kind)


def test_kind_dialog_offers_the_available_kinds(qapp):
    kinds = [
        {
            "kind": "dicom",
            "label": "DICOM",
            "description": "d",
            "available": False,
            "reason": "no",
        },
        {
            "kind": "binary",
            "label": "Binary",
            "description": "b",
            "available": True,
            "reason": None,
        },
    ]
    dialog = ExportKindDialog(kinds)
    buttons = dialog._group.buttons()
    assert not buttons[0].isEnabled() and "no" in buttons[0].toolTip()
    assert dialog.kind() == "binary"
    none = ExportKindDialog([{**kinds[0]}])
    assert none.kind() is None


def test_parts_dialog_follows_the_spec(widget):
    spec = _spec(widget.session, "dicom")
    dialog = ExportDialog(spec)
    assert dialog.windowTitle() == "Export DICOM"
    plan = dialog._parts["plan"]
    assert not plan.isEnabled() and not plan.isChecked() and "Not available" in plan.toolTip()
    assert dialog._parts["doses"].isChecked() and dialog._doses["physical_dose"].isEnabled()
    dialog._parts["doses"].setChecked(False)
    assert not dialog._doses["physical_dose"].isEnabled()
    dialog._options["structure_format"].setCurrentIndex(1)
    dialog._options["anonymize"].setChecked(True)
    assert dialog.selection() == {
        "kind": "dicom",
        "parts": ["ct", "cst"],
        "doses": ["physical_dose"],
        "options": {"structure_format": "seg", "dose_grid": True, "dvh": False, "anonymize": True},
    }

    workspace = ExportDialog(_spec(widget.session, "workspace"))
    ct = workspace._parts["ct"]
    assert ct.isChecked() and not ct.isEnabled()


def test_parts_dialog_needs_a_part(widget):
    dialog = ExportDialog(_spec(widget.session, "binary"))
    for box in dialog._parts.values():
        box.setChecked(False)
    dialog.accept()
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert "at least one" in dialog._status.text()


def test_export_dicom_writes_the_folder_and_asks_before_replacing(widget, tmp_path, monkeypatch):
    monkeypatch.setattr(
        _export_dialog.ExportDialog, "exec", lambda self: QDialog.DialogCode.Accepted
    )
    monkeypatch.setattr(
        _workflow_widget.QFileDialog, "getExistingDirectory", lambda *a, **k: str(tmp_path)
    )
    widget.export_dicom()
    modalities = {
        str(pydicom.dcmread(p, stop_before_pixels=True).Modality) for p in tmp_path.glob("*.dcm")
    }
    assert modalities == {"CT", "RTSTRUCT", "RTDOSE"}

    asked = []
    monkeypatch.setattr(
        _workflow_widget.QMessageBox,
        "question",
        lambda *a, **k: asked.append(a[2]) or QMessageBox.StandardButton.Yes,
    )
    widget.export_dicom()
    assert asked and "already contains" in asked[0]


def test_export_to_a_folder_of_another_study_is_refused_with_a_warning(
    widget, tmp_path, monkeypatch
):
    from pyRadPlan.io.dicom import DicomExporter

    dose = sitk.Cast(widget.session.workspace.ct.cube_hu, sitk.sitkFloat32) * 0.0 + 1.0
    DicomExporter(tmp_path).save(dose=dose)
    before = sorted(p.name for p in tmp_path.glob("*.dcm"))

    monkeypatch.setattr(
        _export_dialog.ExportDialog, "exec", lambda self: QDialog.DialogCode.Accepted
    )
    monkeypatch.setattr(
        _export_dialog.ExportDialog,
        "selection",
        lambda self: {"kind": "dicom", "parts": ["doses"]},
    )
    monkeypatch.setattr(
        _workflow_widget.QFileDialog, "getExistingDirectory", lambda *a, **k: str(tmp_path)
    )
    warned = []
    monkeypatch.setattr(_workflow_widget.QMessageBox, "warning", lambda *a: warned.append(a[2]))
    widget.export_dicom()
    assert warned and "another study" in warned[0] and "Choose another folder" in warned[0]
    assert sorted(p.name for p in tmp_path.glob("*.dcm")) == before


def test_export_button_asks_for_the_kind_then_writes_a_workspace(widget, tmp_path, monkeypatch):
    from pyRadPlan import load_data

    class _KindDialog:
        def __init__(self, kinds, parent):
            self.offered = [k["kind"] for k in kinds]

        def exec(self):
            return QDialog.DialogCode.Accepted

        def kind(self):
            return "workspace"

    monkeypatch.setattr(_export_dialog, "ExportKindDialog", _KindDialog)
    monkeypatch.setattr(
        _export_dialog.ExportDialog, "exec", lambda self: QDialog.DialogCode.Accepted
    )
    target = tmp_path / "patient"
    monkeypatch.setattr(
        _workflow_widget.QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), "")
    )
    assert widget._btn_export.isEnabled()
    widget.export()
    data = load_data(str(target) + ".h5")
    assert {"ct", "cst", "result"} <= set(data)


def test_unavailable_kind_is_explained(qapp, monkeypatch):
    w = WorkflowWidget(WorkspaceManager())
    warned = []
    monkeypatch.setattr(_workflow_widget.QMessageBox, "warning", lambda *a: warned.append(a[2]))
    w.export_binary()
    assert warned == ["Not available: Load a CT first"]
    assert not w._btn_export.isEnabled()


def test_file_menu_has_the_export_entries(widget):
    from pyRadPlan.gui.menus import FileMenu

    menu = FileMenu(widget._ws, widget)
    labels = [a.text() for a in menu.actions()]
    save = labels.index("Save Workspace…")
    assert labels[save + 1 : save + 3] == ["Export DICOM…", "Export Binary…"]
    assert menu._act_export_dicom.isEnabled() and menu._act_export_binary.isEnabled()
