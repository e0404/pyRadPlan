"""The dose grid options of the export, Save Result and import dialogs."""

from pathlib import Path
from unittest.mock import Mock

import pydicom
import pytest
import SimpleITK as sitk
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QInputDialog
from voxelplan_synthetic import write_dataset

from pyRadPlan.app._export import export_options
from pyRadPlan.app._io import ADOPT_DOSE_GRID_HINT, OWN_GRID_HINT, voxelplan_catalog
from pyRadPlan.core import grid_of_image
from pyRadPlan.gui.widgets.result._save_result_dialog import SaveResultDialog
from pyRadPlan.gui.widgets.workflow import WorkflowWidget
from pyRadPlan.gui.widgets.workflow import _export_dialog, _workflow_widget
from pyRadPlan.gui.widgets.workflow._dicom_import_dialog import DicomImportDialog
from pyRadPlan.gui.widgets.workflow._export_dialog import ExportDialog
from pyRadPlan.gui.widgets.workflow._voxelplan_import_dialog import VoxelplanImportDialog
from pyRadPlan.gui.workspace import WorkspaceManager
from pyRadPlan.io.dicom import DicomImporter
from pyRadPlan.io.voxelplan import VoxelplanImporter
from pyRadPlan.result import validate_result

DICOM_DIR = Path(__file__).parents[4] / "test" / "data" / "dicom"


def _on_dose_grid(ct):
    """A dose of 2 Gy on a grid twice as coarse as the CT grid, as a result of the CT."""
    dose = sitk.Image([(n + 1) // 2 for n in ct.cube_hu.GetSize()], sitk.sitkFloat32) + 2.0
    dose.SetSpacing(tuple(2 * s for s in ct.cube_hu.GetSpacing()))
    dose.SetOrigin(ct.cube_hu.GetOrigin())
    return validate_result({"physical_dose": dose, "ct_grid": grid_of_image(ct.cube_hu)})


@pytest.fixture
def widget(qapp, monkeypatch):
    """A workflow widget with TG119 and a result on a dose grid; saves run synchronously."""
    ws = WorkspaceManager()
    w = WorkflowWidget(ws)
    w.session.load_phantom("TG119")
    w.session.workspace.result = _on_dose_grid(ws.ct)
    monkeypatch.setattr(w, "_run_save", lambda operation, title: w.session.execute(operation))
    return w


# --------------------------------------------------------------------------
# Save Result
# --------------------------------------------------------------------------


def test_save_result_dialog_offers_the_dose_grid(qapp):
    dialog = SaveResultDialog(["physical_dose"])
    box = dialog.dose_grid_checkbox
    assert box.text() == "Export doses on the dose grid"
    assert box.isChecked() and box.isEnabled() and dialog.dose_grid()
    assert "CT grid" in box.toolTip()
    box.setChecked(False)
    assert not dialog.dose_grid()


def test_save_result_dialog_explains_that_ct_grid_results_are_written_there(qapp):
    dialog = SaveResultDialog(["physical_dose"], dose_grid_available=False)
    box = dialog.dose_grid_checkbox
    assert not box.isEnabled() and box.isChecked()
    assert "stored on the CT grid" in box.toolTip()


@pytest.mark.parametrize("on_dose_grid", [True, False])
def test_save_result_writes_on_the_chosen_grid(widget, tmp_path, monkeypatch, on_dose_grid):
    from pyRadPlan.gui.widgets.result import _save_result_dialog

    ct = widget.session.workspace.ct
    created = {}

    class _Dialog:
        def __init__(self, keys, parent=None, **kwargs):
            created.update(kwargs)

        def exec(self):
            return 1

        def selected_quantities(self):
            return ["physical_dose"]

        def dose_grid(self):
            return on_dose_grid

    monkeypatch.setattr(_save_result_dialog, "SaveResultDialog", _Dialog)
    monkeypatch.setattr(QInputDialog, "getItem", lambda *a, **k: ("Image files", True))
    monkeypatch.setattr(
        _workflow_widget.QFileDialog,
        "getSaveFileName",
        lambda parent, title, name, offered: (str(tmp_path / name), ""),
    )
    monkeypatch.setattr(_workflow_widget.QMessageBox, "information", Mock())
    monkeypatch.setattr(
        WorkflowWidget,
        "_run_in_thread",
        staticmethod(lambda fn, on_success, **kw: on_success(fn())),
    )

    widget._on_save_result_to_disk()

    assert created == {"dose_grid_available": True}
    written = sitk.ReadImage(str(tmp_path / "physical_dose.nii.gz"))
    expected = (
        widget.session.workspace.result["physical_dose"].values.GetSize()
        if on_dose_grid
        else ct.cube_hu.GetSize()
    )
    assert written.GetSize() == expected
    assert float(sitk.GetArrayFromImage(written).max()) == pytest.approx(2.0)


def test_save_result_says_when_every_result_is_on_the_ct_grid(qapp, monkeypatch):
    from pyRadPlan.gui.widgets.result import _save_result_dialog

    ws = WorkspaceManager()
    w = WorkflowWidget(ws)
    w.session.load_phantom("TG119")
    ws.result = {"physical_dose": sitk.Cast(ws.ct.cube_hu, sitk.sitkFloat32) * 0.0 + 2.0}
    created = {}

    class _Dialog:
        def __init__(self, keys, parent=None, **kwargs):
            created.update(kwargs)

        def exec(self):
            return QDialog.DialogCode.Rejected

    monkeypatch.setattr(_save_result_dialog, "SaveResultDialog", _Dialog)
    w._on_save_result_to_disk()
    assert created == {"dose_grid_available": False}


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------


def _spec(session, kind):
    return next(k for k in export_options(session)["kinds"] if k["kind"] == kind)


@pytest.mark.parametrize("kind", ["dicom", "binary"])
def test_export_dialog_offers_the_dose_grid_with_the_doses(widget, kind):
    dialog = ExportDialog(_spec(widget.session, kind))
    box = dialog._options["dose_grid"]
    assert box.text() == "Export doses on the dose grid" and box.isChecked()
    assert "CT grid" in box.toolTip()
    assert dialog.selection()["options"]["dose_grid"] is True

    dialog._parts["doses"].setChecked(False)
    assert not box.isEnabled()
    dialog._parts["doses"].setChecked(True)
    assert box.isEnabled()
    box.setChecked(False)
    assert dialog.selection()["options"]["dose_grid"] is False


def test_the_workspace_export_has_no_dose_grid(widget):
    assert "dose_grid" not in ExportDialog(_spec(widget.session, "workspace"))._options


@pytest.mark.parametrize("on_dose_grid", [True, False])
def test_dicom_export_writes_the_doses_on_the_chosen_grid(
    widget, tmp_path, monkeypatch, on_dose_grid
):
    def accept(self):
        self._options["dose_grid"].setChecked(on_dose_grid)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(_export_dialog.ExportDialog, "exec", accept)
    monkeypatch.setattr(
        _workflow_widget.QFileDialog, "getExistingDirectory", lambda *a, **k: str(tmp_path)
    )
    widget.export_dicom()

    ds = pydicom.dcmread(tmp_path / "RTDOSE_physical_dose.dcm", stop_before_pixels=True)
    ct = widget.session.workspace.ct.cube_hu
    dose = widget.session.workspace.result["physical_dose"].values
    expected = dose.GetSpacing() if on_dose_grid else ct.GetSpacing()
    assert [float(v) for v in ds.PixelSpacing] == pytest.approx(list(expected[1::-1]))


# --------------------------------------------------------------------------
# DICOM import
# --------------------------------------------------------------------------


def test_dicom_dialog_offers_the_dose_grid_choices(qapp):
    dialog = DicomImportDialog(DicomImporter(str(DICOM_DIR)))
    assert dialog._own_grid.text() == "Keep dose on its own grid"
    assert dialog._own_grid.isChecked() and dialog._own_grid.toolTip() == OWN_GRID_HINT
    assert dialog._adopt_grid.text() == "Use the grid of the dose for the dose calculation"
    assert not dialog._adopt_grid.isChecked()
    assert dialog._adopt_grid.toolTip() == ADOPT_DOSE_GRID_HINT

    selection = dialog.selection()
    assert selection["own_grid"] is True and selection["adopt_dose_grid"] is False


def test_dicom_dialog_adopting_needs_the_dose_on_its_own_grid(qapp):
    dialog = DicomImportDialog(DicomImporter(str(DICOM_DIR)))
    assert dialog._adopt_grid.isEnabled()
    dialog._adopt_grid.setChecked(True)
    assert dialog.selection()["adopt_dose_grid"] is True

    dialog._own_grid.setChecked(False)
    assert not dialog._adopt_grid.isEnabled()
    selection = dialog.selection()
    assert selection["own_grid"] is False and selection["adopt_dose_grid"] is False

    dialog._own_grid.setChecked(True)
    dialog._dose_combo.setCurrentIndex(0)
    assert dialog.selection()["load_dose"] is False
    assert not dialog._own_grid.isEnabled() and not dialog._adopt_grid.isEnabled()
    assert dialog.selection()["adopt_dose_grid"] is False


# --------------------------------------------------------------------------
# Voxelplan import
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    return write_dataset(tmp_path_factory.mktemp("voxelplan_grids"))


@pytest.fixture
def voxelplan(qapp, dataset):
    importer = VoxelplanImporter(dataset)
    return VoxelplanImportDialog(importer, catalog=voxelplan_catalog(importer))


def _check_dose(dialog, label, checked=True):
    table = dialog._dose_table
    row = next(r for r in range(table.rowCount()) if table.item(r, 0).text() == label)
    state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
    table.item(row, 0).setCheckState(state)


def test_voxelplan_dialog_offers_the_dose_grid_choices(voxelplan):
    assert voxelplan._own_grid.text() == "Keep dose on its own grid"
    assert voxelplan._own_grid.isChecked() and voxelplan._own_grid.toolTip() == OWN_GRID_HINT
    assert voxelplan._adopt_grid.text() == "Use the grid of the dose for the dose calculation"
    assert voxelplan._adopt_grid.toolTip() == ADOPT_DOSE_GRID_HINT
    selection = voxelplan.selection()
    assert selection["own_grid"] is True and selection["adopt_dose_grid"] is False
    assert not voxelplan._adopt_grid.isEnabled() and not voxelplan._adopt_grid.isChecked()


def test_the_dose_grid_is_adopted_with_a_plan_and_its_dose(voxelplan):
    voxelplan._plan_combo.setCurrentIndex(voxelplan._plan_combo.findData("105"))
    assert voxelplan._adopt_grid.isEnabled() and voxelplan._adopt_grid.isChecked()
    assert voxelplan.selection()["adopt_dose_grid"] is True

    voxelplan._own_grid.setChecked(False)
    assert not voxelplan._adopt_grid.isEnabled() and not voxelplan._adopt_grid.isChecked()
    selection = voxelplan.selection()
    assert selection["own_grid"] is False and selection["adopt_dose_grid"] is False
    voxelplan._own_grid.setChecked(True)
    assert voxelplan._adopt_grid.isChecked()


def test_the_dose_grid_is_not_adopted_without_a_dose(voxelplan):
    voxelplan._plan_combo.setCurrentIndex(voxelplan._plan_combo.findData("105"))
    _check_dose(voxelplan, "synth105_dc.h5", False)
    assert not voxelplan._adopt_grid.isEnabled() and not voxelplan._adopt_grid.isChecked()
    assert voxelplan.selection()["adopt_dose_grid"] is False
    _check_dose(voxelplan, "synth105_dc.h5", True)
    assert voxelplan._adopt_grid.isChecked()


def test_the_dose_grid_is_not_adopted_for_a_dose_alone(voxelplan):
    voxelplan._plan_combo.setCurrentIndex(voxelplan._plan_combo.findData("105"))
    voxelplan._import_plan.setChecked(False)
    assert voxelplan._adopt_grid.isEnabled() and not voxelplan._adopt_grid.isChecked()
    assert voxelplan.selection()["adopt_dose_grid"] is False
    voxelplan._adopt_grid.click()
    assert voxelplan.selection()["adopt_dose_grid"] is True


def test_the_choice_of_the_user_is_kept(voxelplan):
    voxelplan._plan_combo.setCurrentIndex(voxelplan._plan_combo.findData("105"))
    assert voxelplan._adopt_grid.isChecked()
    voxelplan._adopt_grid.click()
    assert not voxelplan._adopt_grid.isChecked()
    _check_dose(voxelplan, "synth105_bc_dc.h5")
    voxelplan._plan_combo.setCurrentIndex(voxelplan._plan_combo.findData("105"))
    assert voxelplan.selection()["adopt_dose_grid"] is False


def test_the_dose_influence_matrix_excludes_the_dose_grid(voxelplan):
    voxelplan._plan_combo.setCurrentIndex(voxelplan._plan_combo.findData("107"))
    assert voxelplan._import_dij.isEnabled()
    _check_dose(voxelplan, "synth105_dc.h5")
    voxelplan._import_dij.setChecked(True)
    assert not voxelplan._adopt_grid.isEnabled()
    assert voxelplan.selection()["adopt_dose_grid"] is False
    voxelplan._import_dij.setChecked(False)
    assert voxelplan._adopt_grid.isEnabled()
