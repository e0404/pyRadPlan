"""Tests for the optimization objectives editor widget."""

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox

from pyRadPlan.io import load_tg119
from pyRadPlan.gui.workspace import WorkspaceManager
from pyRadPlan.gui.widgets.optimization import OptimizationWidget
from pyRadPlan.gui.widgets._display_names import select_identifier
from pyRadPlan.optimization.objectives import Objective, get_objective


@pytest.fixture
def tg119():
    ct, cst = load_tg119()
    return ct, cst


def _objectives(voi):
    return [get_objective(o) for o in voi.objectives if o is not None]


def _total_objectives(cst):
    return sum(len(_objectives(v)) for v in cst.vois)


def test_constructs_with_empty_workspace(qapp):
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)
    assert widget is not None
    assert widget._table.rowCount() == 0


def test_builds_rows_for_vois_with_objectives(qapp, tg119):
    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)

    ws.set_many(ct=ct, cst=cst)

    # All objectives are listed together, one row each, grouped by VOI.
    expected = _total_objectives(cst)
    assert expected > 0
    assert widget._table.rowCount() == expected


def test_add_objective_updates_cst_and_adds_row(qapp, tg119):
    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)
    ws.set_many(ct=ct, cst=cst)

    before_rows = widget._table.rowCount()
    before_total = _total_objectives(ws.cst)

    widget._cmb_voi.setCurrentIndex(0)
    widget._on_add_objective()

    assert _total_objectives(ws.cst) == before_total + 1
    assert widget._table.rowCount() == before_rows + 1


def test_remove_objective_updates_cst(qapp, tg119):
    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)
    ws.set_many(ct=ct, cst=cst)

    # find a VOI that has at least one objective
    voi_idx = next(i for i, v in enumerate(ws.cst.vois) if _objectives(v))
    before_total = _total_objectives(ws.cst)
    before_rows = widget._table.rowCount()

    widget._on_remove_objective(voi_idx, 0)

    assert _total_objectives(ws.cst) == before_total - 1
    assert widget._table.rowCount() == before_rows - 1


def test_change_penalty_writes_through(qapp, tg119):
    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)
    ws.set_many(ct=ct, cst=cst)

    voi_idx = next(i for i, v in enumerate(ws.cst.vois) if _objectives(v))
    widget._on_penalty_changed(voi_idx, 0, 123.0)

    assert _objectives(ws.cst.vois[voi_idx])[0].priority == pytest.approx(123.0)


def test_change_param_writes_through(qapp, tg119):
    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)
    ws.set_many(ct=ct, cst=cst)

    voi_idx = next(i for i, v in enumerate(ws.cst.vois) if _objectives(v))
    obj = _objectives(ws.cst.vois[voi_idx])[0]
    param = obj.parameter_names[0]

    widget._on_param_changed(voi_idx, 0, param, 42.0)

    updated = _objectives(ws.cst.vois[voi_idx])[0]
    assert getattr(updated, param) == pytest.approx(42.0)


def test_change_objective_type_preserves_penalty(qapp, tg119):
    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)
    ws.set_many(ct=ct, cst=cst)

    voi_idx = next(i for i, v in enumerate(ws.cst.vois) if _objectives(v))
    obj = _objectives(ws.cst.vois[voi_idx])[0]
    obj.priority = 77.0
    cst2 = ws.cst
    cst2.vois[voi_idx].objectives = [obj]
    with widget.hold_updates():
        ws.cst = cst2

    new_name = next(n for n in widget._available if n != obj.name)
    widget._on_objective_changed(voi_idx, 0, new_name)

    result = _objectives(ws.cst.vois[voi_idx])[0]
    assert result.name == new_name
    assert result.priority == pytest.approx(77.0)


def test_hold_updates_prevents_recursion(qapp, tg119):
    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)
    ws.set_many(ct=ct, cst=cst)

    calls = []
    original = widget._do_update
    widget._do_update = lambda keys: (calls.append(keys), original(keys))[1]

    voi_idx = next(i for i, v in enumerate(ws.cst.vois) if _objectives(v))
    widget._on_penalty_changed(voi_idx, 0, 5.0)

    # the write happened inside hold_updates, so _do_update must not have fired
    assert calls == []


def test_invalid_param_is_ignored(qapp, tg119):
    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)
    ws.set_many(ct=ct, cst=cst)

    voi_idx = next(i for i, v in enumerate(ws.cst.vois) if _objectives(v))
    obj = _objectives(ws.cst.vois[voi_idx])[0]
    param = obj.parameter_names[0]
    before = getattr(obj, param)

    # negative value violates the ge=0.0 constraint on reference parameters
    widget._on_param_changed(voi_idx, 0, param, -100.0)

    after = getattr(_objectives(ws.cst.vois[voi_idx])[0], param)
    assert after == pytest.approx(before)


def test_ai_button_requires_cst_and_pln(qapp, tg119, monkeypatch):
    # Pretend AI is usable so the cst/pln gating is exercised even on machines
    # without pydantic-ai or provider API keys.
    monkeypatch.setattr(
        "pyRadPlan.gui.widgets.optimization._optimization_widget.ai_disabled_reason",
        lambda: None,
    )
    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)

    # cst but no pln -> still disabled
    ws.set_many(ct=ct, cst=cst)
    assert not widget._btn_ai.isEnabled()

    from pyRadPlan.plan import PhotonPlan

    ws.pln = PhotonPlan()
    assert widget._btn_ai.isEnabled()


def test_ai_button_disabled_with_reason(qapp, tg119, monkeypatch):
    monkeypatch.setattr(
        "pyRadPlan.gui.widgets.optimization._optimization_widget.ai_disabled_reason",
        lambda: "no model",
    )
    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)

    from pyRadPlan.plan import PhotonPlan

    ws.set_many(ct=ct, cst=cst)
    ws.pln = PhotonPlan()
    assert not widget._btn_ai.isEnabled()
    assert widget._btn_ai.toolTip() == "no model"


def test_change_quantity_writes_through(qapp, tg119):
    from pyRadPlan.quantities import get_available_quantities

    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)
    ws.set_many(ct=ct, cst=cst)

    voi_idx = next(i for i, v in enumerate(ws.cst.vois) if _objectives(v))
    obj = _objectives(ws.cst.vois[voi_idx])[0]
    new_quantity = next(q for q in get_available_quantities() if q != obj.quantity)

    row = next(
        r
        for r in range(widget._table.rowCount())
        if widget._table.cellWidget(r, OptimizationWidget._COL_QUANTITY) is not None
    )
    cmb = widget._table.cellWidget(row, OptimizationWidget._COL_QUANTITY)
    # the display name is shown, the identifier is kept as item data
    assert cmb.currentData() == obj.quantity
    assert cmb.currentText() == get_available_quantities()[obj.quantity].name

    cmb.setCurrentIndex(cmb.findData(new_quantity))
    assert _objectives(ws.cst.vois[voi_idx])[0].quantity == new_quantity


def test_quantity_combo_offers_only_compatible_quantities(qapp, tg119):
    from pyRadPlan.optimization.objectives import NTCPPOLO

    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)
    ws.set_many(ct=ct, cst=cst)

    voi_idx = next(i for i, v in enumerate(ws.cst.vois) if _objectives(v))
    generic = _objectives(ws.cst.vois[voi_idx])[0]
    cst2 = ws.cst
    cst2.vois[voi_idx].objectives = [generic, NTCPPOLO(risk_voi_name="Core")]
    ws.cst = cst2

    rows = [
        (v, o)
        for v, voi in enumerate(widget._ws.cst.vois)
        for o in range(len(widget._iter_objectives(voi)))
    ]

    def offered(obj_idx):
        row = rows.index((voi_idx, obj_idx))
        cmb = widget._table.cellWidget(row, OptimizationWidget._COL_QUANTITY)
        return [cmb.itemData(i) for i in range(cmb.count())]

    assert "physical_dose" in offered(0)
    assert not {"polo", "linear_polo"} & set(offered(0))
    assert offered(1) == ["polo"]


def _robustness_combo(widget, voi_idx, obj_idx=0):
    """Robustness combo box of the *obj_idx*-th objective row of VOI *voi_idx*."""
    rows = [
        (v, o)
        for v, voi in enumerate(widget._ws.cst.vois)
        for o in range(len(widget._iter_objectives(voi)))
    ]
    return widget._table.cellWidget(rows.index((voi_idx, obj_idx)), widget._COL_ROBUSTNESS)


def test_robustness_column_writes_through(qapp, tg119):
    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)
    ws.set_many(ct=ct, cst=cst)

    header = widget._table.horizontalHeaderItem(OptimizationWidget._COL_ROBUSTNESS).text()
    assert header == "Robustness"
    assert OptimizationWidget._COL_ROBUSTNESS == OptimizationWidget._COL_QUANTITY + 1

    voi_idx = next(i for i, v in enumerate(ws.cst.vois) if _objectives(v))
    obj = _objectives(ws.cst.vois[voi_idx])[0]
    cmb = _robustness_combo(widget, voi_idx)
    options = [cmb.itemData(i) for i in range(cmb.count())]
    assert options == type(obj).available_robustness()
    assert cmb.currentData() == "none"
    assert cmb.currentText() == "None"
    assert cmb.itemText(options.index("voxel_worst_case")) == "Voxel-wise worst case"
    assert cmb.isEnabled()
    assert "nominal scenario only" in cmb.toolTip()

    new = next(name for name in options if name != "none")
    select_identifier(cmb, new)
    assert _objectives(ws.cst.vois[voi_idx])[0].robustness == new
    # the edit does not rebuild the table, so the combo stays in place
    assert _robustness_combo(widget, voi_idx) is cmb


def test_long_names_do_not_widen_the_columns(qapp, tg119):
    """The closed combo boxes elide long labels, their open popups show them in full."""
    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)
    ws.set_many(ct=ct, cst=cst)

    voi_idx = next(i for i, v in enumerate(ws.cst.vois) if _objectives(v))
    cmb = _robustness_combo(widget, voi_idx)
    longest = max(cmb.fontMetrics().horizontalAdvance(cmb.itemText(i)) for i in range(cmb.count()))
    # the closed combo elides the longest label, the open popup shows it in full
    assert cmb.sizeHint().width() < longest
    cmb.showPopup()
    assert cmb.view().width() > longest
    cmb.hidePopup()


def test_objective_type_change_keeps_robustness(qapp, tg119):
    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)
    ws.set_many(ct=ct, cst=cst)

    voi_idx = next(i for i, v in enumerate(ws.cst.vois) if _objectives(v))
    select_identifier(_robustness_combo(widget, voi_idx), "expected_value")
    current = _objectives(ws.cst.vois[voi_idx])[0].name
    other = next(name for name in widget._available if name != current)
    widget._on_objective_changed(voi_idx, 0, other)

    obj = _objectives(ws.cst.vois[voi_idx])[0]
    assert obj.name == other
    assert obj.robustness == "expected_value"
    assert _robustness_combo(widget, voi_idx).currentData() == "expected_value"


def test_scenario_aware_objectives_show_their_single_robustness(qapp, tg119, monkeypatch):
    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)
    ws.set_many(ct=ct, cst=cst)

    voi_idx = next(i for i, v in enumerate(ws.cst.vois) if _objectives(v))
    monkeypatch.setattr(
        type(_objectives(ws.cst.vois[voi_idx])[0]), "scenario_aware", True, raising=False
    )
    widget._rebuild_table(ws.cst)

    cmb = _robustness_combo(widget, voi_idx)
    assert [cmb.itemData(i) for i in range(cmb.count())] == ["scenario_stack"]
    assert not cmb.isEnabled()


def test_change_all_quantities_applies_to_all_vois(qapp, tg119):
    from pyRadPlan.quantities import get_available_quantities

    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)
    ws.set_many(ct=ct, cst=cst)

    button = widget._btn_all_quantity
    assert button.text() == "Change all quantities…"

    current = _objectives(next(v for v in ws.cst.vois if _objectives(v)))[0].quantity
    action = next(a for a in button.menu().actions() if a.data() != current)
    new_quantity = action.data()
    assert action.text() == get_available_quantities()[new_quantity].name
    action.trigger()

    assert _total_objectives(ws.cst) > 0
    assert all(o.quantity == new_quantity for v in ws.cst.vois for o in _objectives(v))
    # the per-objective column reflects the choice
    for row in range(widget._table.rowCount()):
        assert widget._table.cellWidget(row, OptimizationWidget._COL_QUANTITY).currentData() == (
            new_quantity
        )
    assert button.text() == "Change all quantities…"


@pytest.mark.parametrize("confirm", [False, True])
def test_bulk_quantity_keyboard_navigation_waits_for_confirmation(qapp, tg119, confirm):
    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)
    ws.set_many(ct=ct, cst=cst)
    button = widget._btn_all_quantity
    menu = button.menu()
    before = [o.quantity for v in ws.cst.vois for o in _objectives(v)]

    menu.popup(button.mapToGlobal(QPoint(0, button.height())))
    try:
        # Navigate beyond the first quantity without applying intermediate choices.
        QTest.keyClick(menu, Qt.Key_Down)
        QTest.keyClick(menu, Qt.Key_Down)
        assert menu.activeAction() == menu.actions()[1]
        assert [o.quantity for v in ws.cst.vois for o in _objectives(v)] == before

        quantity = menu.activeAction().data()
        QTest.keyClick(menu, Qt.Key_Return if confirm else Qt.Key_Escape)
        assert not menu.isVisible()
        expected = [quantity] * len(before) if confirm else before
        assert [o.quantity for v in ws.cst.vois for o in _objectives(v)] == expected
    finally:
        menu.close()


def test_new_objectives_follow_the_shared_quantity(qapp, tg119):
    from pyRadPlan.quantities import get_available_quantities

    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)
    ws.set_many(ct=ct, cst=cst)

    voi_idx = next(i for i, v in enumerate(ws.cst.vois) if _objectives(v))
    widget._cmb_voi.setCurrentIndex(widget._cmb_voi.findData(voi_idx))
    shared = _objectives(ws.cst.vois[voi_idx])[0].quantity
    other = next(q for q in get_available_quantities() if q != shared)

    # after "Change all quantities" a new objective does not reintroduce a mix
    next(a for a in widget._btn_all_quantity.menu().actions() if a.data() == other).trigger()
    widget._on_add_objective()
    assert _objectives(ws.cst.vois[voi_idx])[-1].quantity == other

    # while the objectives disagree, a new one keeps its default quantity
    widget._on_quantity_changed(voi_idx, 0, shared)
    widget._on_add_objective()
    assert _objectives(ws.cst.vois[voi_idx])[-1].quantity == "physical_dose"


def _image_reference_combos(widget):
    """All dropdowns in the parameters column (image and VOI references)."""
    combos = []
    for row in range(widget._table.rowCount()):
        cell = widget._table.cellWidget(row, OptimizationWidget._COL_PARAMS)
        if cell is not None:
            combos.extend(cell.findChildren(QComboBox))
    return combos


@pytest.fixture
def mimicking_workspace(qapp, tg119):
    """Workspace with a Squared Mimicking objective and one result dose."""
    import SimpleITK as sitk
    from pyRadPlan.result import create_result

    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)

    voi_idx = next(i for i, v in enumerate(cst.vois) if _objectives(v))
    cst.vois[voi_idx].objectives = list(cst.vois[voi_idx].objectives) + [
        get_objective("Squared Mimicking")
    ]

    ref = sitk.Image([4, 4, 4], sitk.sitkFloat32)
    ws.set_many(ct=ct, cst=cst, result=create_result({"physical_dose": ref}))
    return ws, widget, voi_idx, ref


def test_image_reference_param_shows_dropdown(mimicking_workspace):
    ws, widget, voi_idx, ref = mimicking_workspace

    combos = _image_reference_combos(widget)
    assert len(combos) == 1
    labels = [combos[0].itemText(i) for i in range(combos[0].count())]
    # default d_ref is not a workspace entry, so it is kept as a "Custom" line
    assert labels[0].startswith("Custom image (1×1×1")
    assert "dose" in labels  # display name of physical_dose


def test_image_reference_selection_writes_through(mimicking_workspace):
    ws, widget, voi_idx, ref = mimicking_workspace

    cmb = _image_reference_combos(widget)[0]
    cmb.setCurrentIndex(cmb.findText("dose"))

    assert _objectives(ws.cst.vois[voi_idx])[-1].d_ref is ref

    # after a rebuild the selection is re-identified from the workspace
    widget._rebuild_table(ws.cst)
    cmb = _image_reference_combos(widget)[0]
    assert cmb.currentText() == "dose"
    labels = [cmb.itemText(i) for i in range(cmb.count())]
    assert not any(label.startswith("Custom") for label in labels)


def test_image_reference_accepts_imported_dose(mimicking_workspace):
    import SimpleITK as sitk

    ws, widget, voi_idx, ref = mimicking_workspace

    # An imported dose is a result of its own and keeps its own grid.
    measured = sitk.Image([8, 8, 8], sitk.sitkFloat32)
    measured.SetSpacing((2.0, 2.0, 2.0))
    ws.add_result("measured", {"physical_dose": measured})

    cmb = _image_reference_combos(widget)[0]
    cmb.setCurrentIndex(cmb.findText("dose (measured)"))

    d_ref = _objectives(ws.cst.vois[voi_idx])[-1].d_ref
    assert d_ref is ws.results["measured"].quantities["physical_dose"].values
    assert d_ref.GetSize() == (8, 8, 8)


def test_voi_reference_param_selects_structure(qapp, tg119):
    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)

    voi_idx = next(i for i, v in enumerate(cst.vois) if v.name == "BODY")
    cst.vois[voi_idx].objectives = [get_objective("NTCP POLO")]
    ws.set_many(ct=ct, cst=cst)

    # the default risk structure is not part of TG119, so it is shown as missing
    cmb = _image_reference_combos(widget)[0]
    assert cmb.itemText(0) == "Ventricles_4mm (not in structures)"
    assert cmb.findText("Core") > 0

    cmb.setCurrentIndex(cmb.findText("Core"))
    assert _objectives(ws.cst.vois[voi_idx])[0].risk_voi_name == "Core"

    cmb = _image_reference_combos(widget)[0]
    assert cmb.currentText() == "Core"
    assert cmb.findText("Ventricles_4mm (not in structures)") < 0


def _tg119_dose_image(ct):
    import numpy as np
    import SimpleITK as sitk

    dose_array = np.zeros(ct.size[::-1])
    dose_array[60:80, 80:120, 80:120] = 1.0
    dose = sitk.GetImageFromArray(dose_array)
    dose.SetSpacing((ct.resolution["x"], ct.resolution["y"], ct.resolution["z"]))
    dose.SetOrigin(tuple(ct.origin))
    dose.SetDirection(tuple(ct.direction[i] for i in range(9)))
    return dose


def test_prompt_qi_adaptation_skipped_without_result(qapp, tg119):
    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)
    ws.set_many(ct=ct, cst=cst)

    qis, accepted = widget._prompt_qi_adaptation(ws.cst)
    assert qis is None
    assert accepted


def test_prompt_qi_adaptation_computes_collection(qapp, tg119, monkeypatch):
    from pyRadPlan.analysis import QICollection
    from pyRadPlan.gui.widgets.optimization import _optimization_widget as mod

    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)
    ws.set_many(ct=ct, cst=cst, result={"physical_dose": _tg119_dose_image(ct)})

    monkeypatch.setattr(
        mod.QInputDialog,
        "getItem",
        staticmethod(lambda *a, **k: ("Adapt using QIs from 'dose'", True)),
    )

    qis, accepted = widget._prompt_qi_adaptation(ws.cst)
    assert accepted
    assert isinstance(qis, QICollection)
    assert all(voi.name in qis for voi in ws.cst.vois)


def test_prompt_qi_adaptation_cancel_and_decline(qapp, tg119, monkeypatch):
    from pyRadPlan.gui.widgets.optimization import _optimization_widget as mod

    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)
    ws.set_many(ct=ct, cst=cst, result={"physical_dose": _tg119_dose_image(ct)})

    monkeypatch.setattr(mod.QInputDialog, "getItem", staticmethod(lambda *a, **k: ("", False)))
    qis, accepted = widget._prompt_qi_adaptation(ws.cst)
    assert qis is None
    assert not accepted

    monkeypatch.setattr(
        mod.QInputDialog,
        "getItem",
        staticmethod(lambda *a, **k: ("No — suggest new objectives", True)),
    )
    qis, accepted = widget._prompt_qi_adaptation(ws.cst)
    assert qis is None
    assert accepted


def test_objectives_normalized_to_instances(qapp, tg119):
    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)
    ws.set_many(ct=ct, cst=cst)

    voi_idx = next(i for i, v in enumerate(ws.cst.vois) if _objectives(v))
    widget._on_penalty_changed(voi_idx, 0, 9.0)

    for obj in ws.cst.vois[voi_idx].objectives:
        assert isinstance(obj, Objective)


def test_robustness_change_guards_and_rejections(qapp, tg119):
    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)
    widget._on_robustness_changed(0, 0, "expected_value")  # no structures loaded yet

    ws.set_many(ct=ct, cst=cst)
    voi_idx = next(i for i, v in enumerate(ws.cst.vois) if _objectives(v))
    before = _objectives(ws.cst.vois[voi_idx])[0].robustness

    widget._on_robustness_changed(voi_idx, 99, "expected_value")
    widget._on_robustness_changed(voi_idx, 0, before)
    widget._on_robustness_changed(voi_idx, 0, "not_a_robustness")

    assert _objectives(ws.cst.vois[voi_idx])[0].robustness == before
    assert "Rejected robustness" in widget._lbl_status.text()


def test_edits_reach_the_row_of_a_structure_named_like_another(qapp, tg119):
    """Rows are bound to positions: a second structure of the same name keeps its own."""
    from pyRadPlan.cst import recreate_voi

    ct, cst = tg119
    vois = list(cst.vois)
    vois[1] = recreate_voi(vois[1], name=vois[0].name)
    cst.vois = vois
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)
    ws.set_many(ct=ct, cst=cst)
    first_before = [o.priority for o in _objectives(ws.cst.vois[0])]

    widget._cmb_voi.setCurrentIndex(widget._cmb_voi.findData(1))
    widget._on_add_objective()
    added = len(_objectives(ws.cst.vois[1])) - 1
    widget._on_penalty_changed(1, added, 42.0)

    assert [o.priority for o in _objectives(ws.cst.vois[0])] == first_before
    assert _objectives(ws.cst.vois[1])[added].priority == 42.0


def test_a_rejected_edit_is_shown_and_leaves_the_objective(qapp, tg119):
    ct, cst = tg119
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)
    ws.set_many(ct=ct, cst=cst)
    voi = next(i for i, v in enumerate(ws.cst.vois) if _objectives(v))
    before = _objectives(ws.cst.vois[voi])[0].priority

    widget._on_penalty_changed(voi, 0, -1.0)

    assert widget._lbl_status.text().startswith("Ignored invalid penalty -1.0: ")
    assert _objectives(ws.cst.vois[voi])[0].priority == before


def _scripted_objective(monkeypatch):
    """Register an objective only code can create: it needs a ``handle`` no editor has."""
    from typing import Any, ClassVar, Literal

    from pydantic import Field, model_validator

    from pyRadPlan.optimization.objectives import Objective
    from pyRadPlan.optimization.objectives._factory import OBJECTIVES

    class Scripted(Objective):
        name: Literal["Scripted"] = "Scripted"
        selectable: ClassVar[bool] = False
        loads: ClassVar[int] = 0
        model: str
        handle: Any = Field(default=None, exclude=True)

        @model_validator(mode="before")
        @classmethod
        def _load(cls, data: Any) -> Any:
            if isinstance(data, dict) and data.get("handle") is None:
                Scripted.loads += 1
                data = {**data, "handle": object()}
            return data

        def compute_objective(self, values):
            return values.sum()

        def compute_gradient(self, values):
            return values

    monkeypatch.setitem(OBJECTIVES, "Scripted", Scripted)
    return Scripted


def test_objectives_created_in_code_are_shown_but_not_offered(qapp, tg119, monkeypatch):
    from pyRadPlan.optimization.objectives import get_available_objectives

    scripted = _scripted_objective(monkeypatch)
    ct, cst = tg119
    voi = next(i for i, v in enumerate(cst.vois) if _objectives(v))
    cst.vois[voi].objectives = [scripted(model="some model"), *cst.vois[voi].objectives]
    ws = WorkspaceManager()
    widget = OptimizationWidget(workspace=ws)
    ws.set_many(ct=ct, cst=cst)

    assert widget._available == list(get_available_objectives(selectable_only=True))
    assert not {"Scripted", "Outcome Model", "Outcome LR"} & set(widget._available)

    combos = [
        widget._table.cellWidget(row, widget._COL_OBJECTIVE)
        for row in range(widget._table.rowCount())
    ]
    row = next(i for i, cmb in enumerate(combos) if cmb.currentText() == "Scripted")
    assert combos[row].count() == 1 and not combos[row].isEnabled()
    other = combos[row + 1]
    assert other.isEnabled()
    assert [other.itemText(i) for i in range(other.count())] == widget._available

    widget._on_penalty_changed(voi, 0, 9.0)
    stored = _objectives(ws.cst.vois[voi])[0]
    assert isinstance(stored, scripted) and stored.priority == 9.0
    assert scripted.loads == 1

    widget._on_objective_changed(voi, 0, "Max DVH")
    assert "cannot be changed" in widget._lbl_status.text()
    assert _objectives(ws.cst.vois[voi])[0].name == "Scripted"

    widget._on_objective_changed(voi, 1, "Scripted")
    assert "cannot be selected" in widget._lbl_status.text()
    assert _objectives(ws.cst.vois[voi])[1].name != "Scripted"
