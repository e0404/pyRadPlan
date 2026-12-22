import threading
import time

from PySide6.QtCore import Qt
from pyRadPlan.gui.widgets._analysis_widget import _NONE_LABEL, AnalysisWidget
from pyRadPlan.gui.widgets.analysis._dvh_bands import DVHBandsWidget
from pyRadPlan.core import ComputeCancelledError, checkpoint
from pyRadPlan.gui.widgets._base import is_field_modified
import numpy as np
import pytest
import SimpleITK as sitk

# Widget methods are patched on the class: undoing a patch on an instance leaves
# the bound method behind as an attribute, a reference cycle whose garbage
# collection segfaults PySide (Linux, Python 3.14).


def _masks(cst):
    return {
        voi.name: sitk.GetArrayFromImage(voi.mask)
        if isinstance(voi.mask, sitk.Image)
        else np.asarray(voi.mask)
        for voi in cst.vois
    }


def test_analysis_widget_init(qapp):
    widget = AnalysisWidget()
    assert widget is not None
    assert widget.tabs.count() == 3


def test_analysis_widget_plot(qapp, test_data_photons):
    ct, cst, result = test_data_photons

    dose = np.swapaxes(result["physicalDose"], 0, 1)

    quantities = {"Dose": dose}
    masks = _masks(cst)

    widget = AnalysisWidget()
    widget.set_data(quantities=quantities, masks=masks)

    assert widget.dvh_widget is not None
    assert widget.qi_widget is not None


def test_analysis_widget_populates_qi_table(qapp, test_data_photons):
    ct, cst, result = test_data_photons
    dose = np.swapaxes(result["physicalDose"], 0, 1)
    masks = _masks(cst)

    widget = AnalysisWidget()
    widget.set_data(quantities={"Dose": dose}, masks=masks, overlay_units={"Dose": "Gy"})

    rows = widget.qi_widget.to_rows()
    assert rows, "QI table was not populated"

    header, body = rows[0], rows[1:]
    assert header[0] == "Structure"
    assert "Quantity" not in header
    assert len(body) == len(masks)
    assert any(h.startswith("mean") for h in header)


def test_analysis_widget_qi_follows_structure_selection(qapp, test_data_photons):
    ct, cst, result = test_data_photons
    dose = np.swapaxes(result["physicalDose"], 0, 1)

    widget = AnalysisWidget()
    widget.set_data(quantities={"Dose": dose}, masks=_masks(cst))

    widget._deselect_all_vois()
    assert widget.qi_widget.to_rows() == []

    widget._select_all_vois()
    assert len(widget.qi_widget.to_rows()) - 1 == len(cst.vois)


def test_analysis_widget_qi_custom_parameters(qapp, test_data_photons):
    ct, cst, result = test_data_photons
    dose = np.swapaxes(result["physicalDose"], 0, 1)

    widget = AnalysisWidget()
    widget.set_data(quantities={"Dose": dose}, masks=_masks(cst), overlay_units={"Dose": "Gy"})

    widget.ref_vols_edit.setText("50")
    widget.ref_doses_edit.setText("1")
    widget._replot()

    metrics = [h.split(" [")[0] for h in widget.qi_widget.to_rows()[0][1:]]
    assert metrics == ["mean", "std", "max", "min", "D50", "V1Gy"]


def test_analysis_widget_qi_invalid_parameters_fall_back(qapp, test_data_photons):
    """Garbage in the D_x/V_x fields must not raise; defaults are used instead."""
    ct, cst, result = test_data_photons
    dose = np.swapaxes(result["physicalDose"], 0, 1)

    widget = AnalysisWidget()
    widget.set_data(quantities={"Dose": dose}, masks=_masks(cst), overlay_units={"Dose": "Gy"})

    widget.ref_vols_edit.setText("not a number")
    widget._replot()

    metrics = [h.split(" [")[0] for h in widget.qi_widget.to_rows()[0][1:]]
    assert "D50" in metrics  # the default ref_vols were used


def test_analysis_widget_qi_unparseable_unit(qapp, test_data_photons):
    """A unit string pint cannot parse degrades to unitless QIs instead of raising."""
    ct, cst, result = test_data_photons
    dose = np.swapaxes(result["physicalDose"], 0, 1)

    widget = AnalysisWidget()
    widget.set_data(
        quantities={"Other": dose},
        masks=_masks(cst),
        overlay_units={"Other": "bogus unit"},
    )

    header = widget.qi_widget.to_rows()[0]
    assert "mean" in header  # no unit suffix, and no empty "[]"
    assert "mean []" not in header


def test_analysis_widget_qi_rbe_unit_alias(qapp, test_data_photons):
    """'Gy (RBE)' is a display label pint cannot parse; it is aliased to Gy."""
    ct, cst, result = test_data_photons
    dose = np.swapaxes(result["physicalDose"], 0, 1)

    widget = AnalysisWidget()
    widget.set_data(
        quantities={"RBExDose": dose},
        masks=_masks(cst),
        overlay_units={"RBExDose": "Gy (RBE)"},
    )

    header = widget.qi_widget.to_rows()[0]
    assert "mean [Gy]" in header


def test_analysis_widget_metric_checkboxes(qapp, test_data_photons):
    """Only the fixed reductions get a checkbox; D_x/V_x are driven by the inputs."""
    ct, cst, result = test_data_photons
    dose = np.swapaxes(result["physicalDose"], 0, 1)

    widget = AnalysisWidget()
    widget.set_data(
        quantities={"Dose": dose},
        masks=_masks(cst),
        overlay_units={"Dose": "Gy"},
    )

    assert list(widget._metric_checkboxes) == ["mean", "std", "max", "min"]
    assert all(cb.isChecked() for cb in widget._metric_checkboxes.values())

    # Listing them twice in the same box would be redundant
    assert not [n for n in widget._metric_checkboxes if n.startswith(("D", "V"))]

    # ... but they are still columns
    columns = [h.split(" [")[0] for h in widget.qi_widget.to_rows()[0][1:]]
    assert "D50" in columns
    assert columns[:4] == ["mean", "std", "max", "min"]


def test_analysis_widget_param_fields_show_actual_values(qapp, test_data_photons):
    """The D_x/V_x inputs display the reference values actually used, never 'auto'."""
    ct, cst, result = test_data_photons
    dose = np.swapaxes(result["physicalDose"], 0, 1)

    widget = AnalysisWidget()
    widget.set_data(quantities={"Dose": dose}, masks=_masks(cst), overlay_units={"Dose": "Gy"})

    assert widget.ref_vols_edit.text() == "2 5 50 95 98"

    # The auto-derived V_x doses are written back rather than left blank
    ref_doses = widget.ref_doses_edit.text().split()
    assert len(ref_doses) == 5
    columns = widget.qi_widget.to_rows()[0]
    for value in ref_doses:
        assert any(h.startswith(f"V{value}") for h in columns)

    # Clearing re-derives them
    widget.ref_doses_edit.setText("")
    widget._replot()
    assert widget.ref_doses_edit.text().split() == ref_doses

    # Invalid input falls back to the defaults, and that is made visible
    widget.ref_vols_edit.setText("not a number")
    widget._replot()
    assert widget.ref_vols_edit.text() == "2 5 50 95 98"


def test_analysis_widget_metric_selection_filters_columns(qapp, test_data_photons):
    ct, cst, result = test_data_photons
    dose = np.swapaxes(result["physicalDose"], 0, 1)

    widget = AnalysisWidget()
    widget.set_data(quantities={"Dose": dose}, masks=_masks(cst), overlay_units={"Dose": "Gy"})

    widget._metric_checkboxes["std"].setChecked(False)
    columns = [h.split(" [")[0] for h in widget.qi_widget.to_rows()[0][1:]]
    assert "std" not in columns
    assert "mean" in columns

    # Unchecking every reduction leaves the parameter-driven columns in place
    widget._deselect_all_metrics()
    columns = [h.split(" [")[0] for h in widget.qi_widget.to_rows()[0][1:]]
    assert columns
    assert not any(c in columns for c in ("mean", "std", "max", "min"))
    assert "D50" in columns

    widget._select_all_metrics()
    columns = [h.split(" [")[0] for h in widget.qi_widget.to_rows()[0][1:]]
    assert columns[:4] == ["mean", "std", "max", "min"]


def test_analysis_widget_metric_selection_survives_param_change(qapp, test_data_photons):
    """Changing D_x/V_x keeps the reduction check states."""
    ct, cst, result = test_data_photons
    dose = np.swapaxes(result["physicalDose"], 0, 1)

    widget = AnalysisWidget()
    widget.set_data(quantities={"Dose": dose}, masks=_masks(cst), overlay_units={"Dose": "Gy"})

    widget._metric_checkboxes["std"].setChecked(False)
    widget.ref_doses_edit.setText("1 2")
    widget._replot()

    assert not widget._metric_checkboxes["std"].isChecked()
    columns = [h.split(" [")[0] for h in widget.qi_widget.to_rows()[0][1:]]
    assert "std" not in columns
    assert "V1Gy" in columns and "V2Gy" in columns


def test_analysis_widget_qi_out_of_range_parameters(qapp, test_data_photons):
    """An out-of-range D_x falls back to its defaults without wiping the V_x field."""
    ct, cst, result = test_data_photons
    dose = np.swapaxes(result["physicalDose"], 0, 1)

    widget = AnalysisWidget()
    widget.set_data(quantities={"Dose": dose}, masks=_masks(cst), overlay_units={"Dose": "Gy"})

    widget.ref_vols_edit.setText("150")
    widget.ref_doses_edit.setText("1 2")
    widget._replot()

    assert widget.ref_vols_edit.text() == "2 5 50 95 98"
    assert widget.ref_doses_edit.text() == "1 2"
    columns = [h.split(" [")[0] for h in widget.qi_widget.to_rows()[0][1:]]
    assert "D50" in columns and "V1Gy" in columns

    # A negative V_x dose likewise falls back to the defaults
    widget.ref_doses_edit.setText("-5")
    widget._replot()
    assert len(widget.ref_doses_edit.text().split()) == 5


def test_analysis_widget_qi_sync_keeps_fields_without_results(qapp):
    """With nothing computed, the D_x/V_x fields keep the user's input."""
    widget = AnalysisWidget()
    widget.ref_vols_edit.setText("10")
    widget.ref_doses_edit.setText("3")
    widget._sync_param_fields(None)
    assert widget.ref_vols_edit.text() == "10"
    assert widget.ref_doses_edit.text() == "3"


def test_analysis_widget_qi_enter_corrects_invalid_text(qapp, test_data_photons):
    """Pressing Enter (focus stays in the field) still shows the defaults used."""
    ct, cst, result = test_data_photons
    dose = np.swapaxes(result["physicalDose"], 0, 1)

    widget = AnalysisWidget()
    widget.set_data(quantities={"Dose": dose}, masks=_masks(cst), overlay_units={"Dose": "Gy"})
    widget.show()
    widget.activateWindow()
    widget.ref_vols_edit.setFocus()
    qapp.processEvents()
    assert widget.ref_vols_edit.hasFocus()

    widget.ref_vols_edit.setText("abc")
    widget.ref_vols_edit.editingFinished.emit()

    assert widget.ref_vols_edit.text() == "2 5 50 95 98"
    widget.close()


def _dose_and_let(cst, result):
    dose = np.swapaxes(result["physicalDose"], 0, 1)
    widget = AnalysisWidget()
    widget.set_data(
        quantities={"Dose": dose, "LET": dose * 3.0},
        masks=_masks(cst),
        overlay_units={"Dose": "Gy", "LET": "keV/µm"},
        initial_quantity="Dose",
    )
    return widget


def test_analysis_widget_quantity_switch_updates_units(qapp, test_data_photons):
    """Switching the quantity relabels the DVH axis, QI headers and V_x label."""
    ct, cst, result = test_data_photons
    widget = _dose_and_let(cst, result)

    assert widget.quantity_selector.current_key() == "Dose"
    assert "Gy" in widget.dvh_widget.shown_plot.x_label

    widget.quantity_selector.set_current_key("LET")

    assert "keV" in widget.dvh_widget.shown_plot.x_label
    header = widget.qi_widget.to_rows()[0]
    assert "mean [keV / \u03bcm]" in header
    assert not any("Gy" in h for h in header)
    assert "keV" in widget._ref_doses_label.text()


def test_analysis_widget_vx_label_unit(qapp, test_data_photons):
    """The V_x label carries the shown quantity's unit, or none when unparsable."""
    ct, cst, result = test_data_photons
    dose = np.swapaxes(result["physicalDose"], 0, 1)

    widget = AnalysisWidget()
    widget.set_data(
        quantities={"Dose": dose, "Other": dose},
        masks=_masks(cst),
        overlay_units={"Dose": "Gy", "Other": "bogus unit"},
        initial_quantity="Dose",
    )
    assert widget._ref_doses_label.text() == "V_x [Gy]:"

    widget.quantity_selector.set_current_key("Other")
    assert widget._ref_doses_label.text() == "V_x:"


def test_analysis_widget_vx_remembered_per_quantity(qapp, test_data_photons):
    """Typed V_x thresholds belong to their quantity; others keep derived defaults."""
    ct, cst, result = test_data_photons
    widget = _dose_and_let(cst, result)

    widget.ref_doses_edit.setText("1 2")
    widget.ref_doses_edit.editingFinished.emit()
    assert widget.ref_doses_edit.text() == "1 2"

    widget.quantity_selector.set_current_key("LET")
    let_doses = widget.ref_doses_edit.text().split()
    assert len(let_doses) == 5
    assert let_doses != ["1", "2"]

    widget.quantity_selector.set_current_key("Dose")
    assert widget.ref_doses_edit.text() == "1 2"
    columns = [h.split(" [")[0] for h in widget.qi_widget.to_rows()[0][1:]]
    assert "V1Gy" in columns and "V2Gy" in columns

    widget.quantity_selector.set_current_key("LET")
    assert widget.ref_doses_edit.text().split() == let_doses


def test_analysis_widget_dvhs_computed_lazily(qapp, test_data_photons):
    """DVHs are only computed for the shown quantity."""
    ct, cst, result = test_data_photons
    widget = _dose_and_let(cst, result)

    assert widget._dvh_cache
    assert {qty for qty, _ in widget._dvh_cache} == {"Dose"}

    widget.quantity_selector.set_current_key("LET")
    assert {qty for qty, _ in widget._dvh_cache} == {"Dose", "LET"}


def test_analysis_widget_voi_toggle_reuses_qi_cache(qapp, test_data_photons):
    """Toggling a VOI re-renders from the QI cache without adding entries."""
    ct, cst, result = test_data_photons
    widget = _dose_and_let(cst, result)

    n_cached = len(widget._qi_cache)
    name = next(iter(widget._voi_checkboxes))
    widget._voi_checkboxes[name].setChecked(False)
    widget._voi_checkboxes[name].setChecked(True)
    widget._replot()
    assert len(widget._qi_cache) == n_cached


def _linestyles(widget):
    return {curve.line_style for curve in widget.dvh_widget.shown_plot.curves}


def test_analysis_widget_secondary_defaults_to_none(qapp, test_data_photons):
    """The compare dropdown lists every quantity after the None entry, which is preselected."""
    ct, cst, result = test_data_photons
    widget = _dose_and_let(cst, result)

    combo = widget.secondary_selector.quantity_combo
    items = [combo.itemText(i) for i in range(combo.count())]
    assert items == [_NONE_LABEL, "Dose", "LET"]
    assert combo.currentText() == _NONE_LABEL
    assert widget.secondary_selector.current_key() == ""
    assert _linestyles(widget) == {"solid"}


def test_analysis_widget_secondary_compatible_unit_shares_axis(qapp, test_data_photons):
    """A Gy-compatible secondary is dashed on the same axis; the QI table stays on the primary."""
    ct, cst, result = test_data_photons
    dose = np.swapaxes(result["physicalDose"], 0, 1)

    widget = AnalysisWidget()
    widget.set_data(
        quantities={"Dose": dose, "RBExDose": dose * 1.1},
        masks=_masks(cst),
        overlay_units={"Dose": "Gy", "RBExDose": "Gy (RBE)"},
        initial_quantity="Dose",
    )
    vx_label = widget._ref_doses_label.text()

    widget.secondary_selector.set_current_key("RBExDose")

    assert widget.dvh_widget.shown_plot.secondary_x_label is None
    assert _linestyles(widget) == {"solid", "dashed"}
    assert "mean [Gy]" in widget.qi_widget.to_rows()[0]
    assert widget._ref_doses_label.text() == vx_label


def test_analysis_widget_secondary_incompatible_unit_gets_twin_axis(qapp, test_data_photons):
    """An incompatible secondary unit gets its own x axis; the QI table stays on the primary."""
    ct, cst, result = test_data_photons
    widget = _dose_and_let(cst, result)

    widget.secondary_selector.set_current_key("LET")

    assert "keV" in widget.dvh_widget.shown_plot.secondary_x_label
    assert "Gy" in widget.dvh_widget.shown_plot.x_label
    assert not any("keV" in h for h in widget.qi_widget.to_rows()[0])


def test_analysis_widget_secondary_equal_to_primary_is_ignored(qapp, test_data_photons):
    """Comparing the primary quantity against itself draws no dashed curves."""
    ct, cst, result = test_data_photons
    widget = _dose_and_let(cst, result)

    widget.secondary_selector.set_current_key("Dose")

    assert widget._secondary_quantity() == ""
    assert "dashed" not in _linestyles(widget)
    assert widget.dvh_widget.shown_plot.secondary_x_label is None


def test_analysis_widget_secondary_caches_dvhs_only(qapp, test_data_photons):
    """The secondary quantity adds DVHs to the cache but never computes QIs."""
    ct, cst, result = test_data_photons
    widget = _dose_and_let(cst, result)
    n_qi_cached = len(widget._qi_cache)

    widget.secondary_selector.set_current_key("LET")

    assert {qty for qty, _ in widget._dvh_cache} == {"Dose", "LET"}
    assert len(widget._qi_cache) == n_qi_cached


def test_analysis_widget_shows_quantity_names(qapp, test_data_photons):
    ct, cst, result = test_data_photons
    dose = np.swapaxes(result["physicalDose"], 0, 1)
    widget = AnalysisWidget()
    widget.set_data(
        quantities={"physical_dose": dose, "rbe_x_dose": dose * 1.1},
        masks=_masks(cst),
        initial_quantity="rbe_x_dose",
    )

    assert widget.quantity_selector.quantity_combo.currentText() == "RBExDose"
    assert widget.quantity_selector.current_key() == "rbe_x_dose"

    widget.secondary_selector.set_current_key("physical_dose")
    assert widget.secondary_selector.quantity_combo.currentText() == "dose"
    assert widget._secondary_quantity() == "physical_dose"
    widget.close()


# ---------------------------------------------------------------------------
# DVH / QI table interaction
# ---------------------------------------------------------------------------


def _first_structure(widget):
    return widget.qi_widget.to_rows()[1][0]


def test_qi_cell_selection_highlights_the_dvh_point(qapp, test_data_photons):
    ct, cst, result = test_data_photons
    widget = _dose_and_let(cst, result)
    name = _first_structure(widget)
    table = widget.qi_widget

    table.table.setCurrentCell(0, 1 + table._metric_keys.index("D98"))
    assert widget.dvh_widget.highlighted() == (name, "D98")
    assert widget.dvh_widget.parameter_line is not None

    table.table.setCurrentCell(0, 1 + table._metric_keys.index("mean"))
    assert widget.dvh_widget.highlighted() == (name, None)


def test_dvh_clicks_select_in_the_qi_table(qapp, test_data_photons):
    ct, cst, result = test_data_photons
    widget = _dose_and_let(cst, result)
    name = _first_structure(widget)

    widget.dvh_widget.structure_clicked.emit(name)
    assert widget.qi_widget.selected() == (name, "")
    assert widget.dvh_widget.highlighted() == (name, None)

    widget.dvh_widget.marker_clicked.emit(name, "D50")
    assert widget.qi_widget.selected() == (name, "D50")
    assert widget.dvh_widget.highlighted() == (name, "D50")

    widget.dvh_widget.structure_clicked.emit("")
    assert widget.qi_widget.selected() == ("", "")
    assert widget.dvh_widget.highlighted() == (None, None)


def test_show_in_dvh_checkboxes_toggle_marker_kinds(qapp, test_data_photons):
    ct, cst, result = test_data_photons
    widget = _dose_and_let(cst, result)
    assert len(widget.dvh_widget.marker_item.points()) == 0

    def kinds():
        return {p.data().kind for p in widget.dvh_widget.marker_item.points()}

    widget.show_markers_checkboxes["vx"].setChecked(True)
    assert kinds() == {"vx"}
    widget.show_markers_checkboxes["dx"].setChecked(True)
    assert kinds() == {"dx", "vx"}
    widget.show_markers_checkboxes["vx"].setChecked(False)
    assert kinds() == {"dx"}


def test_double_click_point_is_added_after_confirmation(qapp, test_data_photons, monkeypatch):
    ct, cst, result = test_data_photons
    widget = _dose_and_let(cst, result)
    asked = []
    monkeypatch.setattr(
        widget, "_ask_qi_point", lambda *args, **kwargs: asked.append(args) or ("dx", 90.0, False)
    )

    widget._add_point(1.2, 90.0)

    assert asked == [(1.2, 90.0)]
    assert "90" in widget.ref_vols_edit.text().split()
    assert "98" in widget.ref_vols_edit.text().split()
    assert "D90" in widget.qi_widget._metric_keys
    assert widget.show_markers_checkboxes["dx"].isChecked()
    assert not widget.show_markers_checkboxes["vx"].isChecked()


def test_added_vx_point_is_remembered_for_the_quantity(qapp, test_data_photons, monkeypatch):
    ct, cst, result = test_data_photons
    widget = _dose_and_let(cst, result)
    monkeypatch.setattr(
        AnalysisWidget,
        "_ask_qi_point",
        staticmethod(lambda *args, **kwargs: ("vx", 1.25, False)),
    )

    widget._add_point(1.25, 50.0)

    assert "1.25" in widget.ref_doses_edit.text().split()
    assert "1.25" in widget._ref_doses_by_quantity["Dose"]
    assert widget.show_markers_checkboxes["vx"].isChecked()
    assert not widget.show_markers_checkboxes["dx"].isChecked()


def test_dragged_point_replaces_its_metric(qapp, test_data_photons, monkeypatch):
    ct, cst, result = test_data_photons
    widget = _dose_and_let(cst, result)
    name = _first_structure(widget)
    widget.dvh_widget.marker_clicked.emit(name, "D98")
    asked = []

    def ask(*args, **kwargs):
        asked.append(kwargs)
        return ("dx", 90.0, True)

    monkeypatch.setattr(AnalysisWidget, "_ask_qi_point", staticmethod(ask))
    widget._move_point(name, "D98", 90.0)

    assert asked == [{"kind": "dx", "replace": "D98"}]
    values = widget.ref_vols_edit.text().split()
    assert "90" in values and "98" not in values
    assert widget.dvh_widget.highlighted() == (name, "D90")
    assert widget.qi_widget.selected() == (name, "D90")


def test_cancelled_drag_snaps_back(qapp, test_data_photons, monkeypatch):
    ct, cst, result = test_data_photons
    widget = _dose_and_let(cst, result)
    name = _first_structure(widget)
    widget.dvh_widget.marker_clicked.emit(name, "D98")
    before = widget.ref_vols_edit.text()
    widget.dvh_widget.parameter_line.setValue(60.0)
    monkeypatch.setattr(
        AnalysisWidget, "_ask_qi_point", staticmethod(lambda *args, **kwargs: None)
    )

    widget._move_point(name, "D98", 60.0)

    assert widget.ref_vols_edit.text() == before
    assert widget.dvh_widget.highlighted() == (name, "D98")
    assert widget.dvh_widget.parameter_line.value() == 98.0


def _scenario_widget(scenario_labels=None):
    """Dose of a nominal and two perturbed scenarios (index 2 left out) in two structures."""
    base = np.linspace(0.0, 2.0, 64).reshape(4, 4, 4)
    quantities = {"physical_dose": base, "physical_dose_beam 0": base}
    for i, scale in ((0, 1.0), (1, 0.9), (3, 1.1)):
        quantities[f"physical_dose_scenario {i}"] = scale * base
    quantities["let"] = base
    masks = {"PTV": base > 1.0, "OAR": base <= 1.0}
    widget = AnalysisWidget()
    widget.set_data(
        quantities=quantities,
        masks=masks,
        voi_colors={"PTV": (255, 0, 0), "OAR": (0, 0, 255)},
        initial_quantity="physical_dose",
        scenario_labels=scenario_labels,
    )
    return widget


def test_all_scenarios_overlays_one_curve_per_scenario_and_structure(qapp):
    widget = _scenario_widget()
    checkbox = widget.all_scenarios_checkbox
    assert not checkbox.isHidden() and not checkbox.isChecked()
    assert widget.dvh_widget.band_items == []

    checkbox.setChecked(True)

    band = widget.dvh_widget.band_items
    assert len(band) == 3 * 2
    primary = {curve.name: curve.color for curve in widget.dvh_widget.shown_plot.curves}
    assert all(curve.color == primary[curve.name] for curve, _ in band)
    assert all(item.zValue() < 0 for _, item in band)
    assert len(widget.dvh_widget.curve_items) == 2

    checkbox.setChecked(False)
    assert widget.dvh_widget.band_items == []


def test_all_scenarios_is_offered_for_quantities_with_scenarios_only(qapp):
    widget = _scenario_widget()
    widget.all_scenarios_checkbox.setChecked(True)

    widget.quantity_selector.set_current_key("let")
    assert widget.all_scenarios_checkbox.isHidden()
    assert widget.dvh_widget.band_items == []

    # A single scenario as primary still shows the band of its quantity.
    widget.quantity_selector.set_current_key("physical_dose_scenario 1")
    assert not widget.all_scenarios_checkbox.isHidden()
    assert len(widget.dvh_widget.band_items) == 3 * 2


def test_analysis_widget_labels_scenarios(qapp):
    widget = _scenario_widget(["nominal", "setup (+3.0, 0.0, 0.0) mm"])
    combo = widget.quantity_selector.component_combo
    items = [combo.itemText(i) for i in range(combo.count())]
    assert items == [
        "full",
        "beam 0",
        "scenario 0: nominal",
        "scenario 1: setup (+3.0, 0.0, 0.0) mm",
        "scenario 3",
    ]


def test_gamma_widget_computes_and_fills_views(qapp, test_data_photons):
    ct, cst, result = test_data_photons
    dose = np.swapaxes(result["physicalDose"], 0, 1)
    masks = _masks(cst)

    widget = AnalysisWidget()
    widget.set_data(
        quantities={"Dose": dose, "Scaled": dose * 2.0},
        masks=masks,
        initial_quantity="Dose",
        ct_geometry={"spacing": (3.0, 3.0, 3.0)},
    )
    gamma = widget.gamma_widget
    assert gamma.evaluated_selector.current_key() == "Scaled"

    gamma.dta_spin.setValue(2.0)
    gamma.dose_diff_spin.setValue(3.0)
    gamma.threshold_spin.setValue(20.0)
    res = gamma.compute()

    assert res is not None
    assert (res.dta, res.dose_diff, res.threshold) == (2.0, 3.0, 20.0)
    assert 0.0 <= res.pass_rate() < 100.0
    assert gamma.pass_rate_label.text().endswith("%")
    assert gamma.table.rowCount() == 1 + len(masks)
    assert gamma.hist_plot.items
    assert gamma.viewer._active_quantity_name == "gamma"
    assert gamma.viewer._quantity_item is not None


def test_gamma_widget_normalizes_to_given_dose(qapp):
    dose = np.ones((6, 6, 6))
    widget = AnalysisWidget()
    widget.set_data(
        quantities={"Dose": dose, "Scaled": dose * 1.02},
        masks={},
        initial_quantity="Dose",
        overlay_units={"Dose": "Gy", "Scaled": "Gy"},
        ct_geometry={"spacing": (3.0, 3.0, 3.0)},
    )
    gamma = widget.gamma_widget
    gamma.dose_diff_spin.setValue(3.0)
    assert gamma.norm_mode_combo.itemText(0) == "Reference max (1 Gy)"
    assert not gamma.norm_dose_spin.isEnabled()
    assert gamma.compute().normalization_dose == 1.0
    np.testing.assert_allclose(gamma.result.values(), 2.0 / 3.0)

    # A custom dose starts at the reference maximum, in steps of about 1 % of it.
    gamma.norm_mode_combo.setCurrentText("Custom dose")
    assert gamma.norm_dose_spin.isEnabled()
    assert gamma.norm_dose_spin.value() == 1.0
    assert gamma.norm_dose_spin.singleStep() == pytest.approx(0.01)
    gamma.norm_dose_spin.setValue(2.0)
    res = gamma.compute()
    assert res.normalization_dose == 2.0
    np.testing.assert_allclose(res.values(), 1.0 / 3.0)
    assert "Relative to 2 Gy." in gamma.status_label.text()

    # Switching back keeps the entered dose for later.
    gamma.norm_mode_combo.setCurrentText(widget.gamma_widget.norm_mode_combo.itemText(0))
    assert gamma.compute().normalization_dose == 1.0
    gamma.norm_mode_combo.setCurrentText("Custom dose")
    assert gamma.norm_dose_spin.value() == 2.0


def test_gamma_widget_frames_settings_changed_since_compute(qapp):

    dose = np.ones((6, 6, 6))
    widget = AnalysisWidget()
    widget.set_data(
        quantities={"Dose": dose, "Scaled": dose * 1.02},
        masks={},
        initial_quantity="Dose",
        ct_geometry={"spacing": (3.0, 3.0, 3.0)},
    )
    gamma = widget.gamma_widget
    # Nothing computed yet: nothing to be out of date.
    gamma.dta_spin.setValue(2.0)
    assert not is_field_modified(gamma.dta_spin)
    assert gamma.compute_btn.text() == "Compute"

    gamma.compute()
    gamma.dta_spin.setValue(2.5)
    gamma.norm_mode_combo.setCurrentText("Custom dose")
    assert is_field_modified(gamma.dta_spin)
    assert is_field_modified(gamma.norm_mode_combo)
    assert is_field_modified(gamma.norm_dose_spin)
    assert not is_field_modified(gamma.threshold_spin)
    assert gamma.compute_btn.text() == "Compute *"
    assert "Compute to update" in gamma.status_label.text()

    # Changing a setting back clears its frame; all back restores the result's status.
    gamma.norm_mode_combo.setCurrentIndex(0)
    assert not is_field_modified(gamma.norm_mode_combo)
    assert not is_field_modified(gamma.norm_dose_spin)
    gamma.dta_spin.setValue(2.0)
    assert not is_field_modified(gamma.dta_spin)
    assert gamma.compute_btn.text() == "Compute"
    assert gamma.status_label.text().startswith("γ ≤ 1 for 3 % / 2 mm")

    gamma.threshold_spin.setValue(50.0)
    gamma.compute()
    assert not is_field_modified(gamma.threshold_spin)
    assert gamma.compute_btn.text() == "Compute"


def test_analysis_widget_shows_precomputed_gamma(qapp):
    from pyRadPlan.analysis import gamma_index  # noqa: PLC0415

    z = np.arange(8)[:, None, None]
    dose = np.broadcast_to(1.0 + 0.1 * z, (8, 6, 5)).copy()
    reference, evaluated = "Reference", "Evaluated"
    widget = AnalysisWidget()
    widget.set_data(
        quantities={reference: dose, evaluated: dose * 1.02},
        masks={},
        ct_geometry={"spacing": (2.0, 3.0, 4.0)},
    )
    # Computed outside on the (z, y, x) arrays, with criteria differing from the controls.
    result = gamma_index(
        dose, dose * 1.02, (4.0, 3.0, 2.0), dta=2.0, dose_diff=2.5, local=True, interp_fraction=4
    )

    widget.show_gamma(result, reference, evaluated)

    gamma = widget.gamma_widget
    assert widget.tabs.currentWidget() is gamma
    assert gamma.evaluated_selector.current_key() == evaluated
    assert gamma.result.gamma.shape == (8, 5, 6)  # viewer (z, x, y) order
    np.testing.assert_array_equal(gamma.result.gamma, np.transpose(result.gamma, (0, 2, 1)))
    assert gamma.pass_rate_label.text() == f"{result.pass_rate():.1f} %"
    assert (gamma.dta_spin.value(), gamma.dose_diff_spin.value()) == (2.0, 2.5)
    assert gamma.normalization_combo.currentText() == "Local"
    assert gamma.interp_spin.value() == 4
    assert gamma.compute_btn.text() == "Compute"
    assert gamma.norm_mode_combo.currentText().startswith("Reference max")
    # The controls match the result, so recomputing reproduces it.
    np.testing.assert_allclose(gamma.compute().gamma, np.transpose(result.gamma, (0, 2, 1)))

    prescribed = gamma_index(dose, dose * 1.02, (4.0, 3.0, 2.0), normalization_dose=2.5)
    widget.show_gamma(prescribed, reference, evaluated)
    assert gamma.norm_mode_combo.currentText() == "Custom dose"
    assert gamma.norm_dose_spin.value() == 2.5
    np.testing.assert_allclose(gamma.compute().gamma, np.transpose(prescribed.gamma, (0, 2, 1)))

    widget.show_gamma(result, reference, evaluated)
    assert gamma.norm_mode_combo.currentText().startswith("Reference max")
    assert "Relative to" not in gamma.status_label.text()

    with pytest.raises(ValueError, match="Unknown"):
        widget.show_gamma(result, reference, "other")
    with pytest.raises(ValueError, match="shape"):
        widget.show_gamma(gamma_index(dose[1:], dose[1:], (4, 3, 2)), reference, evaluated)


def _pump(qapp, predicate, timeout=10.0):
    deadline = time.time() + timeout
    while not predicate() and time.time() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    assert predicate()


def _stop_at_checkpoint():
    if not checkpoint():
        raise ComputeCancelledError("stopped")


def _gamma_widget(shape=(6, 5, 4)):
    widget = AnalysisWidget()
    dose = np.ones(shape)
    widget.set_data(
        quantities={"Reference": dose, "Evaluated": dose * 1.02},
        masks={},
        ct_geometry={"spacing": (2.0, 2.0, 2.0)},
    )
    return widget, widget.gamma_widget


def test_gamma_widget_computes_in_background(qapp):
    widget, gamma = _gamma_widget()
    gamma.dta_spin.setValue(3.0)
    assert gamma.start_compute()
    assert gamma.is_busy
    assert not gamma.start_compute()
    assert gamma.compute() is None
    gamma.dta_spin.setValue(2.5)
    assert gamma.compute_btn.text() == "Stop"
    _pump(qapp, lambda: not gamma.is_busy)

    assert gamma.result is not None
    assert gamma.result.dta == 3.0
    assert gamma.compute_btn.isEnabled()
    assert gamma.compute_btn.text() == "Compute *"
    assert is_field_modified(gamma.dta_spin)
    assert "Compute to update" in gamma.status_label.text()
    assert gamma.pass_rate_label.text().endswith("%")
    widget.shutdown()


def test_gamma_widget_stop_keeps_previous_result(qapp, monkeypatch):
    import pyRadPlan.gui.widgets.analysis._gamma as gamma_module  # noqa: PLC0415

    widget, gamma = _gamma_widget()
    previous = gamma.compute()
    started = threading.Event()

    def blocking(*args, **kwargs):
        started.set()
        while True:
            _stop_at_checkpoint()
            time.sleep(0.005)

    monkeypatch.setattr(gamma_module, "gamma_index", blocking)
    gamma.dta_spin.setValue(2.0)
    gamma.compute_btn.click()
    assert gamma.compute_btn.text() == "Stop"
    assert gamma.status_label.text() == "Computing…"
    assert started.wait(5.0)

    gamma.compute_btn.click()
    assert not gamma.compute_btn.isEnabled()
    assert gamma.status_label.text() == "Stopping…"
    _pump(qapp, lambda: not gamma.is_busy)

    assert gamma.status_label.text() == "Stopped."
    assert gamma.result is previous
    assert gamma.compute_btn.isEnabled()
    assert gamma.compute_btn.text() == "Compute *"
    assert is_field_modified(gamma.dta_spin)
    widget.shutdown()


def test_gamma_widget_set_data_discards_running_computation(qapp, monkeypatch):
    import pyRadPlan.gui.widgets.analysis._gamma as gamma_module  # noqa: PLC0415

    widget, gamma = _gamma_widget()
    started = threading.Event()
    finished = threading.Event()

    def blocking(*args, **kwargs):
        started.set()
        try:
            while True:
                _stop_at_checkpoint()
                time.sleep(0.005)
        finally:
            finished.set()

    monkeypatch.setattr(gamma_module, "gamma_index", blocking)
    assert gamma.start_compute()
    assert started.wait(5.0)

    widget.set_data(
        quantities={"A": np.ones((3, 3, 3)), "B": np.ones((3, 3, 3))},
        masks={},
        ct_geometry={"spacing": (1.0, 1.0, 1.0)},
    )
    assert finished.is_set()
    assert not gamma.is_busy
    assert gamma.result is None
    assert gamma.compute_btn.text() == "Compute"
    assert gamma.compute_btn.isEnabled()
    for _ in range(20):
        qapp.processEvents()
        time.sleep(0.005)
    assert gamma.result is None
    assert "Stopped" not in gamma.status_label.text()


def test_analysis_window_close_stops_gamma_computation(qapp, monkeypatch):
    import pyRadPlan.gui.widgets.analysis._gamma as gamma_module  # noqa: PLC0415
    from pyRadPlan.gui.windows._analysis_win import AnalysisWindow  # noqa: PLC0415

    dose = np.ones((6, 5, 4))
    window = AnalysisWindow(
        {"Reference": dose, "Evaluated": dose * 1.02},
        {},
        ct_geometry={"spacing": (2.0, 2.0, 2.0)},
    )
    gamma = window.widget.gamma_widget
    started = threading.Event()

    def blocking(*args, **kwargs):
        started.set()
        while True:
            _stop_at_checkpoint()
            time.sleep(0.005)

    monkeypatch.setattr(gamma_module, "gamma_index", blocking)
    assert gamma.start_compute()
    assert started.wait(5.0)
    window.close()
    assert not gamma.is_busy
    assert gamma.result is None


def test_gamma_widget_shows_error_of_background_computation(qapp, monkeypatch):
    import pyRadPlan.gui.widgets.analysis._gamma as gamma_module  # noqa: PLC0415

    widget, gamma = _gamma_widget()

    def failing(*args, **kwargs):
        raise ValueError("bad criteria")

    monkeypatch.setattr(gamma_module, "gamma_index", failing)
    assert gamma.start_compute()
    _pump(qapp, lambda: not gamma.is_busy)
    assert gamma.status_label.text() == "bad criteria"
    assert gamma.result is None
    assert gamma.compute_btn.text() == "Compute"
    widget.shutdown()


def test_gamma_histogram_colors_follow_gamma_value(qapp):
    from pyRadPlan.analysis import gamma_index  # noqa: PLC0415
    from pyRadPlan.gui.widgets.analysis._gamma import GAMMA_COLORMAP  # noqa: PLC0415

    dose = np.ones((6, 5, 4))
    widget, gamma = _gamma_widget()
    result = gamma_index(dose, dose * 1.5, (2.0, 2.0, 2.0), dose_diff=1.0)
    assert np.nanmax(result.gamma) > 2.0
    widget.show_gamma(result, "Reference", "Evaluated")
    bars = next(i for i in gamma.hist_plot.items if hasattr(i, "opts") and "brushes" in i.opts)
    x = np.asarray(bars.opts["x"])
    colors = [b.color().getRgb()[:3] for b in bars.opts["brushes"]]
    expected = GAMMA_COLORMAP.map(np.clip(x / 2.0, 0, 1), mode="qcolor")
    assert colors == [c.getRgb()[:3] for c in expected]


def test_gamma_widget_computes_in_the_zyx_order_of_the_app(qapp):
    from scipy.ndimage import gaussian_filter  # noqa: PLC0415

    from pyRadPlan.analysis import gamma_index  # noqa: PLC0415

    # The search spheres are sampled along the array axes, so at a coarse step the result
    # depends on the axis order; the Qt tab must match analysis.gamma, which uses (z, y, x).
    rng = np.random.default_rng(0)
    dose = gaussian_filter(rng.random((16, 14, 12)), 2.0) * 100
    shifted = np.roll(dose, 1, axis=1) * 1.01
    widget = AnalysisWidget()
    widget.set_data(
        quantities={"Reference": dose, "Evaluated": shifted},
        masks={},
        ct_geometry={"spacing": (1.0, 2.0, 3.0)},
    )
    gamma = widget.gamma_widget
    gamma.reference_selector.set_current_key("Reference")
    gamma.evaluated_selector.set_current_key("Evaluated")
    gamma.dta_spin.setValue(2.0)
    gamma.dose_diff_spin.setValue(2.0)
    gamma.interp_spin.setValue(3)
    expected = gamma_index(
        dose, shifted, (3.0, 2.0, 1.0), dta=2.0, dose_diff=2.0, interp_fraction=3
    )

    result = gamma.compute()

    np.testing.assert_allclose(result.gamma, np.transpose(expected.gamma, (0, 2, 1)))


def test_gamma_widget_draws_contours_of_checked_structures(qapp, test_data_photons):
    ct, cst, result = test_data_photons
    dose = np.swapaxes(result["physicalDose"], 0, 1)
    masks = _masks(cst)
    first, *others = sorted(masks, key=str.lower)

    widget = AnalysisWidget()
    widget.set_data(
        quantities={"Dose": dose, "Scaled": dose * 1.02},
        masks=masks,
        initial_vois=[first],
        ct_geometry={"spacing": (3.0, 3.0, 3.0)},
    )
    gamma = widget.gamma_widget
    assert list(gamma.viewer._selected_vois) == [first]

    item = gamma.table.item(2, 0)
    assert item.text() == others[0]
    item.setCheckState(Qt.CheckState.Checked)
    assert set(gamma.viewer._selected_vois) == {first, others[0]}


def test_gamma_map_follows_the_viewer_and_recenters(qapp, test_data_photons):
    ct, cst, result = test_data_photons
    dose = np.swapaxes(result["physicalDose"], 0, 1)

    widget = AnalysisWidget()
    widget.set_data(
        quantities={"Dose": dose, "Scaled": dose * 1.05},
        masks=_masks(cst),
        ct_geometry={"spacing": (3.0, 3.0, 3.0)},
    )
    gamma = widget.gamma_widget
    res = gamma.compute()
    viewer = gamma.viewer
    # (z, y, x) input is shown in the viewer's (z, x, y) order.
    assert res.gamma.shape == (dose.shape[0], dose.shape[2], dose.shape[1])
    viewer.slice_slider.setValue(0)
    qapp.processEvents()
    np.testing.assert_array_equal(
        viewer._quantity_item.image, viewer._extract_slice(res.gamma, "Axial", 0)
    )

    # Recenter goes back to the slice with the most evaluated voxels and resets the zoom.
    busiest = int(np.argmax(np.asarray(res.evaluated).sum(axis=(1, 2))))
    viewer._view_box.scaleBy((0.2, 0.2))
    zoomed = viewer._view_box.viewRange()
    gamma.recenter_btn.click()
    assert viewer.slice_slider.value() == busiest
    assert viewer._view_box.viewRange() != zoomed


def test_gamma_widget_needs_evaluated_quantity(qapp, test_data_photons):
    ct, cst, result = test_data_photons
    dose = np.swapaxes(result["physicalDose"], 0, 1)

    widget = AnalysisWidget()
    widget.set_data(quantities={"Dose": dose}, masks=_masks(cst))
    assert widget.gamma_widget.compute() is None
    assert widget.gamma_widget.result is None


def test_gamma_widget_shows_dose_difference(qapp, test_data_photons):
    ct, cst, result = test_data_photons
    dose = np.swapaxes(result["physicalDose"], 0, 1)

    widget = AnalysisWidget()
    widget.set_data(
        quantities={"Dose": dose, "Scaled": dose * 1.1},
        masks=_masks(cst),
        initial_quantity="Dose",
        ct_geometry={"spacing": (3.0, 3.0, 3.0)},
    )
    gamma = widget.gamma_widget
    gamma.view_combo.setCurrentText("Dose difference")

    viewer = gamma.viewer
    assert viewer._active_quantity_name == "difference"
    diff = viewer._quantities["difference"]
    expected = np.transpose(dose * 1.1 - dose, (0, 2, 1))
    both_zero = np.transpose(dose == 0, (0, 2, 1))
    np.testing.assert_allclose(diff[~both_zero], expected[~both_zero])
    assert np.isnan(diff[both_zero]).all()
    limit = np.nanmax(np.abs(diff))
    assert viewer.get_window_level("quantity") == (0.0, 2 * limit)

    gamma.compute()
    gamma.view_combo.setCurrentText("Gamma index")
    assert viewer._active_quantity_name == "gamma"
    assert viewer.get_window_level("quantity") == (1.0, 2.0)


class _Band:
    """Stand-in for a :class:`~pyRadPlan.analysis.DVHBand` of one 90 % band."""

    def __init__(self, name):
        self.name = name
        self.bins = np.linspace(0.0, 2.0, 5)
        self.mean = np.array([100.0, 90.0, 50.0, 10.0, 0.0])
        self.nominal = self.mean + 2.0
        self.scenario_dvhs = np.zeros((25, 5))

    def confidence_bands(self):
        return [(0.9, self.mean - 5.0, self.mean + 5.0)]

    def confidence_levels(self):
        return [0.9]

    def confidence_band(self, level):
        if level > 0.96:  # not covered by 25 equally weighted scenarios
            return np.full(5, np.nan), np.full(5, np.nan)
        return self.mean - 10 * level, self.mean + 10 * level


class _Bands:
    """Stand-in for a :class:`~pyRadPlan.analysis.DVHBandCollection`."""

    def __init__(self, names):
        self._bands = {name: _Band(name) for name in names}
        self.names = list(names)

    def __getitem__(self, name):
        return self._bands[name]


def test_analysis_widget_dvh_bands_tab(qapp, test_data_photons, monkeypatch):
    _, cst, result = test_data_photons
    dose = np.swapaxes(result["physicalDose"], 0, 1)
    masks = _masks(cst)
    names = list(masks)

    widget = AnalysisWidget()
    bands = widget.bands_widget
    widget.set_data(quantities={"Dose": dose}, masks=masks, initial_vois=names)
    assert widget.tabs.tabText(2) == "DVH Bands"
    assert not bands.has_bands and bands._stack.currentWidget() is bands.empty_label
    # The DVH / QI tab never shows bands.
    assert widget.dvh_widget.fill_items == []

    widget.set_data(
        quantities={"Dose": dose},
        masks=masks,
        overlay_labels={"Dose": "Physical dose"},
        initial_quantity="Dose",
        initial_vois=names[:1],
        dvh_bands={"Dose": _Bands(names[:2])},
    )
    assert bands.has_bands and bands.quantity_combo.currentText() == "Physical dose"
    assert bands.checked_structures() == names[:1]
    assert [fill.name for fill, _ in bands.dvh_widget.fill_items] == names[:1]
    assert [curve.name for curve in bands.dvh_widget.shown_plot.curves] == names[:1]
    assert widget.dvh_widget.fill_items == []

    bands._check_all(True)
    assert [fill.name for fill, _ in bands.dvh_widget.fill_items] == names[:2]
    assert len(bands.dvh_widget.band_mean_items) == 2
    bands._check_all(False)
    assert bands.dvh_widget.fill_items == []

    widget.show_bands_tab()
    assert widget.tabs.currentWidget() is bands

    # Band entries: tick a band, change its level.
    bands._check_all(True)
    entries = bands.level_entries
    assert len(entries) == 4
    # The stand-in analysis has the single level 90 %: one entry ticked, the others not.
    assert [box.isChecked() for box, _ in entries] == [True, False, False, False]
    assert entries[0][1].value() == pytest.approx(90.0)
    assert bands.levels() == pytest.approx([0.9])

    entries[0][1].setValue(68.0)
    entries[1][1].setValue(95.0)
    entries[1][0].setChecked(True)
    assert bands.levels() == pytest.approx([0.95, 0.68])
    shown = sorted({round(f.level, 2) for f, _ in bands.dvh_widget.fill_items}, reverse=True)
    assert shown == [0.95, 0.68]

    # Ticking a level the 25 scenarios do not cover warns and leaves it unticked.
    warnings = []
    monkeypatch.setattr(
        DVHBandsWidget, "_warn_uncovered", lambda self, text: warnings.append(text)
    )
    entries[2][1].setValue(98.0)
    assert warnings == [] and "needs at least 50" in entries[2][1].toolTip()
    entries[2][0].setChecked(True)
    assert len(warnings) == 1 and "needs at least 50" in warnings[0]
    assert not entries[2][0].isChecked()
    assert bands.levels() == pytest.approx([0.95, 0.68])
    assert "needs" not in entries[1][1].toolTip()
    # So does changing a ticked entry to such a level.
    entries[1][1].setValue(97.0)
    assert len(warnings) == 2 and not entries[1][0].isChecked()
    entries[1][1].setValue(95.0)
    entries[1][0].setChecked(True)
    assert len(warnings) == 2

    entries[1][0].setChecked(False)
    assert bands.levels() == pytest.approx([0.68])
    shown = sorted({round(f.level, 2) for f, _ in bands.dvh_widget.fill_items}, reverse=True)
    assert shown == [0.68]

    # Uncovered levels start unticked, without a warning.
    bands.set_levels([0.98, 0.5, 0.25])
    assert [box.isChecked() for box, _ in entries] == [False, True, True, False]
    assert len(warnings) == 2
    assert bands.levels() == pytest.approx([0.5, 0.25])
