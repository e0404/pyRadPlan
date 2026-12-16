"""Dialog to import from a Voxelplan / KonRad folder: patient, CT, structures, plan and doses.

The scan of the folder (file names and headers only) is normally done by the caller in a
worker thread and handed in as *catalog* (see :func:`pyRadPlan.app._io.voxelplan_catalog`);
the import runs in the caller's worker thread with :meth:`VoxelplanImportDialog.selection`.
"""

from __future__ import annotations

import os
from typing import Any, Optional

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QWidget,
)

from pyRadPlan.app._io import VOXELPLAN_DOSE_NAMES, voxelplan_catalog

_BROWSE = "__browse__"
_RADIATION_MODES = ("photons", "protons", "helium", "carbon")
_DOSE_LABELS = {
    "dc": "Nominal dose",
    "bc_dc": "Best case",
    "wc_dc": "Worst case",
    "dos": ".dos dose",
}
_TOLERANCE_HINT = (
    "Largest accepted difference between a particle energy of the plan and a machine energy. "
    "Plans of the 'siemens' machine need about 5 MeV/u on the Generic proton machine; a "
    "machine file of the plan's centre (e.g. HIT) needs 0.5."
)


def plan_label(entry: dict) -> str:
    """Describe a plan of the catalog by what it has, e.g. ``107 - 3 fields (stf+bwf, siemens)``."""
    fields = max(entry["stf"], entry["bwf"])
    if fields:
        files = "+".join(name for name in ("stf", "bwf") if entry[name])
        details = ", ".join([files, *entry["machines"]])
        parts = [f"{fields} field{'s' if fields != 1 else ''} ({details})"]
    else:
        parts = ["no steering files"]
    if entry["doses"]:
        parts.append("dose")
    if entry["has_dvh"]:
        parts.append("DVH")
    return f"{entry['plan']} — {', '.join(parts)}"


class VoxelplanImportDialog(QDialog):
    """Choose what to import from a Voxelplan / KonRad folder.

    Parameters
    ----------
    importer : VoxelplanImporter
        The importer bound to the folder. Only used to scan it when no *catalog* is given.
    parent : QWidget, optional
        The parent widget.
    catalog : dict, optional
        A scan of the folder (:func:`pyRadPlan.app._io.voxelplan_catalog`).
    patient : str, optional
        The patient to preselect (default: the catalog's).
    plan : str, optional
        The plan to preselect, if the patient has it.
    series : str, optional
        The CT series to preselect, if the patient has it.
    """

    def __init__(
        self,
        importer: Any,
        parent: Optional[QWidget] = None,
        catalog: Optional[dict] = None,
        patient: Optional[str] = None,
        plan: Optional[str] = None,
        series: Optional[str] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import Voxelplan / KonRad")
        self.resize(620, 200)

        if catalog is None:
            catalog = voxelplan_catalog(importer, patient)
        self._patients = {entry["patient"]: entry for entry in catalog["patients"]}
        self._entry: dict = {}

        self._form = QFormLayout(self)

        self._patient_combo = QComboBox()
        for name in self._patients:
            self._patient_combo.addItem(name, name)
        wanted = patient if patient in self._patients else catalog.get("patient")
        if wanted in self._patients:
            self._patient_combo.setCurrentIndex(self._patient_combo.findData(wanted))
        self._form.addRow("Patient:", self._patient_combo)
        self._form.setRowVisible(self._patient_combo, len(self._patients) > 1)

        self._series_combo = QComboBox()
        self._form.addRow("CT series:", self._series_combo)

        self._plan_combo = QComboBox()
        self._form.addRow("Plan:", self._plan_combo)

        self._structures_combo = QComboBox()
        self._form.addRow("Structures:", self._structures_combo)

        self._constraints_combo = QComboBox()
        self._form.addRow("Constraints (.cst):", self._constraints_combo)

        self._import_plan = QCheckBox("Import plan and weights")
        self._form.addRow(self._import_plan)

        self._import_dij = QCheckBox("Import dose influence matrix (.dij)")
        self._form.addRow(self._import_dij)

        self._mode_combo = QComboBox()
        self._mode_combo.addItem("Auto (from the energies)", None)
        for mode in _RADIATION_MODES:
            self._mode_combo.addItem(mode, mode)
        self._form.addRow("Radiation mode:", self._mode_combo)

        self._machine_combo = QComboBox()
        self._form.addRow("Machine:", self._machine_combo)

        self._tolerance = QDoubleSpinBox()
        self._tolerance.setRange(0.0, 100.0)
        self._tolerance.setDecimals(2)
        self._tolerance.setSingleStep(0.5)
        self._tolerance.setValue(1.0)
        self._tolerance.setSuffix(" MeV/u")
        self._tolerance.setToolTip(_TOLERANCE_HINT)
        self._form.addRow("Energy tolerance:", self._tolerance)

        doses = QWidget()
        row = QHBoxLayout(doses)
        row.setContentsMargins(0, 0, 0, 0)
        self._dose_checks: dict[str, QCheckBox] = {}
        for kind, label in _DOSE_LABELS.items():
            check = QCheckBox(label)
            check.setToolTip(f"Imported as the result '{VOXELPLAN_DOSE_NAMES[kind]}'")
            self._dose_checks[kind] = check
            row.addWidget(check)
        self._form.addRow("KonRad dose:", doses)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self._form.addRow(buttons)

        self._previous: dict[QComboBox, int] = {}
        self._patient_combo.currentIndexChanged.connect(lambda _: self._fill_patient(None))
        self._plan_combo.currentIndexChanged.connect(lambda _: self._plan_changed())
        self._mode_combo.currentIndexChanged.connect(lambda _: self._fill_machines())
        self._import_plan.toggled.connect(lambda _: self._update_enabled())
        for combo, title, pattern in (
            (
                self._structures_combo,
                "Select structure file",
                "Structure files (*.vdx *.voibits *.voi)",
            ),
            (self._constraints_combo, "Select constraints", "Voxelplan constraints (*.cst)"),
            (self._machine_combo, "Select machine", "Machine files (*.mat)"),
        ):
            combo.activated.connect(
                lambda index, c=combo, t=title, p=pattern: self._browse_selected(c, index, t, p)
            )
            self._previous[combo] = 0

        self._fill_patient(plan)
        if series is not None:
            index = self._series_combo.findData(series)
            if index >= 0:
                self._series_combo.setCurrentIndex(index)

    # ------------------------------------------------------------------ filling

    def _fill_patient(self, plan: Optional[str]) -> None:
        self._entry = self._patients.get(self._patient_combo.currentData(), {})
        series = self._entry.get("series", [])
        self._series_combo.clear()
        for item in series:
            size = item["size"]
            text = (
                item["series"] if not size else f"{item['series']}  ({'x'.join(map(str, size))})"
            )
            self._series_combo.addItem(text, item["series"])
        if not series:
            self._series_combo.addItem("Cube of the plan", None)
        self._series_combo.setEnabled(len(series) > 1)

        self._plan_combo.blockSignals(True)
        self._plan_combo.clear()
        self._plan_combo.addItem("None (CT and structures only)", None)
        plans = self._entry.get("plans", [])
        for item in plans:
            self._plan_combo.addItem(plan_label(item), item["plan"])
        complete = [item["plan"] for item in plans if item["complete"]]
        chosen = plan if plan in [item["plan"] for item in plans] else None
        if chosen is None and len(complete) == 1:
            chosen = complete[0]
        self._plan_combo.setCurrentIndex(self._plan_combo.findData(chosen))
        self._plan_combo.blockSignals(False)

        self._fill_files(
            self._structures_combo,
            [("Auto", "auto"), ("None", None)],
            [
                (f"{s['label']}  [{s['origin']}]", s["path"])
                for s in self._entry.get("structures", [])
            ],
        )
        self._fill_files(
            self._constraints_combo,
            [("Auto", "auto")],
            [
                (f"{c['label']}  [{c['origin']}]", c["path"])
                for c in self._entry.get("constraints", [])
            ],
        )
        self._fill_machines()
        self._plan_changed()

    def _fill_files(self, combo: QComboBox, leading: list, files: list) -> None:
        combo.clear()
        for text, data in [*leading, *files]:
            combo.addItem(text, data)
        combo.addItem("Browse…", _BROWSE)
        combo.setCurrentIndex(0)
        self._previous[combo] = 0

    def _fill_machines(self) -> None:
        mode = self._mode_combo.currentData()
        combo = self._machine_combo
        combo.clear()
        combo.addItem("Generic (default)", None)
        if mode is not None:
            from pyRadPlan.machines import get_available_machines  # noqa: PLC0415

            for name in get_available_machines(mode).get(mode, []):
                if name != "Generic":
                    combo.addItem(name, name)
        combo.addItem("Browse .mat…", _BROWSE)
        combo.setCurrentIndex(0)
        self._previous[combo] = 0

    def _plan_changed(self) -> None:
        plan = self._plan_combo.currentData()
        entry = next((p for p in self._entry.get("plans", []) if p["plan"] == plan), None)
        self._import_plan.setChecked(bool(entry and entry["has_steering"]))
        self._import_plan.setEnabled(bool(entry and entry["has_steering"]))
        has_dij = bool(entry and entry["has_dij"])
        size = entry["dij_mb"] if entry else 0
        self._import_dij.setText(f"Import dose influence matrix (.dij, ~{size} MB)")
        self._import_dij.setChecked(False)
        self._import_dij.setEnabled(has_dij)
        for kind, check in self._dose_checks.items():
            present = bool(entry and kind in entry["doses"])
            check.setEnabled(present)
            check.setChecked(present and kind == "dc")
        self._update_enabled()

    def _update_enabled(self) -> None:
        on = self._import_plan.isChecked() and self._import_plan.isEnabled()
        self._import_dij.setEnabled(on and self._has_dij())
        for widget in (self._mode_combo, self._machine_combo, self._tolerance):
            widget.setEnabled(on)

    def _has_dij(self) -> bool:
        plan = self._plan_combo.currentData()
        entry = next((p for p in self._entry.get("plans", []) if p["plan"] == plan), None)
        return bool(entry and entry["has_dij"])

    # ------------------------------------------------------------------ browsing

    def _browse_selected(self, combo: QComboBox, index: int, title: str, pattern: str) -> None:
        if combo.itemData(index) != _BROWSE:
            self._previous[combo] = index
            return
        path, _ = QFileDialog.getOpenFileName(self, title, "", pattern)
        if not path:
            combo.setCurrentIndex(self._previous[combo])
            return
        existing = combo.findData(path)
        if existing < 0:
            existing = combo.count() - 1
            combo.insertItem(existing, os.path.basename(path), path)
        combo.setCurrentIndex(existing)
        self._previous[combo] = existing

    # ------------------------------------------------------------------ result

    def selection(self) -> dict:
        """Return the chosen import, the selection of ``import_voxelplan``.

        Returns
        -------
        dict
            ``patient``, ``series``, ``plan`` (``None``: CT and structures only),
            ``structures`` (``"auto"``, ``None`` or a path), ``constraints`` (``"auto"`` or a
            path), ``load_plan``, ``radiation_mode``, ``machine`` (``None`` for Generic, a name
            or the path of a ``.mat``), ``energy_tolerance``, ``load_dij`` and ``doses`` (the checked kinds).
        """
        plan = self._plan_combo.currentData()
        load_plan = plan is not None and self._import_plan.isChecked()
        return {
            "patient": self._patient_combo.currentData(),
            "series": self._series_combo.currentData(),
            "plan": plan,
            "structures": self._structures_combo.currentData(),
            "constraints": self._constraints_combo.currentData(),
            "load_plan": load_plan,
            "radiation_mode": self._mode_combo.currentData(),
            "machine": self._machine_combo.currentData(),
            "energy_tolerance": self._tolerance.value(),
            "load_dij": load_plan
            and self._import_dij.isEnabled()
            and self._import_dij.isChecked(),
            "doses": [
                kind
                for kind, check in self._dose_checks.items()
                if plan is not None and check.isEnabled() and check.isChecked()
            ],
        }
