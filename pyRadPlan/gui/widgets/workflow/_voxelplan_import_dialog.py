"""Dialog to import from a Voxelplan / KonRad folder: patient, CT, structures, plan and doses.

The scan of the folder (file names and headers only) is normally done by the caller in a
worker thread and handed in as *catalog* (see :func:`pyRadPlan.app._io.voxelplan_catalog`);
the import runs in the caller's worker thread with :meth:`VoxelplanImportDialog.selection`.
"""

from __future__ import annotations

import os
from typing import Any, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pyRadPlan.app._io import (
    ADOPT_DOSE_GRID_HINT,
    OWN_GRID_HINT,
    voxelplan_catalog,
    voxelplan_dose_entry,
)

_BROWSE = "__browse__"
_CURRENT_CT = "__current_ct__"
_RADIATION_MODES = ("photons", "protons", "helium", "carbon")
_DOSE_TYPES = {
    "dc": "Nominal (_dc.h5)",
    "bc_dc": "Best case (_bc_dc.h5)",
    "wc_dc": "Worst case (_wc_dc.h5)",
    "dos": "Dose cube (.dos)",
}
_KEEP_STRUCTURES = "Keep current structures"
_PATH_ROLE = Qt.ItemDataRole.UserRole
_MANUAL_ROLE = Qt.ItemDataRole.UserRole + 1
_ENTRY_ROLE = Qt.ItemDataRole.UserRole + 2
_DOSE_ROWS = 6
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
    if entry["has_dose"]:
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
    has_ct : bool
        Whether the workspace has a CT: offers "Current CT", which keeps it and imports onto
        it. Structures, plan and dose influence are importable only if a series of the
        catalog has ``matches_ct`` (its grid is that of the CT, see
        :func:`pyRadPlan.app._io.voxelplan_catalog`); otherwise only doses are.
    dose : str, optional
        A dose file (e.g. the ``.dos`` of Load File) to check, added to the table if the
        catalog does not list it. With *has_ct*, the current CT is preselected, no plan is
        imported (the file is only added to the patient), and the file is the only dose
        checked at first.
    prefer_current_ct : bool
        Preselect the current CT if a series of the catalog matches it (Load File of a
        ``.pln``). An explicit *series* (a ``.hed``) is preselected otherwise.
    """

    def __init__(
        self,
        importer: Any,
        parent: Optional[QWidget] = None,
        catalog: Optional[dict] = None,
        patient: Optional[str] = None,
        plan: Optional[str] = None,
        series: Optional[str] = None,
        has_ct: bool = False,
        dose: Optional[str] = None,
        prefer_current_ct: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import Voxelplan / KonRad")
        self.resize(680, 460)
        self._has_ct = has_ct
        self._manual: dict[str, dict] = {}
        self._structures_keep: Optional[bool] = None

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

        self._current_ct_hint = QLabel()
        self._current_ct_hint.setWordWrap(True)
        self._form.addRow(self._current_ct_hint)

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

        self._form.addRow("Doses:", self._build_dose_widget())

        self._build_grid_options()

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self._form.addRow(buttons)

        self._previous: dict[QComboBox, int] = {}
        self._patient_combo.currentIndexChanged.connect(lambda _: self._fill_patient(None))
        self._plan_combo.currentIndexChanged.connect(lambda _: self._plan_changed())
        self._mode_combo.currentIndexChanged.connect(lambda _: self._fill_machines())
        self._import_plan.toggled.connect(lambda _: self._update_enabled())
        self._series_combo.currentIndexChanged.connect(lambda _: self._update_enabled())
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
        if has_ct and (dose is not None or (prefer_current_ct and self._matching_series())):
            self._series_combo.setCurrentIndex(self._series_combo.findData(_CURRENT_CT))
            if dose is not None:
                self._plan_combo.setCurrentIndex(self._plan_combo.findData(None))
        if dose is not None:
            self._select_dose(dose, only=True)

    def _build_dose_widget(self) -> QWidget:
        """Return the dose table with the button to add files."""
        self._dose_table = QTableWidget(0, 3)
        self._dose_table.setHorizontalHeaderLabels(["File", "Plan", "Type"])
        self._dose_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._dose_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._dose_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._dose_table.verticalHeader().setVisible(False)
        self._dose_table.horizontalHeader().setStretchLastSection(True)
        self._dose_table.setColumnWidth(0, 300)
        self._dose_table.setColumnWidth(1, 60)
        self._dose_table.setFixedHeight(
            self._dose_table.horizontalHeader().sizeHint().height()
            + _DOSE_ROWS * self._dose_table.verticalHeader().defaultSectionSize()
            + 2 * self._dose_table.frameWidth()
        )
        self._add_dose_button = QPushButton("Add .dos files…")
        self._add_dose_button.setToolTip(
            "Add dose files of KonRad (.dos, with the header .hed of the same name next to it)"
        )
        self._add_dose_button.clicked.connect(self._add_dose_files)
        doses = QWidget()
        column = QVBoxLayout(doses)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self._dose_table)
        column.addWidget(self._add_dose_button, alignment=Qt.AlignmentFlag.AlignLeft)
        return doses

    # ------------------------------------------------------------------ filling

    def _fill_patient(self, plan: Optional[str]) -> None:
        self._entry = self._patients.get(self._patient_combo.currentData(), {})
        series = self._entry.get("series", [])
        keep_ct = self._keep_ct()
        self._series_combo.blockSignals(True)
        self._series_combo.clear()
        if self._has_ct:
            label = "keep patient" if self._matching_series() else "import doses only"
            self._series_combo.addItem(f"Current CT ({label})", _CURRENT_CT)
        for item in series:
            size = item["size"]
            text = (
                item["series"] if not size else f"{item['series']}  ({'x'.join(map(str, size))})"
            )
            self._series_combo.addItem(text, item["series"])
        if not series:
            self._series_combo.addItem("Cube of the plan", None)
        if keep_ct:
            self._series_combo.setCurrentIndex(0)
        elif self._has_ct:
            self._series_combo.setCurrentIndex(1)
        self._series_combo.blockSignals(False)
        self._series_combo.setEnabled(len(series) > 1 or self._has_ct)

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

        self._structures_keep = None
        self._fill_structures()
        self._fill_files(
            self._constraints_combo,
            [("Auto", "auto")],
            [
                (f"{c['label']}  [{c['origin']}]", c["path"])
                for c in self._entry.get("constraints", [])
            ],
        )
        self._fill_machines()
        self._fill_doses()
        self._plan_changed()

    def _fill_structures(self) -> None:
        """List the structure files; onto the current CT, the first choice keeps its structures."""
        keep = self._keep_ct() and self._import_usable()
        if keep == self._structures_keep:
            return
        self._structures_keep = keep
        leading = [(_KEEP_STRUCTURES, None), ("Auto", "auto")]
        if not keep:
            leading = [("Auto", "auto"), ("None", None)]
        self._fill_files(
            self._structures_combo,
            leading,
            [
                (f"{s['label']}  [{s['origin']}]", s["path"])
                for s in self._entry.get("structures", [])
            ],
        )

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

    def _plan_entry(self) -> Optional[dict]:
        plan = self._plan_combo.currentData()
        return next((p for p in self._entry.get("plans", []) if p["plan"] == plan), None)

    def _plan_changed(self) -> None:
        plan = self._plan_combo.currentData()
        entry = self._plan_entry()
        self._import_plan.setChecked(bool(entry and entry["has_steering"]))
        size = entry["dij_mb"] if entry else 0
        self._import_dij.setText(f"Import dose influence matrix (.dij, ~{size} MB)")
        self._import_dij.setChecked(False)
        for row in range(self._dose_table.rowCount()):
            item = self._dose_table.item(row, 0)
            if item.data(_MANUAL_ROLE):
                continue
            dose = item.data(_ENTRY_ROLE)
            wanted = plan is not None and dose["plan"] == plan and dose["primary"]
            item.setCheckState(Qt.CheckState.Checked if wanted else Qt.CheckState.Unchecked)
        self._update_enabled()

    def _keep_ct(self) -> bool:
        return self._series_combo.currentData() == _CURRENT_CT

    def _matching_series(self) -> Optional[str]:
        """Return the first series of the patient whose grid is that of the current CT."""
        return next(
            (s["series"] for s in self._entry.get("series", []) if s.get("matches_ct")), None
        )

    def _import_usable(self) -> bool:
        """Whether structures, plan and dose influence can be imported with the chosen CT."""
        return not self._keep_ct() or self._matching_series() is not None

    def _update_enabled(self) -> None:
        keep_ct = self._keep_ct()
        usable = self._import_usable()
        self._fill_structures()
        entry = self._plan_entry()
        steering = bool(entry and entry["has_steering"])
        for widget in (self._structures_combo, self._constraints_combo, self._plan_combo):
            widget.setEnabled(usable)
        self._import_plan.setEnabled(steering and usable)
        self._current_ct_hint.setText(
            "The grid of the loaded CT differs from the CT of this folder, so only doses can "
            "be imported onto it."
            if self._entry.get("series")
            else "This folder has no CT image series to compare with the loaded CT, so only "
            "doses can be imported onto it."
        )
        self._form.setRowVisible(self._current_ct_hint, keep_ct and not usable)
        on = self._import_plan.isChecked() and self._import_plan.isEnabled()
        self._import_dij.setEnabled(on and bool(entry and entry["has_dij"]))
        for widget in (self._mode_combo, self._machine_combo, self._tolerance):
            widget.setEnabled(on)
        self._update_adopt()

    def _build_grid_options(self) -> None:
        self._own_grid = QCheckBox("Keep dose on its own grid")
        self._own_grid.setChecked(True)
        self._own_grid.setToolTip(OWN_GRID_HINT)
        self._form.addRow(self._own_grid)

        self._adopt_grid = QCheckBox("Use the grid of the dose for the dose calculation")
        self._adopt_grid.setToolTip(ADOPT_DOSE_GRID_HINT)
        self._adopt_touched = False
        self._adopt_grid.clicked.connect(self._adopt_clicked)
        self._form.addRow(self._adopt_grid)
        self._own_grid.toggled.connect(lambda _: self._update_adopt())
        self._import_dij.toggled.connect(lambda _: self._update_adopt())
        self._dose_table.itemChanged.connect(lambda _: self._update_adopt())

    def _checked_doses(self) -> list[str]:
        return [
            self._dose_table.item(row, 0).data(_PATH_ROLE)
            for row in range(self._dose_table.rowCount())
            if self._dose_table.item(row, 0).checkState() == Qt.CheckState.Checked
        ]

    def _adopt_clicked(self) -> None:
        self._adopt_touched = True

    def _update_adopt(self) -> None:
        """Offer the dose grid for the plan, checked while a plan is imported with a dose.

        The matrix of an imported ``.dij`` is on the CT grid, so it excludes the choice.
        """
        if not hasattr(self, "_adopt_grid"):
            return
        with_dose = bool(self._checked_doses())
        dij = self._import_dij.isEnabled() and self._import_dij.isChecked()
        allowed = with_dose and self._own_grid.isChecked() and not dij
        self._adopt_grid.setEnabled(allowed)
        if not self._adopt_touched:
            plan = self._import_plan.isEnabled() and self._import_plan.isChecked()
            self._adopt_grid.blockSignals(True)
            self._adopt_grid.setChecked(allowed and plan)
            self._adopt_grid.blockSignals(False)

    # ------------------------------------------------------------------ doses

    def _dose_row(self, path: str) -> Optional[int]:
        target = _norm(path)
        for row in range(self._dose_table.rowCount()):
            if _norm(self._dose_table.item(row, 0).data(_PATH_ROLE)) == target:
                return row
        return None

    def _append_dose(self, entry: dict, checked: bool, manual: bool) -> None:
        file_item = QTableWidgetItem(entry["label"])
        file_item.setFlags(
            Qt.ItemFlag.ItemIsEnabled
            | Qt.ItemFlag.ItemIsSelectable
            | Qt.ItemFlag.ItemIsUserCheckable
        )
        file_item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        file_item.setData(_PATH_ROLE, entry["path"])
        file_item.setData(_ENTRY_ROLE, entry)
        file_item.setData(_MANUAL_ROLE, manual)
        file_item.setToolTip(f"{entry['path']}\nImported as the result '{entry['name']}'")
        row = self._dose_table.rowCount()
        self._dose_table.insertRow(row)
        self._dose_table.setItem(row, 0, file_item)
        for column, text in ((1, entry["plan"] or "—"), (2, _DOSE_TYPES[entry["kind"]])):
            cell = QTableWidgetItem(text)
            cell.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            self._dose_table.setItem(row, column, cell)

    def _fill_doses(self) -> None:
        """List the doses of the patient, followed by the doses added by hand."""
        was_checked = {
            _norm(item.data(_PATH_ROLE)): item.checkState() == Qt.CheckState.Checked
            for item in (
                self._dose_table.item(row, 0) for row in range(self._dose_table.rowCount())
            )
        }
        self._dose_table.setRowCount(0)
        for entry in self._entry.get("doses", []):
            self._append_dose(entry, False, False)
        for key, entry in self._manual.items():
            if self._dose_row(entry["path"]) is None:
                self._append_dose(entry, was_checked.get(key, True), True)

    def _add_dose_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add KonRad dose files", "", "KonRad dose (*.dos *.DOS)"
        )
        for path in paths:
            self._select_dose(path)

    def _select_dose(self, path: str, only: bool = False) -> None:
        """Check the dose *path*, adding it to the table if needed; with *only*, no other."""
        row = self._dose_row(path)
        if row is None:
            try:
                entry = voxelplan_dose_entry(path)
            except ValueError as exc:
                QMessageBox.warning(self, "Import Voxelplan", str(exc))
                return
            self._manual[_norm(path)] = entry
            self._append_dose(entry, True, True)
            row = self._dose_table.rowCount() - 1
        if only:
            for other in range(self._dose_table.rowCount()):
                self._dose_table.item(other, 0).setCheckState(Qt.CheckState.Unchecked)
        self._dose_table.item(row, 0).setCheckState(Qt.CheckState.Checked)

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
            or the path of a ``.mat``), ``energy_tolerance``, ``load_dij``, ``doses`` (the
            paths of the checked doses, in the order of the table) and ``keep_ct`` (import onto
            the CT of the workspace), ``own_grid`` (keep the doses on their own grid, else
            resample them onto the CT grid) and ``adopt_dose_grid`` (the plan takes the grid of
            the first dose as its dose grid; checked as long as the user has not touched it
            while a plan is imported with a dose). With ``keep_ct``, ``series`` is the first series that
            matches the CT and ``structures`` is ``None`` (keep those of the workspace) unless
            a file is chosen; if no series matches, only the doses are imported: ``series``,
            ``plan`` and ``structures`` are ``None``.
        """
        keep_ct = self._keep_ct()
        usable = self._import_usable()
        plan = self._plan_combo.currentData() if usable else None
        load_plan = plan is not None and self._import_plan.isChecked()
        return {
            "patient": self._patient_combo.currentData(),
            "series": self._matching_series() if keep_ct else self._series_combo.currentData(),
            "plan": plan,
            "structures": self._structures_combo.currentData() if usable else None,
            "constraints": self._constraints_combo.currentData(),
            "load_plan": load_plan,
            "radiation_mode": self._mode_combo.currentData(),
            "machine": self._machine_combo.currentData(),
            "energy_tolerance": self._tolerance.value(),
            "load_dij": load_plan
            and self._import_dij.isEnabled()
            and self._import_dij.isChecked(),
            "doses": [
                self._dose_table.item(row, 0).data(_PATH_ROLE)
                for row in range(self._dose_table.rowCount())
                if self._dose_table.item(row, 0).checkState() == Qt.CheckState.Checked
            ],
            "keep_ct": keep_ct,
            "own_grid": self._own_grid.isChecked(),
            "adopt_dose_grid": self._adopt_grid.isEnabled() and self._adopt_grid.isChecked(),
        }


def _norm(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))
