"""Dialog to import from a DICOM folder: pick a CT series, structure set and dose.

Enumeration (a header read per file) is done by the :class:`DicomImporter`; the
caller normally does it in a worker thread and hands the result in as *catalog*,
so a large folder does not freeze the GUI while it is scanned.  The actual pixel
loading also runs in the caller's worker thread, using the selectors returned by
:meth:`DicomImportDialog.selection`.
"""

from __future__ import annotations

import os
from typing import Optional

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QWidget,
)

from pyRadPlan.app._io import ADOPT_DOSE_GRID_HINT, OWN_GRID_HINT
from pyRadPlan.app._io import dicom_catalog as scan_folder


class DicomImportDialog(QDialog):
    """Choose which CT series, structure set and dose to import from a DICOM folder.

    Parameters
    ----------
    importer : DicomImporter
        The importer bound to the folder. Only used to enumerate the contents
        when no *catalog* is given.
    parent : QWidget, optional
        The parent widget.
    catalog : dict, optional
        A previously enumerated folder content with the keys ``series``,
        ``structs`` and ``doses`` (see :meth:`DicomImporter.list_ct_series` and
        friends). Pass the result of a background scan here to keep the dialog
        construction instant.
    """

    def __init__(
        self,
        importer,
        parent: Optional[QWidget] = None,
        catalog: Optional[dict] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import DICOM")
        self.resize(520, 200)

        if catalog is None:
            catalog = scan_folder(importer)
        self._series = catalog["series"]
        self._structs = catalog["structs"]
        self._doses = catalog["doses"]

        form = QFormLayout(self)

        # CT series (required).
        self._ct_combo = QComboBox()
        for s in self._series:
            desc = s["description"] or s["series_uid"][:12]
            self._ct_combo.addItem(f"{desc}  ({s['num_slices']} slices)", s["series_uid"])
        form.addRow("CT series:", self._ct_combo)

        # Structure set (optional).
        self._struct_combo = QComboBox()
        self._struct_combo.addItem("None", None)
        for st in self._structs:
            n = len(st["structure_names"])
            self._struct_combo.addItem(
                f"{st['label']}  [{st['modality']}, {n} structures]", st["path"]
            )
        if self._structs:
            self._struct_combo.setCurrentIndex(1)  # default to the first real set
        form.addRow("Structure set:", self._struct_combo)

        # Dose (optional). "Auto" defers to the importer's plan-physical selection.
        self._dose_combo = QComboBox()
        self._dose_combo.addItem("None", _NO_DOSE)
        if self._doses:
            self._dose_combo.addItem("Auto (plan physical dose)", _AUTO_DOSE)
            for d in self._doses:
                label = d["description"] or os.path.basename(d["path"])
                self._dose_combo.addItem(f"{label}  [{d['summation']}]", d["path"])
            self._dose_combo.setCurrentIndex(1)  # default to Auto
        form.addRow("Dose:", self._dose_combo)

        self._own_grid = QCheckBox("Keep dose on its own grid")
        self._own_grid.setChecked(True)
        self._own_grid.setToolTip(OWN_GRID_HINT)
        form.addRow(self._own_grid)

        self._adopt_grid = QCheckBox("Use the grid of the dose for the dose calculation")
        self._adopt_grid.setToolTip(ADOPT_DOSE_GRID_HINT)
        form.addRow(self._adopt_grid)
        self._dose_combo.currentIndexChanged.connect(lambda _: self._update_enabled())
        self._own_grid.toggled.connect(lambda _: self._update_enabled())
        self._update_enabled()

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _update_enabled(self) -> None:
        has_dose = self._dose_combo.currentData() != _NO_DOSE
        self._own_grid.setEnabled(has_dose)
        self._adopt_grid.setEnabled(has_dose and self._own_grid.isChecked())

    def selection(self) -> dict:
        """Return the chosen selectors.

        Returns
        -------
        dict
            ``series_uid`` (``None`` lets the importer choose), ``struct_file``
            (``None`` skips structures), ``load_dose`` (whether to load a dose at
            all), ``dose_file`` (an explicit path, or ``None`` to let
            :meth:`DicomImporter.load_dose` auto-select the plan physical dose),
            ``own_grid`` (keep the dose on its own grid instead of resampling it onto the CT)
            and ``adopt_dose_grid`` (the plan takes the grid of the dose as its dose grid).
        """
        dose_data = self._dose_combo.currentData()
        load_dose = dose_data != _NO_DOSE
        dose_file = None if dose_data in (_NO_DOSE, _AUTO_DOSE) else dose_data

        return {
            "series_uid": self._ct_combo.currentData(),
            "struct_file": self._struct_combo.currentData(),
            "load_dose": load_dose,
            "dose_file": dose_file,
            "own_grid": self._own_grid.isChecked(),
            "adopt_dose_grid": load_dose
            and self._own_grid.isChecked()
            and self._adopt_grid.isChecked(),
        }


#: Sentinels distinguishing "no dose" from "auto-select a dose" in the combo data.
_NO_DOSE = "__none__"
_AUTO_DOSE = "__auto__"
