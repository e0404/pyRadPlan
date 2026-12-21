"""Visualization settings widget."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
    QDialog,
    QLineEdit,
    QDialogButtonBox,
)

from .._base import parse_number_list
from .._quantity_selector import QuantitySelector

#: Tooltip of the beam overlay toggle while beam angles are available.
_BEAMS_TOOLTIP = (
    "Draw each beam as a line running from its source towards the isocenter,\n"
    "projected onto the displayed plane.\n"
    "A beam leaving the plane is drawn as a wedge: its source end is wider when\n"
    "the source lies in front of the plane and narrower when it lies behind it,\n"
    "and its label is marked ⊙ (coming out of the screen) or ⊗ (going into it).\n"
    "A beam along the viewing direction gets that mark at the isocenter.\n"
    "Drag a beam's source marker along its dashed orbit to change its gantry angle."
)

#: Tooltip of the dose grid voxel toggle while the displayed quantity is stored on another grid
#: than the CT.
_DOSE_GRID_TOOLTIP = (
    "Show the stored values of the displayed quantity as blocks of its own (dose grid)\n"
    "voxels, taken from the nearest one, instead of interpolating them onto the CT grid.\n"
    "Isolines, structures and the cursor stay on the voxels of the CT."
)


class VisualizationWidget(QWidget):
    """Widget for visualization settings (overlays, isolines, etc.)."""

    # Signals
    overlay_toggled = Signal(str, bool)  # overlay name, checked
    isolines_toggled = Signal(bool)
    isocenter_toggled = Signal(bool)
    beams_toggled = Signal(bool)
    orientation_toggled = Signal(bool)
    dose_grid_toggled = Signal(bool)
    quantity_changed = Signal(str)
    isolines_set = Signal(list)  # list of float levels
    recenter_requested = Signal()
    show_analysis_requested = Signal()
    show_sequence_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        self._build_toggles(layout)
        self._build_quantity_row(layout)
        self._build_buttons(layout)

        layout.addStretch(1)

    def _build_toggles(self, parent_layout: QVBoxLayout) -> None:
        """Create overlay/plot toggles in a compact 2-column grid."""
        self.use_ct_checkbox = QCheckBox("CT")
        self.use_ct_checkbox.setChecked(True)
        self.use_ct_checkbox.stateChanged.connect(
            lambda s: self.overlay_toggled.emit("CT", bool(s))
        )

        self.use_cst_checkbox = QCheckBox("CST")
        self.use_cst_checkbox.setChecked(True)
        self.use_cst_checkbox.stateChanged.connect(
            lambda s: self.overlay_toggled.emit("CST", bool(s))
        )

        self.use_quantity_checkbox = QCheckBox("Quantity")
        self.use_quantity_checkbox.setChecked(True)
        self.use_quantity_checkbox.stateChanged.connect(
            lambda s: self.overlay_toggled.emit("quantity", bool(s))
        )

        self.isolines_checkbox = QCheckBox("Isolines")
        self.isolines_checkbox.stateChanged.connect(lambda s: self.isolines_toggled.emit(bool(s)))

        self.isocenter_checkbox = QCheckBox("Isocenter")
        self.isocenter_checkbox.stateChanged.connect(
            lambda s: self.isocenter_toggled.emit(bool(s))
        )

        self.beams_checkbox = QCheckBox("Beams")
        self.beams_checkbox.setEnabled(False)
        self.beams_checkbox.setToolTip("Configure a plan with gantry angles first")
        self.beams_checkbox.stateChanged.connect(lambda s: self.beams_toggled.emit(bool(s)))

        self.orientation_checkbox = QCheckBox("Orientation")
        self.orientation_checkbox.setChecked(True)
        self.orientation_checkbox.setToolTip(
            "Show a small figure of the patient in the corner of the viewer,\n"
            "lying as the patient does in the displayed plane."
        )
        self.orientation_checkbox.stateChanged.connect(
            lambda s: self.orientation_toggled.emit(bool(s))
        )

        self.dose_grid_checkbox = QCheckBox("Dose grid voxels")
        self.dose_grid_checkbox.setEnabled(False)
        self.dose_grid_checkbox.setToolTip("No result to show")
        self.dose_grid_checkbox.toggled.connect(self.dose_grid_toggled)

        check_grid = QGridLayout()
        check_grid.setContentsMargins(0, 0, 0, 0)
        check_grid.setHorizontalSpacing(8)
        check_grid.setVerticalSpacing(2)
        check_grid.addWidget(self.use_ct_checkbox, 0, 0)
        check_grid.addWidget(self.use_cst_checkbox, 0, 1)
        check_grid.addWidget(self.use_quantity_checkbox, 1, 0)
        check_grid.addWidget(self.isolines_checkbox, 1, 1)
        check_grid.addWidget(self.isocenter_checkbox, 2, 0)
        check_grid.addWidget(self.beams_checkbox, 2, 1)
        check_grid.addWidget(self.orientation_checkbox, 3, 0)
        check_grid.addWidget(self.dose_grid_checkbox, 3, 1)
        parent_layout.addLayout(check_grid)

    def _build_quantity_row(self, parent_layout: QVBoxLayout) -> None:
        """Create the overlay-quantity selector on a single row."""
        quantity_row = QHBoxLayout()
        quantity_row.setContentsMargins(0, 0, 0, 0)
        quantity_row.setSpacing(4)
        quantity_row.addWidget(QLabel("Overlay quantity:"))
        self.quantity_selector = QuantitySelector()
        self.quantity_selector.key_changed.connect(self.quantity_changed)
        quantity_row.addWidget(self.quantity_selector, 1)
        parent_layout.addLayout(quantity_row)

    def _build_buttons(self, parent_layout: QVBoxLayout) -> None:
        """Create the isolines/recenter button row and the DVH button."""
        self.set_isolines_btn = QPushButton("Set isolines")
        self.set_isolines_btn.setToolTip("Set custom isoline levels (e.g. 30 50 95)")
        self.set_isolines_btn.clicked.connect(self._on_set_isolines)

        self.recenter_btn = QPushButton("Recenter")
        self.recenter_btn.setToolTip("Recenter view to isocenter")
        self.recenter_btn.clicked.connect(self.recenter_requested)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(4)
        btn_row.addWidget(self.set_isolines_btn)
        btn_row.addWidget(self.recenter_btn)
        parent_layout.addLayout(btn_row)

        self.dvh_btn = QPushButton("Analyze plan")
        self.dvh_btn.setToolTip("Open the plan analysis: DVHs, quality indicators and gamma index")
        self.dvh_btn.setEnabled(True)
        self.dvh_btn.clicked.connect(self.show_analysis_requested)
        parent_layout.addWidget(self.dvh_btn)

        self.sequence_btn = QPushButton("Show Sequence")
        self.sequence_btn.setToolTip(
            "Show the sequence viewer for the sequenced plan (requires sequencing "
            "to have been run)"
        )
        self.sequence_btn.setEnabled(False)
        self.sequence_btn.clicked.connect(self.show_sequence_requested)
        parent_layout.addWidget(self.sequence_btn)

    def set_sequence_enabled(self, enabled: bool) -> None:
        """Enable/disable the sequence viewer button (whether a sequence is available)."""
        self.sequence_btn.setEnabled(enabled)

    def set_beams_available(self, available: bool) -> None:
        """Enable the beam toggle only while the workspace defines beam angles."""
        self.beams_checkbox.setEnabled(available)
        if not available:
            self.beams_checkbox.setToolTip("Configure a plan with gantry angles first")
        else:
            self.beams_checkbox.setToolTip(_BEAMS_TOOLTIP)

    def set_dose_grid_available(self, available: bool, reason: str = "") -> None:
        """Enable the dose grid voxel toggle while the displayed quantity is on a dose grid.

        *reason* is the tooltip of the disabled toggle. The choice stays checked meanwhile and
        applies again to the next quantity that is stored on a dose grid.
        """
        self.dose_grid_checkbox.setEnabled(available)
        self.dose_grid_checkbox.setToolTip(_DOSE_GRID_TOOLTIP if available else reason)

    def update_quantity_selector(self, quantities: list[str], active: str | None = None) -> None:
        """Update the selectable result keys, grouped by quantity and beam."""
        self.quantity_selector.set_keys(quantities, active)

    def set_scenario_labels(self, labels: list[str] | dict[str, list[str]]) -> None:
        """Label the scenario components of the quantity selector by flat scenario index.

        A mapping gives the labels of each result by its tag.
        """
        self.quantity_selector.set_scenario_labels(labels)

    def _on_set_isolines(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Set isolines")
        layout = QVBoxLayout(dialog)

        layout.addWidget(QLabel("Enter isoline levels (Gy) separated by space:"))

        line_edit = QLineEdit()
        layout.addWidget(line_edit)

        btn_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        reset_btn = btn_box.addButton("Reset", QDialogButtonBox.ResetRole)

        btn_box.accepted.connect(dialog.accept)
        btn_box.rejected.connect(dialog.reject)

        # Handle Reset
        def on_reset():
            self.isolines_set.emit([])  # Emit empty list to reset to defaults
            dialog.reject()

        reset_btn.clicked.connect(on_reset)

        layout.addWidget(btn_box)

        if dialog.exec() == QDialog.Accepted:
            text = line_edit.text()
            if text:
                try:
                    levels = parse_number_list(text)
                    self.isolines_set.emit(levels)
                except ValueError:
                    pass
