"""Export dialogs: choose the export kind, then the parts and options of that kind.

Both are built from :func:`pyRadPlan.app._export.export_options`, the description the web
frontend renders too: a part or choice that cannot be exported is shown disabled with the
reason as its tooltip.
"""

from __future__ import annotations

from typing import Any, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from pyRadPlan.app._export import selection_defaults


class ExportKindDialog(QDialog):
    """Ask what to export: DICOM, binary images or a workspace (the workflow's Export…)."""

    def __init__(self, kinds: list[dict], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export")
        self._group = QButtonGroup(self)
        root = QVBoxLayout(self)
        root.addWidget(QLabel("What do you want to export?"))
        for index, spec in enumerate(kinds):
            button = QRadioButton(spec["label"])
            tip = spec["description"]
            if not spec["available"]:
                button.setEnabled(False)
                tip = f"{tip}\n\nNot available: {spec['reason']}"
            button.setToolTip(tip)
            button.setProperty("kind", spec["kind"])
            self._group.addButton(button, index)
            root.addWidget(button)
            hint = QLabel(spec["description"] if spec["available"] else spec["reason"])
            hint.setEnabled(spec["available"])
            hint.setWordWrap(True)
            hint.setIndent(22)
            root.addWidget(hint)
        first = next((b for b in self._group.buttons() if b.isEnabled()), None)
        if first is not None:
            first.setChecked(True)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Next…")
        buttons.button(QDialogButtonBox.Ok).setEnabled(first is not None)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def kind(self) -> Optional[str]:
        """Return the chosen kind, ``None`` if none is available."""
        button = self._group.checkedButton()
        return None if button is None else button.property("kind")


class ExportDialog(QDialog):
    """Choose the parts, doses and options of one export kind.

    Parameters
    ----------
    spec:
        The entry of the kind in :func:`~pyRadPlan.app._export.export_options`.
    """

    def __init__(self, spec: dict, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._spec = spec
        self.setWindowTitle(f"Export {spec['label']}")
        defaults = selection_defaults(spec)
        root = QVBoxLayout(self)

        parts_box = QGroupBox("Export")
        parts_layout = QVBoxLayout(parts_box)
        self._parts: dict[str, QCheckBox] = {}
        self._doses: dict[str, QCheckBox] = {}
        self._options: dict[str, Any] = {}
        for part in spec["parts"]:
            checkbox = QCheckBox(part["label"])
            checkbox.setChecked(part["id"] in defaults["parts"])
            if not part["available"]:
                checkbox.setEnabled(False)
                checkbox.setToolTip(f"Not available: {part['reason']}")
            elif part["locked"]:
                checkbox.setEnabled(False)
                checkbox.setToolTip("Always part of this export")
            self._parts[part["id"]] = checkbox
            parts_layout.addWidget(checkbox)
            if part["id"] == "doses" and spec["doses"]:
                for dose in spec["doses"]:
                    dose_box = QCheckBox(dose["label"])
                    dose_box.setChecked(dose["key"] in defaults["doses"])
                    dose_box.setToolTip(dose["key"])
                    dose_box.setStyleSheet("margin-left: 20px;")
                    self._doses[dose["key"]] = dose_box
                    parts_layout.addWidget(dose_box)
                checkbox.toggled.connect(self._sync_doses)
        root.addWidget(parts_box)
        self._sync_doses()

        if spec["options"]:
            options_box = QGroupBox("Options")
            form = QFormLayout(options_box)
            for option in spec["options"]:
                if option["type"] == "bool":
                    widget = QCheckBox(option["label"])
                    widget.setChecked(bool(option["value"]))
                    widget.setToolTip(option.get("tooltip", ""))
                    form.addRow(widget)
                else:
                    widget = QComboBox()
                    for choice in option["choices"]:
                        widget.addItem(choice["label"], choice["value"])
                        index = widget.count() - 1
                        if not choice["available"]:
                            widget.model().item(index).setEnabled(False)
                            widget.setItemData(
                                index, f"Not available: {choice['reason']}", Qt.ToolTipRole
                            )
                    widget.setCurrentIndex(max(0, widget.findData(option["value"])))
                    form.addRow(f"{option['label']}:", widget)
                self._options[option["id"]] = widget
            root.addWidget(options_box)
            self._sync_doses()

        self._status = QLabel("")
        self._status.setStyleSheet("color: #c0392b;")
        root.addWidget(self._status)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Export…")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _sync_doses(self) -> None:
        enabled = "doses" in self._parts and self._parts["doses"].isChecked()
        for checkbox in self._doses.values():
            checkbox.setEnabled(enabled)
        # The grid of the doses matters only with doses.
        grid = self._options.get("dose_grid")
        if grid is not None:
            grid.setEnabled(enabled)

    def selection(self) -> dict[str, Any]:
        """Return the selection for :func:`~pyRadPlan.app._export.prepare_export_path`."""
        parts = [part_id for part_id, box in self._parts.items() if box.isChecked()]
        options = {
            option_id: widget.isChecked()
            if isinstance(widget, QCheckBox)
            else widget.currentData()
            for option_id, widget in self._options.items()
        }
        selection: dict[str, Any] = {
            "kind": self._spec["kind"],
            "parts": parts,
            "options": options,
        }
        if self._doses:
            selection["doses"] = [key for key, box in self._doses.items() if box.isChecked()]
        return selection

    def accept(self) -> None:  # noqa: D102 (Qt override)
        selection = self.selection()
        parts = list(selection["parts"])
        if "doses" in parts and not selection.get("doses"):
            parts.remove("doses")
        if not parts:
            self._status.setText("Select at least one part to export.")
            return
        super().accept()
