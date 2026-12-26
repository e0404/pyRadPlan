"""Dialog to choose one of the curated phantoms (the workflow's Load Example Case…).

The phantoms are those of :func:`pyRadPlan.io.provided_phantoms`: the ones shipped with
pyRadPlan, then those of ``settings.provided_phantoms_path``. Each is listed with where it
comes from: ``local`` for a file on this computer, ``download`` for one that must be fetched
first (none yet).
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from pyRadPlan.io import ProvidedPhantom, provided_phantoms


def phantom_label(phantom: ProvidedPhantom) -> str:
    """Entry of the dropdown, e.g. ``"TG119 (local)"``."""
    return f"{phantom.name} ({phantom.location})"


def phantom_tooltip(phantom: ProvidedPhantom) -> str:
    """Tooltip of a dropdown entry: where the phantom comes from."""
    return "Shipped with pyRadPlan" if phantom.source == "bundled" else str(phantom.path)


class PhantomDialog(QDialog):
    """Choose a curated phantom to load."""

    def __init__(
        self, phantoms: Optional[list[ProvidedPhantom]] = None, parent: Optional[QWidget] = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Load Example Case")
        self._phantoms = provided_phantoms() if phantoms is None else phantoms

        root = QVBoxLayout(self)
        intro = QLabel("Load one of the example cases provided with pyRadPlan.")
        intro.setWordWrap(True)
        root.addWidget(intro)

        form = QFormLayout()
        self._combo = QComboBox()
        for index, phantom in enumerate(self._phantoms):
            self._combo.addItem(phantom_label(phantom), phantom.name)
            self._combo.setItemData(index, phantom_tooltip(phantom), Qt.ItemDataRole.ToolTipRole)
        self._combo.setEnabled(bool(self._phantoms))
        form.addRow("Phantom:", self._combo)
        root.addLayout(form)

        if not self._phantoms:
            root.addWidget(QLabel("No example cases are available."))

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Load")
        buttons.button(QDialogButtonBox.Ok).setEnabled(bool(self._phantoms))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def phantom(self) -> Optional[str]:
        """Name of the chosen phantom, ``None`` if there is none."""
        return self._combo.currentData() if self._phantoms else None
