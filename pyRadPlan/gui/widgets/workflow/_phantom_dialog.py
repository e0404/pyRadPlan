"""Dialog to choose one of the provided phantoms (the workflow's Load Phantom…).

The phantoms are those of :func:`pyRadPlan.io.list_phantoms` (shipped ones first, then the
user's and the shared ones). Each is listed with where it comes from: ``local`` for a file on
this computer, ``download`` for one that must be fetched first (none yet).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal, Optional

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

from pyRadPlan.io import list_phantoms

PhantomLocation = Literal["local", "download"]


@dataclass(frozen=True)
class PhantomChoice:
    """A phantom offered by :class:`PhantomDialog`."""

    name: str
    location: PhantomLocation
    tooltip: str

    @property
    def label(self) -> str:
        """Entry of the dropdown, e.g. ``"TG119 (local)"``."""
        return f"{self.name} ({self.location})"


def phantom_choices() -> list[PhantomChoice]:
    """Return the phantoms to offer, in the order of :func:`pyRadPlan.io.list_phantoms`."""
    choices = []
    for entry in list_phantoms():
        tooltip = "Shipped with pyRadPlan" if entry.source == "bundled" else str(entry.path)
        choices.append(PhantomChoice(os.path.splitext(entry.name)[0], "local", tooltip))
    return choices


class PhantomDialog(QDialog):
    """Choose a provided phantom to load."""

    def __init__(
        self, choices: Optional[list[PhantomChoice]] = None, parent: Optional[QWidget] = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Load Phantom")
        self._choices = phantom_choices() if choices is None else choices

        root = QVBoxLayout(self)
        intro = QLabel(
            "Load one of the phantoms provided with pyRadPlan or in your phantom folder. "
            "The current patient is replaced."
        )
        intro.setWordWrap(True)
        root.addWidget(intro)

        form = QFormLayout()
        self._combo = QComboBox()
        for index, choice in enumerate(self._choices):
            self._combo.addItem(choice.label, choice.name)
            self._combo.setItemData(index, choice.tooltip, Qt.ItemDataRole.ToolTipRole)
        self._combo.setEnabled(bool(self._choices))
        form.addRow("Phantom:", self._combo)
        root.addLayout(form)

        if not self._choices:
            root.addWidget(QLabel("No phantoms are available."))

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Load")
        buttons.button(QDialogButtonBox.Ok).setEnabled(bool(self._choices))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def phantom(self) -> Optional[str]:
        """Name of the chosen phantom, ``None`` if there is none."""
        return self._combo.currentData() if self._choices else None
