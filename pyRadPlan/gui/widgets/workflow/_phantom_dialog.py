"""Dialog to choose one of the curated phantoms (the workflow's Load Example Case…).

The phantoms are those of :func:`pyRadPlan.io.provided_phantoms`: the ones shipped with
pyRadPlan, those of ``settings.provided_phantoms_path``, then the cases of the example datasets
(:mod:`pyRadPlan.datasets`), each under the heading of its group, e.g. its dataset. Each is
listed with where it comes from: ``local`` for a file on this computer, ``download`` and its size
for one that must be fetched first. License and citation of the chosen one are shown below.
"""

from __future__ import annotations

from html import escape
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

from pyRadPlan.app._datasets import hidden_cases_note
from pyRadPlan.io import ProvidedPhantom, provided_phantoms


def phantom_label(phantom: ProvidedPhantom) -> str:
    """Entry of the dropdown, e.g. ``"TG119 (local)"`` or ``"LIVER (download, 66 MB)"``."""
    size = "" if phantom.size is None else f", {phantom.size / 1e6:.0f} MB"
    return f"{phantom.label} ({phantom.location}{size})"


def phantom_tooltip(phantom: ProvidedPhantom) -> str:
    """Tooltip of a dropdown entry: where the phantom comes from."""
    return "Shipped with pyRadPlan" if phantom.source == "bundled" else str(phantom.path)


def phantom_details(phantom: ProvidedPhantom) -> str:
    """Rich text on the chosen phantom: what it is, its license, what to cite, its web page."""
    lines = [
        escape(phantom.description),
        phantom.license and f"License: {escape(phantom.license)}",
        phantom.citation and f"Please cite: {escape(phantom.citation)}",
    ]
    if phantom.homepage.startswith("https://"):
        address = escape(phantom.homepage, quote=True)
        lines.append(f'<a href="{address}">{address}</a>')
    return "<br>".join(line for line in lines if line)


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
        self._fill_combo()
        self._combo.setEnabled(bool(self._phantoms))
        form.addRow("Phantom:", self._combo)
        root.addLayout(form)

        self._details = QLabel()
        self._details.setTextFormat(Qt.TextFormat.RichText)
        self._details.setWordWrap(True)
        self._details.setOpenExternalLinks(True)
        self._details.setMinimumWidth(420)
        root.addWidget(self._details)
        self._combo.currentIndexChanged.connect(self._show_details)
        self._show_details()

        if not self._phantoms:
            root.addWidget(QLabel("No example cases are available."))

        if note := hidden_cases_note():
            label = QLabel(note)
            label.setWordWrap(True)
            label.setObjectName("hidden_cases_note")
            root.addWidget(label)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Load")
        buttons.button(QDialogButtonBox.Ok).setEnabled(bool(self._phantoms))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _fill_combo(self) -> None:
        """List the phantoms, with a heading per group if there are several."""
        groups: dict[str, list[ProvidedPhantom]] = {}
        for phantom in self._phantoms:
            groups.setdefault(phantom.group, []).append(phantom)
        for group, phantoms in groups.items():
            if group and len(groups) > 1:
                self._combo.addItem(group)
                heading = self._combo.model().item(self._combo.count() - 1)
                heading.setFlags(Qt.ItemFlag.NoItemFlags)
                font = heading.font()
                font.setBold(True)
                heading.setFont(font)
            for phantom in phantoms:
                self._combo.addItem(phantom_label(phantom), phantom.name)
                self._combo.setItemData(
                    self._combo.count() - 1, phantom_tooltip(phantom), Qt.ItemDataRole.ToolTipRole
                )
        if self._phantoms:
            self._combo.setCurrentIndex(self._combo.findData(self._phantoms[0].name))

    def _show_details(self) -> None:
        name = self.phantom()
        chosen = next((p for p in self._phantoms if p.name == name), None)
        text = phantom_details(chosen) if chosen is not None else ""
        self._details.setText(text)
        self._details.setVisible(bool(text))

    def phantom(self) -> Optional[str]:
        """Name of the chosen phantom, ``None`` if there is none."""
        return self._combo.currentData() if self._phantoms else None
