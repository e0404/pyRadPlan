"""DVH bands tab of the analysis window (results of a probabilistic analysis)."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Optional

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ._dvh import DVHPlotWidget

if TYPE_CHECKING:
    from pyRadPlan.analysis import DVHBandCollection

#: Text of the tab while no quantity has DVH bands.
EMPTY_TEXT = (
    "No probabilistic analysis of the shown results yet.\n\n"
    'Run "Probabilistic analysis…" next to "Analyze plan" to compute the dose in '
    "sampled error scenarios; its DVH bands are shown here."
)


#: Confidence levels of the band entries without an analysis (matRad's: P1-P99 to P25-P75).
DEFAULT_LEVELS = (0.98, 0.9, 0.75, 0.5)

_LEVEL_TOOLTIP = (
    "Central band between two percentiles of the scenario DVHs, e.g. 90 % between the "
    "5th and the 95th percentile"
)


def _swatch(color: tuple[int, int, int]) -> QIcon:
    pixmap = QPixmap(12, 12)
    pixmap.fill(QColor(*color))
    return QIcon(pixmap)


class DVHBandsWidget(QWidget):
    """DVH bands of the quantities a probabilistic analysis was run for.

    Per checked structure the nominal DVH (solid), the confidence bands between symmetric
    percentiles (filled, widest first) and the mean DVH (dotted) of the sampled scenarios.
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._bands: dict[str, DVHBandCollection] = {}
        self._voi_colors: dict[str, tuple[int, int, int]] = {}
        self._units: dict[str, str] = {}
        self._labels: dict[str, str] = {}
        self._initial_vois: list[str] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        self._stack = QStackedWidget()
        layout.addWidget(self._stack)

        self.empty_label = QLabel(EMPTY_TEXT)
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setWordWrap(True)
        self._stack.addWidget(self.empty_label)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)

        row = QHBoxLayout()
        row.addWidget(QLabel("Quantity:"))
        self.quantity_combo = QComboBox()
        self.quantity_combo.currentIndexChanged.connect(self._on_quantity_changed)
        row.addWidget(self.quantity_combo, 1)
        btn_all = QPushButton("All")
        btn_all.clicked.connect(lambda: self._check_all(True))
        btn_none = QPushButton("None")
        btn_none.clicked.connect(lambda: self._check_all(False))
        row.addWidget(btn_all)
        row.addWidget(btn_none)
        content_layout.addLayout(row)

        self.structure_list = QListWidget()
        self.structure_list.setFlow(QListView.Flow.LeftToRight)
        self.structure_list.setWrapping(True)
        self.structure_list.setMaximumHeight(70)
        self.structure_list.itemChanged.connect(self._replot)
        content_layout.addWidget(self.structure_list)

        # One entry per band: tick to shade it, its confidence level next to the box.
        levels_row = QHBoxLayout()
        levels_row.addWidget(QLabel("Confidence bands:"))
        #: (checkbox, level box in %) per band entry.
        self.level_entries: list[tuple[QCheckBox, QDoubleSpinBox]] = []
        for level in DEFAULT_LEVELS:
            checkbox = QCheckBox()
            checkbox.setChecked(True)
            checkbox.setToolTip("Shade this band")
            checkbox.toggled.connect(partial(self._on_entry_changed, len(self.level_entries)))
            spin = QDoubleSpinBox()
            spin.setRange(1.0, 99.9)
            spin.setDecimals(1)
            spin.setSingleStep(1.0)
            spin.setSuffix(" %")
            spin.setValue(100 * level)
            spin.setToolTip(_LEVEL_TOOLTIP)
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(partial(self._on_entry_changed, len(self.level_entries)))
            levels_row.addSpacing(8)
            levels_row.addWidget(checkbox)
            levels_row.addWidget(spin)
            self.level_entries.append((checkbox, spin))
        levels_row.addStretch(1)
        content_layout.addLayout(levels_row)

        self.dvh_widget = DVHPlotWidget()
        content_layout.addWidget(self.dvh_widget, 1)
        self._stack.addWidget(content)

    def set_data(  # noqa: PLR0913
        self,
        bands: Optional[dict[str, DVHBandCollection]],
        voi_colors: Optional[dict[str, tuple[int, int, int]]] = None,
        units: Optional[dict[str, str]] = None,
        labels: Optional[dict[str, str]] = None,
        initial_quantity: str = "",
        initial_vois: Optional[list[str]] = None,
    ) -> None:
        """Show the DVH bands by quantity key; *units* / *labels* name the keys' axes.

        The quantity selector opens on *initial_quantity* if it has bands, and the
        structures in *initial_vois* are checked (all, if none of them has a band).
        """
        self._bands = dict(bands) if bands else {}
        self._voi_colors = dict(voi_colors) if voi_colors else {}
        self._units = dict(units) if units else {}
        self._labels = dict(labels) if labels else {}
        self._initial_vois = list(initial_vois or [])
        self._stack.setCurrentIndex(1 if self._bands else 0)

        self.quantity_combo.blockSignals(True)
        self.quantity_combo.clear()
        for key in self._bands:
            self.quantity_combo.addItem(self._labels.get(key) or key, key)
        index = self.quantity_combo.findData(initial_quantity)
        self.quantity_combo.setCurrentIndex(max(index, 0))
        self.quantity_combo.blockSignals(False)
        self._reset_levels()
        self._on_quantity_changed()

    @property
    def has_bands(self) -> bool:
        """Whether any quantity has DVH bands."""
        return bool(self._bands)

    def current_quantity(self) -> str:
        """Key of the shown quantity (``""`` without bands)."""
        return self.quantity_combo.currentData() or ""

    def checked_structures(self) -> list[str]:
        """Names of the checked structures, in list order."""
        items = (self.structure_list.item(i) for i in range(self.structure_list.count()))
        return [item.text() for item in items if item.checkState() == Qt.CheckState.Checked]

    def _on_quantity_changed(self, *_: object) -> None:
        collection = self._bands.get(self.current_quantity())
        previous = set(self.checked_structures()) or set(self._initial_vois)
        names = list(collection.names) if collection is not None else []
        checked = previous & set(names) or set(names)
        self.structure_list.blockSignals(True)
        self.structure_list.clear()
        for name in names:
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                Qt.CheckState.Checked if name in checked else Qt.CheckState.Unchecked
            )
            if name in self._voi_colors:
                item.setIcon(_swatch(self._voi_colors[name]))
            self.structure_list.addItem(item)
        self.structure_list.blockSignals(False)
        self._replot()

    def levels(self) -> list[float]:
        """Confidence levels in (0, 1) of the ticked band entries, widest first."""
        values = {
            round(spin.value() / 100.0, 6) for box, spin in self.level_entries if box.isChecked()
        }
        return sorted(values, reverse=True)

    def set_levels(self, levels: list[float]) -> None:
        """Fill the band entries with *levels* in (0, 1), ticked if the scenarios cover them.

        Further entries are unticked.
        """
        self._fill_entries(levels)
        self._replot()

    def _reset_levels(self) -> None:
        """Start the band entries at the analysis' own levels, the covered ones ticked."""
        collection = self._bands.get(self.current_quantity())
        own = []
        if collection and collection.names:
            own = collection[collection.names[0]].confidence_levels()
        self._fill_entries(own or list(DEFAULT_LEVELS))

    def _fill_entries(self, levels: list[float]) -> None:
        levels = sorted(levels, reverse=True)[: len(self.level_entries)]
        for i, (box, spin) in enumerate(self.level_entries):
            box.blockSignals(True)
            spin.blockSignals(True)
            if i < len(levels):
                spin.setValue(100 * levels[i])
            box.setChecked(i < len(levels) and self._covered(levels[i]))
            box.blockSignals(False)
            spin.blockSignals(False)

    def _first_band(self) -> object:
        collection = self._bands.get(self.current_quantity())
        if not collection or not collection.names:
            return None
        return collection[collection.names[0]]

    def _covered(self, level: float) -> bool:
        """Whether the scenarios of the shown quantity cover the band at *level*."""
        band = self._first_band()
        if band is None:
            return True
        try:
            lower, upper = band.confidence_band(level)
        except KeyError:
            return False
        return not (np.all(np.isnan(lower)) or np.all(np.isnan(upper)))

    def _uncovered_reason(self, level: float) -> str:
        band = self._first_band()
        scenarios = getattr(band, "scenario_dvhs", None)
        if scenarios is None:
            return (
                f"The {100 * level:g} % band is not available: the analysis did not keep "
                "the scenario DVHs, only its own levels."
            )
        needed = int(np.ceil(1.0 / (1.0 - level) - 1e-9))
        return (
            f"The {len(scenarios)} scenarios do not cover the {100 * level:g} % band: it "
            f"needs at least {needed} equally weighted scenarios."
        )

    def _on_entry_changed(self, index: int, *_: object) -> None:
        box, spin = self.level_entries[index]
        level = round(spin.value() / 100.0, 6)
        if box.isChecked() and not self._covered(level):
            self._warn_uncovered(
                self._uncovered_reason(level)
                + "\n\nRun the probabilistic analysis with more samples to show it."
            )
            box.blockSignals(True)
            box.setChecked(False)
            box.blockSignals(False)
        self._replot()

    def _warn_uncovered(self, text: str) -> None:
        QMessageBox.warning(self, "Confidence band not available", text)

    def _check_all(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        self.structure_list.blockSignals(True)
        for i in range(self.structure_list.count()):
            self.structure_list.item(i).setCheckState(state)
        self.structure_list.blockSignals(False)
        self._replot()

    def _replot(self, *_: object) -> None:
        key = self.current_quantity()
        collection = self._bands.get(key)
        bands = [collection[n] for n in self.checked_structures()] if collection else []
        levels = self.levels()
        self.dvh_widget.plot_bands(
            bands,
            voi_colors=self._voi_colors,
            overlay_unit=self._units.get(key, ""),
            overlay_label=self._labels.get(key, ""),
            levels=levels,
        )
        self._mark_uncovered()

    def _mark_uncovered(self) -> None:
        """Say in its tooltip why an entry's level cannot be shown: too few scenarios."""
        for _, spin in self.level_entries:
            level = round(spin.value() / 100.0, 6)
            if self._covered(level):
                spin.setToolTip(_LEVEL_TOOLTIP)
            else:
                spin.setToolTip(self._uncovered_reason(level))
