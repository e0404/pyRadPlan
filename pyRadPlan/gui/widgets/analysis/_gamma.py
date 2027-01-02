"""Gamma analysis widget: criteria, gamma map, histogram and pass rates."""

from __future__ import annotations

import collections.abc
import dataclasses
import logging
import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QThread, Qt, Slot
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pyRadPlan.analysis._gamma import (
    DEFAULT_DOSE_DIFF,
    DEFAULT_DTA,
    DEFAULT_INTERP_FRACTION,
    DEFAULT_THRESHOLD,
    GammaResult,
    gamma_index,
)
from pyRadPlan.app._analysis import (
    GAMMA_ALL_REGION,
    gamma_histogram,
    gamma_histogram_edges,
    gamma_region_stats,
)
from pyRadPlan.core import ComputeCancelledError, ComputeControl
from pyRadPlan.core.xp_utils import to_numpy
from pyRadPlan.gui.widgets._base import Worker, set_field_modified
from pyRadPlan.gui.widgets._plot_theme import apply_pyqtgraph_colors, plot_colors
from pyRadPlan.gui.widgets._quantity_selector import QuantitySelector
from pyRadPlan.gui.widgets.result._display_arrays import DisplayArrays
from pyRadPlan.gui.widgets.result.quantity_widget import QuantityWidget

logger = logging.getLogger(__name__)

_NONE_LABEL = "— None —"
_ALL_REGION = GAMMA_ALL_REGION
#: Axis order of the arrays shown by :class:`QuantityWidget`.
_VIEWER_AXES = "zxy"
#: Axis order the gamma index is computed in, as by ``analysis.gamma`` for the web version:
#: the search spheres are sampled along the array axes, so the order changes the result.
_COMPUTE_AXES = "zyx"
_GAMMA_KEY = "gamma"
_DIFF_KEY = "difference"
_VIEW_GAMMA = "Gamma index"
_VIEW_DIFF = "Dose difference"
#: Red (evaluated higher) - white - blue (evaluated lower), centered on 0.
_DIFF_COLORMAP = "bwr"
_NORM_MAX = "Reference max"
_NORM_CUSTOM = "Custom dose"
_GAMMA_OPACITY = 0.8

#: Gamma colormap over [0, 2]: navy to white for passing voxels, yellow to red above 1.
GAMMA_COLORMAP = pg.ColorMap(
    pos=np.array([0.0, 0.5, 0.5 + 1e-6, 0.75, 1.0]),
    color=np.array(
        [
            (25, 25, 112, 255),
            (255, 255, 255, 255),
            (255, 240, 0, 255),
            (255, 140, 0, 255),
            (220, 20, 0, 255),
        ],
        dtype=np.ubyte,
    ),
)
_COLORBAR_RANGE = (0.0, 2.0)
#: Axis labels are HTML, hence the escaped "<".
_COLORBAR_LABEL = "passed voxels &lt; 1"


class _Reordered(collections.abc.Mapping):
    """The arrays of a mapping in the viewer's axis order, transposed (not copied) when read.

    Reading does not touch the other items, which matters for arrays that are converted when
    read (:class:`DisplayArrays`).
    """

    def __init__(self, source: Mapping[str, Any], keys: Sequence[str], order: Sequence[int]):
        self._source = source
        self._keys = list(keys)
        self._order = tuple(order)

    def __getitem__(self, key: str) -> np.ndarray:
        if key not in self._keys:
            raise KeyError(key)
        return np.transpose(np.asarray(self._source[key]), self._order)

    def __iter__(self):
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._keys)

    def __contains__(self, key: object) -> bool:
        return key in self._keys


class GammaWidget(QWidget):
    """Gamma index comparison of two quantities.

    The reference and evaluated quantities and the criteria (distance to
    agreement, dose difference, dose threshold, global or local normalization)
    are chosen at the top; *Compute* runs
    :func:`~pyRadPlan.analysis.gamma_index` in a background thread and turns
    into *Stop* meanwhile.  The gamma map is shown on the CT
    with structure contours in the same slice viewer as the main GUI (scroll
    to change slices), next to a histogram and a table of pass rates for all
    evaluated voxels and per structure.  Selecting a table row restricts the
    histogram to it; its checkbox toggles the structure's contour.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        #: Quantities, masks and CT in the viewer's (z, x, y) axis order.
        self._quantities: dict[str, np.ndarray] = {}
        self._masks: dict[str, np.ndarray] = {}
        self._ct: Optional[np.ndarray] = None
        self._voi_colors: dict[str, tuple[int, int, int]] = {}
        self._overlay_units: dict[str, str] = {}
        self._overlay_labels: dict[str, str] = {}
        self._shown_vois: set[str] = set()
        #: Voxel size in mm along the (z, x, y) axes, ``None`` when unknown.
        self._resolution: Optional[tuple[float, float, float]] = None
        #: The last computed result, on the viewer's (z, x, y) grid.
        self.result: Optional[GammaResult] = None
        self._custom_dose_edited = False
        self._computed_settings: Optional[list] = None
        self._result_keys: tuple[str, str] = ("", "")
        self._region = _ALL_REGION
        self._slice_initialized = False
        self._thread: Optional[QThread] = None
        self._worker: Optional[Worker] = None
        self._control: Optional[ComputeControl] = None
        self._pending: Optional[tuple[tuple[str, str], list]] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self._build_controls())

        self.viewer = QuantityWidget()
        self.viewer.zero_transparent = False
        self.viewer.set_colormap(GAMMA_COLORMAP)
        self.viewer.set_opacity(_GAMMA_OPACITY)
        self._viewer_mode = _VIEW_GAMMA

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_viewer_panel())
        right = QSplitter(Qt.Orientation.Vertical)
        right.addWidget(self._build_histogram())
        right.addWidget(self._build_table())
        right.setStretchFactor(0, 3)
        right.setStretchFactor(1, 2)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, 1)

        self._apply_plot_colors()
        self._show_result()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_controls(self) -> QWidget:
        panel = QWidget()
        row = QHBoxLayout(panel)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)

        dist_group = QGroupBox("Distributions")
        form = QFormLayout(dist_group)
        self.reference_selector = QuantitySelector()
        self.reference_selector.setToolTip("Reference distribution; its voxels are evaluated")
        self.evaluated_selector = QuantitySelector(none_label=_NONE_LABEL)
        self.evaluated_selector.setToolTip(
            "Evaluated distribution, searched within the DTA around each reference voxel"
        )
        form.addRow(QLabel("Reference:"), self.reference_selector)
        form.addRow(QLabel("Evaluated:"), self.evaluated_selector)
        row.addWidget(dist_group, 2)

        crit_group = QGroupBox("Criteria")
        crit = QFormLayout(crit_group)
        self.dta_spin = self._spin(0.5, 50.0, DEFAULT_DTA, " mm", "Distance to agreement")
        self.dose_diff_spin = self._spin(
            0.5, 100.0, DEFAULT_DOSE_DIFF, " %", "Dose difference criterion"
        )
        self.threshold_spin = self._spin(
            0.0,
            100.0,
            DEFAULT_THRESHOLD,
            " %",
            "Only reference voxels above this percentage of the normalization dose are evaluated",
        )
        self.normalization_combo = QComboBox()
        self.normalization_combo.addItems(["Global", "Local"])
        self.normalization_combo.setToolTip(
            "Dose difference relative to the normalization dose (global) or to the "
            "reference dose in each voxel (local)"
        )
        norm_tip = (
            "Dose that the global dose difference and the threshold are relative to:\n"
            "the maximum of the reference, or a dose you enter, e.g. the prescription."
        )
        self.norm_mode_combo = QComboBox()
        self.norm_mode_combo.addItems([_NORM_MAX, _NORM_CUSTOM])
        self.norm_mode_combo.setToolTip(norm_tip)
        self.norm_dose_spin = QDoubleSpinBox()
        self.norm_dose_spin.setRange(0.001, 1e6)
        self.norm_dose_spin.setDecimals(3)
        self.norm_dose_spin.setValue(1.0)
        self.norm_dose_spin.setEnabled(False)
        self.norm_dose_spin.setToolTip(norm_tip)
        norm_row = QWidget()
        norm_layout = QHBoxLayout(norm_row)
        norm_layout.setContentsMargins(0, 0, 0, 0)
        norm_layout.addWidget(self.norm_mode_combo)
        norm_layout.addWidget(self.norm_dose_spin, 1)
        self.interp_spin = QSpinBox()
        self.interp_spin.setRange(1, 50)
        self.interp_spin.setValue(DEFAULT_INTERP_FRACTION)
        self.interp_spin.setPrefix("DTA / ")
        self.interp_spin.setToolTip(
            "Largest step of the sub-voxel search around each voxel. Finer steps find the\n"
            "minimum more exactly but take longer; DTA / 10 matches pymedphys' default."
        )
        crit.addRow(QLabel("DTA:"), self.dta_spin)
        crit.addRow(QLabel("Dose difference:"), self.dose_diff_spin)
        crit.addRow(QLabel("Dose threshold:"), self.threshold_spin)
        crit.addRow(QLabel("Normalization:"), self.normalization_combo)
        crit.addRow(QLabel("Relative to:"), norm_row)
        crit.addRow(QLabel("Search step:"), self.interp_spin)
        row.addWidget(crit_group, 1)

        res_group = QGroupBox("Result")
        res = QVBoxLayout(res_group)
        self.compute_btn = QPushButton("Compute")
        self.compute_btn.clicked.connect(self._on_compute_clicked)
        res.addWidget(self.compute_btn)
        self.pass_rate_label = QLabel()
        font = QFont(self.pass_rate_label.font())
        font.setPointSizeF(font.pointSizeF() * 1.6)
        font.setBold(True)
        self.pass_rate_label.setFont(font)
        self.pass_rate_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        res.addWidget(self.pass_rate_label)
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        res.addWidget(self.status_label)
        res.addStretch(1)
        row.addWidget(res_group, 1)

        for spin in (
            self.dta_spin,
            self.dose_diff_spin,
            self.threshold_spin,
            self.interp_spin,
        ):
            spin.valueChanged.connect(self._mark_stale)
        self.normalization_combo.currentIndexChanged.connect(self._mark_stale)
        self.norm_mode_combo.currentIndexChanged.connect(self._on_norm_mode_changed)
        self.norm_dose_spin.valueChanged.connect(self._on_custom_dose_changed)
        self.reference_selector.key_changed.connect(self._on_selection_changed)
        self.evaluated_selector.key_changed.connect(self._on_selection_changed)
        return panel

    def _build_viewer_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Show:"))
        self.view_combo = QComboBox()
        self.view_combo.addItems([_VIEW_GAMMA, _VIEW_DIFF])
        self.view_combo.setItemData(
            1,
            "Evaluated minus reference: red where the evaluated dose is higher, "
            "blue where it is lower",
            Qt.ItemDataRole.ToolTipRole,
        )
        self.view_combo.currentIndexChanged.connect(self._update_viewer)
        bar.addWidget(self.view_combo)
        bar.addStretch(1)
        self.recenter_btn = QPushButton("Recenter")
        self.recenter_btn.setToolTip(
            "Reset zoom and pan, and go to the slice with the most evaluated voxels"
        )
        self.recenter_btn.clicked.connect(self.recenter)
        bar.addWidget(self.recenter_btn)
        layout.addLayout(bar)
        layout.addWidget(self.viewer, 1)
        return panel

    @staticmethod
    def _spin(lo: float, hi: float, value: float, suffix: str, tip: str) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(lo, hi)
        spin.setDecimals(1)
        spin.setSingleStep(0.5)
        spin.setValue(value)
        spin.setSuffix(suffix)
        spin.setToolTip(tip)
        return spin

    def _build_histogram(self) -> QWidget:
        self.hist_view = pg.GraphicsLayoutWidget()
        self.hist_plot: pg.PlotItem = self.hist_view.addPlot(row=0, col=0)
        self.hist_plot.setLabel("bottom", "γ")
        self.hist_plot.setLabel("left", "Voxels [%]")
        self.hist_plot.showGrid(x=True, y=True, alpha=0.3)
        self.hist_plot.setMouseEnabled(x=False, y=False)
        return self.hist_view

    def _build_table(self) -> QWidget:
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Region", "Pass rate [%]", "Mean γ", "Max γ", "Voxels"]
        )
        self.table.horizontalHeaderItem(0).setToolTip(
            "Select a row to show its histogram; check a structure to draw its contour"
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in range(1, 5):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._on_region_selected)
        self.table.itemChanged.connect(self._on_item_changed)
        return self.table

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_data(
        self,
        quantities: dict[str, np.ndarray],
        masks: dict[str, np.ndarray] | None = None,
        *,
        axes: str = "zyx",
        ct: Optional[np.ndarray] = None,
        ct_geometry: Optional[Mapping[str, Any]] = None,
        voi_colors: dict[str, tuple[int, int, int]] | None = None,
        overlay_units: dict[str, str] | None = None,
        overlay_labels: dict[str, str] | None = None,
        initial_quantity: str = "",
        scenario_labels: list[str] | dict[str, list[str]] | None = None,
    ) -> None:
        """Set the quantities to compare and clear any previous result.

        Parameters
        ----------
        quantities:
            Quantity name → 3D array, all on the same grid.
        masks:
            Structure name → mask on that grid, for contours and per-structure pass rates.
        axes:
            Patient axis of each array axis, ``"zyx"`` for SimpleITK arrays and
            ``"zxy"`` for the main viewer's arrays.
        ct:
            Optional CT on the same grid, shown underneath the gamma map.
        ct_geometry:
            ``origin``, ``spacing`` and ``direction`` of the grid in SimpleITK's
            (x, y, z) convention. The spacing is needed for the DTA; without it
            1 mm voxels are assumed.
        voi_colors:
            RGB (0-255) color per structure.
        overlay_units, overlay_labels:
            Unit and display label per quantity.
        initial_quantity:
            Quantity preselected as the reference.
        scenario_labels:
            Labels of uncertainty scenarios, see :class:`QuantitySelector`.
        """
        if sorted(axes) != ["x", "y", "z"]:
            raise ValueError(f"axes must be a permutation of 'xyz', got {axes!r}")
        order = [axes.index(a) for a in _VIEWER_AXES]
        self._order = order

        def to_viewer(arr: np.ndarray) -> np.ndarray:
            return np.transpose(np.asarray(arr), order)

        quantities = quantities if quantities is not None else {}
        lazy = isinstance(quantities, DisplayArrays)
        keys = [k for k in quantities if lazy or np.ndim(quantities[k]) == 3]
        self._quantities = _Reordered(quantities, keys, order)
        shape = None
        if keys:
            shape = quantities.shape if lazy else np.shape(quantities[keys[0]])
            shape = tuple(shape[i] for i in order)
        self._masks = {
            name: to_viewer(mask)
            for name, mask in (masks or {}).items()
            if np.ndim(mask) == 3 and to_viewer(mask).shape == shape
        }
        self._voi_colors = dict(voi_colors or {})
        self._overlay_units = dict(overlay_units or {})
        self._overlay_labels = dict(overlay_labels or {})
        self._shown_vois = set(self._masks)
        self.shutdown()
        self.result = None
        self._region = _ALL_REGION
        self._slice_initialized = False

        geometry = dict(ct_geometry or {})
        spacing = geometry.get("spacing")
        if spacing is not None:
            spacing = [float(s) for s in spacing]
            self._resolution = (spacing[2], spacing[0], spacing[1])
        else:
            self._resolution = None

        if shape is None:
            self._ct = None
        elif ct is not None and to_viewer(ct).shape == shape:
            self._ct = to_viewer(ct)
        else:
            self._ct = np.zeros(shape)
        if self._ct is not None:
            self.viewer.set_ct_geometry(geometry.get("origin"), spacing, geometry.get("direction"))
            self.viewer.set_data(self._ct)
            self.viewer.set_masks(self._masks)
            self.viewer.set_voi_colors(self._voi_colors)
            self._update_contours()

        keys = list(self._quantities)
        for selector in (self.reference_selector, self.evaluated_selector):
            selector.set_scenario_labels(scenario_labels or [])
        self.reference_selector.set_keys(keys, initial_quantity)
        reference = self.reference_selector.current_key()
        totals = [k for k in keys if "_beam" not in k and "_scenario" not in k]
        evaluated = next((k for k in totals if k != reference), None)
        self.evaluated_selector.set_keys(keys, evaluated)
        self._update_normalization()

        self._show_result()

    def show_contours(self, names: Sequence[str]) -> None:
        """Draw the contours of the structures *names* only."""
        self._shown_vois = set(names)
        if self._ct is not None:
            self._update_contours()
        self._fill_table()

    def set_voi_colors(self, voi_colors: dict[str, tuple[int, int, int]]) -> None:
        """Update the structure colors of the contours and the table."""
        self._voi_colors = dict(voi_colors)
        if self._ct is not None:
            self.viewer.set_voi_colors(self._voi_colors)
        self._fill_table()

    def parameters(self) -> dict:
        """Criteria currently set in the controls, as keyword arguments of gamma_index."""
        return {
            "dta": self.dta_spin.value(),
            "dose_diff": self.dose_diff_spin.value(),
            "threshold": self.threshold_spin.value(),
            "local": self.normalization_combo.currentText() == "Local",
            "interp_fraction": self.interp_spin.value(),
            "normalization_dose": self.norm_dose_spin.value() if self._custom_norm() else None,
        }

    def compute(self) -> Optional[GammaResult]:
        """Compute the gamma index for the selected quantities and criteria.

        Blocks until the result is shown and returns it. The computation runs
        in the calling thread, so the GUI is unresponsive meanwhile; the
        *Compute* button uses :meth:`start_compute` instead. Returns ``None``
        if the selection is incomplete, the criteria are invalid or a
        background computation is running.
        """
        if self.is_busy:
            return None
        job = self._prepare_job()
        if job is None:
            return None
        fn, keys, settings = job
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            result = fn()
        except ValueError as exc:
            self.status_label.setText(str(exc))
            return None
        finally:
            QApplication.restoreOverrideCursor()
        self._apply_result(result, keys, settings)
        return self.result

    def start_compute(self) -> bool:
        """Compute the gamma index in a background thread.

        The result is shown when it arrives; :meth:`stop_compute` or new data
        discard it. Returns whether a computation was started.
        """
        if self.is_busy:
            return False
        job = self._prepare_job()
        if job is None:
            return False
        fn, keys, settings = job
        self._pending = (keys, settings)
        self._control = ComputeControl()
        self._worker = Worker(fn, control=self._control)
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._worker.finished.connect(self._on_worker_finished)
        self._worker.error.connect(self._on_worker_error)
        self._thread.started.connect(self._worker.run)
        self.compute_btn.setText("Stop")
        self.compute_btn.setStyleSheet("")
        self.compute_btn.setEnabled(True)
        self.status_label.setText("Computing…")
        self._thread.start()
        return True

    def stop_compute(self) -> None:
        """Request a cooperative stop of the running computation."""
        if self._control is None:
            return
        self._control.request_stop()
        self.compute_btn.setEnabled(False)
        self.status_label.setText("Stopping…")

    @property
    def is_busy(self) -> bool:
        """Whether a background computation is running."""
        return self._thread is not None

    def shutdown(self, timeout_ms: int = 5000) -> None:
        """Stop a running background computation and discard its result.

        Waits up to *timeout_ms* for the thread to end and terminates it as a
        last resort, since a QThread destroyed while running aborts the process.
        """
        if self._thread is None:
            return
        self._control.request_stop()
        self._worker.finished.disconnect(self._on_worker_finished)
        self._worker.error.disconnect(self._on_worker_error)
        self._thread.quit()
        if not self._thread.wait(timeout_ms):
            self._thread.terminate()
            self._thread.wait()
        self._release_thread()
        self.compute_btn.setEnabled(True)
        self._mark_stale()

    def _release_thread(self) -> None:
        self._worker.deleteLater()
        self._thread.deleteLater()
        self._worker = self._thread = self._control = self._pending = None

    def _on_compute_clicked(self) -> None:
        if self.is_busy:
            self.stop_compute()
        else:
            self.start_compute()

    def _prepare_job(self) -> Optional[tuple[Any, tuple[str, str], list]]:
        """Snapshot the selection and criteria into a callable computing the result."""
        reference = self.reference_selector.current_key()
        evaluated = self.evaluated_selector.current_key()
        if reference not in self._quantities or evaluated not in self._quantities:
            self.status_label.setText("Select a reference and an evaluated quantity.")
            return None
        to_compute = [_VIEWER_AXES.index(a) for a in _COMPUTE_AXES]
        to_viewer = [_COMPUTE_AXES.index(a) for a in _VIEWER_AXES]
        resolution = self._resolution or (1.0, 1.0, 1.0)
        ref = np.transpose(self._quantities[reference], to_compute)
        ev = np.transpose(self._quantities[evaluated], to_compute)
        spacing = tuple(resolution[i] for i in to_compute)
        parameters = self.parameters()

        def job() -> GammaResult:
            result = gamma_index(ref, ev, spacing, **parameters)
            return dataclasses.replace(result, gamma=np.transpose(result.gamma, to_viewer))

        return job, (reference, evaluated), [value for _, value in self._tracked_fields()]

    def _apply_result(self, result: GammaResult, keys: tuple[str, str], settings: list) -> None:
        self.result = result
        self._result_keys = keys
        self._show_result(settings)

    def _end_run(self) -> None:
        self._thread.quit()
        self._thread.wait()
        self._release_thread()
        self.compute_btn.setEnabled(True)

    @Slot(object)
    def _on_worker_finished(self, result: object) -> None:
        if self.sender() is not self._worker:
            return
        keys, settings = self._pending
        self._end_run()
        self._apply_result(result, keys, settings)

    @Slot(object)
    def _on_worker_error(self, exc: object) -> None:
        if self.sender() is not self._worker:
            return
        self._end_run()
        self._mark_stale()
        if isinstance(exc, ComputeCancelledError):
            self.status_label.setText("Stopped.")
        elif isinstance(exc, ValueError):
            self.status_label.setText(str(exc))
        else:
            logger.error("Gamma computation failed", exc_info=exc)
            self.status_label.setText(f"{type(exc).__name__}: {exc}")

    def show_result(self, result: GammaResult, reference: str, evaluated: str) -> None:
        """Show a gamma *result* computed elsewhere, e.g. with :func:`gamma_index`.

        The result must be on the grid and in the axis order of the quantities
        given to :meth:`set_data`. The controls take over its criteria.

        Raises
        ------
        ValueError
            If *reference* or *evaluated* is unknown or the result has another shape.
        """
        missing = [k for k in (reference, evaluated) if k not in self._quantities]
        if missing:
            raise ValueError(f"Unknown quantities {missing}; available: {list(self._quantities)}")
        gamma = np.transpose(to_numpy(result.gamma), self._order)
        if gamma.shape != self._quantities[reference].shape:
            raise ValueError(
                f"Gamma result of shape {gamma.shape} (viewer order) does not match the "
                f"quantities of shape {self._quantities[reference].shape}."
            )
        self.shutdown()
        self.reference_selector.set_current_key(reference)
        self.evaluated_selector.set_current_key(evaluated)
        self.dta_spin.setValue(result.dta)
        self.dose_diff_spin.setValue(result.dose_diff)
        self.threshold_spin.setValue(result.threshold)
        steps = round(result.interp_fraction)
        self.interp_spin.setValue(
            min(max(steps, self.interp_spin.minimum()), self.interp_spin.maximum())
        )
        self.normalization_combo.setCurrentText("Local" if result.local else "Global")
        norm = result.normalization_dose
        reference_max = self._reference_max()
        if norm is None or (reference_max is not None and np.isclose(norm, reference_max)):
            self.norm_mode_combo.setCurrentIndex(0)  # its text carries the maximum
        else:
            self.norm_dose_spin.setValue(norm)
            self.norm_mode_combo.setCurrentText(_NORM_CUSTOM)
        self.result = dataclasses.replace(
            result,
            gamma=gamma,
            voi_masks={k: np.transpose(m, self._order) for k, m in result.voi_masks.items()},
            geometry=None,
        )
        self._result_keys = (reference, evaluated)
        self._show_result()

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def recenter(self) -> None:
        """Fit the slice into the view on the slice with the most evaluated voxels.

        Without a gamma result, the middle slice is shown.
        """
        if self._ct is None:
            return
        if self.result is not None:
            self._show_busiest_slice()
        else:
            self.viewer.slice_slider.setValue(self.viewer.slice_slider.maximum() // 2)
        self.viewer.reset_view()

    def _custom_norm(self) -> bool:
        return self.norm_mode_combo.currentText() == _NORM_CUSTOM

    def _reference_max(self) -> Optional[float]:
        """Largest dose of the selected reference, if it has a positive one."""
        values = self._quantities.get(self.reference_selector.current_key() or "")
        if values is None or not np.isfinite(values).any():
            return None
        peak = float(np.nanmax(values))
        return peak if peak > 0 else None

    def _update_normalization(self) -> None:
        """Show the reference maximum and its unit, and size the custom dose's steps."""
        unit = self._overlay_units.get(self.reference_selector.current_key() or "", "")
        self.norm_dose_spin.setSuffix(f" {unit}" if unit else "")
        peak = self._reference_max()
        label = _NORM_MAX
        if peak is not None:
            label += f" ({peak:.3g}{' ' + unit if unit else ''})"
            # About 1 % of the maximum, rounded to a power of ten.
            self.norm_dose_spin.setSingleStep(10.0 ** math.floor(math.log10(peak / 100.0)))
        self.norm_mode_combo.setItemText(0, label)

    def _on_norm_mode_changed(self, *_) -> None:
        custom = self._custom_norm()
        self.norm_dose_spin.setEnabled(custom)
        peak = self._reference_max()
        if custom and not self._custom_dose_edited and peak is not None:
            self.norm_dose_spin.blockSignals(True)
            self.norm_dose_spin.setValue(peak)
            self.norm_dose_spin.blockSignals(False)
        self._mark_stale()

    def _on_custom_dose_changed(self, *_) -> None:
        self._custom_dose_edited = True
        self._mark_stale()

    def _on_selection_changed(self, *_) -> None:
        self._update_normalization()
        self._mark_stale()
        if self.view_combo.currentText() == _VIEW_DIFF:
            self._update_viewer()

    def _tracked_fields(self) -> list[tuple[QWidget, Any]]:
        """Each control that the result depends on, with its current setting."""
        custom = self._custom_norm()
        return [
            (self.reference_selector, self.reference_selector.current_key()),
            (self.evaluated_selector, self.evaluated_selector.current_key()),
            (self.dta_spin, self.dta_spin.value()),
            (self.dose_diff_spin, self.dose_diff_spin.value()),
            (self.threshold_spin, self.threshold_spin.value()),
            (self.normalization_combo, self.normalization_combo.currentText()),
            (self.norm_mode_combo, custom),
            (self.norm_dose_spin, self.norm_dose_spin.value() if custom else None),
            (self.interp_spin, self.interp_spin.value()),
        ]

    def _mark_stale(self, *_) -> None:
        """Frame the controls changed since the shown result was computed, as in the plan.

        While a computation runs, only the framing is updated; the button and
        the status belong to the run.
        """
        snapshot = self._computed_settings if self.result is not None else None
        changed = False
        for i, (widget, value) in enumerate(self._tracked_fields()):
            modified = snapshot is not None and value != snapshot[i]
            set_field_modified(widget, modified)
            changed = changed or modified
        if self.is_busy:
            return
        self.compute_btn.setText("Compute *" if changed else "Compute")
        self.compute_btn.setStyleSheet("font-weight: bold;" if changed else "")
        if changed:
            self.status_label.setText("Settings changed; press Compute to update.")
        elif self.result is not None:
            self._update_status()

    def _show_result(self, settings: Optional[list] = None) -> None:
        self._fill_table()
        self._update_viewer()
        self._update_histogram()
        result = self.result
        if result is None:
            self._computed_settings = None
        else:
            self._computed_settings = (
                settings if settings is not None else [v for _, v in self._tracked_fields()]
            )
        self._mark_stale()
        if result is None:
            self.pass_rate_label.setText("–")
            self.status_label.setText("Choose the distributions and criteria, then Compute.")
            return
        self.pass_rate_label.setText(_format_rate(result.pass_rate()))

    def _update_status(self) -> None:
        result = self.result
        status = f"γ ≤ 1 for {result.criteria_label()}."
        if self._custom_norm():
            status += f"\nRelative to {result.normalization_dose:g}{self.norm_dose_spin.suffix()}."
        units = {self._overlay_units.get(k, "") for k in self._result_keys}
        if len(units) > 1:
            status += f"\nWarning: comparing different units ({' vs. '.join(sorted(units))})."
        if self._resolution is None:
            status += "\nVoxel size unknown; 1 mm assumed."
        self.status_label.setText(status)

    def _dose_difference(self, ref_key: str, ev_key: str) -> np.ndarray:
        """Return evaluated minus reference, NaN (transparent) where both are zero."""
        ref = self._quantities[ref_key].astype(float)
        ev = self._quantities[ev_key].astype(float)
        diff = ev - ref
        diff[(ref == 0) & (ev == 0)] = np.nan
        return diff

    def _update_viewer(self, *_) -> None:
        """Show the gamma map or the dose difference.

        The cursor readout lists both, together with the compared quantities.
        """
        if self._ct is None:
            return
        mode = self.view_combo.currentText()
        if mode == _VIEW_GAMMA and self.result is not None:
            ref_key, ev_key = self._result_keys
        else:
            ref_key = self.reference_selector.current_key()
            ev_key = self.evaluated_selector.current_key()
        if (
            ref_key not in self._quantities
            or ev_key not in self._quantities
            or (mode == _VIEW_GAMMA and self.result is None)
        ):
            self.viewer.set_data(self._ct)
            return

        diff = self._dose_difference(ref_key, ev_key)
        unit = self._overlay_units.get(ref_key, "")
        if mode == _VIEW_GAMMA:
            active, cmap = _GAMMA_KEY, GAMMA_COLORMAP
            lo, hi = _COLORBAR_RANGE
        else:
            active, cmap = _DIFF_KEY, _DIFF_COLORMAP
            finite = np.abs(diff[np.isfinite(diff)])
            limit = float(finite.max()) if finite.size and finite.max() > 0 else 1.0
            lo, hi = -limit, limit

        # The active quantity first: the viewer shows the first one on new data.
        shown: dict[str, np.ndarray] = {}
        if self.result is not None:
            shown[_GAMMA_KEY] = self.result.gamma
        shown[_DIFF_KEY] = diff
        shown = {active: shown[active], **shown}
        shown.setdefault(ref_key, self._quantities[ref_key])
        shown.setdefault(ev_key, self._quantities[ev_key])
        units = {k: self._overlay_units.get(k, "") for k in shown}
        units.update({_GAMMA_KEY: "", _DIFF_KEY: unit})
        labels = {k: self._overlay_labels.get(k, k) for k in shown}
        ref_label = self._overlay_labels.get(ref_key, ref_key)
        labels.update({_GAMMA_KEY: _COLORBAR_LABEL, _DIFF_KEY: f"Δ {ref_label} (eval − ref)"})

        if mode != self._viewer_mode:
            self._viewer_mode = mode
            self.viewer.set_colormap(cmap)
        self.viewer.set_data(self._ct, shown, units, overlay_label=labels)
        self.viewer.set_active_quantity(active)
        self.viewer.set_window_level((lo + hi) / 2, hi - lo, mode="quantity")

        if self.result is not None and not self._slice_initialized:
            self._slice_initialized = True
            self._show_busiest_slice()

    def _show_busiest_slice(self) -> None:
        """Move the viewer to the slice with the most evaluated voxels."""
        axis = QuantityWidget._PLANE_MAP.get(self.viewer._plane, 0)
        other = tuple(a for a in range(3) if a != axis)
        counts = np.asarray(self.result.evaluated).sum(axis=other)
        if counts.any():
            self.viewer.slice_slider.setValue(int(np.argmax(counts)))

    def _update_contours(self) -> None:
        self.viewer.on_vois_selection_changed([n for n in self._masks if n in self._shown_vois])
        self.viewer.update_slice()

    def _regions(self) -> list[tuple[str, Optional[np.ndarray]]]:
        regions: list[tuple[str, Optional[np.ndarray]]] = [(_ALL_REGION, None)]
        regions += [(name, self._masks[name]) for name in sorted(self._masks, key=str.lower)]
        return regions

    def _fill_table(self) -> None:
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        select_row = 0
        for row, (name, mask) in enumerate(self._regions()):
            self.table.insertRow(row)
            item = QTableWidgetItem(name)
            if mask is not None:
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                checked = name in self._shown_vois
                item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
                if name in self._voi_colors:
                    item.setData(Qt.ItemDataRole.DecorationRole, QColor(*self._voi_colors[name]))
            self.table.setItem(row, 0, item)

            stats = gamma_region_stats(self.result, mask) if self.result is not None else None
            if stats is not None and stats["voxels"]:
                prefix = "≥ " if stats["capped"] else ""
                cells = [
                    _format_rate(stats["pass_rate"]),
                    f"{prefix}{stats['mean']:.3f}",
                    f"{prefix}{stats['max']:.3f}",
                    str(stats["voxels"]),
                ]
            else:
                cells = ["–", "–", "–", "0" if stats is not None else "–"]
            for col, text in enumerate(cells, start=1):
                cell = QTableWidgetItem(text)
                cell.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(row, col, cell)
            if name == self._region:
                select_row = row
        self.table.selectRow(select_row)
        self._region = self.table.item(select_row, 0).text()
        self.table.blockSignals(False)

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() != 0 or item.text() not in self._masks:
            return
        if item.checkState() == Qt.CheckState.Checked:
            self._shown_vois.add(item.text())
        else:
            self._shown_vois.discard(item.text())
        self._update_contours()

    def _on_region_selected(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if rows:
            self._region = self.table.item(rows[0].row(), 0).text()
            self._update_histogram()

    def _update_histogram(self) -> None:
        self.hist_plot.clear()
        self.hist_plot.setTitle("")
        if self.result is None:
            self._apply_plot_colors()
            return
        mask = self._masks.get(self._region)
        if gamma_region_stats(self.result, mask)["voxels"] == 0:
            self.hist_plot.setTitle(f"{self._region}: no evaluated voxels")
            self._apply_plot_colors()
            return
        edges = gamma_histogram_edges(self.result)
        top = edges[-1]
        percent = gamma_histogram(self.result, mask)
        centers = 0.5 * (edges[:-1] + edges[1:])
        lo, hi = _COLORBAR_RANGE
        shades = GAMMA_COLORMAP.map(np.clip((centers - lo) / (hi - lo), 0.0, 1.0), mode="qcolor")
        brushes = [pg.mkBrush(c) for c in shades]
        bars = pg.BarGraphItem(
            x=centers,
            height=percent,
            width=edges[1] - edges[0],
            brushes=brushes,
            pen=pg.mkPen("#555"),
        )
        self.hist_plot.addItem(bars)
        line = pg.InfiniteLine(
            pos=1.0,
            angle=90,
            pen=pg.mkPen(plot_colors(self).foreground, width=1.5, style=Qt.PenStyle.DashLine),
        )
        self.hist_plot.addItem(line)
        self.hist_plot.setXRange(0.0, top, padding=0.02)
        self.hist_plot.setTitle(
            f"{self._region}: pass rate {_format_rate(self.result.pass_rate(mask))}"
            f" (last bin ≥ {edges[-2]:g})"
        )
        self._apply_plot_colors()

    def _apply_plot_colors(self) -> None:
        apply_pyqtgraph_colors(self.hist_view, plot_colors(self))

    def changeEvent(self, event) -> None:  # noqa: N802 - Qt override name
        """Restyle the histogram when the application palette/theme changes."""
        if event.type() == event.Type.PaletteChange and hasattr(self, "hist_view"):
            self._apply_plot_colors()
        super().changeEvent(event)


def _format_rate(rate: Optional[float]) -> str:
    return "–" if rate is None or np.isnan(rate) else f"{rate:.1f} %"
