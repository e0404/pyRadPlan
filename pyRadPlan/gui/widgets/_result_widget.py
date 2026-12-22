"""Viewer settings widget."""

from __future__ import annotations

import logging
import re
import warnings
from typing import Callable, Optional, Sequence

import numpy as np
import SimpleITK as sitk

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from pyRadPlan.app import PreconditionError
from pyRadPlan.app._results import result_keys_meta, scenario_labels
from pyRadPlan.app._stages import available_actions
from pyRadPlan.app._views import beam_geometry, plan_beam_angles, plan_iso_centers
from pyRadPlan.app._views import default_quantity as default_quantity_key
from pyRadPlan.cst import VOI
from pyRadPlan.core.resample import resample_image
from pyRadPlan.ct import CT
from pyRadPlan.cst import StructureSet
from pyRadPlan.gui.widgets.result.aperture_widget import SequenceViewContext
from pyRadPlan.gui.windows._sequence_win import show_sequence_viewer
from pyRadPlan.gui.workspace import WorkspaceManager
from pyRadPlan.result import PlanResult

# Local import (module is in the same folder)
from ._base import WorkspaceWidget
from ._display_names import result_key
from pyRadPlan.biology._editing import load_machine_quietly, plan_dose_engine
from .result.quantity_widget import QuantityWidget
from .result.visualization_widget import VisualizationWidget
from .result.viewer_options_widget import ViewerOptionsWidget
from .result.vois_widget import VOIsWidget

logger = logging.getLogger(__name__)


# --- Data derivation helpers (workspace objects -> viewer-ready arrays) -------


def _on_grid(image: sitk.Image, reference: Optional[sitk.Image]) -> sitk.Image:
    """Return *image* on the grid of *reference*, resampling it if the grids differ."""
    if reference is None or image is reference:
        return image

    def geometry(img: sitk.Image) -> np.ndarray:
        return np.concatenate([img.GetSpacing(), img.GetOrigin(), img.GetDirection()])

    if image.GetSize() == reference.GetSize() and np.allclose(
        geometry(image), geometry(reference), rtol=0.0, atol=1e-4
    ):
        return image
    return resample_image(
        image, interpolator=sitk.sitkLinear, target_image=reference, extrapolate=0
    )


def _display_array(
    images: sitk.Image | tuple[Optional[sitk.Image], ...] | None,
    reference: Optional[sitk.Image] = None,
) -> np.ndarray | list | None:
    """Transpose an image (or each per-beam/per-scenario image) into the viewer's axis order.

    Images on another grid than *reference* (the CT) are resampled onto it first.
    ``None`` entries (scenarios without a result) stay ``None``, so that list positions keep
    their meaning (beam or flat scenario index).
    """
    if images is None:
        return None
    if isinstance(images, tuple):
        return [_display_array(image, reference) for image in images]
    return np.transpose(sitk.GetArrayFromImage(_on_grid(images, reference)), (0, 2, 1))


def _same_images(a: object, b: object) -> bool:
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(x is y for x, y in zip(a, b))
    return a is b


def _build_overlay_meta(
    quantity_data: dict | np.ndarray | None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Build overlay unit and label dicts from the processed quantity data."""

    overlay_units: dict[str, str] = {}
    overlay_labels: dict[str, str] = {}
    if isinstance(quantity_data, dict):
        expanded_keys = [
            f"{k} {i}" if isinstance(v, list) else k
            for k, v in quantity_data.items()
            for i in (range(len(v)) if isinstance(v, list) else [None])
        ]
        for expanded, (qname, unit) in result_keys_meta(expanded_keys).items():
            overlay_units[expanded] = unit
            overlay_labels[expanded] = qname
    else:
        overlay_units = {"Physical quantity": "Gy"}
        overlay_labels = {"Physical quantity": "Dose"}

    return overlay_units, overlay_labels


def _isocenter_vox(ct: CT, iso_centers: np.ndarray | None) -> np.ndarray | None:
    """Viewer voxel coordinates (z, x, y) of the isocenter marker (the first beam's)."""
    if iso_centers is None:
        return None
    origin = np.array(ct.cube_hu.GetOrigin())
    spacing = np.array(ct.cube_hu.GetSpacing())
    return _to_viewer_vox(iso_centers[0], origin, spacing)


def _to_viewer_vox(point_lps: np.ndarray, origin: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    """Convert an LPS point in mm to the viewer's (z, x, y) voxel coordinates."""
    vox = (np.asarray(point_lps, dtype=float).ravel() - origin) / spacing
    return np.array([vox[2], vox[0], vox[1]])


def _to_viewer_direction(direction_lps: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    """Convert an LPS direction to (z, x, y) voxel space (anisotropic spacing)."""
    vec = np.asarray(direction_lps, dtype=float).ravel() / spacing
    return np.array([vec[2], vec[0], vec[1]])


def _viewer_beams(ct: CT, geometry: dict, edited: bool = False) -> list[dict]:
    """Beam axes of :func:`pyRadPlan.app._views.beam_geometry` in the viewer's voxel space.

    Beams with plan angles carry their ``index`` in the plan, ``gantry``/``couch``
    angles and gantry ``orbit`` ``(u, w)`` with its ``orbit_axis``, so the viewer can
    rotate them; *edited* adds the ``pending`` flags of drawn but unapplied angles.
    """
    origin = np.array(ct.cube_hu.GetOrigin())
    spacing = np.array(ct.cube_hu.GetSpacing())
    beams = []
    for entry in geometry["beams"]:
        beam = {
            "iso_center": _to_viewer_vox(entry["iso_center"], origin, spacing),
            "source_direction": _to_viewer_direction(entry["source_direction"], spacing),
            "name": entry["name"],
            "label": entry["label"],
        }
        if "orbit_axis" in entry:
            beam.update(
                index=entry["index"],
                gantry=entry["gantry"],
                couch=entry["couch"],
                orbit=(
                    _to_viewer_direction(entry["orbit_u"], spacing),
                    _to_viewer_direction(entry["orbit_w"], spacing),
                ),
                orbit_axis=_to_viewer_direction(entry["orbit_axis"], spacing),
            )
        if edited:
            beam["pending"] = entry["pending"]
        beams.append(beam)
    return beams


class ViewingWidget(WorkspaceWidget):
    """Composite slice viewer bound to a :class:`WorkspaceManager`.

    Derives viewer-ready arrays from the workspace ``ct``, ``cst`` and ``result``
    objects and drives the embedded rendering widgets.  Provides:

    - Plane selection (Axial/Sagittal/Coronal), overlays and isolines
    - Window/level, colormap and opacity controls
    - Dynamic VOI list with visibility and color selection

    The viewer updates automatically whenever the workspace changes -- populate
    the :class:`WorkspaceManager` instead of calling the deprecated
    ``set_data``/``set_vois``/``set_masks`` shims directly.
    """

    # Signals to integrate with the rest of the app
    plane_changed = Signal(str)  # "Axial" | "Sagittal" | "Coronal"
    global_max_toggled = Signal(bool)
    isolines_toggled = Signal(bool)
    overlay_toggled = Signal(str, bool)  # overlay name, checked
    voi_toggled = Signal(str, bool)  # voi name, checked
    vois_selection_changed = Signal(list)  # list[str] of selected VOIs
    voi_metadata_changed = Signal(str)  # voi name whose metadata was edited

    # Only the data, the computed result and the beam geometry drive the
    # display; of the dij, only its scenario labels are shown.
    _watched_keys = ("ct", "cst", "pln", "stf", "dij", "result")

    def __init__(
        self,
        workspace: Optional[WorkspaceManager] = None,
        parent: Optional[QWidget] = None,
        build_layout: bool = True,
    ) -> None:
        super().__init__(workspace, parent)

        self._vois: list[VOI] = []
        self._has_data = False
        # Identity-based caches of derived (transposed) arrays.  The workspace
        # notifies on every write (e.g. per objective edit), but the underlying
        # images rarely change; converting a full CT / all VOI masks per
        # notification would block the GUI thread with large memcopies.
        self._ct_cache: Optional[tuple[object, np.ndarray]] = None
        self._mask_cache: dict[str, tuple[object, np.ndarray]] = {}
        self._quantity_cache: dict[str, tuple[object, object]] = {}
        #: Beam angles edited in a plan form but not applied yet (see set_beam_editor).
        self._edited_angles: Optional[tuple[list[float], list[float]]] = None
        self._beam_editor: Optional[Callable[[int, float], None]] = None
        #: Runs a probabilistic analysis (see set_probabilistic_runner).
        self._probabilistic_runner: Optional[Callable[[], None]] = None
        #: Scenario labels of each result by its tag, by flat scenario index.
        self._scenario_labels: dict[str, list[str]] = {}

        # Create and wire the four sub-widgets.  Whether they are arranged here
        # (standalone use) or placed individually by a host window (e.g. the
        # MainWindow's matRad-style panels) is controlled by ``build_layout``.
        self.vis_widget = VisualizationWidget()
        self.vis_widget.overlay_toggled.connect(self.overlay_toggled)
        self.vis_widget.isolines_toggled.connect(self.isolines_toggled)
        self.vis_widget.isocenter_toggled.connect(self._on_isocenter_toggled)
        self.vis_widget.beams_toggled.connect(self._on_beams_toggled)
        self.vis_widget.orientation_toggled.connect(self._on_orientation_toggled)
        self.vis_widget.quantity_changed.connect(self._on_quantity_changed)
        self.vis_widget.isolines_set.connect(self._on_isolines_set)
        self.vis_widget.recenter_requested.connect(self._on_recenter)
        self.vis_widget.show_analysis_requested.connect(self._on_show_analysis)
        self.vis_widget.probabilistic_analysis_requested.connect(self._on_probabilistic_analysis)
        self.vis_widget.show_sequence_requested.connect(self._on_show_sequence)
        self._sequence_window = None
        self._shown_sequence = None

        self.quantity_widget = QuantityWidget(self)

        self.opts_widget = ViewerOptionsWidget()
        self.opts_widget.mode_changed.connect(self._on_mode_changed)
        self.opts_widget.colormap_changed.connect(self._on_colormap_changed)
        self.opts_widget.window_level_changed.connect(self._on_window_level_changed)
        self.opts_widget.opacity_changed.connect(self._on_opacity_changed)
        self.opts_widget.reset_requested.connect(self._on_reset_options)
        self.opts_widget.local_range_requested.connect(self._on_use_local_min_max)

        self.vois_widget = VOIsWidget()
        self.vois_widget.set_machine_provider(self._plan_machine)
        self.vois_widget.set_bio_model_provider(self._plan_bio_model)
        self.vois_widget.set_engine_provider(self._plan_engine)
        self.vois_widget.set_color_writer(self._write_voi_color)
        self.vois_widget.voi_toggled.connect(self._on_voi_toggled)
        self.vois_widget.selection_changed.connect(self.vois_selection_changed)
        self.vois_widget.color_changed.connect(self._on_voi_color_changed)
        self.vois_widget.metadata_changed.connect(self.voi_metadata_changed)
        self.vois_widget.voi_replaced.connect(self._on_voi_replaced)

        # Wire viewer signals to quantity widget
        self.quantity_widget.connect_viewer_signals(self)
        self.quantity_widget.range_changed.connect(self._on_range_changed)
        self.quantity_widget.beam_angle_changed.connect(self._on_beam_angle_changed)

        if build_layout:
            self._build_default_layout()

        # First render from the (possibly already populated) workspace
        self.initialize()

    @staticmethod
    def _group(title: str, content: QWidget) -> QGroupBox:
        """Wrap *content* in a titled group box (the sub-widgets are bare)."""
        box = QGroupBox(title)
        lay = QVBoxLayout(box)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(content)
        return box

    def _build_default_layout(self) -> None:
        """Arrange the sub-widgets in the standalone 3-panel layout."""
        root_layout = QHBoxLayout(self)

        # --- Left Panel: Visualization ---
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(6, 6, 6, 6)
        left_layout.addWidget(self._group("Visualization", self.vis_widget))
        left_layout.addStretch(1)
        root_layout.addWidget(left_panel, 0)

        # --- Center: Quantity Widget ---
        root_layout.addWidget(self.quantity_widget, 1)

        # --- Right Panel: Viewer Options + VOIs ---
        right_panel = QWidget()
        right_panel.setFixedWidth(320)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(6, 6, 6, 6)
        right_layout.addWidget(self._group("Viewer Options", self.opts_widget))
        right_layout.addWidget(self._group("VOIs", self.vois_widget))
        root_layout.addWidget(right_panel, 0)

    # --- Workspace-driven update --------------------------------------
    def _do_update(self, changed_keys: list) -> None:
        """Derive viewer arrays from the workspace and drive the child widgets."""
        ws = self.workspace
        self._update_probabilistic_button()
        full = not changed_keys
        if full or "dij" in changed_keys or "result" in changed_keys:
            self._apply_scenario_labels(ws.dij, ws.result_entries())
        ct = ws.ct
        if ct is None:
            # Workspace was cleared: drop the previous patient's display state
            # instead of keeping stale images/VOIs on screen.
            self._clear_data()
            return

        data_changed = full or "ct" in changed_keys or "result" in changed_keys
        cst_changed = full or "cst" in changed_keys or "ct" in changed_keys
        # The beam axes are anchored to the (target-derived) isocenter, so a new
        # structure set moves them as much as a new plan does.
        beams_changed = cst_changed or "pln" in changed_keys or "stf" in changed_keys

        if data_changed:
            self._apply_ct_and_result(ct, ws.cst, ws.result_entries())
            self._has_data = True
            has_sequence = bool(
                isinstance(ws.result, PlanResult)
                and ws.result.sequence is not None
                and ws.result.sequence.beams
            )
            self.vis_widget.set_sequence_enabled(has_sequence)

        if cst_changed:
            self._apply_vois(ws.cst)

        if data_changed or beams_changed:
            self._apply_beams(ct, ws.cst, ws.pln, ws.stf)

    def _apply_scenario_labels(self, dij, entries=()) -> None:
        # Each result's own labels: it can stem from another scenario set than the current dij
        labels = {
            tag: scenario_labels(result)
            for tag, result in entries
            if result.scenario_labels is not None
        }
        if "" not in labels and hasattr(dij, "scenario_labels"):
            labels[""] = scenario_labels(None, dij)
        self._scenario_labels = labels
        self.vis_widget.set_scenario_labels(labels)

    def _clear_data(self) -> None:
        self._has_data = False
        self._ct_cache = None
        self._quantity_cache.clear()
        self._mask_cache.clear()
        self._vois = []
        self.vois_widget.set_vois([])
        self.quantity_widget.clear_data()
        self.vis_widget.update_quantity_selector([], None)
        self.vis_widget.set_sequence_enabled(False)
        self.vis_widget.set_beams_available(False)

    def _ct_array(self, ct: CT) -> np.ndarray:
        """Get the transposed CT array, reusing the cache for an unchanged image."""
        if self._ct_cache is not None and self._ct_cache[0] is ct.cube_hu:
            return self._ct_cache[1]
        ct_arr = np.transpose(sitk.GetArrayFromImage(ct.cube_hu), (0, 2, 1))
        self._ct_cache = (ct.cube_hu, ct_arr)
        return ct_arr

    def _display_arrays(
        self,
        results: PlanResult | Sequence[tuple[str, PlanResult]] | None,
        reference: Optional[sitk.Image] = None,
    ) -> dict | None:
        """Viewer-ready arrays of the *results*, reusing per-quantity conversions by identity.

        *results* are ``(tag, result)`` pairs (see
        :meth:`~pyRadPlan.gui.workspace.WorkspaceManager.result_entries`) or a single
        result; their quantities are listed under
        :func:`~pyRadPlan.gui.widgets._display_names.result_key`.  Quantities on another
        grid than *reference* (the CT) are resampled onto it.

        A stored :class:`~pyRadPlan.result.PlanResult` is replaced (not mutated) on
        every optimization/recalculation, and a snapshot shares the images of the
        result it copies, so unchanged cubes are not converted again.
        """
        if isinstance(results, PlanResult):
            results = [("", results)]
        if not results:
            self._quantity_cache.clear()
            return None
        cache: dict[str, tuple[object, object]] = {}
        processed: dict = {}
        entries: list[tuple[str, object]] = []
        for tag, result in results:
            entries += [
                (result_key(tag, name), qd.values) for name, qd in result.quantities.items()
            ]
            entries += [
                (result_key(tag, f"{name}_beam"), tuple(qd.values for qd in qds))
                for name, qds in result.beam_quantities.items()
            ]
            entries += [
                (
                    result_key(tag, f"{name}_scenario"),
                    tuple(None if qd is None else qd.values for qd in qds),
                )
                for name, qds in result.scenario_quantities.items()
                if any(qd is not None for qd in qds)
            ]
        for key, images in entries:
            cached = self._quantity_cache.get(key)
            if cached is None or not _same_images(cached[0], images):
                # A snapshot lists the images of the result it copies under its own keys.
                known = (*cache.values(), *self._quantity_cache.values())
                cached = next((c for c in known if _same_images(c[0], images)), None)
            cache[key] = cached or (images, _display_array(images, reference))
            processed[key] = cache[key][1]
        self._quantity_cache = cache
        return processed

    def _apply_ct_and_result(self, ct: CT, cst, results) -> None:
        if self._ct_cache is None or self._ct_cache[0] is not ct.cube_hu:
            # Quantities on another grid were resampled onto the previous CT.
            self._quantity_cache.clear()
        ct_arr = self._ct_array(ct)
        quantity_data = self._display_arrays(results, ct.cube_hu)
        overlay_units, overlay_labels = _build_overlay_meta(quantity_data)
        isocenter_vox = _isocenter_vox(ct, plan_iso_centers(self.workspace.pln, cst))

        self.quantity_widget.set_ct_geometry(
            ct.cube_hu.GetOrigin(), ct.cube_hu.GetSpacing(), ct.cube_hu.GetDirection()
        )
        self.quantity_widget.set_data(
            ct_arr,
            quantity_data,
            overlay_units,
            isocenter_vox,
            overlay_label=overlay_labels,
        )

        quantities = self.quantity_widget.get_available_quantities()
        active_quantity = default_quantity_key(quantities)
        if active_quantity is not None:
            self.quantity_widget.set_active_quantity(active_quantity)

        self.vis_widget.update_quantity_selector(quantities, active_quantity)

        mode = "quantity" if self.opts_widget.cmap_mode_btn.isChecked() else "ct"
        self._sync_ui_to_mode(mode)

    def _plan_machine(self) -> Optional[object]:
        """
        Machine base data of the workspace plan, whose tissue classes the editor offers.

        None if there is no plan or the base data cannot be loaded. Resolved on demand,
        since this widget does not watch the plan; a machine named by the plan is reduced
        to what the editor reads off it, see
        :func:`~pyRadPlan.gui.widgets._tissue_params.load_machine_quietly`.
        """
        machine = getattr(self._ws.pln, "machine", None)
        if machine is None:
            return None
        if not isinstance(machine, str):
            return machine  # the plan already carries the loaded machine
        return load_machine_quietly(getattr(self._ws.pln, "radiation_mode", ""), machine)

    def _plan_bio_model(self) -> Optional[object]:
        """Biological model of the workspace plan, whose own tissue classes the editor offers."""
        return getattr(self._ws.pln, "bio_model", None)

    def _plan_engine(self) -> Optional[type]:
        """Dose engine class of the workspace plan (its own or the default), None if none."""
        return plan_dose_engine(self._ws.pln)

    def _apply_beams(self, ct: CT, cst, pln, stf) -> None:
        """Hand the beam axes to the viewer and enable the toggle when there are any.

        Beam angles edited but not applied yet are drawn in place of the plan's,
        each changed beam flagged ``pending``.
        """
        iso_centers = plan_iso_centers(pln, cst)
        self.quantity_widget.set_isocenter(_isocenter_vox(ct, iso_centers))
        edited = self._edited_angles if pln is not None else None
        draft = None
        if edited is not None:
            draft = {"gantry_angles": list(edited[0]), "couch_angles": list(edited[1])}
        try:
            geometry = beam_geometry(pln, stf, cst, draft, iso_centers=iso_centers)
            beams = _viewer_beams(ct, geometry, edited=draft is not None)
        except Exception:  # noqa: BLE001 - the overlay must never break the viewer
            logger.warning("Could not derive the beam geometry for the viewer", exc_info=True)
            beams = []
        self.quantity_widget.set_beams(beams)
        self.vis_widget.set_beams_available(bool(beams))

    def _apply_vois(self, cst: Optional[StructureSet]) -> None:
        vois = list(cst.vois) if cst is not None else []
        self._vois = vois
        self.vois_widget.set_vois(vois)
        self.quantity_widget.set_voi_colors(self.vois_widget.get_voi_colors())
        self.quantity_widget.set_masks({voi.name: self._mask_array(voi) for voi in vois})
        self._prune_mask_cache({voi.name for voi in vois})

    def _mask_array(self, voi: VOI) -> np.ndarray:
        """Get the transposed mask array, reusing the cache for an unchanged mask."""
        cached = self._mask_cache.get(voi.name)
        if cached is not None and cached[0] is voi.mask:
            return cached[1]
        arr = np.transpose(sitk.GetArrayFromImage(voi.mask), (0, 2, 1))
        self._mask_cache[voi.name] = (voi.mask, arr)
        return arr

    def _prune_mask_cache(self, names: set) -> None:
        for name in list(self._mask_cache):
            if name not in names:
                del self._mask_cache[name]

    def selected_vois(self) -> list[str]:
        """Return the list of currently checked VOIs by name."""
        return self.vois_widget.selected_vois()

    # --- Deprecated direct-population API (pre-workspace, kept as shims) ---
    def set_data(
        self,
        ct_volume,
        quantity_volume=None,
        overlay_unit="Gy",
        overlay_label=None,
        isocenter=None,
    ) -> None:
        """Forward data assignment to the internal quantity widget.

        .. deprecated:: 0.5
            Populate the :class:`~pyRadPlan.gui.workspace.WorkspaceManager`
            instead; the viewer derives its display from the workspace.
        """
        warnings.warn(
            "ViewingWidget.set_data is deprecated; populate the WorkspaceManager instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.quantity_widget.set_data(
            ct_volume, quantity_volume, overlay_unit, isocenter, overlay_label=overlay_label
        )
        quantities = self.quantity_widget.get_available_quantities()
        active_quantity = self.quantity_widget._active_quantity_name
        self.vis_widget.update_quantity_selector(quantities, active_quantity)
        mode = "quantity" if self.opts_widget.cmap_mode_btn.isChecked() else "ct"
        self._sync_ui_to_mode(mode)

    def set_masks(self, masks: dict[str, np.ndarray]) -> None:
        """Assign VOI masks for contour display.

        .. deprecated:: 0.5
            Populate the :class:`~pyRadPlan.gui.workspace.WorkspaceManager`
            instead; masks are derived from the workspace ``cst``.
        """
        warnings.warn(
            "ViewingWidget.set_masks is deprecated; populate the WorkspaceManager instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.quantity_widget.set_masks(masks)

    def set_vois(self, vois: list[VOI], checked=None) -> None:
        """Populate the VOIs section with checkboxes.

        .. deprecated:: 0.5
            Populate the :class:`~pyRadPlan.gui.workspace.WorkspaceManager`
            instead; VOIs are derived from the workspace ``cst``.
        """
        warnings.warn(
            "ViewingWidget.set_vois is deprecated; populate the WorkspaceManager instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self._vois = list(vois)
        self.vois_widget.set_vois(self._vois, checked)
        self.quantity_widget.set_voi_colors(self.vois_widget.get_voi_colors())

    # --- Helpers ---
    def _on_voi_toggled(self, name: str, checked: bool) -> None:
        self.voi_toggled.emit(name, checked)
        # selection_changed is emitted by vois_widget directly

    def _on_voi_replaced(self, old_voi, new_voi) -> None:
        """Write the metadata edited in the VOI editor to the workspace ``cst``.

        The edited type, overlap priority and tissue go through
        :meth:`~pyRadPlan.app.Session.update_structure` (the editor has already asked
        about tissue errors), addressing the structure by its position, which recreates
        the VOI in the structure set; the stored VOI then replaces the editor's in the VOI
        list. While a calculation runs, the session refuses structure edits, so the edit is
        applied once the calculation has ended, unless another structure set has been
        loaded meanwhile.
        The write is wrapped in :meth:`hold_updates` so this widget does not rebuild (and
        reset the VOI selection) from its own change, while peer widgets refresh.
        """
        name = old_voi.name
        position = next((i for i, v in enumerate(self._vois) if v is old_voi), None)
        self._vois = [new_voi if v is old_voi else v for v in self._vois]
        changes = {
            "type": new_voi.voi_type,
            "overlap_priority": new_voi.overlap_priority,
            "tissue": new_voi.tissue_properties,
        }
        queued_cst = self._ws.cst

        def apply() -> None:
            cst = self._ws.cst
            if cst is None or cst is not queued_cst or position is None:
                logger.warning("Dropped the edit of structure %r: the structure set changed", name)
                return
            if not 0 <= position < len(cst.vois) or cst.vois[position].name != name:
                logger.warning("Dropped the edit of structure %r: it is no longer there", name)
                return
            try:
                with self.hold_updates():
                    self._ws.session.update_structure(
                        position, changes, apply_anyway=True, detail=False
                    )
            except (PreconditionError, LookupError, ValueError, TypeError):
                logger.exception("Rejected VOI type change for %r", name)
                return
            stored = cst.vois[position]
            self._vois = [stored if v is new_voi else v for v in self._vois]
            self.vois_widget.replace_voi(name, stored)

        self._ws.session.call_when_idle(apply)

    def _write_voi_color(self, voi: VOI, rgb: tuple) -> None:
        """Set a picked colour through the session (a display edit, also during a run)."""
        cst = self._ws.cst
        position = next((i for i, v in enumerate(self._vois) if v is voi), None)
        if (
            cst is not None
            and position is not None
            and position < len(cst.vois)
            and cst.vois[position].name == voi.name
        ):
            self._ws.session.update_structure(position, {"color": rgb}, detail=False)
        else:
            voi.color = rgb

    def _on_voi_color_changed(self, name: str, rgb: tuple) -> None:
        """Re-propagate updated colors to quantity widget for contour redraw."""
        if hasattr(self.quantity_widget, "set_voi_colors"):
            self.quantity_widget.set_voi_colors(self.vois_widget.get_voi_colors())

    def set_plane(self, plane: str) -> None:
        """Programmatically set the active plane by its display name."""
        self.quantity_widget.set_plane(plane)

    def _on_isocenter_toggled(self, checked: bool) -> None:
        self.quantity_widget.set_isocenter_visible(checked)

    def _on_beams_toggled(self, checked: bool) -> None:
        self.quantity_widget.set_beams_visible(checked)

    def _on_orientation_toggled(self, checked: bool) -> None:
        self.quantity_widget.set_orientation_visible(checked)

    def set_beam_editor(self, editor: Optional[Callable[[int, float], None]]) -> None:
        """Route dragged beam angles to *editor* instead of writing them to the plan.

        *editor* is called with the beam's index and new gantry angle, e.g. a plan
        form's ``set_gantry_angle``, so a drag becomes an edit that is applied with
        the form.  Pass the form's edited angles to :meth:`set_edited_beam_angles`
        to draw them.  ``None`` (the default) writes drags straight to the plan.
        """
        self._beam_editor = editor

    def set_probabilistic_runner(self, runner: Optional[Callable[[], None]]) -> None:
        """Run probabilistic analyses with *runner* (e.g. the workflow widget's).

        The runner asks for the settings and runs the analysis; its host shows the result
        with :meth:`show_probabilistic_analysis`. Without one (the default) the
        "Probabilistic analysis…" button stays disabled.
        """
        self._probabilistic_runner = runner
        self._update_probabilistic_button()

    def _update_probabilistic_button(self) -> None:
        if self._probabilistic_runner is None:
            self.vis_widget.set_probabilistic_enabled(False)
            return
        available = available_actions(self.workspace.present())["probabilistic_analysis"]
        self.vis_widget.set_probabilistic_enabled(
            available, "Needs the beams (steering information) and an optimized result"
        )

    def _on_probabilistic_analysis(self) -> None:
        if self._probabilistic_runner is None:
            return
        session = getattr(self.workspace, "session", None)
        last = session.last_probabilistic_analysis() if session is not None else None
        if last is not None:
            choice = self._ask_show_or_rerun(last)
            if choice == "show":
                self.show_probabilistic_analysis()
                return
            if choice != "new":
                return
        self._probabilistic_runner()

    def _ask_show_or_rerun(self, summary: dict) -> str:
        """Offer the kept analysis of the active result or a new run: ``show`` / ``new`` / ``""``."""
        box = QMessageBox(self)
        box.setWindowTitle("Probabilistic Analysis")
        box.setIcon(QMessageBox.Icon.Question)
        box.setText("This result already has a probabilistic analysis.")
        box.setInformativeText(probabilistic_settings_text(summary))
        show = box.addButton("Show last analysis", QMessageBox.ButtonRole.AcceptRole)
        new = box.addButton("New run…", QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(show)
        box.exec()
        clicked = box.clickedButton()
        return "show" if clicked is show else "new" if clicked is new else ""

    def show_probabilistic_analysis(self) -> None:
        """Open the plan analysis on its DVH Bands tab."""
        self._analysis_window = None
        self._on_show_analysis()
        window = getattr(self, "_analysis_window", None)
        if window is not None:
            window.widget.show_bands_tab()

    def set_edited_beam_angles(
        self, angles: Optional[tuple[Sequence[float], Sequence[float]]]
    ) -> None:
        """Draw the beams at these ``(gantry, couch)`` angles until they are applied.

        ``None`` draws the plan's beams.
        """
        self._edited_angles = (
            None
            if angles is None
            else ([float(a) for a in angles[0]], [float(a) for a in angles[1]])
        )
        ct = self._ws.ct
        if ct is not None:
            self._apply_beams(ct, self._ws.cst, self._ws.pln, self._ws.stf)

    def _on_beam_angle_changed(self, index: int, gantry: float) -> None:
        """Hand a beam's dragged gantry angle to the beam editor, or write it to the plan."""
        if self._beam_editor is not None:
            self._beam_editor(index, gantry)
            return
        pln = self._ws.pln
        angles = plan_beam_angles(pln)
        if angles is None or not 0 <= index < angles[0].size:
            return
        gantry_angles = [float(angle) for angle in angles[0]]
        gantry_angles[index] = float(gantry)
        prop_stf = {**pln.prop_stf, "gantry_angles": gantry_angles}
        self._ws.pln = pln.model_copy(update={"prop_stf": prop_stf})

    def _on_isolines_set(self, levels: list[float]) -> None:
        self.quantity_widget.set_isolines(levels)

    def _on_recenter(self) -> None:
        self.quantity_widget.recenter_to_isocenter()

    def _on_quantity_changed(self, name: str) -> None:
        """Update the active quantity in the widget."""
        self.quantity_widget.set_active_quantity(name)
        # Only update UI limits if we are already in quantity/Quantity mode
        if self.opts_widget.cmap_mode_btn.isChecked():
            # Just update the range limits
            dmin, dmax = self.quantity_widget.get_data_range("quantity")
            # We need to update the opts widget limits, but not reset everything
            # The sync_ui method does a lot, maybe too much?
            # Let's reuse sync_ui for now as it sets ranges based on data
            wl = self.quantity_widget.get_window_level("quantity")
            cmap = self.quantity_widget.get_colormap("quantity")
            self.opts_widget.sync_ui("quantity", (dmin, dmax), wl, cmap)

    def _on_mode_changed(self, mode: str) -> None:
        # Switch active mode in quantity widget
        self.quantity_widget.set_active_mode(mode)
        # Sync UI controls
        self._sync_ui_to_mode(mode)

    def _on_colormap_changed(self, name: str, mode: str) -> None:
        self.quantity_widget.set_colormap(name, mode)

    def _on_window_level_changed(self, center: float, width: float, mode: str) -> None:
        self.quantity_widget.set_window_level(center, width, mode)

    def _on_opacity_changed(self, value: float) -> None:
        self.quantity_widget.set_opacity(value)

    def _sync_ui_to_mode(self, mode: str) -> None:
        """Update UI controls to reflect settings for the given mode."""
        # Get data range for limits
        dmin, dmax = self.quantity_widget.get_data_range(mode)
        wl = self.quantity_widget.get_window_level(mode)
        cmap = self.quantity_widget.get_colormap(mode)

        self.opts_widget.sync_ui(mode, (dmin, dmax), wl, cmap)

    def _on_range_changed(self, min_val: float, max_val: float) -> None:
        # This signal comes from QuantityWidget with slice data range.
        pass

    def _on_reset_options(self) -> None:
        """Reset all viewer options to defaults."""
        # Reset quantity widget state
        self.quantity_widget.reset_options()

        # Reset UI controls
        self.opts_widget.reset_ui()
        self.quantity_widget.set_active_mode("quantity")

        self._sync_ui_to_mode("quantity")

    def _on_use_local_min_max(self) -> None:
        """Set range to min/max of current data."""
        mode = "quantity" if self.opts_widget.cmap_mode_btn.isChecked() else "ct"
        dmin, dmax = self.quantity_widget.get_current_slice_range(mode)

        # Update range spinboxes in opts widget
        self.opts_widget.set_range_values(dmin, dmax)

    def _on_show_analysis(self) -> None:
        """Show the Analysis window with all quantities and masks."""
        # Deferred: _analysis_win imports the widgets package, which imports this module.
        from pyRadPlan.gui.windows._analysis_win import show_analysis  # noqa: PLC0415

        quantities = self.quantity_widget._quantities
        if not quantities:
            return

        masks = self.quantity_widget._masks
        if not masks:
            return

        initial_quantity = self.quantity_widget._active_quantity_name or ""
        initial_vois = list(self.selected_vois())
        voi_colors = self.vois_widget.get_voi_colors()
        voi_types = {v.name: getattr(v, "voi_type", "") for v in self._vois}
        viewer = self.quantity_widget
        ct_geometry = {
            "origin": viewer._ct_origin,
            "spacing": viewer._ct_spacing,
            "direction": viewer._ct_direction,
        }

        self._analysis_window = show_analysis(
            quantities=quantities,
            masks=masks,
            parent=self,
            overlay={"voi_colors": voi_colors},
            overlay_units=self.quantity_widget._overlay_units,
            overlay_labels=self.quantity_widget._overlay_labels,
            initial_quantity=initial_quantity,
            initial_vois=initial_vois,
            voi_types=voi_types,
            scenario_labels=self._scenario_labels,
            axes="zxy",
            ct=viewer._ct,
            ct_geometry=ct_geometry,
            dvh_bands=self._dvh_bands(),
        )

    def _dvh_bands(self) -> dict:
        """DVH bands the workspace's session sampled for the shown results, by quantity key."""
        session = getattr(self.workspace, "session", None)
        return session.dvh_band_collections() if session is not None else {}

    def _on_show_sequence(self) -> None:
        """Show the delivery sequence viewer for the workspace's sequenced result."""
        result = self.workspace.result
        if not isinstance(result, PlanResult) or result.sequence is None:
            return

        initial_beam_ix = None
        active_name = self.quantity_widget._active_quantity_name or ""
        match = re.search(r"_beam (\d+)$", active_name)
        if match:
            initial_beam_ix = int(match.group(1))

        context = SequenceViewContext(
            stf=self.workspace.stf,
            result=result,
            ct=self.workspace.ct,
            cst=self.workspace.cst,
        )

        if self._sequence_window is not None:
            if result.sequence is not self._shown_sequence:
                self._sequence_window.viewer.set_sequence(
                    result.sequence, stf=self.workspace.stf, context=context
                )
                self._shown_sequence = result.sequence
            if initial_beam_ix is not None:
                self._sequence_window.viewer.set_current_beam(initial_beam_ix)
            self._sequence_window.show()
            self._sequence_window.raise_()
            self._sequence_window.activateWindow()
            return

        self._sequence_window = show_sequence_viewer(
            result.sequence,
            stf=self.workspace.stf,
            initial_beam_ix=initial_beam_ix,
            context=context,
        )
        self._shown_sequence = result.sequence


def probabilistic_settings_text(summary: dict) -> str:
    """One line per setting of a probabilistic analysis summary, for a dialog."""
    settings = summary.get("settings", {})
    seed = settings.get("seed")
    sd = ", ".join(f"{v:g}" for v in settings.get("setup_sd", []))
    lines = [
        f"{summary['num_scenarios']} scenarios ({settings.get('scenario_model', 'random')} "
        f"sampling, seed {'random' if seed is None else seed})",
        f"Setup SD x, y, z: {sd} mm",
        f"Range SD: {settings.get('range_abs_sd', 0):g} mm + {settings.get('range_rel_sd', 0):g} %",
    ]
    return "\n".join(lines)
