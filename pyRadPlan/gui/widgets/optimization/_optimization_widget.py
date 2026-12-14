"""Optimization objectives editor widget for the pyRadPlan GUI.

Python translation of matRad's ``matRad_OptimizationWidget``: a per-VOI editor of
the optimization objectives stored on the structure set (``cst``).  Each row binds
one objective on one VOI; the user can change the objective type, its penalty
(priority), its quantity, its robustness (how it is combined over uncertainty scenarios) and its
numeric parameters, and add or remove objectives. A "Change all
quantities" selector above the table sets one quantity on the objectives of all VOIs at once.
Constraints are intentionally out of scope because pyRadPlan currently ships objectives only.
"""

from __future__ import annotations

import json
from typing import Any, Optional

import SimpleITK as sitk

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMenu,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from pyRadPlan.app import PreconditionError
from pyRadPlan.app._objectives import objectives_of, reference_values
from pyRadPlan.optimization.objectives import Objective, get_available_objectives
from pyRadPlan.quantities import get_available_quantities
from pyRadPlan.gui.workspace import WorkspaceManager
from .._base import AdaptiveDoubleSpinBox, CompactComboBox, WorkspaceWidget
from .._display_names import (
    add_identified_item,
    robustness_display_name,
    select_identifier,
    show_identifiers_when_open,
)
from ..ai import ai_disabled_reason

_ROBUSTNESS_TOOLTIP = (
    "How the objective is combined over the scenarios of the dose influence data; "
    "'None' uses the nominal scenario only"
)


class OptimizationWidget(WorkspaceWidget):
    """Editor for the optimization objectives held on the workspace ``cst``.

    Binds to a :class:`~pyRadPlan.gui.workspace.WorkspaceManager` and rebuilds a
    table (one row per VOI/objective pair) whenever ``ct`` or ``cst`` change.
    Edits go through the objectives editor of the workspace's session
    (:meth:`~pyRadPlan.app.Session.objectives_edit`), which validates them and writes
    ``workspace.cst``, inside :meth:`~WorkspaceWidget.hold_updates` so other widgets are
    notified while this widget does not re-enter its own update.

    Parameters
    ----------
    workspace:
        Shared :class:`WorkspaceManager`.  Falls back to the process-wide
        singleton when *None*.
    parent:
        Optional Qt parent widget.
    """

    _watched_keys = ("ct", "cst", "pln", "result")

    # All objectives are listed together, sorted/grouped by VOI; the VOI label is
    # shown once on the first row of each group.
    _COL_VOI = 0
    _COL_OBJECTIVE = 1
    _COL_PENALTY = 2
    _COL_QUANTITY = 3
    _COL_ROBUSTNESS = 4
    _COL_PARAMS = 5
    _COL_REMOVE = 6
    _COLUMNS = ("VOI", "Objective", "Penalty", "Quantity", "Robustness", "Parameters", "")
    #: Widths of the closed combo boxes, in characters; longer names are elided.
    _OBJECTIVE_CHARACTERS = 9
    _QUANTITY_CHARACTERS = 5
    _ROBUSTNESS_CHARACTERS = 7

    def __init__(
        self,
        workspace: Optional[WorkspaceManager] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(workspace, parent)
        self._available = list(get_available_objectives(selectable_only=True))
        self._setup_ui()
        self.initialize()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        controls = QHBoxLayout()
        self._cmb_voi = QComboBox()
        self._cmb_voi.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        # The selector chooses which VOI a newly added objective belongs to.
        self._btn_add = QPushButton("+ Add objective")
        self._btn_add.clicked.connect(self._on_add_objective)
        self._btn_ai = QPushButton("✨ AI")
        self._btn_ai.clicked.connect(self._on_ai_objectives)
        controls.addWidget(QLabel("VOI:"))
        controls.addWidget(self._cmb_voi)
        controls.addWidget(self._btn_add)
        controls.addWidget(self._btn_ai)
        controls.addStretch()
        # Shortcut setting one quantity on every objective at once; the per-row
        # Quantity column keeps individual overrides possible.
        self._btn_all_quantity = QToolButton()
        self._btn_all_quantity.setText("Change all quantities…")
        self._btn_all_quantity.setFocusPolicy(Qt.StrongFocus)
        self._btn_all_quantity.setPopupMode(QToolButton.InstantPopup)
        self._btn_all_quantity.setToolTip(
            "Set the quantity of the objectives of all VOIs at once.\n"
            "Objectives that cannot use it (e.g. the POLO objectives) keep theirs.\n"
            "Single objectives can still be changed in the Quantity column below."
        )
        quantity_menu = QMenu(self._btn_all_quantity)
        quantity_menu.setToolTipsVisible(True)
        for identifier, quantity in get_available_quantities().items():
            action = quantity_menu.addAction(quantity.name)
            action.setData(identifier)
            action.setToolTip(identifier)
            action.triggered.connect(
                lambda _checked=False, q=identifier: self._set_all_quantities(q)
            )
        self._btn_all_quantity.setMenu(quantity_menu)
        controls.addWidget(self._btn_all_quantity)
        # Plan-wide objective count.
        self._lbl_count = QLabel("0 objectives")
        controls.addWidget(self._lbl_count)
        root.addLayout(controls)

        self._table = QTableWidget(0, len(self._COLUMNS))
        self._table.setHorizontalHeaderLabels(self._COLUMNS)
        self._table.verticalHeader().setVisible(False)
        header = self._table.horizontalHeader()
        # Size every column to its content and let the table scroll horizontally
        # rather than squeezing the spinbox cells until their arrows overrun the
        # value. The last section is not stretched for the same reason.
        for col in range(len(self._COLUMNS)):
            header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        header.setStretchLastSection(False)
        # Smooth (per-pixel) scrolling in both directions; per-item scrolling
        # jumps by whole rows, which looks erratic with the tall widget cells.
        self._table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self._table.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        # Every cell holds an editor widget, so a cell selection highlight only
        # draws a stray square around it. Disable selection and the focus frame.
        self._table.setSelectionMode(QAbstractItemView.NoSelection)
        self._table.setFocusPolicy(Qt.NoFocus)
        self._table.setShowGrid(False)
        root.addWidget(self._table)

        self._lbl_status = QLabel("")
        root.addWidget(self._lbl_status)

    # ------------------------------------------------------------------
    # Workspace -> UI synchronisation
    # ------------------------------------------------------------------

    def _do_update(self, _changed_keys: list) -> None:
        cst = self._ws.cst
        self._rebuild_voi_combo(cst)
        self._rebuild_table(cst)
        self._update_ai_button()

    def _update_ai_button(self) -> None:
        # Re-checked on every workspace update so a provider key added to the
        # environment (or .env) mid-session enables the button.
        ai_blocked = ai_disabled_reason()
        ready = ai_blocked is None and self._ws.cst is not None and self._ws.pln is not None
        self._btn_ai.setEnabled(ready)
        if ai_blocked:
            self._btn_ai.setToolTip(ai_blocked)
        elif self._ws.cst is None:
            self._btn_ai.setToolTip("Load a structure set first")
        elif self._ws.pln is None:
            self._btn_ai.setToolTip("Configure a plan first")
        else:
            tip = "Suggest objectives for all VOIs using an LLM"
            if self._reference_dose_options():
                tip += "; result doses can provide QIs to adapt the current objectives"
            self._btn_ai.setToolTip(tip)

    def _rebuild_voi_combo(self, cst) -> None:
        previous = self._cmb_voi.currentData()
        self._cmb_voi.blockSignals(True)
        self._cmb_voi.clear()
        if cst is not None:
            for idx, voi in enumerate(cst.vois):
                self._cmb_voi.addItem(f"{voi.name} ({voi.voi_type})", idx)
            if previous is not None:
                restored = self._cmb_voi.findData(previous)
                if restored >= 0:
                    self._cmb_voi.setCurrentIndex(restored)
        self._cmb_voi.blockSignals(False)
        self._btn_add.setEnabled(cst is not None and self._cmb_voi.count() > 0)

    def _rebuild_table(self, cst) -> None:
        self._table.setRowCount(0)
        if cst is None:
            self._set_status("No structure set loaded")
            self._update_count(cst)
            return

        for voi_idx, voi in enumerate(cst.vois):
            objectives = self._iter_objectives(voi)
            for obj_idx, obj in enumerate(objectives):
                # Show the VOI label only on the first row of each group.
                label = f"{voi.name} ({voi.voi_type})" if obj_idx == 0 else ""
                self._insert_row(voi_idx, obj_idx, obj, label)
        self._set_status("")
        self._update_count(cst)

    def _shared_quantity(self, cst) -> Optional[str]:
        """Return the quantity all objectives agree on, or *None* for none or a mix."""
        if cst is None:
            return None
        used = {obj.quantity for voi in cst.vois for obj in self._iter_objectives(voi)}
        return next(iter(used)) if len(used) == 1 else None

    def _update_count(self, cst) -> None:
        total = 0
        if cst is not None:
            total = sum(len(self._iter_objectives(voi)) for voi in cst.vois)
        self._lbl_count.setText(f"{total} objective{'s' if total != 1 else ''}")

    _iter_objectives = staticmethod(objectives_of)

    def _insert_row(self, voi_idx: int, obj_idx: int, obj: Objective, voi_label: str) -> None:
        row = self._table.rowCount()
        self._table.insertRow(row)

        voi_item = QTableWidgetItem(voi_label)
        voi_item.setFlags(Qt.ItemIsEnabled)
        if voi_label:
            font = voi_item.font()
            font.setBold(True)
            voi_item.setFont(font)
        self._table.setItem(row, self._COL_VOI, voi_item)

        cmb = CompactComboBox(self._OBJECTIVE_CHARACTERS)
        if type(obj).selectable:
            cmb.addItems(self._available)
            cmb.setCurrentText(obj.name)
        else:
            cmb.addItem(obj.name)
            cmb.setEnabled(False)
            cmb.setToolTip(f"{obj.name} is set up in code; its type cannot be changed here.")
        cmb.currentTextChanged.connect(
            lambda text, v=voi_idx, o=obj_idx: self._on_objective_changed(v, o, text)
        )
        self._table.setCellWidget(row, self._COL_OBJECTIVE, cmb)

        penalty = AdaptiveDoubleSpinBox()
        penalty.setRange(0.0, 1.0e9)
        penalty.setValue(float(obj.priority))
        penalty.valueChanged.connect(
            lambda value, v=voi_idx, o=obj_idx: self._on_penalty_changed(v, o, value)
        )
        self._table.setCellWidget(row, self._COL_PENALTY, penalty)

        cmb_quantity = CompactComboBox(self._QUANTITY_CHARACTERS)
        show_identifiers_when_open(cmb_quantity)
        compatible = type(obj).compatible_quantities()
        for identifier, quantity in get_available_quantities().items():
            if identifier in compatible or identifier == obj.quantity:
                add_identified_item(cmb_quantity, quantity.name, identifier, identifier)
        current = cmb_quantity.findData(obj.quantity)
        if current >= 0:
            cmb_quantity.setCurrentIndex(current)
        cmb_quantity.currentIndexChanged.connect(
            lambda idx, c=cmb_quantity, v=voi_idx, o=obj_idx: self._on_quantity_changed(
                v, o, c.itemData(idx)
            )
        )
        self._table.setCellWidget(row, self._COL_QUANTITY, cmb_quantity)

        cmb_robustness = CompactComboBox(self._ROBUSTNESS_CHARACTERS)
        cmb_robustness.setToolTip(_ROBUSTNESS_TOOLTIP)
        show_identifiers_when_open(cmb_robustness)
        options = type(obj).available_robustness()
        # A scenario-aware objective has a single option, which applies regardless of the
        # value stored on it.
        if len(options) > 1 and obj.robustness not in options:
            options = [*options, obj.robustness]
        for option in options:
            add_identified_item(cmb_robustness, robustness_display_name(option), option, option)
        if len(options) > 1:
            select_identifier(cmb_robustness, obj.robustness)
        else:
            cmb_robustness.setEnabled(False)
        cmb_robustness.currentIndexChanged.connect(
            lambda idx, c=cmb_robustness, v=voi_idx, o=obj_idx: self._on_robustness_changed(
                v, o, c.itemData(idx)
            )
        )
        self._table.setCellWidget(row, self._COL_ROBUSTNESS, cmb_robustness)

        self._table.setCellWidget(
            row, self._COL_PARAMS, self._build_param_editor(voi_idx, obj_idx, obj)
        )

        btn_remove = QPushButton("Remove")
        btn_remove.clicked.connect(
            lambda _=False, v=voi_idx, o=obj_idx: self._on_remove_objective(v, o)
        )
        self._table.setCellWidget(row, self._COL_REMOVE, btn_remove)

    def _build_param_editor(self, voi_idx: int, obj_idx: int, obj: Objective) -> QWidget:
        container = QWidget()
        lay = QHBoxLayout(container)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        names = obj.parameter_names
        if not names:
            lay.addWidget(QLabel("—"))
            lay.addStretch()
            return container

        for name, kind in zip(names, obj.parameter_types):
            value = getattr(obj, name)
            lay.addWidget(QLabel(f"{name}:"))
            if kind == "image_reference":
                lay.addWidget(self._build_image_reference_combo(voi_idx, obj_idx, name, value))
            elif kind == "voi_reference":
                lay.addWidget(self._build_voi_reference_combo(voi_idx, obj_idx, name, value))
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                spin = AdaptiveDoubleSpinBox()
                spin.setRange(-1.0e9, 1.0e9)
                spin.setValue(float(value))
                spin.valueChanged.connect(
                    lambda val, v=voi_idx, o=obj_idx, n=name: self._on_param_changed(v, o, n, val)
                )
                lay.addWidget(spin)
            else:
                label = QLabel(str(value))
                lay.addWidget(label)
        lay.addStretch()
        return container

    def _build_image_reference_combo(
        self, voi_idx: int, obj_idx: int, name: str, value: Any
    ) -> QComboBox:
        """Dropdown of workspace result doses usable as an image-reference parameter.

        The current value is matched by identity against the workspace entries;
        a value not present there (set programmatically, or the objective's
        default placeholder) is kept as a summarized "Custom" entry so it stays
        selectable.
        """
        cmb = QComboBox()
        cmb.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        show_identifiers_when_open(cmb)
        current = -1
        for label, candidate, key in self._reference_dose_options():
            if self._image_ref_matches(value, candidate):
                current = cmb.count()
            add_identified_item(cmb, label, candidate, key)
        if current < 0:
            cmb.insertItem(0, self._summarize_image_reference(value), value)
            current = 0
        cmb.setCurrentIndex(current)
        if cmb.count() == 1 and current == 0 and not self._ws.results:
            cmb.setToolTip("No result doses available yet — compute or import a dose first")
        else:
            cmb.setToolTip("Reference dose image (picked from the workspace results)")
        cmb.currentIndexChanged.connect(
            lambda idx, c=cmb, v=voi_idx, o=obj_idx, n=name: self._on_image_ref_changed(
                v, o, n, c.itemData(idx)
            )
        )
        return cmb

    def _build_voi_reference_combo(
        self, voi_idx: int, obj_idx: int, name: str, value: Any
    ) -> QComboBox:
        """Dropdown of the structure set's VOI names for a VOI-reference parameter.

        A value naming no VOI of the structure set (e.g. the objective's default) is kept
        as a marked first entry, so the mismatch is visible instead of failing only once
        the optimization starts.
        """
        cmb = QComboBox()
        cmb.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        cst = self._ws.cst
        for voi in cst.vois if cst is not None else []:
            cmb.addItem(voi.name, voi.name)
        current = cmb.findData(value)
        if current < 0:
            cmb.insertItem(0, f"{value} (not in structures)", value)
            cmb.setToolTip(f"No structure named '{value}'; pick one from the structure set")
            current = 0
        else:
            cmb.setToolTip("Structure from the structure set")
        cmb.setCurrentIndex(current)
        cmb.currentIndexChanged.connect(
            lambda idx, c=cmb, v=voi_idx, o=obj_idx, n=name: self._on_voi_ref_changed(
                v, o, n, c.itemData(idx)
            )
        )
        return cmb

    def _reference_dose_options(self) -> list[tuple[str, Any, str]]:
        """Workspace result quantities usable as an image-reference value.

        ``(label, value, key)`` triples of
        :func:`pyRadPlan.app._objectives.reference_values`: each whole-volume quantity
        of every workspace result (the active one, imported doses and snapshots).
        """
        return [
            (label, value, key)
            for key, label, value in reference_values(self._ws.result_entries())
        ]

    @staticmethod
    def _image_ref_matches(current: Any, candidate: Any) -> bool:
        if current is candidate:
            return True
        if isinstance(current, tuple) and isinstance(candidate, tuple):
            return current[0] is candidate[0]
        return False

    @staticmethod
    def _summarize_image_reference(value: Any) -> str:
        """One-line description of an image-reference value not held in the workspace."""
        if isinstance(value, sitk.Image):
            size = "×".join(str(s) for s in value.GetSize())
            if value.GetNumberOfPixels() == 1:
                return f"Custom image ({size}, value {value.GetPixel(0, 0, 0):g})"
            return f"Custom image ({size})"
        if isinstance(value, tuple) and len(value) == 2:
            size = "×".join(str(s) for s in getattr(value[0], "shape", ()))
            return f"Custom array ({size})"
        return f"Custom ({type(value).__name__})"

    # ------------------------------------------------------------------
    # Edit callbacks (write back through the workspace)
    # ------------------------------------------------------------------

    def _edit(
        self,
        voi_idx: int,
        op: str,
        rejected: str = "Rejected change",
        rebuild: bool = True,
        **params: Any,
    ) -> None:
        """Run an objectives edit of the session on the VOI at *voi_idx*.

        A rejected edit is shown in the status line, prefixed with *rejected*; the table is
        rebuilt afterwards unless *rebuild* is False (edits of a row's own editors).
        """
        cst = self._ws.cst
        if cst is None or not 0 <= voi_idx < len(cst.vois):
            return
        try:
            with self.hold_updates():
                self._ws.session.objectives_edit(
                    op, cst.vois[voi_idx].name, detail=False, voi_index=voi_idx, **params
                )
        except (PreconditionError, LookupError, ValueError, TypeError) as exc:
            self._set_status(f"{rejected}: {exc}")
            return
        if rebuild:
            self._rebuild_table(self._ws.cst)

    def _objective(self, voi_idx: int, obj_idx: int) -> Optional[Objective]:
        cst = self._ws.cst
        if cst is None or not 0 <= voi_idx < len(cst.vois):
            return None
        objectives = self._iter_objectives(cst.vois[voi_idx])
        return objectives[obj_idx] if 0 <= obj_idx < len(objectives) else None

    def _on_add_objective(self) -> None:
        if self._ws.cst is None or self._cmb_voi.count() == 0:
            return
        self._edit(self._cmb_voi.currentData(), "add")

    def _on_ai_objectives(self) -> None:
        cst = self._ws.cst
        pln = self._ws.pln
        if cst is None or pln is None:
            return

        from pyRadPlan.gui.widgets.ai import AiTask, AiTaskDialog, busy_cursor  # noqa: PLC0415

        # Deferred: keeps the optional ai.agents stack out of widget construction.
        with busy_cursor():
            from pyRadPlan.ai.agents import (  # noqa: PLC0415
                available_models,
                cst_context_summary,
                generate_voi_objectives,
                objectives_system_prompt,
            )

        qis, accepted = self._prompt_qi_adaptation(cst)
        if not accepted:
            return

        def _run(model: str, site: str, context: str):
            return generate_voi_objectives(
                pln,
                cst,
                treatment_site=site or "unspecified",
                additional_context=context or None,
                model=model,
                qis=qis,
            )

        def _apply(new_cst) -> None:
            self._ws.cst = new_cst

        def _summarize(new_cst) -> str:
            total = sum(len(self._iter_objectives(voi)) for voi in new_cst.vois)
            return f"Applied — {total} objective(s) suggested."

        task = AiTask(
            title="Adapt objectives (AI)" if qis is not None else "Suggest objectives (AI)",
            system_prompt=objectives_system_prompt(adapt=qis is not None),
            context_text=json.dumps(cst_context_summary(pln, cst, qis=qis), indent=2, default=str),
            run=_run,
            apply=_apply,
            summarize=_summarize,
        )
        AiTaskDialog(task, available_models(), parent=self).exec()

    def _prompt_qi_adaptation(self, cst) -> tuple[Any, bool]:
        """Optionally build a QI collection from a result dose for objective adaptation.

        When the workspace holds result doses and the structure set carries
        objectives, the user is asked whether the AI should adapt the current
        objectives using quality indicators computed from one of those doses.
        Returns ``(qis, accepted)``; ``accepted`` is False when the user
        cancelled the prompt (aborting the whole AI task).
        """
        options = self._reference_dose_options()
        if not options or not any(self._iter_objectives(voi) for voi in cst.vois):
            return None, True

        from pyRadPlan.analysis import QICollection  # noqa: PLC0415

        choices = ["No — suggest new objectives"] + [
            f"Adapt using QIs from '{label}'" for label, *_ in options
        ]
        choice, ok = QInputDialog.getItem(
            self,
            "Use quality indicators?",
            "A result dose is available. Adapt the current objectives using\n"
            "quality indicators computed from it, or suggest new objectives?",
            choices,
            0,
            False,
        )
        if not ok:
            return None, False
        idx = choices.index(choice) - 1
        if idx < 0:
            return None, True

        label, dose, _ = options[idx]
        if isinstance(dose, tuple):
            dose = dose[0]
        try:
            return QICollection.from_structure_set(cst, dose), True
        except (ValueError, TypeError) as exc:
            self._set_status(f"Could not compute QIs from '{label}': {exc}")
            return None, True

    def _on_remove_objective(self, voi_idx: int, obj_idx: int) -> None:
        self._edit(voi_idx, "remove", index=obj_idx)

    def _on_objective_changed(self, voi_idx: int, obj_idx: int, name: str) -> None:
        current = self._objective(voi_idx, obj_idx)
        if current is None or current.name == name:
            return
        self._edit(voi_idx, "change_type", index=obj_idx, name=name)

    def _update(self, voi_idx: int, obj_idx: int, rejected: str, **changes: Any) -> None:
        self._edit(
            voi_idx, "update", rejected=rejected, rebuild=False, index=obj_idx, changes=changes
        )

    def _on_penalty_changed(self, voi_idx: int, obj_idx: int, value: float) -> None:
        self._update(voi_idx, obj_idx, f"Ignored invalid penalty {value!r}", priority=value)

    def _on_quantity_changed(self, voi_idx: int, obj_idx: int, quantity: str) -> None:
        current = self._objective(voi_idx, obj_idx)
        if current is None or current.quantity == quantity:
            return
        self._update(voi_idx, obj_idx, f"Rejected quantity {quantity!r}", quantity=quantity)

    def _on_robustness_changed(self, voi_idx: int, obj_idx: int, robustness: str) -> None:
        current = self._objective(voi_idx, obj_idx)
        if current is None or current.robustness == robustness:
            return
        self._update(
            voi_idx, obj_idx, f"Rejected robustness {robustness!r}", robustness=robustness
        )

    def _set_all_quantities(self, quantity: str) -> None:
        """Set *quantity* on the objectives of every VOI in one workspace write."""
        cst = self._ws.cst
        if cst is None:
            return
        # Objectives that cannot use the quantity keep theirs; if none can, the session
        # rejects it and the status says so.
        accepting = [
            obj
            for voi in cst.vois
            for obj in self._iter_objectives(voi)
            if type(obj).accepts_quantity(quantity)
        ]
        if accepting and all(obj.quantity == quantity for obj in accepting):
            return
        try:
            with self.hold_updates():
                self._ws.session.objectives_set_quantity_all(quantity)
        except (PreconditionError, LookupError, ValueError, TypeError) as exc:
            self._set_status(f"Rejected quantity {quantity!r}: {exc}")
            return
        self._rebuild_table(self._ws.cst)

    def _on_param_changed(self, voi_idx: int, obj_idx: int, param: str, value: float) -> None:
        self._update(
            voi_idx, obj_idx, f"Ignored invalid value for {param}", parameters={param: value}
        )

    def _on_voi_ref_changed(self, voi_idx: int, obj_idx: int, param: str, value: Any) -> None:
        if value is None:
            return
        # Rebuild so that a marked entry for a missing VOI disappears once replaced.
        self._edit(
            voi_idx,
            "update",
            rejected=f"Rejected structure for {param}",
            rebuild=True,
            index=obj_idx,
            changes={"parameters": {param: value}},
        )

    def _on_image_ref_changed(self, voi_idx: int, obj_idx: int, param: str, value: Any) -> None:
        if value is None:
            return
        self._update(
            voi_idx, obj_idx, f"Rejected reference image for {param}", parameters={param: value}
        )

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def _set_status(self, text: str) -> None:
        self._lbl_status.setText(text)
