"""File menu for the pyRadPlan main window.

Collects all data I/O (loading, importing, exporting) under a single menu so the
workflow widget can focus on the compute steps.  A matRad ``*.mat`` file may hold
a ct, cst and dose at once, so funnelling these through one menu avoids the
confusion of several look-alike load/import buttons.
"""

from __future__ import annotations

import os
from typing import Optional, get_args

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction, QActionGroup, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QMenu,
    QMenuBar,
    QStyle,
    QStyleOptionMenuItem,
    QStylePainter,
    QWidget,
)

from pyRadPlan._settings import GuiSettings, GuiUiMode, get_settings
from pyRadPlan.core import user_base_data_dir
from pyRadPlan.gui.workspace import WorkspaceManager
from pyRadPlan.gui._theme import start_hint_color
from pyRadPlan.gui.widgets.workflow import WorkflowWidget
from pyRadPlan.gui.widgets.workflow._start_hint_button import START_HINT_TIP
from pyRadPlan.io import list_phantoms

from ._base_data import open_folder_in_browser
from ._settings import apply_settings_values

#: Tooltip per GUI presentation mode (``settings.gui.ui_mode``).
_UI_MODE_TIPS = {
    "default": "Show every control",
    "educational": "Reduce the widgets to the basic operations (e.g. beam angles) for teaching",
    "agentic": "Let the planning agent create plans from clinical goals",
}

#: While nothing is loaded, File > Open Example Case > TG119 is highlighted as the place to
#: start (as in the web version's ``menuModel.ts``).
START_HINT_PHANTOM = "TG119"


def _hint_color(widget: QWidget) -> QColor:
    return start_hint_color(widget.palette())


def _hint_icon(widget: QWidget) -> QIcon:
    pixmap = QPixmap(12, 12)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(_hint_color(widget))
    painter.drawEllipse(2, 2, 8, 8)
    painter.end()
    return QIcon(pixmap)


def _mark_start_hint(action: QAction, on: bool, widget: QWidget) -> None:
    font = action.font()
    font.setBold(on)
    action.setFont(font)
    action.setIcon(_hint_icon(widget) if on else QIcon())


class StartHintMenuBar(QMenuBar):
    """Menu bar that tints one entry (the *File* menu while nothing is loaded).

    Style sheets can only style all menu bar entries at once, so the tint is painted over
    the entry, which works with every style.
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._hint_action: Optional[QAction] = None

    @property
    def hint_action(self) -> Optional[QAction]:
        """The highlighted entry, or None."""
        return self._hint_action

    def set_hint_action(self, action: Optional[QAction]) -> None:
        """Highlight *action* (an entry of this menu bar), or nothing for None."""
        self._hint_action = action
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt override)
        super().paintEvent(event)
        action = self._hint_action
        if action is None or not action.isVisible():
            return
        rect = self.actionGeometry(action)
        if rect.isEmpty():
            return
        color = _hint_color(self)
        tint = QColor(color)
        tint.setAlpha(70)
        painter = QStylePainter(self)
        painter.fillRect(rect, tint)
        painter.fillRect(rect.left(), rect.bottom() - 1, rect.width(), 2, color)
        # The entry again on top of the tint: a tint over its text would wash the text out.
        option = QStyleOptionMenuItem()
        self.initStyleOption(option, action)
        option.rect = rect
        painter.setClipRect(rect)
        painter.drawControl(QStyle.ControlElement.CE_MenuBarItem, option)
        painter.end()


class FileMenu(QMenu):
    """The main window's *File* menu, wired to a :class:`WorkflowWidget`.

    The actual file handling lives on the workflow widget (so its background
    thread, progress bar and error dialogs are reused); this menu only exposes
    those entry points and keeps their enabled state in sync with the workspace.
    It also offers the *UI Mode* switch, which writes the GUI presentation mode
    to ``pyRadPlan.settings.gui.ui_mode`` and emits :attr:`ui_mode_changed`.

    Parameters
    ----------
    workspace:
        Shared :class:`WorkspaceManager`.
    workflow_widget:
        The workflow widget providing the load/import/export implementations.
    parent:
        Optional Qt parent widget.
    """

    #: Emitted with the new mode name after a UI mode was picked in this menu.
    ui_mode_changed = Signal(str)
    #: Emitted when the start hint (nothing loaded yet) appears or disappears.
    start_hint_changed = Signal(bool)

    def __init__(
        self,
        workspace: WorkspaceManager,
        workflow_widget: WorkflowWidget,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__("&File", parent)
        self._ws = workspace
        self._wf = workflow_widget
        self._start_hint = not self._ws.has("ct")

        self._act_load_file = self.addAction("Load File…")
        self._act_load_file.triggered.connect(self._wf.load_file)

        self._act_load_folder = self.addAction("Load Folder…")
        self._act_load_folder.setToolTip(
            "Import a folder of DICOM data, of Voxelplan / KonRad data, or of image files "
            "(CT + binary structure masks); DICOM is tried first, then Voxelplan"
        )
        self._act_load_folder.triggered.connect(self._wf.load_folder)

        self._phantom_menu = self.addMenu("Open Example Case")
        self._phantom_menu.setToolTipsVisible(True)
        # Rebuilt on every opening, so phantoms copied into a folder appear without a restart.
        self._phantom_menu.aboutToShow.connect(self._rebuild_phantom_menu)
        self._rebuild_phantom_menu()

        self.addSeparator()
        self._act_save_plan = self.addAction("Save Plan…")
        self._act_save_plan.triggered.connect(self._wf.save_plan)
        self._act_save_dij = self.addAction("Save Dij…")
        self._act_save_dij.triggered.connect(self._wf.save_dij)
        self._act_save_cst = self.addAction("Save CST…")
        self._act_save_cst.setToolTip("Includes the structures' objectives")
        self._act_save_cst.triggered.connect(self._wf.save_cst)
        self._act_save_result = self.addAction("Save Result…")
        self._act_save_result.triggered.connect(self._wf.save_result)

        self.addSeparator()
        self._act_save = self.addAction("Save Workspace…")
        self._act_save.triggered.connect(self._wf.save_workspace)
        self._act_export_dicom = self.addAction("Export DICOM…")
        self._act_export_dicom.setToolTip("CT, structures, RT plan and doses as DICOM")
        self._act_export_dicom.triggered.connect(self._wf.export_dicom)
        self._act_export_binary = self.addAction("Export Binary…")
        self._act_export_binary.setToolTip(
            "CT, one mask per structure and doses as image files (NIfTI, NRRD, MetaImage)"
        )
        self._act_export_binary.triggered.connect(self._wf.export_binary)

        self.addSeparator()
        self._ui_mode_menu = self.addMenu("UI Mode")
        self._ui_mode_menu.setToolTipsVisible(True)
        self._ui_mode_group = QActionGroup(self)
        self._ui_mode_group.setExclusive(True)
        self._ui_mode_actions: dict[str, QAction] = {}
        for mode in get_args(GuiUiMode):
            action = self._ui_mode_menu.addAction(mode.capitalize())
            action.setCheckable(True)
            action.setToolTip(_UI_MODE_TIPS.get(mode, ""))
            action.triggered.connect(lambda checked=False, m=mode: self._on_ui_mode(m))
            self._ui_mode_group.addAction(action)
            self._ui_mode_actions[mode] = action
        self.refresh_ui_mode()

        self.addSeparator()
        self._act_exit = self.addAction("Exit")
        self._act_exit.triggered.connect(self._on_exit)

        # Tooltips show even for disabled actions.
        self.setToolTipsVisible(True)

        self._ws.workspace_changed.connect(self._refresh)
        self._refresh([])
        self._show_start_hint()

    @property
    def start_hint(self) -> bool:
        """Whether Open Example Case is highlighted as the place to start (nothing loaded)."""
        return self._start_hint

    def _show_start_hint(self) -> None:
        _mark_start_hint(self._phantom_menu.menuAction(), self._start_hint, self)
        for action in (self.menuAction(), self._phantom_menu.menuAction()):
            action.setToolTip(START_HINT_TIP if self._start_hint else "")
        self._rebuild_phantom_menu()

    def _refresh(self, _changed_keys: list) -> None:
        start_hint = not self._ws.has("ct")
        if start_hint != self._start_hint:
            self._start_hint = start_hint
            self._show_start_hint()
            self.start_hint_changed.emit(start_hint)
        # Each save action needs its object present; Save Workspace anchors on the CT.
        self._act_save_plan.setEnabled(self._ws.has("pln"))
        self._act_save_dij.setEnabled(self._ws.has("dij"))
        self._act_save_cst.setEnabled(self._ws.has("cst"))
        self._act_save_result.setEnabled(bool(self._ws.results))
        self._act_save.setEnabled(self._ws.has("ct"))
        self._act_export_dicom.setEnabled(self._ws.has("ct"))
        self._act_export_binary.setEnabled(self._ws.has("ct"))

    def _rebuild_phantom_menu(self) -> None:
        """List the phantoms of all phantom folders, grouped by source (see list_phantoms)."""
        menu = self._phantom_menu
        menu.clear()
        previous_source = None
        for entry in list_phantoms():
            if previous_source is not None and entry.source != previous_source:
                menu.addSeparator()
            previous_source = entry.source
            name = os.path.splitext(entry.name)[0]
            action = menu.addAction(name)
            action.setData(name)
            if entry.source == "bundled":
                action.setToolTip("Shipped with pyRadPlan")
                if self._start_hint and name == START_HINT_PHANTOM:
                    _mark_start_hint(action, True, self)
            else:
                action.setToolTip(str(entry.path))
            action.triggered.connect(lambda checked=False, n=name: self._wf.load_phantom(n))
        menu.addSeparator()
        open_folder = menu.addAction("Open Phantom Folder")
        folder = user_base_data_dir("phantoms")
        open_folder.setToolTip(f"Phantoms (.mat, .npz) copied to {folder} are listed here")
        open_folder.triggered.connect(lambda checked=False: open_folder_in_browser(folder))

    def refresh_ui_mode(self) -> None:
        """Check the *UI Mode* entry matching the configured ``settings.gui.ui_mode``."""
        action = self._ui_mode_actions.get(get_settings().gui.ui_mode)
        if action is not None:
            action.setChecked(True)

    def _on_ui_mode(self, mode: str) -> None:
        apply_settings_values(GuiSettings, get_settings().gui, {"ui_mode": mode})
        self.ui_mode_changed.emit(mode)

    def _on_exit(self) -> None:
        window = self.window()
        if window is not None:
            window.close()
