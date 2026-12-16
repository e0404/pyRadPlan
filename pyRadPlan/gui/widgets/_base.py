"""Base class and shared building blocks for workspace-aware pyRadPlan GUI widgets.

This is the PySide6 analogue of matRad's ``matRad_Widget``: a widget that binds
to a :class:`~pyRadPlan.gui.workspace.WorkspaceManager` and is notified through
:meth:`_do_update` whenever the shared pipeline objects change.  Subclasses build
their UI in ``__init__`` and override :meth:`_do_update`.

The module also hosts small widgets/helpers shared across the GUI package:
:class:`Worker` (run a callable in a ``QThread``), :func:`run_in_background` (a lookup
in a plain thread), :class:`AdaptiveDoubleSpinBox`, the number-list parse/format helpers
used by free-text angle/level fields and the orange frame that marks a field changed
since the last apply (:func:`set_field_modified`).
"""

from __future__ import annotations

import logging
import math
import queue
import threading
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional

from PySide6.QtCore import QEvent, QObject, QRect, QRectF, QSize, Qt, Signal, Slot
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QComboBox,
    QDoubleSpinBox,
    QStyle,
    QStyleOptionComboBox,
    QStylePainter,
    QWidget,
)

from pyRadPlan.core import ComputeControl, observe_control, observe_reports
from pyRadPlan.gui.workspace import WorkspaceManager

logger = logging.getLogger(__name__)


#: Orange border marking a field whose value differs from what was applied or computed.
_MODIFIED_COLOR = QColor("#e67e22")


class _ModifiedFrame(QWidget):
    """Orange frame painted over a field marked as modified.

    A style sheet border would switch the field to style-sheet rendering, which
    redraws sub-controls such as the spin box arrows in a different look and place.
    """

    def __init__(self, target: QWidget):
        super().__init__(target)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setGeometry(target.rect())
        target.installEventFilter(self)
        self.hide()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 (Qt override)
        if watched is self.parent() and event.type() == QEvent.Type.Resize:
            self.setGeometry(watched.rect())
        return False

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt override)
        # Paint in device pixels: with fractional scaling (e.g. 150 %) a field can
        # start mid-pixel, and a logical 1 px line on its edge is clipped away.
        painter = QPainter(self)
        to_device = painter.deviceTransform()
        bounds = to_device.mapRect(QRectF(self.rect()))
        eps = 1e-6
        left, top = math.ceil(bounds.left() - eps), math.ceil(bounds.top() - eps)
        right, bottom = math.floor(bounds.right() + eps), math.floor(bounds.bottom() + eps)
        width = max(1, math.floor(self.devicePixelRatioF() + eps))
        painter.setWorldTransform(to_device.inverted()[0])
        rect = QRect(left, top, right - left, bottom - top)
        painter.fillRect(rect.x(), rect.y(), rect.width(), width, _MODIFIED_COLOR)
        painter.fillRect(rect.x(), rect.bottom() + 1 - width, rect.width(), width, _MODIFIED_COLOR)
        painter.fillRect(rect.x(), rect.y(), width, rect.height(), _MODIFIED_COLOR)
        painter.fillRect(rect.right() + 1 - width, rect.y(), width, rect.height(), _MODIFIED_COLOR)


def set_field_modified(widget: QWidget, modified: bool) -> None:
    """Show or hide the orange frame marking *widget* as changed since the last apply."""
    frame = widget.findChild(_ModifiedFrame, options=Qt.FindChildOption.FindDirectChildrenOnly)
    if frame is None:
        if not modified:
            return
        frame = _ModifiedFrame(widget)
    frame.setVisible(modified)
    if modified:
        frame.raise_()


def is_field_modified(widget: QWidget) -> bool:
    """Whether *widget* currently shows the orange modified frame."""
    frame = widget.findChild(_ModifiedFrame, options=Qt.FindChildOption.FindDirectChildrenOnly)
    return frame is not None and not frame.isHidden()


def parse_number_list(text: str, item_type: type = float) -> list:
    """Parse a comma- or blank-separated list of numbers from free text.

    Raises
    ------
    ValueError
        If any token cannot be converted to *item_type*.
    """
    tokens = [t for t in text.replace(",", " ").split() if t]
    return [item_type(t) for t in tokens]


def format_number_list(values) -> str:
    """Format numbers as a blank-separated string (inverse of :func:`parse_number_list`)."""
    return " ".join(f"{float(v):g}" for v in values)


class Worker(QObject):
    """Runs a callable in a QThread and reports the outcome via signals.

    If *report_cb* is given, the callable runs inside an
    :func:`~pyRadPlan.core.observe_reports` context so any compute algorithm it
    triggers reports progress/status to *report_cb* (called in this thread).  If
    *control* is given, it is installed via :func:`~pyRadPlan.core.observe_control`
    so the algorithm can be cooperatively paused/stopped from another thread.
    """

    finished = Signal(object)
    error = Signal(object)

    def __init__(
        self,
        fn: Callable,
        *args: Any,
        report_cb: Optional[Callable] = None,
        control: Optional[ComputeControl] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs
        self._report_cb = report_cb
        self._control = control

    @Slot()
    def run(self) -> None:
        try:
            if self._report_cb is not None:
                with observe_reports(self._report_cb), observe_control(self._control):
                    result = self._fn(*self._args, **self._kwargs)
            else:
                with observe_control(self._control):
                    result = self._fn(*self._args, **self._kwargs)
            self.finished.emit(result)
        # SystemExit too: uncaught it would only end this run, without a signal, and the GUI
        # would wait for the computation forever.
        except (Exception, SystemExit) as exc:  # noqa: BLE001
            self.error.emit(exc)
        finally:
            # Release the callable (and anything captured in its closure, e.g.
            # large pipeline objects) as soon as the run is over.
            self._fn = self._args = self._kwargs = None


def run_in_background(fn: Callable, *args: Any) -> queue.SimpleQueue:
    """Run ``fn(*args)`` in a daemon thread, for a lookup whose result may be dropped.

    Meant for short read-only jobs such as listing suggestions, not for computations
    (those run in a ``QThread`` that the owner stops). The thread needs no teardown:
    neither closing its owner nor quitting the application waits for it.

    The result, or ``None`` if *fn* raised, is put into the returned queue, which the
    caller polls from the GUI thread. The thread must not touch Qt: a ``QObject`` whose
    last reference a foreign thread drops is destroyed there, which corrupts PySide's
    bookkeeping and crashes later, typically in an unrelated widget or at exit.
    """
    box: queue.SimpleQueue = queue.SimpleQueue()

    def job() -> None:
        try:
            box.put(fn(*args))
        except Exception as exc:  # noqa: BLE001 - the result is optional
            logger.debug("Background lookup failed: %s", exc)
            box.put(None)

    threading.Thread(target=job, name="pyRadPlan-gui-lookup", daemon=True).start()
    return box


class AdaptiveDoubleSpinBox(QDoubleSpinBox):
    """A double spin box whose displayed precision adapts to the magnitude.

    Larger values are shown with fewer decimals (``>=10`` -> 1, ``1..10`` -> 2,
    ``<1`` -> 3, and one more for each further power of ten below that), while a
    high internal precision keeps small values from being rounded away.
    """

    _INTERNAL_DECIMALS = 6

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        super().setDecimals(self._INTERNAL_DECIMALS)
        self.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.setAlignment(Qt.AlignRight)
        self.setMinimumWidth(90)
        # Emit valueChanged only on commit (focus-out/Enter/steps), not per
        # keystroke: listeners often push whole workspace updates per change.
        self.setKeyboardTracking(False)

    @classmethod
    def _display_decimals(cls, value: float) -> int:
        magnitude = abs(value)
        if magnitude >= 10.0:
            return 1
        if magnitude >= 1.0 or magnitude == 0.0:
            return 2
        # 3 decimals for [0.1, 1), one more for each further power of ten below.
        return min(2 - math.floor(math.log10(magnitude)), cls._INTERNAL_DECIMALS)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt override name
        return self._compact(super().sizeHint())

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt override name
        return self._compact(super().minimumSizeHint())

    def _compact(self, hint: QSize) -> QSize:
        """Size *hint* for a typical value instead of the range limits Qt measures.

        Wide ranges (e.g. +-1e9 for unbounded parameters) would otherwise make every
        field as wide as its longest possible text.
        """
        metrics = self.fontMetrics()
        # Measure the strings QAbstractSpinBox::sizeHint measures: with fractional glyph
        # advances, dropping its trailing space changes the rounded width by a pixel.
        fixed = self.prefix() + self.suffix() + " "
        range_width = max(
            metrics.horizontalAdvance(self.textFromValue(limit)[:18] + fixed)
            for limit in (self.minimum(), self.maximum())
        )
        typical_width = metrics.horizontalAdvance(self.textFromValue(-999.9) + fixed)
        if range_width > typical_width:
            hint.setWidth(hint.width() - (range_width - typical_width))
        return hint

    def textFromValue(self, value: float) -> str:  # noqa: N802 - Qt override name
        # Qt parses the text back in the widget's locale, so it needs the locale's decimal
        # point and sign: a "." under a "," decimal locale turns an edit of "60.0" into
        # "45.0" into 450. The digits stay ASCII, which Qt accepts in every locale, unlike
        # its own native digits outside the BMP (e.g. Chakma) with several decimals.
        locale = self.locale()
        text = f"{value:.{self._display_decimals(value)}f}"
        return text.replace("-", locale.negativeSign()).replace(".", locale.decimalPoint())


class CompactComboBox(QComboBox):
    """A combo box sized for a few characters, eliding longer item texts.

    The open popup still shows the items in full.

    Parameters
    ----------
    characters:
        Width of the closed combo box, in characters.
    parent:
        Optional Qt parent widget.
    """

    #: Indent of the text in the edit field: the Windows 11 style's, the widest of the styles.
    _LABEL_INSET = 8

    def __init__(self, characters: int, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(characters)

    def showPopup(self) -> None:  # noqa: N802 - Qt override name
        view = self.view()
        width = view.sizeHintForColumn(0) + 2 * view.frameWidth()
        width += view.verticalScrollBar().sizeHint().width()
        view.setMinimumWidth(max(view.minimumWidth(), width))
        super().showPopup()

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt override name
        # As QComboBox paints itself, but with the text elided instead of clipped
        painter = QStylePainter(self)
        option = QStyleOptionComboBox()
        self.initStyleOption(option)
        painter.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, option)
        field = self.style().subControlRect(
            QStyle.ComplexControl.CC_ComboBox,
            option,
            QStyle.SubControl.SC_ComboBoxEditField,
            self,
        )
        option.currentText = painter.fontMetrics().elidedText(
            option.currentText, Qt.TextElideMode.ElideRight, field.width() - self._LABEL_INSET
        )
        painter.drawControl(QStyle.ControlElement.CE_ComboBoxLabel, option)


class WorkspaceWidget(QWidget):
    """A QWidget bound to a :class:`WorkspaceManager`.

    Subclasses should:

    1. Build their UI in ``__init__`` (after calling ``super().__init__``).
    2. Override :meth:`_do_update` to refresh the UI from the workspace.
    3. Call :meth:`initialize` at the end of ``__init__`` for the first render.
    4. Optionally set :attr:`_watched_keys` so the widget only reacts to relevant
       pipeline objects (``ct``, ``cst``, ``pln``, ``stf``, ``dij``, ``result``).

    When a widget writes back to the workspace it should do so inside the
    :meth:`hold_updates` context manager so it does not react to its own change
    (mirrors matRad's ``updateLock``).  Other widgets still update normally.

    Parameters
    ----------
    workspace:
        The shared workspace.  Falls back to ``WorkspaceManager.instance()``.
    parent:
        Optional Qt parent widget.
    """

    #: Pipeline keys this widget reacts to.  Empty means "react to everything".
    _watched_keys: tuple[str, ...] = ()

    #: Emitted (with a human-readable message) when :meth:`_do_update` raises.
    update_failed = Signal(str)

    def __init__(
        self,
        workspace: Optional[WorkspaceManager] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._ws = workspace or WorkspaceManager.instance()
        self._update_locked = False
        self._ws.workspace_changed.connect(self._on_workspace_changed)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def workspace(self) -> WorkspaceManager:
        """The :class:`WorkspaceManager` this widget is bound to."""
        return self._ws

    def initialize(self) -> None:
        """Perform the first update.  Call once at the end of subclass init."""
        self._dispatch_update([])

    @contextmanager
    def hold_updates(self) -> Iterator[None]:
        """Suspend this widget's own reaction to ``workspace_changed``.

        Use around writes to the workspace so the widget does not refresh itself
        from a change it just made (which would clobber in-progress edits).
        """
        previous = self._update_locked
        self._update_locked = True
        try:
            yield
        finally:
            self._update_locked = previous

    # ------------------------------------------------------------------
    # Internal dispatch
    # ------------------------------------------------------------------

    @Slot(list)
    def _on_workspace_changed(self, changed_keys: list) -> None:
        if self._update_locked:
            return
        # An empty changed list means "refresh everything" (initialize/refresh).
        if self._watched_keys and changed_keys:
            if not any(k in self._watched_keys for k in changed_keys):
                return
        self._dispatch_update(list(changed_keys))

    def _dispatch_update(self, changed_keys: list) -> None:
        try:
            self._do_update(changed_keys)
        except Exception as exc:  # noqa: BLE001 - never let an update crash the GUI
            logger.exception("%s update failed", type(self).__name__)
            self.update_failed.emit(f"{type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------
    # To be overridden
    # ------------------------------------------------------------------

    def _do_update(self, changed_keys: list) -> None:
        """Refresh the widget from the workspace.

        Parameters
        ----------
        changed_keys:
            The pipeline keys that changed.  Empty list signals a full refresh.
        """
