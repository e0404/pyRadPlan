"""A push button that can be marked as the place to start."""

from __future__ import annotations

from typing import Optional

from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QPushButton,
    QStyle,
    QStyleOptionButton,
    QStyleOptionFocusRect,
    QStylePainter,
    QWidget,
)

from pyRadPlan.gui._theme import start_hint_color

#: Tooltip of the places to start while nothing is loaded: File > Open Example Case > TG119
#: and the workflow's Load Example Case… button (as in the web version's ``menuModel.ts``).
START_HINT_TIP = "Start here: open an example case, e.g. TG119"


class StartHintButton(QPushButton):
    """Push button that is tinted and bold while it is the place to start.

    Like the *File* menu while nothing is loaded. Style sheets would replace the native look
    of the button, so the tint is painted with the style's own button parts, between its
    background and its label: a tint over the label would wash the text out.
    """

    def __init__(self, text: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(text, parent)
        self._start_hint = False

    @property
    def start_hint(self) -> bool:
        """Whether the button is marked as the place to start."""
        return self._start_hint

    def set_start_hint(self, on: bool) -> None:
        """Mark the button as the place to start, or remove the mark."""
        if on == self._start_hint:
            return
        self._start_hint = on
        font = self.font()
        font.setBold(on)
        self.setFont(font)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if not self._start_hint or not self.isEnabled():
            super().paintEvent(event)
            return
        painter = QStylePainter(self)
        option = QStyleOptionButton()
        self.initStyleOption(option)
        painter.drawControl(QStyle.ControlElement.CE_PushButtonBevel, option)

        color = start_hint_color(self.palette())
        tint = QColor(color)
        tint.setAlpha(70)
        rect = self.rect().adjusted(1, 1, -1, -1)
        painter.fillRect(rect, tint)
        painter.fillRect(rect.left(), rect.bottom() - 1, rect.width(), 2, color)

        label = QStyleOptionButton(option)
        label.rect = self.style().subElementRect(
            QStyle.SubElement.SE_PushButtonContents, option, self
        )
        painter.drawControl(QStyle.ControlElement.CE_PushButtonLabel, label)
        if option.state & QStyle.StateFlag.State_HasFocus:
            focus = QStyleOptionFocusRect()
            focus.initFrom(self)
            focus.backgroundColor = self.palette().window().color()
            focus.rect = self.style().subElementRect(
                QStyle.SubElement.SE_PushButtonFocusRect, option, self
            )
            painter.drawPrimitive(QStyle.PrimitiveElement.PE_FrameFocusRect, focus)
