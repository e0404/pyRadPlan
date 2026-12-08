"""Application font and style sheet matching the look of the web UI (``web/src/styles.css``).

The colors are the web UI's design tokens, for the light and the dark scheme.  The style sheet
sets explicit colors, so the look does not depend on the (possibly very dark) native palette.
"""

from __future__ import annotations

from typing import Mapping

from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication, QWidget

#: Base font of the web UI: 12 px (= 9 pt at 96 dpi) Segoe UI.
FONT_FAMILIES = ("Segoe UI", "Helvetica Neue", "Arial")
FONT_POINT_SIZE = 9.0

#: Design tokens of ``styles.css`` (light) and ``theme.css`` (dark).
TOKENS: Mapping[bool, Mapping[str, str]] = {
    False: {
        "window": "#f0f0f0",
        "panel": "#f7f7f7",
        "base": "#ffffff",
        "text": "#1b1b1b",
        "text_dim": "#6b6b6b",
        "disabled": "#a3a3a3",
        "border": "#c9c9c9",
        "accent": "#005fb8",
        "accent_soft": "#cce4f7",
        "button": "#fdfdfd",
        "button_hover": "#f6f6f6",
        "button_active": "#ebebeb",
        "button_border": "#d1d1d1",
        "button_border_bottom": "#b5b5b5",
        "button_disabled": "#f9f9f9",
        "button_disabled_border": "#e3e3e3",
        "input_border": "#d1d1d1",
        "header": "#f3f3f3",
        "edge": "#e0e0e0",
        "track": "#e2e2e2",
    },
    True: {
        "window": "#353535",
        "panel": "#3a3a3a",
        "base": "#2a2a2a",
        "text": "#f0f0f0",
        "text_dim": "#a0a0a0",
        "disabled": "#7f7f7f",
        "border": "#555555",
        "accent": "#2a82da",
        "accent_soft": "#1f4f80",
        "button": "#404040",
        "button_hover": "#4a4a4a",
        "button_active": "#363636",
        "button_border": "#5a5a5a",
        "button_border_bottom": "#2b2b2b",
        "button_disabled": "#333333",
        "button_disabled_border": "#444444",
        "input_border": "#5a5a5a",
        "header": "#3c3c3c",
        "edge": "#4a4a4a",
        "track": "#484848",
    },
}

_TEMPLATE = """
QMainWindow, QDialog, QDockWidget, QStatusBar {{
    background: {window};
    color: {text};
}}
QToolTip {{
    background: {base};
    color: {text};
    border: 1px solid {border};
    padding: 2px 4px;
}}
QGroupBox {{
    background: {panel};
    border: 1px solid {border};
    border-radius: 4px;
    margin-top: 8px;
    padding: 6px 4px 4px 4px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 8px;
    padding: 0 4px;
}}
QGroupBox QLabel, QGroupBox QCheckBox, QGroupBox QRadioButton {{
    font-weight: normal;
}}
QLabel, QCheckBox, QRadioButton {{
    color: {text};
}}
QLabel:disabled, QCheckBox:disabled, QRadioButton:disabled {{
    color: {disabled};
}}
QPushButton, QToolButton {{
    background: {button};
    color: {text};
    border: 1px solid {button_border};
    border-bottom-color: {button_border_bottom};
    border-radius: 4px;
    padding: 2px 10px;
    min-height: 20px;
}}
QToolButton {{
    padding: 2px 6px;
}}
QPushButton:hover, QToolButton:hover {{
    background: {button_hover};
}}
QPushButton:pressed, QToolButton:pressed {{
    background: {button_active};
}}
QPushButton:checked, QToolButton:checked {{
    background: {accent_soft};
    border-color: {accent};
}}
QPushButton:default {{
    border-color: {accent};
}}
QPushButton:disabled, QToolButton:disabled {{
    background: {button_disabled};
    border-color: {button_disabled_border};
    color: {disabled};
}}
QLineEdit, QPlainTextEdit, QTextEdit, QAbstractSpinBox, QComboBox {{
    background: {base};
    color: {text};
    border: 1px solid {input_border};
    border-radius: 3px;
    padding: 1px 4px;
    min-height: 20px;
    selection-background-color: {accent};
    selection-color: #ffffff;
}}
QPlainTextEdit, QTextEdit {{
    min-height: 0;
}}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QAbstractSpinBox:focus,
QComboBox:focus {{
    border-color: {accent};
}}
QLineEdit:disabled, QAbstractSpinBox:disabled, QComboBox:disabled {{
    color: {disabled};
    background: {button_disabled};
    border-color: {button_disabled_border};
}}
QComboBox QAbstractItemView, QListView, QTreeView, QTableView {{
    background: {base};
    alternate-background-color: {panel};
    color: {text};
    border: 1px solid {border};
    selection-background-color: {accent_soft};
    selection-color: {text};
}}
QHeaderView::section {{
    background: {header};
    color: {text};
    border: none;
    border-right: 1px solid {edge};
    border-bottom: 1px solid {edge};
    padding: 2px 6px;
}}
QTabWidget::pane {{
    border: 1px solid {border};
    background: {panel};
}}
QTabBar::tab {{
    background: {window};
    color: {text_dim};
    border: 1px solid {border};
    border-bottom: none;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    padding: 3px 10px;
}}
QTabBar::tab:selected {{
    background: {panel};
    color: {text};
}}
QProgressBar {{
    background: {track};
    border: 1px solid {border};
    border-radius: 3px;
    text-align: center;
    color: {text};
}}
QProgressBar::chunk {{
    background: {accent};
    border-radius: 2px;
}}
QMenuBar {{
    background: {window};
    color: {text};
    border-bottom: 1px solid {edge};
}}
QMenuBar::item {{
    background: transparent;
    padding: 3px 9px;
    border-radius: 4px;
}}
QMenuBar::item:selected {{
    background: {accent_soft};
}}
QMenu {{
    background: {base};
    color: {text};
    border: 1px solid {border};
    padding: 4px;
}}
QMenu::item {{
    padding: 4px 22px 4px 24px;
    border-radius: 4px;
}}
QMenu::item:selected {{
    background: {accent_soft};
    color: {text};
}}
QMenu::item:disabled {{
    color: {disabled};
    background: transparent;
}}
QMenu::separator {{
    height: 1px;
    background: {edge};
    margin: 4px 2px;
}}
QStatusBar {{
    border-top: 1px solid {edge};
    color: {text_dim};
}}
QScrollBar:vertical {{
    background: transparent;
    width: 12px;
    margin: 0;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 12px;
    margin: 0;
}}
QScrollBar::handle {{
    background: {track};
    border: 1px solid {border};
    border-radius: 4px;
    min-height: 24px;
    min-width: 24px;
}}
QScrollBar::add-line, QScrollBar::sub-line {{
    width: 0;
    height: 0;
}}
QScrollBar::add-page, QScrollBar::sub-page {{
    background: transparent;
}}
"""


def build_stylesheet(dark: bool) -> str:
    """Return the application style sheet for the dark (True) or light (False) scheme."""
    return _TEMPLATE.format(**TOKENS[dark])


def apply_app_font(app: QApplication) -> None:
    """Give the application the web UI's font (Segoe UI, 9 pt); idempotent."""
    if app.property("app_font_applied"):
        return
    font = QFont(app.font())
    font.setFamilies(list(FONT_FAMILIES))
    font.setPointSizeF(FONT_POINT_SIZE)
    app.setFont(font)
    app.setProperty("app_font_applied", True)


def apply_style_sheet(widget: QWidget, dark: bool) -> None:
    """Apply the web-matching style sheet for the given scheme to *widget* and its children.

    Set on the window, not the application: an application style sheet wraps the application
    style, which hides its name from the dark mode fallback.
    """
    widget.setStyleSheet(build_stylesheet(dark))
