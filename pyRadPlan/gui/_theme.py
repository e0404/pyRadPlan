"""Application palette, font and style sheet shared visually with the web UI.

Brand colors follow ``docs/_static/css/custom.css``. Keep the design tokens aligned with
``web/src/styles.css`` and ``web/src/theme.css``. Containers use the documentation's surface
color; editable fields use its background color. The palette also covers unstyled children.
"""

from __future__ import annotations

from typing import Mapping

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication, QWidget

from pyRadPlan.gui.assets import asset_path

#: Base font of the web UI: 12 px (= 9 pt at 96 dpi) Segoe UI.
FONT_FAMILIES = ("Segoe UI", "Helvetica Neue", "Arial")
FONT_POINT_SIZE = 9.0

#: Design tokens of ``styles.css`` (light) and ``theme.css`` (dark).
TOKENS: Mapping[bool, Mapping[str, str]] = {
    False: {
        "window": "#f4f6f8",
        "panel": "#f4f6f8",
        "base": "#ffffff",
        "text": "#222222",
        "text_dim": "#6b6b6b",
        "disabled": "#a3a3a3",
        "border": "#c9c9c9",
        "accent": "#0971b9",
        "accent_text": "#11528b",
        "accent_soft": "#dcecf7",
        "button": "#fdfdfd",
        "button_hover": "#f6f6f6",
        "button_active": "#ebebeb",
        "button_border": "#d1d1d1",
        "button_border_bottom": "#b5b5b5",
        "button_disabled": "#f9f9f9",
        "button_disabled_border": "#e3e3e3",
        "input_border": "#d1d1d1",
        "header": "#e7eef4",
        "edge": "#e0e0e0",
        "track": "#e2e2e2",
    },
    True: {
        "window": "#1e1e1e",
        "panel": "#1e1e1e",
        "base": "#121212",
        "text": "#eeeeee",
        "text_dim": "#a0a0a0",
        "disabled": "#7f7f7f",
        "border": "#555555",
        "accent": "#0971b9",
        "accent_text": "#0acbea",
        "accent_soft": "#163c4a",
        "button": "#404040",
        "button_hover": "#4a4a4a",
        "button_active": "#363636",
        "button_border": "#5a5a5a",
        "button_border_bottom": "#2b2b2b",
        "button_disabled": "#333333",
        "button_disabled_border": "#444444",
        "input_border": "#5a5a5a",
        "header": "#23343b",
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
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 8px;
    padding: 0 4px;
    color: {accent_text};
    background: {window};
    font-weight: 600;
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
QPushButton:focus, QToolButton:focus {{
    border-color: {accent_text};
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
/* Reserve space independently of native Windows 11's side-by-side spin buttons. */
QAbstractSpinBox {{
    padding: 0;
}}
/* Qt 6.11.3 stopped applying the spin box padding to its editor, which then ran under the
   buttons; the editor's own padding keeps the text clear of them with every Qt version. */
QAbstractSpinBox > QLineEdit {{
    padding: 0 4px;
    border: none;
    background: transparent;
}}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{
    subcontrol-origin: border;
    width: 18px;
    border-left: 1px solid {input_border};
    background: {button};
}}
QAbstractSpinBox::up-button {{
    subcontrol-position: top right;
    border-bottom: 1px solid {input_border};
    border-top-right-radius: 3px;
}}
QAbstractSpinBox::down-button {{
    subcontrol-position: bottom right;
    border-bottom-right-radius: 3px;
}}
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{
    background: {accent_soft};
}}
QAbstractSpinBox::up-button:pressed, QAbstractSpinBox::down-button:pressed {{
    background: {header};
}}
QAbstractSpinBox::up-arrow {{
    image: url("{spin_up}");
    width: 8px;
    height: 5px;
}}
QAbstractSpinBox::down-arrow {{
    image: url("{spin_down}");
    width: 8px;
    height: 5px;
}}
QAbstractSpinBox::up-arrow:disabled, QAbstractSpinBox::up-arrow:off {{
    image: url("{spin_up_disabled}");
}}
QAbstractSpinBox::down-arrow:disabled, QAbstractSpinBox::down-arrow:off {{
    image: url("{spin_down_disabled}");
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
    color: {accent_text};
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
    background: {accent_soft};
    color: {accent_text};
    border-top-color: {accent};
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


def palette_dark(palette: QPalette) -> bool:
    """Whether *palette* is a dark one (the text is lighter than the window)."""
    window = palette.color(QPalette.ColorRole.Window).lightness()
    return palette.color(QPalette.ColorRole.WindowText).lightness() > window


def start_hint_color(palette: QPalette) -> QColor:
    """Return the accent color marking the place to start while nothing is loaded.

    The web version's ``--accent`` (light / dark); the palette's highlight is the system
    accent color, which can be anything.
    """
    return QColor("#2a82da" if palette_dark(palette) else "#005fb8")


def build_stylesheet(dark: bool) -> str:
    """Return the application style sheet for the dark (True) or light (False) scheme."""
    variant = "dark" if dark else "light"
    icons = {
        f"spin_{direction}{suffix}": asset_path(
            "icons", f"spin-{direction}-{color}.svg"
        ).as_posix()
        for direction in ("up", "down")
        for suffix, color in (("", variant), ("_disabled", "disabled"))
    }
    return _TEMPLATE.format(**TOKENS[dark], **icons)


def build_palette(dark: bool) -> QPalette:
    """Return matching colors for native controls, container backgrounds and plots."""
    colors = TOKENS[dark]
    # Derive the bevel shades that native styles use from the same surface colors.
    palette = QPalette(QColor(colors["button"]), QColor(colors["window"]))
    for role, token in {
        QPalette.ColorRole.Window: "window",
        QPalette.ColorRole.WindowText: "text",
        QPalette.ColorRole.Base: "base",
        QPalette.ColorRole.AlternateBase: "panel",
        QPalette.ColorRole.Button: "button",
        QPalette.ColorRole.ButtonText: "text",
        QPalette.ColorRole.Text: "text",
        QPalette.ColorRole.PlaceholderText: "text_dim",
        QPalette.ColorRole.ToolTipBase: "base",
        QPalette.ColorRole.ToolTipText: "text",
        QPalette.ColorRole.Highlight: "accent",
        QPalette.ColorRole.Link: "accent_text",
    }.items():
        palette.setColor(role, QColor(colors[token]))
    # Native Qt >= 6.6 controls may use Accent instead of Highlight.
    if hasattr(QPalette.ColorRole, "Accent"):
        palette.setColor(QPalette.ColorRole.Accent, QColor(colors["accent"]))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    for role in (
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
    ):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(colors["disabled"]))
    return palette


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
    widget.setPalette(build_palette(dark))
    widget.setStyleSheet(build_stylesheet(dark))
