"""Theme regressions on native styles as well as Fusion (including Windows 11)."""

from pathlib import Path
import re

import pytest

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QGroupBox,
    QSpinBox,
    QStyle,
    QStyleFactory,
    QStyleOptionSpinBox,
    QVBoxLayout,
    QWidget,
)

from pyRadPlan.gui._theme import TOKENS, apply_app_font, apply_style_sheet
from pyRadPlan.gui.widgets._base import AdaptiveDoubleSpinBox
from pyRadPlan.gui.widgets._logo_widget import LogoWidget
from pyRadPlan.gui.widgets.analysis._gamma import GammaWidget


@pytest.mark.parametrize("dark", [False, True])
def test_brand_colors_match_documentation_and_web(dark):
    """Keep the three frontends' color contract from drifting independently."""
    root = Path(__file__).resolve().parents[2]
    scheme = "dark" if dark else "light"
    docs = (root / "docs/_static/css/custom.css").read_text(encoding="utf-8")
    block = re.search(r'html\[data-theme="' + scheme + r'"\]\s*\{([^}]+)', docs)[1]
    doc_colors = dict(re.findall(r"--pst-color-([\w-]+):\s*(#[\da-f]+)", block))
    colors = TOKENS[dark]
    assert colors["window"] == colors["panel"] == doc_colors["surface"]
    assert colors["base"] == doc_colors["background"]
    assert colors["text"] == doc_colors["text-base"]
    assert colors["accent"] == doc_colors["primary"]
    assert colors["accent_text"] == doc_colors["secondary"]
    css = (root / "web/src" / ("theme.css" if dark else "styles.css")).read_text(encoding="utf-8")
    block = css.split("{", 1)[1].split("}", 1)[0]
    web_colors = dict(re.findall(r"--([\w-]+):\s*(#[\da-f]+)", block))
    for token, color in colors.items():
        web_token = token.replace("_", "-")
        if web_token in web_colors:
            assert color == web_colors[web_token], token


@pytest.fixture(params=QStyleFactory.keys())
def native_style(qapp, request):
    """Explicitly exercise installed native styles, even on an offscreen platform."""
    apply_app_font(qapp)
    original = qapp.style().name()
    qapp.setStyle(request.param)
    yield request.param
    qapp.setStyle(original)


@pytest.mark.parametrize("dark", [False, True])
@pytest.mark.parametrize("spin_type", [AdaptiveDoubleSpinBox, QSpinBox])
def test_spin_buttons_do_not_cover_values_and_step(qapp, native_style, dark, spin_type):
    """The native step controls neither overlap the editor nor lose their input behavior."""
    host = QWidget()
    host.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    apply_style_sheet(host, dark)
    layout = QVBoxLayout(host)
    spin = spin_type()
    spin.setRange(-1000, 1000)
    spin.setValue(100)
    layout.addWidget(spin)
    # The objectives table uses each editor's hint, including font/DPI-dependent width.
    spin.setFixedWidth(max(90, spin.sizeHint().width()))
    try:
        host.show()
        qapp.processEvents()
        option = QStyleOptionSpinBox()
        spin.initStyleOption(option)
        buttons = [
            spin.style().subControlRect(QStyle.CC_SpinBox, option, control, spin)
            for control in (QStyle.SC_SpinBoxUp, QStyle.SC_SpinBoxDown)
        ]
        edit = spin.lineEdit().geometry()
        assert edit.width() - 8 >= spin.fontMetrics().horizontalAdvance(spin.textFromValue(-999))
        assert not buttons[0].intersects(buttons[1])
        for button in buttons:
            assert spin.rect().contains(button)
            # Qt >= 6.11.3 lets the editor run 1 px under the button's border; the editor's own
            # 4 px padding keeps the text clear of it.
            assert not button.intersects(edit.adjusted(0, 0, -4, 0))
            assert 0 < button.width() <= 20
        QTest.mouseClick(spin, Qt.MouseButton.LeftButton, pos=buttons[0].center())
        assert spin.value() == 101
        QTest.mouseClick(spin, Qt.MouseButton.LeftButton, pos=buttons[1].center())
        assert spin.value() == 100
        spin.setFocus()
        QTest.keyClick(spin, Qt.Key.Key_Up)
        assert spin.value() == 101
        spin.setEnabled(False)
        QTest.mouseClick(spin, Qt.MouseButton.LeftButton, pos=buttons[0].center())
        assert spin.value() == 101
    finally:
        host.close()
        host.deleteLater()
        qapp.processEvents()


def test_containers_and_svg_logos_follow_the_window_surface(qapp, native_style):
    """Styled and unstyled children paint the same surface through scheme changes."""
    host = QWidget()
    host.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    layout = QVBoxLayout(host)
    group = QGroupBox("Objectives and constraints")
    content = QWidget()
    content.setMinimumSize(80, 30)
    QVBoxLayout(group).addWidget(content)
    logo = LogoWidget()
    layout.addWidget(logo)
    layout.addWidget(group)
    host.resize(600, 240)
    try:
        host.show()
        # Repeated changes also catch a stale palette or logo variant after a toggle.
        for dark in (False, True, False):
            apply_style_sheet(host, dark)
            qapp.processEvents()
            surface = QColor(TOKENS[dark]["window"])
            for widget in (host, group, content, logo, logo._logo, logo._dkfz):
                assert widget.palette().color(QPalette.ColorRole.Window) == surface
                # Top-left is outside each SVG's artwork and the group box's border.
                assert widget.grab().toImage().pixelColor(0, 0) == surface
            assert ("white" in logo._dkfz_variant()) == dark
            assert (
                host.palette().color(QPalette.ColorRole.Highlight).name() == TOKENS[dark]["accent"]
            )
    finally:
        host.close()
        host.deleteLater()
        qapp.processEvents()


def test_group_titles_preserve_gamma_result_font(qapp, native_style):
    """Theme switches keep the pass-rate label bold and enlarged without bolding its siblings."""
    host = QWidget()
    host.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    apply_style_sheet(host, False)
    gamma = GammaWidget()
    expected_size = gamma.pass_rate_label.font().pointSizeF()
    QVBoxLayout(host).addWidget(gamma)
    try:
        host.show()
        for dark in (False, True, False):
            apply_style_sheet(host, dark)
            qapp.processEvents()
            assert gamma.pass_rate_label.font().bold()
            assert gamma.pass_rate_label.font().pointSizeF() == expected_size
            assert not gamma.status_label.font().bold()
            assert not gamma.compute_btn.font().bold()
    finally:
        host.close()
        host.deleteLater()
        qapp.processEvents()
