"""Tests for the update notice of the main window. No test talks to the network."""

import json
import os
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")

from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QMessageBox

from pyRadPlan import _settings as settings_module
from pyRadPlan._settings import get_settings
from pyRadPlan.app import _updates as updates
from pyRadPlan.app._updates import Release, UpdateState
from pyRadPlan.gui.menus import _settings as settings_menu
from pyRadPlan.gui.menus._settings import SettingsDialog
from pyRadPlan.gui.widgets import _update_check
from pyRadPlan.gui.windows._main_win import MainWindow
from pyRadPlan.gui.workspace import WorkspaceManager

REPO = "https://github.com/e0404/pyRadPlan/"
PAGE = f"{REPO}releases/tag/v0.11.0"
MSI = f"{REPO}releases/download/v0.11.0/pyRadPlan-0.11.0.msi"
VARIABLE = "PYRADPLAN_GUI_CHECK_FOR_UPDATES"


def _payload(version="0.11.0", assets=None):
    return json.dumps(
        {
            "tag_name": f"v{version}",
            "html_url": PAGE,
            "assets": [{"name": n, "browser_download_url": u} for n, u in (assets or {}).items()],
        }
    ).encode()


@pytest.fixture(autouse=True)
def environment(tmp_path, monkeypatch):
    """A fresh data folder, pyRadPlan 0.10.2 from a checkout, and the check switched off."""
    data_dir = tmp_path / "data"
    monkeypatch.setenv("PYRADPLAN_DATA_DIR", str(data_dir))
    monkeypatch.setattr(settings_module, "EXTERNAL_ENV", frozenset())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(updates, "current_version", lambda: "0.10.2")
    monkeypatch.setattr(updates, "is_desktop_app", lambda: False)
    monkeypatch.setattr(updates, "installer_suffix", lambda: ".msi")
    gui = get_settings().gui
    saved = gui.model_dump()
    gui.check_for_updates = False
    yield data_dir
    for name, value in saved.items():
        setattr(gui, name, value)
    os.environ.pop(VARIABLE, None)
    os.environ.pop("PYRADPLAN_GUI_UI_MODE", None)


@pytest.fixture
def window(qapp, monkeypatch):
    win = MainWindow(WorkspaceManager())
    controller = win.update_controller
    requests = []
    monkeypatch.setattr(controller, "_fetch", lambda: requests.append(True))
    win.show()
    yield SimpleNamespace(
        win=win, controller=controller, banner=win._update_banner, requests=requests
    )
    win.close()


@pytest.fixture
def opened(monkeypatch):
    urls = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: urls.append(url.toString()))
    return urls


@pytest.fixture
def boxes(monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "open", lambda self: shown.append(self))
    return shown


def test_banner_is_hidden_initially(window):
    assert not window.banner.isVisible()


def test_no_request_on_startup_by_default(window):
    window.controller.check_on_startup()
    assert not window.requests


def test_request_on_startup_when_enabled(window):
    get_settings().gui.check_for_updates = True
    window.controller.check_on_startup()
    assert window.requests


def test_recent_check_is_shown_from_the_stored_release(window):
    UpdateState().record(
        Release("0.11.0", PAGE),
        updates.evaluate(Release("0.11.0", PAGE)),
    )
    get_settings().gui.check_for_updates = True
    window.controller.check_on_startup()
    assert not window.requests
    assert window.banner.isVisible()


def test_newer_release_shows_the_banner(window):
    window.controller.handle_response(_payload())
    assert window.banner.isVisible()
    assert window.banner.label.text() == "pyRadPlan 0.11.0 is available (you have 0.10.2)."
    assert not window.banner.btn_download.isVisible()


def test_same_release_shows_nothing(window, boxes):
    window.controller.handle_response(_payload("0.10.2"))
    assert not window.banner.isVisible()
    assert not boxes


def test_automatic_failure_is_silent(window, boxes):
    window.controller.handle_failure("offline")
    assert not window.banner.isVisible()
    assert not boxes


def test_desktop_app_waits_for_the_installer(window, monkeypatch):
    monkeypatch.setattr(updates, "is_desktop_app", lambda: True)
    window.controller.handle_response(_payload())
    assert not window.banner.isVisible()


def test_desktop_app_offers_the_installer(window, opened, monkeypatch):
    monkeypatch.setattr(updates, "is_desktop_app", lambda: True)
    window.controller.handle_response(_payload(assets={"pyRadPlan-0.11.0.msi": MSI}))
    assert window.banner.btn_download.isVisible()
    window.banner.btn_download.click()
    assert opened == [MSI]


def test_release_notes_button(window, opened):
    window.controller.handle_response(_payload())
    window.banner.btn_notes.click()
    assert opened == [PAGE]


def test_dismiss_hides_until_the_next_check(window):
    window.controller.handle_response(_payload())
    window.banner.btn_dismiss.click()
    assert not window.banner.isVisible()
    window.controller.handle_response(_payload())
    assert window.banner.isVisible()


def test_skip_silences_this_version_only(window):
    window.controller.handle_response(_payload())
    window.banner.btn_skip.click()
    assert not window.banner.isVisible()
    assert UpdateState.load().skipped_version == "0.11.0"
    window.controller.handle_response(_payload())
    assert not window.banner.isVisible()
    window.controller.handle_response(_payload("0.12.0"))
    assert window.banner.isVisible()


def test_help_menu_checks_even_when_switched_off(window):
    window.win._help_menu._act_updates.trigger()
    assert window.requests


def test_manual_check_reports_up_to_date(window, boxes):
    window.controller.check_now()
    window.controller.handle_response(_payload("0.10.2"))
    assert [box.text() for box in boxes] == ["pyRadPlan 0.10.2 is up to date."]


def test_manual_check_reports_a_skipped_version(window, boxes, opened):
    UpdateState(skipped_version="0.11.0").save()
    window.controller.check_now()
    window.controller.handle_response(_payload())
    (box,) = boxes
    assert "0.11.0 is available" in box.text()
    next(b for b in box.buttons() if b.text() == "Release notes").click()
    assert opened == [PAGE]


def test_manual_check_reports_a_pending_installer(window, boxes, monkeypatch):
    monkeypatch.setattr(updates, "is_desktop_app", lambda: True)
    window.controller.check_now()
    window.controller.handle_response(_payload())
    assert "not available yet" in boxes[0].text()


def test_manual_check_reports_a_failure(window, boxes):
    window.controller.check_now()
    window.controller.handle_failure("Host api.github.com not found")
    assert "Host api.github.com not found" in boxes[0].text()


def test_unusable_answer_is_a_failure(window, boxes):
    window.controller.check_now()
    window.controller.handle_response(b'{"message": "API rate limit exceeded"}')
    assert "Could not check for updates" in boxes[0].text()


def test_switching_the_setting_on_checks_right_away(window):
    window.controller.check_on_startup()
    window.controller.settings_changed()
    assert not window.requests
    get_settings().gui.check_for_updates = True
    window.controller.settings_changed()
    assert window.requests == [True]
    window.controller.settings_changed()
    assert window.requests == [True]


def test_preferences_save_the_choice(qapp, environment):
    dialog = SettingsDialog(section="gui")
    dialog._sub_forms["gui"]._editors["check_for_updates"].setChecked(True)
    dialog.apply()
    assert get_settings().gui.check_for_updates is True
    assert f"{VARIABLE}=true" in (environment / ".env").read_text()


def test_preferences_do_not_save_an_untouched_value(qapp, environment):
    get_settings().gui.check_for_updates = True  # e.g. the default of an installation
    dialog = SettingsDialog(section="gui")
    dialog.apply()
    assert not (environment / ".env").exists()


def test_preferences_lock_an_overridden_value(qapp, environment, monkeypatch):
    monkeypatch.setattr(settings_module, "EXTERNAL_ENV", frozenset({VARIABLE}))
    dialog = SettingsDialog(section="gui")
    editor = dialog._sub_forms["gui"]._editors["check_for_updates"]
    assert not editor.isEnabled()
    assert VARIABLE in editor.toolTip()
    dialog._sub_forms["gui"]._set_value("check_for_updates", True)
    dialog.apply()
    assert get_settings().gui.check_for_updates is False
    assert not (environment / ".env").exists()


def test_preferences_warn_when_the_choice_cannot_be_saved(qapp, monkeypatch):
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[2]))

    def fail(section, values):
        if values:
            raise PermissionError("read-only")

    monkeypatch.setattr(settings_menu, "persist_settings_values", fail)
    dialog = SettingsDialog(section="gui")
    dialog._sub_forms["gui"]._editors["check_for_updates"].setChecked(True)
    dialog.apply()
    assert get_settings().gui.check_for_updates is True
    assert len(warnings) == 1 and "read-only" in warnings[0]


def test_request_targets_the_releases_api(qapp, monkeypatch):
    requests = []

    class Signal:
        def connect(self, slot):
            pass

    class Manager:
        def __init__(self, parent):
            pass

        def get(self, request):
            requests.append(request)
            return SimpleNamespace(finished=Signal())

    monkeypatch.setattr(_update_check, "QNetworkAccessManager", Manager)
    win = MainWindow(WorkspaceManager())
    win.update_controller.check_now()
    win.update_controller.check_now()  # one request at a time
    assert [r.url().toString() for r in requests] == [updates.LATEST_RELEASE_URL]
    win.update_controller._reply = None
