"""The result grid in the Qt Preferences: saved for the next start, locked when set externally."""

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QLabel, QMessageBox

from pyRadPlan import _settings as settings_module
from pyRadPlan._settings import get_settings
from pyRadPlan.gui.menus import _settings as settings_menu
from pyRadPlan.gui.menus._settings import SettingsDialog

VARIABLE = "PYRADPLAN_RESULT_GRID"


@pytest.fixture
def environment(tmp_path, monkeypatch):
    """A fresh per-user data folder; what the dialog writes to the environment is undone."""
    data_dir = tmp_path / "data"
    monkeypatch.setenv("PYRADPLAN_DATA_DIR", str(data_dir))
    monkeypatch.setattr(settings_module, "EXTERNAL_ENV", frozenset())
    # set first: monkeypatch only restores what it has seen
    for name in (VARIABLE, "PYRADPLAN_BASE_DATA_PATH"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    settings = get_settings()
    saved = settings.model_dump(include={"result_grid", "base_data_path"})
    settings.result_grid = "dose_grid"
    yield data_dir
    for name, value in saved.items():
        setattr(settings, name, value)


def _editor(dialog):
    return dialog._general_form._editors["result_grid"]


def test_preferences_save_the_result_grid(qapp, environment):
    dialog = SettingsDialog()
    dialog._general_form._set_value("result_grid", "both")
    dialog.apply()
    assert get_settings().result_grid == "both"
    assert f"{VARIABLE}=both" in (environment / ".env").read_text()


def test_preferences_do_not_save_an_untouched_result_grid(qapp, environment):
    SettingsDialog().apply()
    assert not (environment / ".env").exists()


def test_preferences_lock_an_overridden_result_grid(qapp, environment, monkeypatch):
    monkeypatch.setattr(settings_module, "EXTERNAL_ENV", frozenset({VARIABLE}))
    dialog = SettingsDialog()
    assert not _editor(dialog).isEnabled()
    assert VARIABLE in _editor(dialog).toolTip()
    dialog._general_form._set_value("result_grid", "ct_grid")
    dialog.apply()
    assert get_settings().result_grid == "dose_grid"
    assert not (environment / ".env").exists()


def test_the_result_grid_is_editable_without_an_override(qapp, environment):
    assert _editor(SettingsDialog()).isEnabled()


def test_preferences_warn_when_the_result_grid_cannot_be_saved(qapp, environment, monkeypatch):
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[2]))

    def fail(section, values):
        if values:
            raise PermissionError("read-only")

    monkeypatch.setattr(settings_menu, "persist_settings_values", fail)
    dialog = SettingsDialog()
    dialog._general_form._set_value("result_grid", "ct_grid")
    dialog.apply()
    assert get_settings().result_grid == "ct_grid"
    assert len(warnings) == 1 and "read-only" in warnings[0]


def test_the_general_tab_explains_the_three_modes(qapp, environment):
    dialog = SettingsDialog()
    text = " ".join(label.text() for label in dialog._tabs.widget(0).findChildren(QLabel))
    for mode in ("dose_grid", "ct_grid", "both"):
        assert mode in text
