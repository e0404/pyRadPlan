"""Tests for the update check logic and the persistence of its setting."""

import json
import os

import pytest

from pyRadPlan import _settings as settings_module
from pyRadPlan._settings import GuiSettings, get_settings
from pyRadPlan.app import _settings as app_settings
from pyRadPlan.app import _updates as updates
from pyRadPlan.app._updates import Release, Status, UpdateState

REPO = "https://github.com/e0404/pyRadPlan/"
VARIABLE = "PYRADPLAN_GUI_CHECK_FOR_UPDATES"


def _release(version="0.11.0", assets=()):
    return Release(
        version=version,
        page_url=f"{REPO}releases/tag/v{version}",
        assets={name: f"{REPO}releases/download/v{version}/{name}" for name in assets},
    )


def _payload(tag="v0.11.0", page=None, assets=()):
    return json.dumps(
        {
            "tag_name": tag,
            "html_url": page or f"{REPO}releases/tag/{tag}",
            "assets": [{"name": n, "browser_download_url": u} for n, u in assets],
        }
    )


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    path = tmp_path / "data"
    monkeypatch.setenv("PYRADPLAN_DATA_DIR", str(path))
    monkeypatch.setattr(settings_module, "EXTERNAL_ENV", frozenset())
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    gui = get_settings().gui
    saved = gui.check_for_updates
    gui.check_for_updates = False
    os.environ.pop(VARIABLE, None)
    yield path
    gui.check_for_updates = saved
    os.environ.pop(VARIABLE, None)


@pytest.mark.parametrize(
    "candidate, current, newer",
    [
        ("0.11.0", "0.10.2", True),
        ("0.10.10", "0.10.2", True),
        ("1.0.0", "0.99.0", True),
        ("v0.11.0", "0.10.2", True),
        ("0.10.2", "0.10.2", False),
        ("0.10", "0.10.0", False),
        ("0.10.1", "0.10.2", False),
        ("0.10.2", "0.10.2+develop.ab071a47", False),
        ("0.10.2", "0.11.0", False),
        ("0.11.0", "0.11.0rc1", True),
        ("0.11.0", "0.11.0.dev3", True),
        ("0.11.0rc1", "0.11.0", False),
        ("0.11.0", "0.11.0.post1", False),
    ],
)
def test_is_newer(candidate, current, newer):
    assert updates.is_newer(candidate, current) is newer


def test_is_newer_rejects_non_versions():
    with pytest.raises(ValueError):
        updates.is_newer("0.11.0", "")


def test_current_version_of_a_checkout_is_read_from_pyproject(tmp_path, monkeypatch):
    import pyRadPlan

    package = tmp_path / "pyRadPlan"
    package.mkdir()
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "pyRadPlan"\nversion = "9.8.7"\n')
    monkeypatch.setattr(pyRadPlan, "__file__", str(package / "__init__.py"))
    monkeypatch.setattr(pyRadPlan, "__version__", "0.0.1")
    assert updates.current_version() == "9.8.7"


@pytest.mark.parametrize("pyproject", [None, '[project]\nname = "other"\nversion = "9.8.7"\n'])
def test_current_version_of_an_installation_is_the_metadata(tmp_path, monkeypatch, pyproject):
    import pyRadPlan

    package = tmp_path / "pyRadPlan"
    package.mkdir()
    if pyproject is not None:
        (tmp_path / "pyproject.toml").write_text(pyproject)
    monkeypatch.setattr(pyRadPlan, "__file__", str(package / "__init__.py"))
    monkeypatch.setattr(pyRadPlan, "__version__", "0.0.1")
    assert updates.current_version() == "0.0.1"


def test_parse_release():
    url = f"{REPO}releases/download/v0.11.0/pyRadPlan-0.11.0.msi"
    release = updates.parse_release(_payload(assets=[("pyRadPlan-0.11.0.msi", url)]))
    assert release.version == "0.11.0"
    assert release.assets == {"pyRadPlan-0.11.0.msi": url}


def test_parse_release_drops_foreign_asset_links():
    release = updates.parse_release(_payload(assets=[("evil.msi", "https://example.com/e.msi")]))
    assert release.assets == {}


@pytest.mark.parametrize(
    "payload",
    [
        "not json",
        "[]",
        "{}",
        json.dumps({"message": "API rate limit exceeded"}),
        _payload(page="https://example.com/"),
        _payload(tag="nightly"),
    ],
)
def test_parse_release_rejects_anything_else(payload):
    with pytest.raises(ValueError):
        updates.parse_release(payload)


def test_evaluate_up_to_date():
    info = updates.evaluate(_release("0.10.2"), current="0.10.2", desktop_app=True)
    assert info.status is Status.UP_TO_DATE


def test_evaluate_outside_the_desktop_app_needs_no_installer():
    info = updates.evaluate(_release(), current="0.10.2", desktop_app=False)
    assert info.status is Status.AVAILABLE
    assert info.download_url is None
    assert info.page_url == f"{REPO}releases/tag/v0.11.0"


def test_evaluate_desktop_app_waits_for_its_installer(monkeypatch):
    monkeypatch.setattr(updates, "installer_suffix", lambda: ".msi")
    release = _release(assets=["pyRadPlan-0.11.0-arm64.dmg", "THIRD_PARTY_NOTICES-windows.txt"])
    info = updates.evaluate(release, current="0.10.2", desktop_app=True)
    assert info.status is Status.PENDING


def test_evaluate_desktop_app_links_its_installer(monkeypatch):
    monkeypatch.setattr(updates, "installer_suffix", lambda: ".msi")
    release = _release(assets=["pyRadPlan-0.11.0-arm64.dmg", "pyRadPlan-0.11.0.msi"])
    info = updates.evaluate(release, current="0.10.2", desktop_app=True)
    assert info.status is Status.AVAILABLE
    assert info.download_url.endswith("/pyRadPlan-0.11.0.msi")


@pytest.mark.parametrize(
    "system, machine, suffix",
    [
        ("win32", "AMD64", ".msi"),
        ("darwin", "arm64", "-arm64.dmg"),
        ("darwin", "x86_64", "-x86_64.dmg"),
        ("linux", "x86_64", ".deb"),
    ],
)
def test_installer_suffix(monkeypatch, system, machine, suffix):
    monkeypatch.setattr(updates.sys, "platform", system)
    monkeypatch.setattr(updates.platform, "machine", lambda: machine)
    assert updates.installer_suffix() == suffix


def test_state_round_trip(data_dir):
    state = UpdateState(last_checked=12.5, release=_release(), skipped_version="0.10.9")
    state.save()
    assert UpdateState.load() == state


@pytest.mark.parametrize("content", [None, "", "garbage", "[]", '{"release": {"version": 1}}'])
def test_state_missing_or_damaged(data_dir, content):
    if content is not None:
        data_dir.mkdir()
        UpdateState.path().write_text(content)
    assert UpdateState.load() == UpdateState()


def test_state_rejects_a_stored_foreign_link(data_dir):
    UpdateState(release=Release("0.11.0", "https://example.com/")).save()
    assert UpdateState.load().release is None


def test_state_is_due():
    state = UpdateState(last_checked=1000.0, release=_release())
    assert not state.is_due(now=1000.0 + updates.CHECK_INTERVAL - 1)
    assert state.is_due(now=1000.0 + updates.CHECK_INTERVAL)
    assert state.is_due(now=999.0)  # the clock was set back
    assert UpdateState(last_checked=1000.0).is_due(now=1001.0)


def test_record_counts_as_checked_unless_the_installer_is_pending(data_dir):
    state = UpdateState(last_checked=999.0, release=_release("0.10.2"))
    pending = updates.UpdateInfo(Status.PENDING, "0.10.2", "0.11.0", REPO)
    state.record(_release(), pending, now=1000.0)
    assert UpdateState.load().is_due(now=1001.0)
    available = updates.UpdateInfo(Status.AVAILABLE, "0.10.2", "0.11.0", REPO)
    state.record(_release(), available, now=1000.0)
    assert not UpdateState.load().is_due(now=1001.0)


def test_check_is_off_by_default(monkeypatch):
    monkeypatch.delenv(VARIABLE, raising=False)
    assert GuiSettings(_env_file=None).check_for_updates is False


def test_persist_keeps_the_rest_of_the_file(data_dir):
    data_dir.mkdir()
    env = data_dir / ".env"
    env.write_text(f"# my keys\nANTHROPIC_API_KEY=dummy\n{VARIABLE}=false\nOTHER='a b'\n")
    app_settings.persist_settings_values("gui", {"check_for_updates": True})
    assert env.read_text() == (
        f"# my keys\nANTHROPIC_API_KEY=dummy\n{VARIABLE}=true\nOTHER='a b'\n"
    )


def test_persisted_value_is_read_by_new_settings(data_dir):
    app_settings.persist_settings_values("gui", {"check_for_updates": True})
    assert GuiSettings().check_for_updates is True


@pytest.mark.parametrize(
    "section, values",
    [
        ("gui", {}),
        ("gui", {"ui_mode": "educational"}),
        ("xp", {"prefer_gpu": False}),
        ("general", {"base_data_path": "somewhere"}),
    ],
)
def test_nothing_else_is_persisted(data_dir, section, values):
    app_settings.persist_settings_values(section, values)
    assert not data_dir.exists()


def test_not_locked_by_default(data_dir):
    assert app_settings.locked_reason("gui", "check_for_updates") is None


def test_locked_by_an_external_environment_variable(data_dir, monkeypatch):
    monkeypatch.setattr(settings_module, "EXTERNAL_ENV", frozenset({VARIABLE}))
    assert VARIABLE in app_settings.locked_reason("gui", "check_for_updates")


def test_not_locked_by_a_variable_the_process_set_itself(data_dir, monkeypatch):
    monkeypatch.setenv(VARIABLE, "true")
    assert app_settings.locked_reason("gui", "check_for_updates") is None


def test_locked_by_the_env_file_of_the_working_directory(data_dir, tmp_path):
    (tmp_path / "work" / ".env").write_text(f"{VARIABLE}=true\n")
    assert ".env" in app_settings.locked_reason("gui", "check_for_updates")


def test_not_locked_by_the_user_env_file_as_working_directory_file(data_dir, monkeypatch):
    app_settings.persist_settings_values("gui", {"check_for_updates": True})
    monkeypatch.chdir(data_dir)
    assert app_settings.locked_reason("gui", "check_for_updates") is None


def test_locked_in_the_browser(data_dir, monkeypatch):
    monkeypatch.setattr(app_settings, "running_in_pyodide", lambda: True)
    assert app_settings.locked_reason("gui", "check_for_updates")


def test_settings_set_persists_a_change(client, data_dir):
    params = {"section": "gui", "values": {"check_for_updates": True}}
    client.ok("app.settings_set", params, session=False)
    assert f"{VARIABLE}=true" in (data_dir / ".env").read_text()


GRID_VARIABLE = "PYRADPLAN_RESULT_GRID"


@pytest.fixture
def result_grid_setting(data_dir, monkeypatch):
    monkeypatch.setenv(GRID_VARIABLE, "dose_grid")
    settings = get_settings()
    saved = settings.result_grid
    settings.result_grid = "dose_grid"
    yield settings
    settings.result_grid = saved


def test_result_grid_is_persisted(result_grid_setting, data_dir):
    app_settings.persist_settings_values("general", {"result_grid": "both"})
    assert f"{GRID_VARIABLE}=both" in (data_dir / ".env").read_text()
    os.environ.pop(GRID_VARIABLE)
    assert settings_module.PyRadPlanSettings().result_grid == "both"


def test_settings_set_persists_the_result_grid(client, result_grid_setting, data_dir):
    params = {"section": "general", "values": {"result_grid": "ct_grid"}}
    client.ok("app.settings_set", params, session=False)
    assert result_grid_setting.result_grid == "ct_grid"
    assert f"{GRID_VARIABLE}=ct_grid" in (data_dir / ".env").read_text()


def test_result_grid_is_locked_by_an_external_environment_variable(data_dir, monkeypatch):
    assert app_settings.locked_reason("general", "result_grid") is None
    monkeypatch.setattr(settings_module, "EXTERNAL_ENV", frozenset({GRID_VARIABLE}))
    assert GRID_VARIABLE in app_settings.locked_reason("general", "result_grid")


def test_settings_set_does_not_persist_an_unchanged_value(client, data_dir):
    params = {"section": "gui", "values": {"check_for_updates": False}}
    client.ok("app.settings_set", params, session=False)
    assert not data_dir.exists()


def test_settings_set_applies_when_the_file_cannot_be_written(client, data_dir, monkeypatch):
    def fail(section, values):
        raise PermissionError("read-only")

    monkeypatch.setattr(app_settings, "persist_settings_values", fail)
    params = {"section": "gui", "values": {"check_for_updates": True}}
    client.ok("app.settings_set", params, session=False)
    assert get_settings().gui.check_for_updates is True
