"""Checks of the Briefcase desktop bundle against the library."""

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

from packaging.version import Version
import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10, where pytest brings tomli
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[2]


def _load_run_briefcase():
    path = ROOT / "packaging/briefcase/scripts/run_briefcase.py"
    spec = importlib.util.spec_from_file_location("run_briefcase", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bundle_requires_match_gui_and_dicom_extras():
    root = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))
    bundle = tomllib.loads((ROOT / "packaging/briefcase/pyproject.toml").read_text("utf-8"))
    requires = bundle["tool"]["briefcase"]["app"]["pyradplan_app"]["requires"]
    extras = root["project"]["optional-dependencies"]

    assert set(extras["gui"]) <= set(requires)
    # The app decodes compressed DICOM; its users cannot install the extra themselves.
    assert set(extras["dicom-codecs"]) <= set(requires)


def test_app_loads_qt_before_simpleitk(monkeypatch):
    """The app imports Qt first, so on Windows Qt uses the C++ runtime PySide6 ships."""
    pytest.importorskip("PySide6")
    monkeypatch.delenv("PYRADPLAN_GUI_DISABLED", raising=False)
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import pyradplan_app.app; "
        "mods = list(sys.modules); "
        "print(mods.index('PySide6.QtCore') < mods.index('SimpleITK'))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(ROOT / "packaging/briefcase/src")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "True"


def test_installer_option_reaches_the_post_install_script():
    bundle = tomllib.loads((ROOT / "packaging/briefcase/pyproject.toml").read_text("utf-8"))
    windows = bundle["tool"]["briefcase"]["app"]["pyradplan_app"]["windows"]
    (option,) = windows["install_option"]
    assert option["name"] == "check_for_updates"
    assert option["default"] is False
    script = ROOT / "packaging/briefcase" / windows["post_install_script"]
    assert "%OPTION_CHECK_FOR_UPDATES%" in script.read_text("utf-8")


@pytest.mark.skipif(sys.platform != "win32", reason="runs the batch file of the Windows MSI")
@pytest.mark.parametrize(
    "option, existing, expected",
    [("1", False, True), ("0", False, False), ("0", True, True), ("1", True, True)],
)
def test_post_install_script(tmp_path, option, existing, expected):
    scripts = tmp_path / "install folder" / "_installer"
    scripts.mkdir(parents=True)
    script = scripts / "post_install.bat"
    shutil.copyfile(ROOT / "packaging/briefcase/scripts/post_install.bat", script)
    marker = scripts.parent / "check_for_updates"
    if existing:
        marker.touch()
    env = {**os.environ, "OPTION_CHECK_FOR_UPDATES": option}
    subprocess.run(["cmd", "/c", str(script)], env=env, check=True, cwd=tmp_path)
    assert marker.exists() is expected


@pytest.mark.parametrize(
    "marker, user_choice, expected",
    [
        (False, None, False),
        (True, None, True),
        (True, False, False),
        (True, True, True),
        (False, True, True),
    ],
)
def test_app_applies_the_installer_default(tmp_path, monkeypatch, marker, user_choice, expected):
    """The choice of the installer holds until the user has made their own."""
    pytest.importorskip("PySide6")
    import pyRadPlan
    from pyRadPlan import GuiSettings

    monkeypatch.syspath_prepend(str(ROOT / "packaging/briefcase/src"))
    monkeypatch.delitem(sys.modules, "pyradplan_app", raising=False)
    monkeypatch.delitem(sys.modules, "pyradplan_app.app", raising=False)
    from pyradplan_app import app

    monkeypatch.delenv("PYRADPLAN_GUI_CHECK_FOR_UPDATES", raising=False)
    env_file = tmp_path / ".env"
    if user_choice is not None:
        env_file.write_text(f"PYRADPLAN_GUI_CHECK_FOR_UPDATES={str(user_choice).lower()}\n")
    monkeypatch.setattr(pyRadPlan.settings, "gui", GuiSettings(_env_file=env_file))
    monkeypatch.setattr(app, "UPDATE_CHECK_MARKER", tmp_path / "check_for_updates")
    if marker:
        app.UPDATE_CHECK_MARKER.touch()

    app.apply_installer_defaults()
    assert pyRadPlan.settings.gui.check_for_updates is expected
    # "pyradplan_app" in sys.modules is how pyRadPlan recognizes the desktop app.
    sys.modules.pop("pyradplan_app.app", None)
    sys.modules.pop("pyradplan_app", None)


def test_copy_msvc_runtime(tmp_path):
    """All msvcp140 DLLs of shiboken6 are copied, replacing older copies."""
    shiboken = tmp_path / "app_packages/shiboken6"
    shiboken.mkdir(parents=True)
    names = ["msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll"]
    for name in [*names, "vcruntime140.dll"]:
        (shiboken / name).write_text(f"new {name}")
    target = tmp_path / "src"
    target.mkdir()
    (target / "msvcp140.dll").write_text("old")

    copied = _load_run_briefcase().copy_msvc_runtime(tmp_path / "app_packages", target)

    assert sorted(p.name for p in copied) == names
    assert (target / "msvcp140.dll").read_text() == "new msvcp140.dll"
    assert not (target / "vcruntime140.dll").exists()


def test_copy_msvc_runtime_fails_without_runtime(tmp_path):
    """A bundle without the runtime fails the build instead of silently shipping without it."""
    (tmp_path / "shiboken6").mkdir()
    with pytest.raises(FileNotFoundError):
        _load_run_briefcase().copy_msvc_runtime(tmp_path, tmp_path)


@pytest.mark.skipif(sys.platform != "win32", reason="PySide6 ships the runtime on Windows only")
def test_pyside6_ships_msvc_runtime_in_shiboken6():
    """The layout the bundle relies on holds for the installed PySide6, e.g. after an update."""
    spec = importlib.util.find_spec("shiboken6")
    if spec is None:
        pytest.skip("PySide6 is not installed")
    assert (Path(spec.origin).parent / "msvcp140.dll").is_file()


@pytest.fixture
def sync_version(tmp_path):
    """The version script in a copy of the repository layout, so it edits files in tmp_path."""
    scripts = tmp_path / "packaging/briefcase/scripts"
    scripts.mkdir(parents=True)
    script = scripts / "sync_version.py"
    shutil.copyfile(ROOT / "packaging/briefcase/scripts/sync_version.py", script)
    (tmp_path / "pyproject.toml").write_bytes(
        b'[project]\r\nname = "pyRadPlan"\r\nversion = "0.10.2"\r\n'
    )
    (tmp_path / "CHANGELOG.md").write_text("# Changelog\n")
    (tmp_path / "packaging/briefcase/pyproject.toml").write_text(
        '[tool.briefcase]\nversion = "0.5.0"\n'
    )
    spec = importlib.util.spec_from_file_location("sync_version", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _versions(module):
    root = tomllib.loads(module.ROOT_PYPROJECT.read_text("utf-8"))
    app = tomllib.loads(module.BRIEFCASE_PYPROJECT.read_text("utf-8"))
    return root["project"]["version"], app["tool"]["briefcase"]["version"]


def test_sync_version_copies_the_root_version_and_changelog(sync_version):
    assert sync_version.main([]) == 0

    assert _versions(sync_version) == ("0.10.2", "0.10.2")
    assert sync_version.BRIEFCASE_CHANGELOG.read_text() == "# Changelog\n"


def test_sync_version_check_only_verifies(sync_version):
    assert sync_version.main(["--check"]) == 1
    assert _versions(sync_version) == ("0.10.2", "0.5.0")
    assert not sync_version.BRIEFCASE_CHANGELOG.exists()

    sync_version.main([])
    assert sync_version.main(["--check"]) == 0


def test_sync_version_local_version_stamps_both_projects(sync_version):
    assert sync_version.main(["--local-version", "develop.ab071a47"]) == 0
    assert _versions(sync_version) == ("0.10.2+develop.ab071a47",) * 2

    # A later label replaces the first one instead of piling up
    assert sync_version.main(["--local-version", "develop.c0ffee1"]) == 0
    stamped = _versions(sync_version)
    assert stamped == ("0.10.2+develop.c0ffee1",) * 2
    assert sync_version.main(["--check"]) == 0

    # Briefcase takes the MSI version from the numeric release segment
    assert Version(stamped[1]).release == (0, 10, 2)


def test_sync_version_keeps_line_endings(sync_version):
    sync_version.main(["--local-version", "dev1"])

    assert sync_version.ROOT_PYPROJECT.read_bytes() == (
        b'[project]\r\nname = "pyRadPlan"\r\nversion = "0.10.2+dev1"\r\n'
    )


@pytest.mark.parametrize("label", ["", "a b", "dev+1", "a..b"])
def test_sync_version_rejects_an_invalid_local_label(sync_version, label):
    with pytest.raises(SystemExit):
        sync_version.main(["--local-version", label])

    assert _versions(sync_version) == ("0.10.2", "0.5.0")
