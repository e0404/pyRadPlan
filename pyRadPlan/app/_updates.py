"""Comparison of the running pyRadPlan with the latest GitHub release.

Frontend-independent and without network access: a frontend fetches :data:`LATEST_RELEASE_URL`
and hands the response to :func:`parse_release` and :func:`evaluate`. What has to survive a
restart without being a setting (time of the last check, the release it found, a skipped
version) is kept in :class:`UpdateState`.
"""

from __future__ import annotations

import json
import logging
import platform
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Mapping, Optional

from pyRadPlan.core import get_data_dir

logger = logging.getLogger(__name__)

REPOSITORY_URL = "https://github.com/e0404/pyRadPlan/"
LATEST_RELEASE_URL = "https://api.github.com/repos/e0404/pyRadPlan/releases/latest"

#: Seconds between two automatic requests.
CHECK_INTERVAL = 24 * 60 * 60

_VERSION = re.compile(r"v?(\d+(?:\.\d+)*)([^+]*)")
_PRE_RELEASE = re.compile(r"(a|b|c|rc|alpha|beta|pre|preview|dev)\d*", re.IGNORECASE)


@dataclass(frozen=True)
class Release:
    """A published release: its version, its page and the download URL per asset name."""

    version: str
    page_url: str
    assets: Mapping[str, str] = field(default_factory=dict)


class Status(Enum):
    """Outcome of comparing the running version with a release."""

    UP_TO_DATE = "up_to_date"
    AVAILABLE = "available"
    #: A newer release exists, but the installer for this platform is not attached yet.
    PENDING = "pending"


@dataclass(frozen=True)
class UpdateInfo:
    """What a frontend shows about a release compared with the running version."""

    status: Status
    current: str
    latest: str
    page_url: str
    #: Installer for this platform; only set for the desktop app.
    download_url: Optional[str] = None


def _version_key(version: str) -> tuple[tuple[int, ...], int]:
    match = _VERSION.match(version.strip())
    if match is None:
        raise ValueError(f"Not a version number: {version!r}")
    numbers = [int(part) for part in match.group(1).split(".")]
    while len(numbers) > 1 and numbers[-1] == 0:
        numbers.pop()
    pre = _PRE_RELEASE.search(match.group(2)) is not None
    return tuple(numbers), 0 if pre else 1


def is_newer(candidate: str, current: str) -> bool:
    """Whether the version *candidate* is newer than *current*.

    A pre-release is older than its release; a local version label (``+...``) is ignored.
    """
    return _version_key(candidate) > _version_key(current)


def current_version() -> str:
    """Version of the running pyRadPlan.

    In a source checkout this is the version of its ``pyproject.toml``: the metadata of an
    editable install is written once and does not follow ``git pull``.
    """
    import pyRadPlan  # noqa: PLC0415

    pyproject = Path(pyRadPlan.__file__).resolve().parents[1] / "pyproject.toml"
    try:
        text = pyproject.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        text = ""
    if re.search(r'^name\s*=\s*"pyRadPlan"', text, flags=re.M):
        match = re.search(r'^version\s*=\s*"([^"]+)"', text, flags=re.M)
        if match:
            return match.group(1)
    return getattr(pyRadPlan, "__version__", "")


def is_desktop_app() -> bool:
    """Whether pyRadPlan runs as the installed desktop application."""
    return "pyradplan_app" in sys.modules


def installer_suffix() -> str:
    """File name ending of the release asset that installs the desktop app here."""
    if sys.platform == "win32":
        return ".msi"
    if sys.platform == "darwin":
        return "-arm64.dmg" if platform.machine() == "arm64" else "-x86_64.dmg"
    return ".deb"


def parse_release(payload: bytes | str) -> Release:
    """Read a release from the response of the GitHub releases API.

    Links that do not point into the pyRadPlan repository are dropped, as they end up
    behind a button.

    Raises
    ------
    ValueError
        If *payload* is not a release of pyRadPlan.
    """
    data = json.loads(payload)
    try:
        version = str(data["tag_name"]).removeprefix("v")
        page_url = str(data["html_url"])
        assets = {
            str(asset["name"]): str(asset["browser_download_url"])
            for asset in data.get("assets") or []
        }
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Unexpected release description: {exc!r}") from exc
    _version_key(version)
    if not page_url.startswith(REPOSITORY_URL):
        raise ValueError(f"Release page outside of the pyRadPlan repository: {page_url}")
    assets = {name: url for name, url in assets.items() if url.startswith(REPOSITORY_URL)}
    return Release(version=version, page_url=page_url, assets=assets)


def evaluate(
    release: Release,
    current: Optional[str] = None,
    desktop_app: Optional[bool] = None,
) -> UpdateInfo:
    """Compare *release* with the running pyRadPlan.

    For the desktop app, a newer release only counts as available once the installer for
    this platform is attached to it: releases are published before their installers are built.
    """
    current = current_version() if current is None else current
    desktop_app = is_desktop_app() if desktop_app is None else desktop_app
    info = {"current": current, "latest": release.version, "page_url": release.page_url}
    if not is_newer(release.version, current):
        return UpdateInfo(Status.UP_TO_DATE, **info)
    if not desktop_app:
        return UpdateInfo(Status.AVAILABLE, **info)
    suffix = installer_suffix()
    url = next((u for name, u in release.assets.items() if name.endswith(suffix)), None)
    if url is None:
        return UpdateInfo(Status.PENDING, **info)
    return UpdateInfo(Status.AVAILABLE, download_url=url, **info)


@dataclass
class UpdateState:
    """Bookkeeping of the update check, stored in ``<data_dir>/update_check.json``."""

    last_checked: float = 0.0
    release: Optional[Release] = None
    skipped_version: str = ""

    @staticmethod
    def path() -> Path:
        return get_data_dir() / "update_check.json"

    @classmethod
    def load(cls) -> UpdateState:
        """Read the stored state; a missing or unreadable file gives the initial one."""
        try:
            data = json.loads(cls.path().read_text(encoding="utf-8"))
            release = data.get("release")
            if release is not None:
                # Through parse_release, so that a stored link is checked like a fetched one.
                release = parse_release(
                    json.dumps(
                        {
                            "tag_name": release["version"],
                            "html_url": release["page_url"],
                            "assets": [
                                {"name": name, "browser_download_url": url}
                                for name, url in release["assets"].items()
                            ],
                        }
                    )
                )
            return cls(
                last_checked=float(data.get("last_checked", 0.0)),
                release=release,
                skipped_version=str(data.get("skipped_version", "")),
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return cls()

    def save(self) -> None:
        """Write the state. A data folder that cannot be written only costs the memory of it."""
        path = self.path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        except OSError as exc:
            logger.debug("Could not save the state of the update check: %s", exc)

    def is_due(self, now: Optional[float] = None) -> bool:
        """Whether an automatic check should ask GitHub again."""
        now = time.time() if now is None else now
        if self.release is None or self.last_checked <= 0:
            return True
        return not 0 <= now - self.last_checked < CHECK_INTERVAL

    def record(self, release: Release, info: UpdateInfo, now: Optional[float] = None) -> None:
        """Remember a fetched *release*.

        A release still waiting for its installer does not count as checked, so that the
        next start looks again.
        """
        self.release = release
        if info.status is Status.PENDING:
            self.last_checked = 0.0
        else:
            self.last_checked = time.time() if now is None else now
        self.save()
