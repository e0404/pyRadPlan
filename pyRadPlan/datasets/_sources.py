"""Adapters that download the files of example datasets.

A new kind of source is a subclass of :class:`DatasetSource` that says which version of the
files it points to (:attr:`~DatasetSource.version`), where a file is
(:meth:`~DatasetSource.url`) and how to download it (``_download``).
"""

import hashlib
import logging
import os
import sys
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import BinaryIO, ClassVar
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field, field_validator

from pyRadPlan._settings import get_settings
from pyRadPlan.core import ComputeCancelledError, ProgressReporter
from pyRadPlan.core._progress import ProgressHandle

logger = logging.getLogger(__name__)

_CHUNK = 1 << 18
#: Number of requests a download is split into in the browser, and their smallest size.
_BROWSER_PARTS = 25
_BROWSER_PART_SIZE = 1 << 20

#: Names that can be a folder on every platform and a part of ``<dataset>/<case>``.
FOLDER_NAME = r"^\w([\w .-]*\w)?$"


def _in_browser() -> bool:
    return sys.platform == "emscripten"


def sha256_of(path: Path) -> str:
    """Return the SHA-256 of a file as a hexadecimal string."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


class DatasetSource(BaseModel, ABC):
    """Where the files of a dataset are and how to get them.

    In the browser, every source downloads from :meth:`url` with a request of the browser, which
    works only if the server allows other websites to read its files (CORS). No source touches
    the network in offline mode (``pyRadPlan.settings.ai.modelhub_offline``).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: Name of the kind of source.
    kind: ClassVar[str]

    #: Version of the files, which must not change afterwards. Names their folder on this computer.
    version: str = Field(pattern=FOLDER_NAME)

    @abstractmethod
    def url(self, file: str) -> str:
        """Return the web address of a file."""

    @abstractmethod
    def _download(self, file: str, folder: Path, size: int, progress: ProgressHandle) -> Path:
        """Download a file into the empty *folder* and return its path.

        Reports the bytes received so far with ``progress.advance`` or ``progress.update``.
        """

    def available(self) -> bool:
        """Whether files can be downloaded in this installation."""
        return True

    def download(self, file: str, target: Path, size: int, sha256: str) -> Path:
        """Return *target*, after downloading *file* to it if it does not exist.

        The download reports its progress in bytes (see :func:`pyRadPlan.core.observe_reports`).

        Raises
        ------
        ComputeCancelledError
            If a stop was requested during the download.
        FileNotFoundError
            If *target* does not exist and the file cannot be downloaded.
        ValueError
            If the content does not match ``sha256``.
        """
        if target.is_file():
            if sha256_of(target) != sha256:
                raise ValueError(
                    f"'{target}' is damaged or was changed. Delete it to have it downloaded again."
                )
            return target
        if get_settings().ai.modelhub_offline:
            raise FileNotFoundError(
                f"'{file}' was not downloaded before, and nothing is downloaded in offline mode "
                "(pyRadPlan.settings.ai.modelhub_offline)."
            )
        logger.info("Downloading %s to %s.", self.url(file), target)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Moved when complete and checked: an interrupted download leaves no broken file
        with (
            tempfile.TemporaryDirectory(
                prefix=".download-", dir=target.parent, ignore_cleanup_errors=True
            ) as folder,
            ProgressReporter().progress(
                "Downloaded", size, console=True, unit="B", unit_scale=True
            ) as progress,
        ):
            try:
                if _in_browser():
                    path = _download_in_browser(self.url(file), Path(folder), size, progress)
                else:
                    path = self._download(file, Path(folder), size, progress)
            except ComputeCancelledError:
                raise
            except Exception as exc:
                raise FileNotFoundError(f"Could not download {self.url(file)}: {exc}") from exc
            if path.stat().st_size != size or sha256_of(path) != sha256:
                raise ValueError(
                    f"{self.url(file)} is not the expected version of the file (its size or "
                    "SHA-256 differs), or the download was interrupted."
                )
            os.replace(path, target)
        return target


class HuggingFaceSource(DatasetSource):
    """A dataset repository on HuggingFace. Only the files asked for are downloaded.

    Attributes
    ----------
    repo_id : str
        Repository id, ``"<organization>/<repository>"``.
    version : str
        Tag or commit of the repository. Not a branch, whose files can change.
    """

    kind: ClassVar[str] = "HuggingFace"

    repo_id: str = Field(pattern=r"^[\w.-]+/[\w.-]+$")

    def available(self) -> bool:
        """Whether ``huggingface_hub`` is installed, which the browser does not need."""
        if _in_browser():
            return True
        try:
            import huggingface_hub  # noqa: F401, PLC0415
        except ImportError:
            return False
        return True

    def url(self, file: str) -> str:
        return (
            f"https://huggingface.co/datasets/{self.repo_id}/resolve/"
            f"{quote(self.version, safe='')}/{quote(file)}"
        )

    def _download(self, file: str, folder: Path, size: int, progress: ProgressHandle) -> Path:
        # Not hf_hub_download, which reports a file of this size in one or two steps
        from huggingface_hub import HfFileSystem  # noqa: PLC0415

        with HfFileSystem().open(
            f"datasets/{self.repo_id}/{file}", "rb", revision=self.version, block_size=0
        ) as stream:
            return _save(stream, folder, size, progress)


class WebSource(DatasetSource):
    """Files on a web server, e.g. of a Zenodo record or a GitHub release.

    Attributes
    ----------
    base_url : str
        Address the file names are appended to. Must use https.
    version : str
        Version of the files, e.g. ``"v1.0"``.
    timeout : float
        Seconds to wait for the server.
    """

    kind: ClassVar[str] = "web"

    base_url: str
    timeout: float = Field(default=30.0, gt=0)

    @field_validator("base_url")
    @classmethod
    def _check_base_url(cls, value: str) -> str:
        if not value.startswith("https://"):
            raise ValueError("The address must start with https://")
        return value.rstrip("/") + "/"

    def url(self, file: str) -> str:
        return self.base_url + quote(file)

    def _download(self, file: str, folder: Path, size: int, progress: ProgressHandle) -> Path:
        from urllib.request import Request, urlopen  # noqa: PLC0415

        request = Request(self.url(file), headers={"User-Agent": "pyRadPlan"})
        with urlopen(request, timeout=self.timeout, context=_ssl_context()) as response:
            if not response.geturl().startswith("https://"):
                raise OSError("the server redirects to an address without https")
            return _save(response, folder, size, progress)


def _save(stream: BinaryIO, folder: Path, size: int, progress: ProgressHandle) -> Path:
    """Write *stream* to a file in *folder*, reporting the bytes received so far."""
    path = folder / "download"
    with path.open("wb") as out:
        # Not read to its end, where old versions of huggingface_hub start the file again
        while out.tell() < size and (chunk := stream.read(_CHUNK)):
            out.write(chunk)
            progress.update(out.tell())
    return path


def _download_in_browser(url: str, folder: Path, size: int, progress: ProgressHandle) -> Path:
    """Download with synchronous requests, which only a web worker may send (Pyodide).

    Such a request does not tell how far it is, so the file is requested in parts.
    """
    import js  # noqa: PLC0415
    import pyodide_js  # noqa: PLC0415

    path = folder / "download"
    part = max(_BROWSER_PART_SIZE, -(-size // _BROWSER_PARTS))
    received = 0
    # Written by JavaScript: the content never takes up memory of the Python runtime
    file = pyodide_js.FS.open(str(path), "w")
    try:
        while received < size:
            request = js.XMLHttpRequest.new()
            request.open("GET", url, False)
            request.setRequestHeader("Range", f"bytes={received}-{received + part - 1}")
            request.responseType = "arraybuffer"
            request.send()
            if not request.responseURL.startswith("https://"):
                raise OSError("the server redirects to an address without https")
            # 200 is the whole file, from a server that does not send parts
            if request.status != 206 and not (request.status == 200 and received == 0):
                raise OSError(f"the server answered with status {request.status}")
            content = js.Uint8Array.new(request.response)
            if not content.length:
                break
            pyodide_js.FS.write(file, content, 0, content.length)
            received += content.length
            progress.update(min(received, size))
            url = request.responseURL
    finally:
        pyodide_js.FS.close(file)
    return path


def _ssl_context():
    """Return an SSL context with the certificates of certifi, if it is installed."""
    import ssl  # noqa: PLC0415

    try:
        import certifi  # noqa: PLC0415
    except ImportError:
        return ssl.create_default_context()
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=certifi.where())
    return context
