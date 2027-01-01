"""The example datasets: their definitions, sources, and how their cases are loaded."""

import hashlib
import io
import sys
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub
import pytest
from pydantic import ValidationError

import pyRadPlan.datasets.__main__ as tool
import pyRadPlan.datasets._sources as sources
from pyRadPlan import settings
from pyRadPlan.app import Session
from pyRadPlan.core import (
    ComputeCancelledError,
    ComputeControl,
    ProgressReporter,
    observe_control,
    observe_reports,
)
from pyRadPlan.datasets import (
    CORT,
    DownloadableCase,
    ExampleCase,
    ExampleDataset,
    HuggingFaceSource,
    WebSource,
    available_datasets,
    download_case,
    downloadable_cases,
    get_dataset,
    register_dataset,
)
from pyRadPlan.io import phantom_path, provided_phantoms


def _dataset(content: bytes, source, name="SET", case="A") -> ExampleDataset:
    return ExampleDataset(
        name=name,
        description="A test dataset",
        license="CC0-1.0",
        citation="Somebody, 2020",
        homepage="https://example.org/set",
        source=source,
        cases=(
            ExampleCase(
                name=case,
                file=f"mat/{case}.mat",
                size=len(content),
                sha256=hashlib.sha256(content).hexdigest(),
            ),
        ),
    )


class Server:
    """Serves one file, whatever is asked for, and records what was asked for."""

    def __init__(self, content):
        self.content = content
        self.requests = []
        self.redirect = None
        #: Bytes sent before the connection is lost.
        self.lost_after = None

    def answer(self, url):
        self.requests.append(url)
        return Response(self.content, self.redirect or url, self.lost_after)


class Response(io.BytesIO):
    """What a server answers; loses the connection after *lost_after* bytes."""

    def __init__(self, content, url, lost_after):
        super().__init__(content[:lost_after])
        self.geturl, self.lost = lambda: url, lost_after is not None

    def read(self, size=-1):
        content = super().read(size)
        if self.lost and not content:
            raise TimeoutError("connection lost")
        return content


@pytest.fixture(params=["huggingface", "web"])
def server(request, monkeypatch, tmp_path):
    """A registered dataset ``SET`` with the case ``SET/A`` at each kind of source."""
    content = phantom_path("TG119").read_bytes()
    server = Server(content)
    monkeypatch.setattr(settings.ai, "modelhub_offline", False)
    monkeypatch.setenv("PYRADPLAN_DATA_DIR", str(tmp_path / "data"))

    if request.param == "huggingface":
        _serve_huggingface(monkeypatch, server)
        source = HuggingFaceSource(repo_id="org/set", version="v1")
        server.url = "https://huggingface.co/datasets/org/set/resolve/v1/mat/A.mat"
    else:
        _serve_web(monkeypatch, server)
        source = WebSource(base_url="https://example.org/files", version="v1")
        server.url = "https://example.org/files/mat/A.mat"
    register_dataset(_dataset(content, source))
    return server


def _serve_web(monkeypatch, server):
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda request, **kwargs: server.answer(request.full_url)
    )


def _serve_huggingface(monkeypatch, server):
    class FileSystem:
        def open(self, path, mode, *, revision, block_size):
            assert (mode, block_size) == ("rb", 0)
            kind, owner, name, file = path.split("/", 3)
            return server.answer(
                f"https://huggingface.co/{kind}/{owner}/{name}/resolve/{revision}/{file}"
            )

    monkeypatch.setattr(huggingface_hub, "HfFileSystem", FileSystem)


@pytest.fixture
def web(monkeypatch, tmp_path):
    server = Server(b"0123456789")
    monkeypatch.setattr(settings.ai, "modelhub_offline", False)
    monkeypatch.setenv("PYRADPLAN_DATA_DIR", str(tmp_path))
    _serve_web(monkeypatch, server)
    return server


def test_a_case_is_listed_with_its_dataset_and_downloaded_once(server, tmp_path):
    listed = provided_phantoms()[-1]
    assert (listed.name, listed.source, listed.location) == ("SET/A", "dataset", "download")
    assert (listed.group, listed.license, listed.citation) == ("SET", "CC0-1.0", "Somebody, 2020")
    assert (listed.path, listed.size) == ("https://example.org/set", len(server.content))
    assert server.requests == []

    path = download_case("set/a")
    folder = tmp_path / "data" / "datasets" / "SET" / "v1" / "mat"
    assert path == folder / "A.mat" and list(folder.iterdir()) == [path]
    assert path.read_bytes() == server.content
    assert download_case("SET/A") == path
    assert server.requests == [server.url]
    listed = provided_phantoms()[-1]
    assert (listed.location, listed.path, listed.size) == ("local", path, None)


def _observe_levels(levels, act=lambda level: None):
    def observe(report):
        for level in getattr(report, "levels", ()):
            levels.append(level)
            act(level)

    return observe_reports(observe)


def test_a_download_reports_the_bytes_received(server, monkeypatch):
    monkeypatch.setattr(ProgressReporter, "min_report_interval", 0)
    levels = []
    with _observe_levels(levels):
        download_case("SET/A")
    size = len(server.content)
    assert {(level.total, level.unit) for level in levels} == {(size, "B")}
    received = [level.current for level in levels]
    assert received == sorted(received) and received[0] == 0 and received[-1] == size
    assert len(received) > size / 2e6


def test_a_stopped_download_leaves_nothing_behind(server, monkeypatch, tmp_path):
    monkeypatch.setattr(ProgressReporter, "min_report_interval", 0)
    control, levels = ComputeControl(), []
    stop = lambda level: control.request_stop() if level.fraction > 0.3 else None  # noqa: E731
    with observe_control(control), _observe_levels(levels, stop):
        with pytest.raises(ComputeCancelledError):
            download_case("SET/A")
    assert levels[-1].fraction < 0.5
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []


def test_a_lost_connection_leaves_nothing_behind(server, tmp_path):
    server.lost_after = 3_000_000
    with pytest.raises(FileNotFoundError, match="connection lost"):
        download_case("SET/A")
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []
    server.lost_after = None
    assert download_case("SET/A").read_bytes() == server.content


def test_offline_only_downloaded_cases_are_offered(server, monkeypatch):
    monkeypatch.setattr(settings.ai, "modelhub_offline", True)
    assert "SET/A" not in [p.name for p in provided_phantoms()]
    with pytest.raises(FileNotFoundError, match="offline mode"):
        download_case("SET/A")
    with pytest.raises(FileNotFoundError, match="offline mode"):
        Session().load_phantom("SET/A")

    monkeypatch.setattr(settings.ai, "modelhub_offline", False)
    path = download_case("SET/A")
    monkeypatch.setattr(settings.ai, "modelhub_offline", True)
    assert download_case("SET/A") == path
    assert len(server.requests) == 1


def test_phantom_path_finds_downloaded_cases_but_downloads_none(server):
    with pytest.raises(FileNotFoundError, match=r"download_case\('SET/A'\)"):
        phantom_path("set/a")
    assert server.requests == []
    path = download_case("SET/A")
    assert phantom_path("set/a") == phantom_path("SET/A.mat") == path
    assert len(server.requests) == 1


def test_the_gui_command_downloads_a_case(server):
    apps = pytest.importorskip("pyRadPlan.gui.apps", exc_type=ImportError)
    assert apps._resolve_patient("SET/A").read_bytes() == server.content
    with pytest.raises(FileNotFoundError, match="Patient dataset not found: SET/B"):
        apps._resolve_patient("SET/B")


def test_an_unknown_case_is_reported_with_the_known_ones(server):
    with pytest.raises(KeyError, match="available: SET/A"):
        download_case("SET/B")


def test_a_file_with_another_content_is_refused(server):
    server.content = b"something else"
    with pytest.raises(ValueError, match="not the expected version"):
        download_case("SET/A")
    assert provided_phantoms()[-1].location == "download"


def test_a_changed_file_is_refused_until_deleted(server):
    path = download_case("SET/A")
    path.write_bytes(b"something else")
    with pytest.raises(ValueError, match="Delete it"):
        download_case("SET/A")
    path.unlink()
    assert download_case("SET/A").read_bytes() == server.content


def test_the_session_downloads_in_the_operation(server):
    session = Session()
    operation = session.prepare("load_phantom", name="SET/A")
    assert operation.label == "Downloading SET/A" and server.requests == []
    session.execute(operation)
    assert len(server.requests) == 1 and session.workspace.ct is not None
    assert session.prepare("load_phantom", name="SET/A").label == "Loading SET/A"


@pytest.mark.parametrize("content", [b"01234", b"0123456789 and more", b"9876543210"])
def test_a_wrong_web_download_leaves_nothing_behind(web, tmp_path, content):
    source = WebSource(base_url="https://example.org", version="1")
    sha256 = hashlib.sha256(web.content).hexdigest()
    size, web.content = len(web.content), content
    with pytest.raises(ValueError, match="not the expected version"):
        source.download("a.mat", tmp_path / "a.mat", size, sha256)
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []


def test_a_web_download_must_stay_on_https(web, tmp_path):
    web.redirect = "http://example.org/a.mat"
    source = WebSource(base_url="https://example.org", version="1")
    with pytest.raises(FileNotFoundError, match="without https"):
        source.download("a.mat", tmp_path / "a.mat", 10, hashlib.sha256(web.content).hexdigest())
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []


def test_a_failed_download_names_the_address(web, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise ConnectionError("no route to host")

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    with pytest.raises(FileNotFoundError, match="example.org/a%20b.mat.*no route to host"):
        WebSource(base_url="https://example.org/", version="1").download(
            "a b.mat", tmp_path / "a b.mat", 1, "0" * 64
        )


@pytest.mark.parametrize(
    "file", ["../a.mat", "/a.mat", "a\\b.mat", "C:a.mat", "folder", "a.pkl", "a.PICKLE"]
)
def test_unsafe_files_are_refused(file):
    with pytest.raises(ValidationError):
        ExampleCase(name="A", file=file, size=1, sha256="0" * 64)


def test_web_sources_need_https():
    with pytest.raises(ValidationError, match="https"):
        WebSource(base_url="http://example.org", version="1")


@pytest.mark.parametrize("name", ["", "..", "A/B", "A\\B", "A:B", "A.", " A"])
def test_names_must_be_usable_as_folders(name):
    source = WebSource(base_url="https://example.org", version="1")
    with pytest.raises(ValidationError, match="name"):
        _dataset(b"a", source, name=name)
    with pytest.raises(ValidationError, match="name"):
        _dataset(b"a", source, case=name)
    with pytest.raises(ValidationError, match="version"):
        WebSource(base_url="https://example.org", version=name)


def test_names_are_unique(monkeypatch):
    monkeypatch.setattr(settings.ai, "modelhub_offline", False)
    source = WebSource(base_url="https://example.org", version="1")
    dataset = _dataset(b"a", source)
    register_dataset(dataset)
    register_dataset(dataset)
    assert available_datasets() == (dataset,)
    with pytest.raises(ValueError, match="already a dataset"):
        register_dataset(_dataset(b"b", source, name="set"))
    register_dataset(_dataset(b"b", source, name="OTHER", case="TG119"))
    assert [case.name for case in downloadable_cases()] == ["SET/A", "OTHER/TG119"]
    with pytest.raises(ValidationError, match="unique"):
        ExampleDataset.model_validate({**dict(dataset), "cases": dataset.cases * 2})


def test_sources_that_do_not_work_here_are_left_out(monkeypatch):
    monkeypatch.setattr(settings.ai, "modelhub_offline", False)
    register_dataset(_dataset(b"a", HuggingFaceSource(repo_id="org/set", version="1")))
    assert [case.name for case in downloadable_cases()] == ["SET/A"]
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    assert downloadable_cases() == ()
    monkeypatch.setattr(sources, "_in_browser", lambda: True)
    assert [case.name for case in downloadable_cases()] == ["SET/A"]


class Array(bytes):
    """Stands in for a Uint8Array."""

    new = classmethod(lambda cls, content: cls(content))
    length = property(len)


class BrowserRequest:
    """Stands in for the XMLHttpRequest of a web worker, whose server sends parts or not."""

    sent = []
    parts = True
    status = None
    response = b"0123456789"
    redirect = "https://cdn.example.org/A.mat"

    @classmethod
    def new(cls):
        return cls()

    def open(self, method, url, asynchronous):
        assert method == "GET" and asynchronous is False
        self.url = url

    def setRequestHeader(self, name, value):  # noqa: N802 - as in JavaScript
        assert name == "Range"
        self.range = value

    def send(self):
        assert self.responseType == "arraybuffer"
        self.sent.append((self.url, self.range))
        self.responseURL = self.redirect
        first, last = map(int, self.range.removeprefix("bytes=").split("-"))
        content = type(self).response
        self.response = content[first : last + 1] if self.parts else content
        self.status = type(self).status or (206 if self.parts else 200)


@pytest.fixture
def browser(monkeypatch, tmp_path):
    request = type("Request", (BrowserRequest,), {"sent": []})
    script = SimpleNamespace(XMLHttpRequest=request, Uint8Array=Array)
    files = SimpleNamespace(
        open=lambda path, mode: Path(path).open(mode + "b"),
        write=lambda file, data, offset, length: file.write(data[offset : offset + length]),
        close=lambda file: file.close(),
    )
    monkeypatch.setattr(sources, "_BROWSER_PART_SIZE", 4)
    monkeypatch.setattr(sources, "_BROWSER_PARTS", 5)
    monkeypatch.setitem(sys.modules, "js", script)
    monkeypatch.setitem(sys.modules, "pyodide_js", SimpleNamespace(FS=files))
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    monkeypatch.setattr(sources, "_in_browser", lambda: True)
    monkeypatch.setattr(settings.ai, "modelhub_offline", False)
    monkeypatch.setenv("PYRADPLAN_DATA_DIR", str(tmp_path / "data"))
    register_dataset(
        _dataset(BrowserRequest.response, HuggingFaceSource(repo_id="org/set", version="v1"))
    )
    return request


def test_the_browser_downloads_in_parts_with_its_own_requests(browser):
    (case,) = downloadable_cases()
    received = []
    with observe_reports(lambda r: received.extend(level.current for level in r.levels)):
        assert case.download().read_bytes() == browser.response
    assert case.download() == case.path
    assert browser.sent == [
        ("https://huggingface.co/datasets/org/set/resolve/v1/mat/A.mat", "bytes=0-3"),
        (browser.redirect, "bytes=4-7"),
        (browser.redirect, "bytes=8-11"),
    ]
    assert received[0] == 0 and received[-1] == 10


def test_the_browser_takes_a_whole_file_from_a_server_without_parts(browser):
    browser.parts = False
    (case,) = downloadable_cases()
    assert case.download().read_bytes() == browser.response and len(browser.sent) == 1


@pytest.mark.parametrize(
    ("name", "value", "error", "match"),
    [
        ("status", 404, FileNotFoundError, "status 404"),
        ("redirect", "http://example.org/A.mat", FileNotFoundError, "without https"),
        ("response", b"9876543210", ValueError, "not the expected version"),
        ("response", b"01234567", ValueError, "not the expected version"),
    ],
)
def test_the_browser_keeps_no_wrong_file(browser, name, value, error, match):
    setattr(browser, name, value)
    (case,) = downloadable_cases()
    with pytest.raises(error, match=match):
        case.download()
    assert case.cached() is None and list(case.path.parent.iterdir()) == []


def test_the_tool_describes_and_checks(server, tmp_path, capsys, monkeypatch):
    file = tmp_path / "A.mat"
    file.write_bytes(server.content)
    monkeypatch.setattr("sys.argv", ["datasets", "describe", str(file)])
    assert tool.main() == 0
    case = get_dataset("SET").cases[0]
    printed = capsys.readouterr().out
    assert f"size={case.size}" in printed and case.sha256 in printed

    monkeypatch.setattr("sys.argv", ["datasets", "check", "SET"])
    assert tool.main() == 0
    assert "ok      SET/A" in capsys.readouterr().out


def test_cort_has_every_case_in_both_resolutions():
    names = [case.name for case in CORT.cases]
    assert {n.removesuffix("_LOWRES") for n in names if n.endswith("_LOWRES")} == {
        n for n in names if not n.endswith("_LOWRES")
    }
    assert len({case.sha256 for case in CORT.cases}) == len(names) == 8
    assert {case.license for case in CORT.cases if "TG119" in case.name} == {"CC-BY-4.0"}
