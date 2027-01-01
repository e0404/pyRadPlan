import hashlib

import pytest

from pyRadPlan import settings
from pyRadPlan.app import PreconditionError, SessionManager, dispatch
from pyRadPlan.datasets import DatasetSource, ExampleCase, ExampleDataset, register_dataset


class LocalSource(DatasetSource):
    """Writes the name of the file as its content."""

    kind = "local"

    def url(self, file):
        return f"https://example.org/{file}"

    def _download(self, file, folder, size, progress):
        path = folder / "download"
        path.write_bytes(file.encode())
        progress.advance(size)
        return path


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(settings.ai, "modelhub_offline", False)
    monkeypatch.setenv("PYRADPLAN_DATA_DIR", str(tmp_path))
    cases = tuple(
        ExampleCase(
            name=name,
            file=f"mat/{name}.mat",
            size=len(f"mat/{name}.mat"),
            sha256=hashlib.sha256(f"mat/{name}.mat".encode()).hexdigest(),
            license=license,
        )
        for name, license in (("A", None), ("B", "CC-BY-4.0"))
    )
    register_dataset(
        ExampleDataset(
            name="SET",
            description="A test dataset",
            license="CC0-1.0",
            citation="Somebody, 2020",
            homepage="https://example.org",
            source=LocalSource(version="v1"),
            cases=cases,
        )
    )
    return tmp_path


def _call(client, method, **params):
    return client.call(f"datasets.{method}", params, session=False)


def _downloaded(client):
    (dataset,) = _call(client, "list")["result"]["datasets"]
    return [case["name"] for case in dataset["cases"] if case["downloaded"]]


def test_list_download_and_remove(client, data_dir):
    (dataset,) = _call(client, "list")["result"]["datasets"]
    folder = data_dir / "datasets" / "SET" / "v1"
    assert dataset["folder"] == str(folder) and dataset["blocked"] is None
    assert [(c["name"], c["label"], c["license"]) for c in dataset["cases"]] == [
        ("SET/A", "A", "CC0-1.0"),
        ("SET/B", "B", "CC-BY-4.0"),
    ]
    assert not (data_dir / "datasets").exists()

    case = _call(client, "download", name="set/a")["result"]
    assert case["downloaded"] and case["path"] == str(folder / "mat" / "A.mat")
    assert _downloaded(client) == ["SET/A"]
    _call(client, "download", name="SET/B")

    assert _call(client, "remove", name="SET/A")["ok"]
    assert _downloaded(client) == ["SET/B"]
    assert _call(client, "remove", name="SET")["ok"]
    assert _downloaded(client) == [] and not (data_dir / "datasets").exists()


def test_a_download_reports_its_progress(client, data_dir):
    events = []
    request = {"id": 1, "method": "datasets.download", "params": {"name": "SET/A"}}
    assert dispatch(request, events.append)["ok"]
    assert {(e["event"], e["session"], e["label"]) for e in events} == {
        ("progress", None, "Downloading SET/A")
    }
    assert events[0]["fraction"] == 0.0 and events[-1]["fraction"] == 1.0
    assert events[-1]["detail"] == "Downloaded 0/0 MB"


def test_only_known_cases_can_be_named(client, data_dir):
    for method, name in (("download", "SET/C"), ("download", "../A"), ("remove", "nope")):
        assert _call(client, method, name=name)["error"]["type"] == "FileNotFoundError"
    assert _call(client, "download", name="SET")["error"]["type"] == "ValueError"


def test_offline_lists_the_cases_but_downloads_none(client, data_dir, monkeypatch):
    _call(client, "download", name="SET/A")
    monkeypatch.setattr(settings.ai, "modelhub_offline", True)
    (dataset,) = _call(client, "list")["result"]["datasets"]
    assert "Offline" in dataset["blocked"] and len(dataset["cases"]) == 2
    assert _call(client, "download", name="SET/A")["ok"]
    assert _call(client, "download", name="SET/B")["error"]["code"] == "not_available"


def test_offline_mode_says_that_cases_are_not_listed(client, data_dir, monkeypatch):
    def listing():
        return client.ok("data.provided_phantoms", session=False)["result"]

    assert listing()["note"] is None
    _call(client, "download", name="SET/A")
    monkeypatch.setattr(settings.ai, "modelhub_offline", True)
    assert "SET/B" not in [p["name"] for p in listing()["phantoms"]]
    assert "Offline mode" in listing()["note"]
    monkeypatch.setattr(settings.ai, "modelhub_offline", False)
    _call(client, "download", name="SET/B")
    monkeypatch.setattr(settings.ai, "modelhub_offline", True)
    assert listing()["note"] is None


def test_a_shared_host_refuses_changes(data_dir):
    manager = SessionManager(allow_global_settings=False)
    for method in ("datasets.download", "datasets.remove"):
        request = {"id": 1, "session": None, "method": method, "params": {"name": "SET/A"}}
        response = dispatch(request, manager=manager)
        assert response["error"]["code"] == "not_available"


def test_a_shared_host_loads_only_downloaded_cases(client, data_dir, monkeypatch):
    loaded = []
    monkeypatch.setattr("pyRadPlan.app._io.load_path_data", lambda path, _: loaded.append(path))
    monkeypatch.setattr("pyRadPlan.app._session.Session._commit_loaded", lambda *_: None)
    session = SessionManager(allow_global_settings=False).create()
    with pytest.raises(PreconditionError) as error:
        session.load_phantom("SET/A")
    assert error.value.code == "not_available" and _downloaded(client) == []
    _call(client, "download", name="SET/A")
    session.load_phantom("SET/A")
    assert len(loaded) == 1
