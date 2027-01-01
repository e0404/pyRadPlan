"""The Example Datasets tab of the Base Data dialog."""

import time


def _wait(qapp, tab):
    end = time.monotonic() + 20
    while tab._running is not None:
        assert time.monotonic() < end, "the download did not finish"
        qapp.processEvents()
        time.sleep(0.01)


def _dataset_dialog(monkeypatch, tmp_path):
    """The dialog with a dataset of two cases, whose downloads are recorded, not made."""
    from pyRadPlan import settings
    from pyRadPlan.datasets import DownloadableCase, ExampleCase, ExampleDataset, WebSource
    from pyRadPlan.datasets import register_dataset
    from pyRadPlan.gui.menus import BaseDataDialog

    monkeypatch.setenv("PYRADPLAN_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(settings.ai, "modelhub_offline", False)
    register_dataset(
        ExampleDataset(
            name="SET",
            description="A test dataset",
            license="CC0-1.0",
            citation="A & B, 2020",
            homepage="https://example.org",
            source=WebSource(base_url="https://example.org", version="v1"),
            cases=tuple(
                ExampleCase(name=n, file=f"{n}.mat", size=2_000_000, sha256="0" * 64)
                for n in ("A", "B")
            ),
        )
    )

    def download(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_bytes(b"")
        return self.path

    monkeypatch.setattr(DownloadableCase, "download", download)
    return BaseDataDialog()


def _states(tab):
    top = tab.tree.topLevelItem(0)
    return [top.text(3)] + [top.child(i).text(3) for i in range(top.childCount())]


def test_dataset_tab_downloads_and_removes(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    dialog = _dataset_dialog(monkeypatch, tmp_path)
    tab = dialog.dataset_tab
    assert _states(tab) == ["0 of 2 downloaded", "Not downloaded", "Not downloaded"]
    assert not tab.btn_download.isEnabled() and not tab.btn_remove.isEnabled()
    assert tab.btn_download_all.text() == "Download all (4 MB)"
    assert "Please cite: A &amp; B, 2020" in tab.details.text()

    tab.tree.setCurrentItem(tab.tree.topLevelItem(0).child(1))
    assert tab.btn_download.isEnabled()
    tab.btn_download.click()
    assert not tab.btn_download.isEnabled() and not tab.btn_download_all.isEnabled()
    _wait(qapp, tab)
    assert _states(tab) == ["1 of 2 downloaded", "Not downloaded", "Downloaded"]
    assert tab._selected_name() == "SET/B" and not tab.btn_download.isEnabled()

    tab.btn_download_all.click()
    _wait(qapp, tab)
    assert _states(tab)[0] == "2 of 2 downloaded" and not tab.btn_download_all.isEnabled()

    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.No)
    assert not tab.remove_selected() and _states(tab)[0] == "2 of 2 downloaded"
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    assert tab.remove_selected() and _states(tab)[0] == "1 of 2 downloaded"
    tab.tree.setCurrentItem(tab.tree.topLevelItem(0))
    assert tab.remove_selected() and _states(tab)[0] == "0 of 2 downloaded"


def test_dataset_tab_stops_between_cases_and_after_an_error(qapp, tmp_path, monkeypatch):
    from pyRadPlan.datasets import DownloadableCase

    dialog = _dataset_dialog(monkeypatch, tmp_path)
    tab = dialog.dataset_tab
    tab.download_all()
    assert _states(tab)[1] == "Downloading…" and tab.btn_stop.isEnabled()
    tab.btn_stop.click()
    _wait(qapp, tab)
    assert _states(tab) == ["1 of 2 downloaded", "Downloaded", "Not downloaded"]

    def fail(self):
        raise FileNotFoundError("no route to host")

    monkeypatch.setattr(DownloadableCase, "download", fail)
    tab.download_all()
    _wait(qapp, tab)
    assert tab.status.text() == "no route to host" and tab.btn_download_all.isEnabled()


def test_dataset_tab_shows_the_progress(qapp, tmp_path, monkeypatch):
    import threading

    from pyRadPlan.core import ProgressReporter
    from pyRadPlan.datasets import DownloadableCase

    dialog = _dataset_dialog(monkeypatch, tmp_path)
    tab = dialog.dataset_tab
    shown = threading.Event()

    def download(self):
        with ProgressReporter().progress("Downloaded", 2_000_000, unit="B") as progress:
            progress.update(1_000_000)
            time.sleep(0.1)
            progress.update(1_000_000)
            assert shown.wait(20)

    monkeypatch.setattr(DownloadableCase, "download", download)
    tab.tree.setCurrentItem(tab.tree.topLevelItem(0).child(0))
    assert tab.progress.isHidden()
    tab.download_selected()
    assert not tab.progress.isHidden() and tab.progress.maximum() == 0
    end = time.monotonic() + 20
    while tab.progress.value() != 500 and time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.01)
    assert tab.progress.value() == 500
    assert tab.status.text() == "Downloading SET/A · Downloaded 1/2 MB"
    shown.set()
    _wait(qapp, tab)
    assert tab.progress.isHidden()


def test_dataset_tab_in_offline_mode(qapp, tmp_path, monkeypatch):
    from pyRadPlan import settings

    dialog = _dataset_dialog(monkeypatch, tmp_path)
    monkeypatch.setattr(settings.ai, "modelhub_offline", True)
    dialog.dataset_tab.populate()
    assert not dialog.dataset_tab.btn_download_all.isEnabled()
    assert "Offline mode" in dialog.dataset_tab.details.text()
