"""*Example Datasets* tab of the Base Data dialog.

Lists the datasets of :mod:`pyRadPlan.datasets` with their cases, shows which cases are on this
computer, and downloads or removes a case or all cases of a dataset.
"""

from __future__ import annotations

import queue
from collections import deque
from html import escape
from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pyRadPlan.app._datasets import download, list_datasets, remove
from pyRadPlan.app._stages import nested_fraction, progress_detail
from pyRadPlan.core import ProgressReport, observe_reports
from pyRadPlan.gui.widgets._base import run_in_background

_NAME_ROLE = Qt.ItemDataRole.UserRole


def size_text(size: int) -> str:
    """Size of files for the user, e.g. ``"66 MB"``."""
    return f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{max(size / 1e6, 1):.0f} MB"


def _outcome(
    fn: Callable[[str], Any], name: str, reports: Optional[deque] = None
) -> Optional[Exception]:
    try:
        with observe_reports((deque(maxlen=1) if reports is None else reports).append):
            fn(name)
    except Exception as exc:  # noqa: BLE001 - reported on the tab
        return exc
    return None


class DatasetTab(QWidget):
    """The example datasets, which of their cases were downloaded, and actions on them.

    Parameters
    ----------
    open_folder:
        Shows a folder in the system's file browser.
    parent:
        Optional Qt parent widget.
    """

    def __init__(
        self, open_folder: Callable[[Path], None], parent: Optional[QWidget] = None
    ) -> None:
        super().__init__(parent)
        self._open_folder = open_folder
        self._datasets: list[dict] = []
        #: Names of the cases still to download, the running one first.
        self._pending: list[str] = []
        self._total = 0
        self._running: Optional[queue.SimpleQueue] = None
        #: Latest progress report of the running download, written by its thread.
        self._reports: deque = deque(maxlen=1)
        self._label = ""
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._poll)

        layout = QVBoxLayout(self)
        intro = QLabel(
            "The cases of these open datasets are offered by Load Example Case. pyRadPlan "
            "downloads a case when it is first loaded, or here in advance."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Case", "Description", "Size", "Status"])
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tree.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.tree.itemSelectionChanged.connect(self._update)
        layout.addWidget(self.tree, 1)

        self.details = QLabel()
        self.details.setTextFormat(Qt.TextFormat.RichText)
        self.details.setWordWrap(True)
        self.details.setOpenExternalLinks(True)
        layout.addWidget(self.details)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setMaximumHeight(8)
        self.progress.hide()
        layout.addWidget(self.progress)

        buttons = QHBoxLayout()
        self.btn_download = QPushButton("Download")
        self.btn_download.clicked.connect(self.download_selected)
        self.btn_download_all = QPushButton("Download all")
        self.btn_download_all.clicked.connect(self.download_all)
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setToolTip("Stop after the case that is being downloaded")
        self.btn_stop.clicked.connect(self.stop)
        self.btn_remove = QPushButton("Remove")
        self.btn_remove.setToolTip("Delete the downloaded files of the case or dataset")
        self.btn_remove.clicked.connect(self.remove_selected)
        for button in (self.btn_download, self.btn_download_all, self.btn_stop, self.btn_remove):
            buttons.addWidget(button)
        buttons.addStretch()
        self.btn_open = QPushButton("Open folder")
        self.btn_open.clicked.connect(self._on_open_folder)
        buttons.addWidget(self.btn_open)
        layout.addLayout(buttons)

        self.populate()

    def populate(self) -> None:
        """List the datasets, keeping the selection."""
        selected = self._selected_name()
        collapsed = {
            self.tree.topLevelItem(i).data(0, _NAME_ROLE)
            for i in range(self.tree.topLevelItemCount())
            if not self.tree.topLevelItem(i).isExpanded()
        }
        self._datasets = list_datasets()["datasets"]
        self.tree.clear()
        current = None
        for dataset in self._datasets:
            cases = dataset["cases"]
            present = sum(case["downloaded"] for case in cases)
            top = QTreeWidgetItem(
                [
                    dataset["name"],
                    dataset["description"],
                    size_text(sum(case["size"] for case in cases)),
                    f"{present} of {len(cases)} downloaded",
                ]
            )
            top.setData(0, _NAME_ROLE, dataset["name"])
            top.setToolTip(1, dataset["description"])
            font = top.font(0)
            font.setBold(True)
            top.setFont(0, font)
            self.tree.addTopLevelItem(top)
            current = top if current is None or dataset["name"] == selected else current
            for case in cases:
                state = "Downloaded" if case["downloaded"] else "Not downloaded"
                if self._pending and case["name"] == self._pending[0]:
                    state = "Downloading…"
                row = [case["label"], case["description"], size_text(case["size"]), state]
                item = QTreeWidgetItem(row)
                item.setData(0, _NAME_ROLE, case["name"])
                item.setToolTip(1, case["description"])
                if case["downloaded"]:
                    item.setToolTip(3, case["path"])
                top.addChild(item)
                current = item if case["name"] == selected else current
            top.setExpanded(dataset["name"] not in collapsed)
        if current is not None:
            self.tree.setCurrentItem(current)
        self._update()

    def _selected_name(self) -> Optional[str]:
        items = self.tree.selectedItems()
        return items[0].data(0, _NAME_ROLE) if items else None

    def _selection(self) -> tuple[Optional[dict], list[dict]]:
        """Return the dataset of the selection and the selected cases (all for a dataset)."""
        name = self._selected_name()
        for dataset in self._datasets:
            if dataset["name"] == name:
                return dataset, dataset["cases"]
            for case in dataset["cases"]:
                if case["name"] == name:
                    return dataset, [case]
        return None, []

    def _update(self) -> None:
        dataset, cases = self._selection()
        idle = self._running is None
        can_download = idle and dataset is not None and dataset["blocked"] is None
        missing = [c for c in dataset["cases"] if not c["downloaded"]] if dataset else []
        single = len(cases) == 1 and cases[0]["name"] == self._selected_name()
        self.btn_download.setEnabled(can_download and single and not cases[0]["downloaded"])
        self.btn_download_all.setEnabled(can_download and bool(missing))
        size = f" ({size_text(sum(c['size'] for c in missing))})" if missing else ""
        self.btn_download_all.setText(f"Download all{size}")
        name = dataset["name"] if dataset else ""
        self.btn_download_all.setToolTip(f"Download all cases of {name} that are missing here")
        self.btn_stop.setEnabled(not idle and len(self._pending) > 1)
        self.btn_remove.setEnabled(idle and any(c["downloaded"] for c in cases))
        self.btn_open.setEnabled(dataset is not None)
        if dataset is None:
            self.details.clear()
            return
        shown = cases[0] if single else dataset
        address = escape(dataset["homepage"], quote=True)
        lines = [
            f"License: {escape(shown['license'])}",
            f"Please cite: {escape(shown['citation'])}",
            f'<a href="{address}">{address}</a>',
            f"Folder: {escape(dataset['folder'])}",
        ]
        if dataset["blocked"]:
            lines.append(escape(dataset["blocked"]))
        self.details.setText("<br>".join(lines))

    def download_selected(self) -> None:
        """Download the selected case."""
        self._start([c for c in self._selection()[1] if not c["downloaded"]])

    def download_all(self) -> None:
        """Download the cases of the selected dataset that are not on this computer."""
        dataset, _ = self._selection()
        if dataset is not None:
            self._start([c for c in dataset["cases"] if not c["downloaded"]])

    def stop(self) -> None:
        """Download no further case. The running download is completed."""
        del self._pending[1:]
        self._update()

    def _start(self, cases: list[dict]) -> None:
        if self._running is not None or not cases:
            return
        self._pending = [case["name"] for case in cases]
        self._total = len(cases)
        self._next()

    def _next(self) -> None:
        number = self._total - len(self._pending) + 1
        of = f" ({number} of {self._total})" if self._total > 1 else ""
        self._label = f"Downloading {self._pending[0]}{of}"
        self._set_status(f"{self._label}…")
        self.progress.setRange(0, 0)  # pulsing until the first report
        self.progress.show()
        self._reports = deque(maxlen=1)
        # A daemon thread: closing the dialog or the application does not wait for the network
        self._running = run_in_background(_outcome, download, self._pending[0], self._reports)
        self._timer.start()
        self.populate()

    def _poll(self) -> None:
        try:
            error = self._running.get_nowait()
        except queue.Empty:
            self._show_progress()
            return
        self._timer.stop()
        self._running = None
        name = self._pending.pop(0)
        if error is not None:
            self._pending.clear()
            self._set_status(str(error), error=True)
        elif self._pending:
            self._next()
            return
        else:
            self._set_status(f"Downloaded {name}.")
        self.progress.hide()
        self.populate()

    def _show_progress(self) -> None:
        report = self._reports[0] if self._reports else None
        if not isinstance(report, ProgressReport) or not report.levels:
            return
        fraction = nested_fraction(report.levels)
        if fraction is not None:
            self.progress.setRange(0, 1000)
            self.progress.setValue(round(fraction * 1000))
        self._set_status(f"{self._label} · {progress_detail(report.levels)}")

    def _set_status(self, text: str, error: bool = False) -> None:
        self.status.setText(text)
        self.status.setStyleSheet("color: red;" if error else "")

    def remove_selected(self) -> bool:
        """Delete the downloaded files of the selected case or dataset, after asking."""
        name = self._selected_name()
        cases = [c for c in self._selection()[1] if c["downloaded"]]
        if self._running is not None or not cases:
            return False
        what = f"'{cases[0]['name']}'" if len(cases) == 1 else f"{len(cases)} cases of '{name}'"
        answer = QMessageBox.question(
            self,
            "Remove Example Data",
            f"Delete the downloaded files of {what} "
            f"({size_text(sum(c['size'] for c in cases))})?\nThey can be downloaded again.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return False
        error = _outcome(remove, name)
        self._set_status("" if error is None else str(error), error=error is not None)
        self.populate()
        return error is None

    def _on_open_folder(self) -> None:
        dataset, _ = self._selection()
        if dataset is not None:
            self._open_folder(Path(dataset["folder"]))
