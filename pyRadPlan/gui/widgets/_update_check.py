"""Update check of the main window: the request to GitHub and how its outcome is shown.

A check the user did not ask for stays silent unless a newer release is available, which
:class:`UpdateBanner` announces. A check from the Help menu always answers, in a message box.
"""

from __future__ import annotations

import logging
from typing import Optional

from PySide6.QtCore import QObject, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QWidget,
)

from pyRadPlan._settings import get_settings
from pyRadPlan.app._updates import (
    LATEST_RELEASE_URL,
    Status,
    UpdateInfo,
    UpdateState,
    evaluate,
    parse_release,
)

logger = logging.getLogger(__name__)

_TIMEOUT_MS = 10_000


def _open_url(url: str) -> None:
    QDesktopServices.openUrl(QUrl(url))


def _available_text(info: UpdateInfo) -> str:
    return f"pyRadPlan {info.latest} is available (you have {info.current})."


class UpdateBanner(QFrame):
    """A dismissible notice that a newer release is available. Hidden until shown."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self._info: Optional[UpdateInfo] = None

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        self.label = QLabel()
        layout.addWidget(self.label)
        layout.addStretch(1)
        self.btn_download = QPushButton("Download")
        self.btn_notes = QPushButton("Release notes")
        self.btn_skip = QPushButton("Skip this version")
        self.btn_dismiss = QPushButton("Dismiss")
        for button in (self.btn_download, self.btn_notes, self.btn_skip, self.btn_dismiss):
            layout.addWidget(button)
        self.btn_download.clicked.connect(self._download)
        self.btn_notes.clicked.connect(self._show_notes)
        self.btn_skip.clicked.connect(self._skip)
        self.btn_dismiss.clicked.connect(self.hide)
        self.hide()

    def show_update(self, info: UpdateInfo) -> None:
        """Announce the release described by *info*."""
        self._info = info
        self.label.setText(_available_text(info))
        self.btn_download.setVisible(info.download_url is not None)
        self.show()

    def _download(self) -> None:
        if self._info is not None and self._info.download_url:
            _open_url(self._info.download_url)

    def _show_notes(self) -> None:
        if self._info is not None:
            _open_url(self._info.page_url)

    def _skip(self) -> None:
        if self._info is not None:
            state = UpdateState.load()
            state.skipped_version = self._info.latest
            state.save()
        self.hide()


class UpdateController(QObject):
    """Runs update checks for a window and shows their outcome.

    Parameters
    ----------
    banner:
        Where automatic checks announce a newer release.
    parent:
        The window; parent of the message boxes of manual checks.
    """

    def __init__(self, banner: UpdateBanner, parent: QWidget) -> None:
        super().__init__(parent)
        self._window = parent
        self._banner = banner
        self._manager: Optional[QNetworkAccessManager] = None
        self._reply: Optional[QNetworkReply] = None
        self._manual = False
        self._enabled = False

    def check_on_startup(self) -> None:
        """Check for a newer release if the settings ask for it."""
        self._enabled = get_settings().gui.check_for_updates
        if not self._enabled:
            return
        state = UpdateState.load()
        if state.is_due():
            self._fetch()
            return
        try:
            info = evaluate(state.release)
        except ValueError as exc:
            logger.debug("Update check: %s", exc)
            return
        self._announce(info)

    def settings_changed(self) -> None:
        """Check right away when the check has just been switched on."""
        if get_settings().gui.check_for_updates == self._enabled:
            return
        self.check_on_startup()

    def check_now(self) -> None:
        """Check on request of the user, regardless of the settings and earlier checks."""
        self._manual = True
        self._fetch()

    def _fetch(self) -> None:
        if self._reply is not None:  # the running request answers
            return
        if self._manager is None:
            self._manager = QNetworkAccessManager(self)
        request = QNetworkRequest(QUrl(LATEST_RELEASE_URL))
        request.setRawHeader(b"Accept", b"application/vnd.github+json")
        request.setRawHeader(b"User-Agent", b"pyRadPlan-update-check")
        request.setTransferTimeout(_TIMEOUT_MS)
        self._reply = self._manager.get(request)
        self._reply.finished.connect(self._on_finished)

    def _on_finished(self) -> None:
        reply, self._reply = self._reply, None
        reply.deleteLater()
        if reply.error() != QNetworkReply.NetworkError.NoError:
            self.handle_failure(reply.errorString())
            return
        self.handle_response(bytes(reply.readAll().data()))

    def handle_response(self, payload: bytes) -> None:
        """Evaluate and show the answer of the releases API."""
        try:
            release = parse_release(payload)
            info = evaluate(release)
        except ValueError as exc:
            self.handle_failure(str(exc))
            return
        UpdateState.load().record(release, info)
        manual, self._manual = self._manual, False
        if manual:
            self._report(info)
        else:
            self._announce(info)

    def handle_failure(self, message: str) -> None:
        """Report a check that got no usable answer, if the user asked for the check."""
        manual, self._manual = self._manual, False
        if not manual:
            logger.debug("Update check failed: %s", message)
            return
        self._message_box(
            QMessageBox.Icon.Warning, f"Could not check for updates:\n{message}"
        ).open()

    def _announce(self, info: UpdateInfo) -> None:
        if info.status is Status.AVAILABLE and info.latest != UpdateState.load().skipped_version:
            self._banner.show_update(info)

    def _report(self, info: UpdateInfo) -> None:
        if info.status is Status.UP_TO_DATE:
            text = f"pyRadPlan {info.current} is up to date."
        elif info.status is Status.PENDING:
            text = (
                f"pyRadPlan {info.latest} has been released (you have {info.current}), but the "
                "installer for this system is not available yet. Please try again later."
            )
        else:
            text = _available_text(info)
        box = self._message_box(QMessageBox.Icon.Information, text)
        if info.status is not Status.UP_TO_DATE:
            links = [("Release notes", info.page_url)]
            if info.download_url:
                links.insert(0, ("Download", info.download_url))
            for label, url in links:
                button = box.addButton(label, QMessageBox.ButtonRole.ActionRole)
                button.clicked.connect(lambda checked=False, url=url: _open_url(url))
        box.open()

    def _message_box(self, icon: QMessageBox.Icon, text: str) -> QMessageBox:
        box = QMessageBox(self._window)
        box.setIcon(icon)
        box.setWindowTitle("Check for Updates")
        box.setText(text)
        box.addButton(QMessageBox.StandardButton.Close)
        return box
