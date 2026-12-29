"""The window: start page, live page and past sessions."""
from __future__ import annotations

import ctypes
import os
import sqlite3
import sys
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox, QStackedWidget

from src.app.guidance import GuidanceRun, Options
from src.app.live_page import LivePage
from src.app.routes_page import RoutesPage
from src.app.sessions_page import SessionsPage
from src.app.start_page import StartPage
from src.app.widgets import STYLE, dark_palette
from src.route_store import RouteStore

ICON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icon.ico")


class MainWindow(QMainWindow):
    """Moves between the pages and owns the running guidance."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("GuideSync")
        self.setStyleSheet(STYLE)
        self.setMinimumSize(1180, 720)
        self.run: Optional[GuidanceRun] = None
        self._closing = False
        self._last_session = 0  # selected when the operator opens the past sessions
        self.start_page, self.live_page, self.sessions_page = StartPage(Options.load()), LivePage(), SessionsPage()
        self.routes_page = RoutesPage()
        self.pages = QStackedWidget()
        for page in (self.start_page, self.live_page, self.sessions_page, self.routes_page):
            self.pages.addWidget(page)
            page.close_app.connect(self.close)
        self.setCentralWidget(self.pages)
        self.start_page.start.connect(self.begin)
        self.start_page.show_sessions.connect(lambda: self.show_sessions(self._last_session))
        self.sessions_page.back.connect(lambda: self.pages.setCurrentWidget(self.start_page))
        self.start_page.edit_routes.connect(self.show_routes)
        self.routes_page.back.connect(self._routes_done)
        self.live_page.stop.connect(self.stop)
        self.live_page.centre_changed.connect(self._keep_centre)
        self.live_page.full_screen.connect(self.toggle_full_screen)
        QShortcut(QKeySequence("Ctrl+Q"), self, activated=self.close)  # full screen hides the X of the window

    def _keep_centre(self, width: float) -> None:
        """Use the width that was changed while guiding for the next start too."""
        self.start_page.centre.setValue(width)
        self.start_page.options().save()

    def begin(self, options: Options) -> None:
        """Start the guidance with these choices."""
        if self.run is not None:
            return
        try:
            mode, sides = RouteStore().mode(options.route), RouteStore().sides(options.route)
        except sqlite3.Error:
            mode = options.route  # main.py then uses the original route too, or reports the problem
            sides = ("left", "right") if mode == "lounge" else ()
        options.save()
        self.run = GuidanceRun(options)
        self.run.finished.connect(self._ended)
        self.live_page.begin(self.run.screen, mode, options.voice, options.centre_m, sides)
        self.pages.setCurrentWidget(self.live_page)
        self.run.start()

    def stop(self) -> None:
        """End the guidance; the start page follows when everything is saved."""
        if self.run is not None:
            self.live_page.show_stopping()
            self.run.stop()

    def _ended(self, session: int, error: str) -> None:
        self.run = None
        self.live_page.end()
        if self._closing:
            self.close()
            return
        self._last_session = session
        if error:
            self.start_page.show_error(f"The guidance has stopped: {error}")
        self.pages.setCurrentWidget(self.start_page)

    def show_sessions(self, select: int = 0) -> None:
        self.sessions_page.load(select)
        self.pages.setCurrentWidget(self.sessions_page)

    def show_routes(self, route: str) -> None:
        self.routes_page.load(route)
        self.pages.setCurrentWidget(self.routes_page)

    def _routes_done(self) -> None:
        """Go back with the route that was on the page, if it is saved, or else the one chosen before."""
        self.start_page.load_routes(self.routes_page.route or self.start_page.route.currentData())
        self.pages.setCurrentWidget(self.start_page)

    def toggle_full_screen(self) -> None:
        self.setWindowState(self.windowState() ^ Qt.WindowState.WindowFullScreen)

    def closeEvent(self, event) -> None:
        """Stop the guidance first, so that the voice and the results end properly."""
        if self.pages.currentWidget() is self.routes_page and not self.routes_page.may_leave():
            event.ignore()
            return
        if self.run is None or self._closing:  # closing again while it still stops: do not wait any longer
            event.accept()
            return
        event.ignore()
        question = "Stop the guidance and close? The wearer will hear nothing more."
        if QMessageBox.question(self, "GuideSync", question) == QMessageBox.StandardButton.Yes:
            if self.run is None:  # it ended while the question was open
                self.close()
                return
            self._closing = True
            self.stop()


def start() -> int:
    """Open the window; return the exit code when it is closed."""
    if sys.platform.startswith("win"):  # else the taskbar shows the icon of Python
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("GuideSync.Operator")
    application = QApplication(sys.argv)
    application.setWindowIcon(QIcon(ICON))
    application.setStyle("Fusion")
    application.setPalette(dark_palette())
    window = MainWindow()
    window.showMaximized()
    return application.exec()
