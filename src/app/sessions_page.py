"""Third page: the saved sessions, the results of one of them, and the export to CSV."""
from __future__ import annotations

import os
import sqlite3
from contextlib import closing

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QFileDialog, QHBoxLayout, QHeaderView, QMessageBox,
                               QScrollArea, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from src import config
from src.app.widgets import ResultsView, button, label
from src.dashboard import time_words
from src.session_store import Analysis, compare, earlier_sessions, export_csv, find_sessions, open_results

COLUMNS = ("No.", "Started", "Route", "Input", "Tester", "Checkpoints", "Route time", "Wrong branch", "Speech delay", "FPS")


def row_texts(a: Analysis) -> tuple[str, ...]:
    """Return one line of the table."""
    return (str(a.id), a.started_at, a.route, a.source, a.tester or "-",
            "-" if a.completed is None else f"{a.done} of {a.total}", time_words(a.route_time_s), str(a.wrong_turns),
            "-" if a.delay_s is None else f"{a.delay_s:.1f} s", "-" if a.fps is None else f"{a.fps:.0f}")


class SessionsPage(QWidget):
    back = Signal()
    close_app = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._sessions: list[Analysis] = []
        self.everything = QCheckBox("Include video and simulated sessions")
        self.everything.toggled.connect(lambda _on: self.load())
        self.export_button = button("Export to CSV...", self._export, picture="export")
        top = QHBoxLayout()
        top.addWidget(button("Back", self.back.emit, picture="back"))
        top.addWidget(label("Past sessions", "title"))
        top.addStretch()
        top.addWidget(self.everything)
        top.addWidget(self.export_button)
        top.addWidget(button("Close app", self.close_app.emit, tip="Ctrl+Q", picture="close"))

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self._show_selected)
        self.results = ResultsView()
        area = QScrollArea(widgetResizable=True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setFixedWidth(460)
        area.setWidget(self.results)
        lists = QHBoxLayout()
        lists.addWidget(self.table, 1)
        lists.addWidget(area)
        self.note = label("", "muted", wrap=True)
        page = QVBoxLayout(self)
        page.setContentsMargins(20, 16, 20, 16)
        page.addLayout(top)
        page.addWidget(self.note)
        page.addLayout(lists, 1)

    @staticmethod
    def database() -> str:
        return os.path.join(config.LOG_DIR, config.SESSION_DB_NAME)

    def load(self, select: int = 0) -> None:
        """Read the sessions again and select one of them, or the newest."""
        self._sessions, problem = [], ""
        if os.path.isfile(self.database()):
            try:
                with closing(open_results(self.database())) as db:
                    self._sessions = find_sessions(db, self.everything.isChecked(), None)
                    if select and select not in {a.id for a in self._sessions}:
                        self._sessions = find_sessions(db, True, None)  # the session just made was a test video
                        self.everything.blockSignals(True)
                        self.everything.setChecked(True)
                        self.everything.blockSignals(False)
            except sqlite3.Error as exc:
                problem = f"Could not read the results: {exc}"
        self.note.setText(problem or ("" if self._sessions else "No sessions yet."))
        self.note.setVisible(bool(self.note.text()))
        self.export_button.setEnabled(bool(self._sessions))
        self.table.blockSignals(True)
        self.table.clearSelection()
        self.table.setRowCount(len(self._sessions))
        for i, analysis in enumerate(self._sessions):
            for column, text in enumerate(row_texts(analysis)):
                self.table.setItem(i, column, QTableWidgetItem(text))
        self.table.blockSignals(False)
        ids = [a.id for a in self._sessions]
        if ids:
            self.table.selectRow(ids.index(select) if select in ids else 0)
        self._show_selected()

    def _show_selected(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            self.results.show_note("Choose a session to see its results." if self._sessions else "")
            return
        chosen = self._sessions[rows[0].row()]
        try:
            with closing(open_results(self.database())) as db:
                self.results.show_results(chosen, compare(earlier_sessions(db, chosen.route, chosen.id)))
        except sqlite3.Error as exc:
            self.results.show_note(f"Could not read the results: {exc}")

    def _export(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Folder for the CSV files")
        if not folder:
            return
        try:
            with closing(open_results(self.database())) as db:
                paths = export_csv(db, self._sessions, folder)
            QMessageBox.information(self, "GuideSync", "Saved:\n" + "\n".join(paths))
        except (OSError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "GuideSync", f"Could not export: {exc}")
