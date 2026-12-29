"""Colours and small parts shared by the pages."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPalette
from PySide6.QtWidgets import QComboBox, QGridLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from src.app.icons import SHOWN, icon
from src.dashboard import analysis_rows, time_words
from src.session_store import Analysis, History

ACCENT, WARNING, ERROR = "#2DD4BF", "#FF9F43", "#E5484D"
TEXT, MUTED, DISABLED = "#F1F4F8", "#9AA4B2", "#5B6472"
BACKGROUND, SURFACE, RAISED, BORDER = "#16191F", "#20252E", "#2A313C", "#3A4250"
CHECK = Path(__file__).with_name("check.svg").as_posix()  # a style sheet can only take a picture from a file

STYLE = f"""
* {{ font-family: 'Segoe UI'; font-size: 11pt; color: {TEXT}; }}
QMainWindow, QStackedWidget, QDialog, QMessageBox {{ background: {BACKGROUND}; }}
QFrame#panel, QTabWidget::pane {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 8px; }}
QLabel#title {{ font-size: 22pt; font-weight: 700; }}
QLabel#heading {{ font-size: 9pt; font-weight: 700; color: {MUTED}; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#small {{ font-size: 9pt; color: {MUTED}; }}
QLabel#good {{ background: #17302F; border: 1px solid {ACCENT}; border-radius: 6px; padding: 10px 14px; }}
QLabel#speech {{ font-size: 16pt; }}
QLabel#error {{ background: #35202A; border: 1px solid {ERROR}; border-radius: 6px; padding: 10px 14px; }}
QPushButton {{ background: {RAISED}; border: 1px solid {BORDER}; border-radius: 6px; padding: 9px 12px;
    min-height: 20px; }}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:pressed {{ background: {BORDER}; }}
QPushButton:focus {{ border: 2px solid {ACCENT}; }}
QPushButton:disabled {{ color: {DISABLED}; background: {SURFACE}; }}
QPushButton#main:enabled {{ background: {ACCENT}; color: {BACKGROUND}; border-color: {ACCENT}; font-weight: 700; }}
QPushButton#main:focus {{ border: 2px solid {TEXT}; }}
QPushButton#warning:enabled {{ background: {WARNING}; color: {BACKGROUND}; border-color: {WARNING}; font-weight: 700; }}
QPushButton#warning:focus {{ border: 2px solid {TEXT}; }}
QPushButton#stop {{ border-color: {ERROR}; }}
QPushButton:checked {{ background: {BORDER}; font-weight: 700; }}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 18px; height: 18px; border: 1px solid {MUTED}; border-radius: 4px; background: {BACKGROUND}; }}
QCheckBox::indicator:hover, QCheckBox::indicator:focus {{ border-color: {ACCENT}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; image: url("{CHECK}"); }}
QCheckBox::indicator:checked:focus {{ border-color: {TEXT}; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{ min-height: 30px; }}
QTabBar::tab {{ background: {BACKGROUND}; color: {MUTED}; padding: 8px 16px; }}
QTabBar::tab:selected {{ background: {SURFACE}; color: {TEXT}; border-bottom: 2px solid {ACCENT}; }}
QTableWidget {{ background: {SURFACE}; border: 1px solid {BORDER}; gridline-color: {BORDER};
    selection-background-color: {BORDER}; }}
QHeaderView::section {{ background: {RAISED}; color: {MUTED}; border: 0; padding: 7px; font-weight: 600; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: 0; }}
QSplitter::handle {{ background: transparent; }}
QToolTip {{ background: {RAISED}; color: {TEXT}; border: 1px solid {BORDER}; }}
"""


def dark_palette() -> QPalette:
    """Return the colours for the parts that STYLE leaves to Qt, such as the arrows and the check marks."""
    palette, role = QPalette(), QPalette.ColorRole
    for part, colour in ((role.Window, BACKGROUND), (role.Base, BACKGROUND), (role.AlternateBase, SURFACE),
                         (role.Button, RAISED), (role.WindowText, TEXT), (role.Text, TEXT), (role.ButtonText, TEXT),
                         (role.PlaceholderText, MUTED), (role.Highlight, "#1C8F80"), (role.HighlightedText, TEXT),
                         (role.Accent, ACCENT), (role.ToolTipBase, RAISED), (role.ToolTipText, TEXT)):
        palette.setColor(part, QColor(colour))
    return palette


class StillCombo(QComboBox):
    """A list that the mouse wheel does not change by accident."""

    def wheelEvent(self, event) -> None:
        event.ignore()


def label(text: str = "", name: str = "", wrap: bool = False) -> QLabel:
    """Return a label; the name chooses its look in STYLE. The text is never read as HTML."""
    result = QLabel(text)
    result.setObjectName(name)
    result.setTextFormat(Qt.TextFormat.PlainText)
    result.setWordWrap(wrap)
    return result


def button(text: str, action, name: str = "", tip: str = "", picture: str = "") -> QPushButton:
    """Return a button. It takes the keyboard focus only with Tab, so a click does not catch the letter keys."""
    result = QPushButton(text)
    result.setObjectName(name)
    result.setToolTip(tip)
    if picture:
        set_icon(result, picture)
    result.setFocusPolicy(Qt.FocusPolicy.TabFocus)
    result.clicked.connect(lambda _checked=False: action())
    return result


def set_icon(target: QPushButton, picture: str) -> None:
    """Put a small icon beside the text, in the colour of the text."""
    target.setIcon(icon(picture, BACKGROUND if target.objectName() in ("main", "warning") else TEXT, DISABLED))
    target.setIconSize(SHOWN)


def set_look(target: QWidget, name: str) -> None:
    """Give a button or label another look from STYLE; set the icon of a button after this."""
    target.setObjectName(name)
    target.style().unpolish(target)
    target.style().polish(target)


def set_colour(widget: QWidget, colour: str) -> None:
    """Change a text colour, only when it is new, because a style change is slow."""
    style = f"color: {colour};"
    if widget.styleSheet() != style:
        widget.setStyleSheet(style)


class Bars(QWidget):
    """The time to reach each checkpoint, as bars."""

    ROW = 46

    def __init__(self) -> None:
        super().__init__()
        self._legs: tuple[tuple[str, float], ...] = ()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_legs(self, legs: tuple[tuple[str, float], ...]) -> None:
        if legs != self._legs:
            self._legs = legs
            self.setFixedHeight(self.ROW * len(legs))
            self.setAccessibleName(", ".join(f"{name} {time_words(s)}" for name, s in legs))
            self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        longest = max((s for _, s in self._legs), default=0) or 1
        for i, (name, seconds) in enumerate(self._legs):
            y = i * self.ROW
            row = QRectF(0, y, self.width(), 22)
            painter.setPen(QColor(TEXT))
            painter.drawText(row, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, name)
            painter.drawText(row, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, time_words(seconds))
            painter.setPen(Qt.PenStyle.NoPen)
            for width, colour in ((self.width(), BORDER), (max(6, self.width() * seconds / longest), ACCENT)):
                painter.setBrush(QColor(colour))
                painter.drawRoundedRect(QRectF(0, y + 26, width, 8), 4, 4)


class ResultsView(QWidget):
    """The results of one session beside the average of the earlier ones."""

    ROWS = 10

    def __init__(self) -> None:
        super().__init__()
        box = QVBoxLayout(self)
        self._note = label("", "muted", wrap=True)
        box.addWidget(self._note)
        self._table = QWidget()
        grid = QGridLayout(self._table)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setVerticalSpacing(8)
        grid.setHorizontalSpacing(14)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 1)
        self._heads = [label("", "heading"), label("THIS SESSION", "heading"), label("", "heading", wrap=True)]
        for column, head in enumerate(self._heads):
            grid.addWidget(head, 0, column)
        self._cells = [[label("", "muted"), label(wrap=True), label("", "muted", wrap=True)] for _ in range(self.ROWS)]
        for i, row in enumerate(self._cells):
            for column, cell in enumerate(row):
                grid.addWidget(cell, i + 1, column)
        box.addWidget(self._table)
        self._legs_title = label("TIME TO REACH EACH CHECKPOINT", "heading")
        self._bars = Bars()
        self._spoken_title = label("TIMES SPOKEN", "heading")
        self._spoken = label(wrap=True)
        box.setSpacing(14)
        for widget in (self._legs_title, self._bars, self._spoken_title, self._spoken):
            box.addWidget(widget)
        box.addStretch()
        self.show_note("")

    def show_note(self, text: str) -> None:
        """Show a sentence instead of results."""
        self._note.setText(text)
        self._note.setVisible(bool(text))
        for widget in (self._table, self._legs_title, self._bars, self._spoken_title, self._spoken):
            widget.setVisible(False)

    def show_results(self, now: Analysis, before: Optional[History]) -> None:
        self._note.setVisible(False)
        self._table.setVisible(True)
        self._heads[2].setText(f"LAST {before.sessions}, SAME ROUTE" if before.sessions else "NO EARLIER SESSIONS")
        rows = analysis_rows(now, before)
        for i, cells in enumerate(self._cells):
            for column, cell in enumerate(cells):
                cell.setText(rows[i][column] if i < len(rows) else "")
                cell.setVisible(i < len(rows))
        self._bars.set_legs(now.legs)
        self._spoken.setText(",  ".join(f"{name.capitalize()} {count}" for name, count in now.announced))
        for widget in (self._legs_title, self._bars):
            widget.setVisible(bool(now.legs))
        for widget in (self._spoken_title, self._spoken):
            widget.setVisible(bool(now.announced))
