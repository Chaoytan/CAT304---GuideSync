"""Fourth page: the steps of each route, with their markers and the messages that are spoken."""
from __future__ import annotations

import re
import sqlite3

from PySide6.QtCore import QRegularExpression, Qt, Signal
from PySide6.QtGui import QRegularExpressionValidator
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QFrame, QHBoxLayout, QHeaderView, QLineEdit, QMessageBox,
                               QTableWidget, QVBoxLayout, QWidget)

from src.app.widgets import StillCombo, button, label, set_look
from src.navigation.step_route import SIDES, Step, choices, in_words
from src.route_store import MAX_MARKER_ID, MAX_MARKERS, NAME_LENGTH, RouteError, RouteStore

MESSAGE_LENGTH = 200
BUILT_IN_NAMES = {"lounge": "Lounge route", "basic": "Basic route"}
COLUMNS = ("Path", "Step", "Marker ID", "Spoken when the marker is seen", "Spoken after it is confirmed")
PATHS = (("Main", ""), ("Left", "left"), ("Centre", "centre"), ("Right", "right"))
ARRIVED = "Arrival confirmed. The route is complete."
CONFIRMED = ("Confirmed. Continue straight ahead.", "Confirmed. Turn left here.", "Confirmed. Turn right here.",
             "Confirmed. Turn around.")
FIRST_STEPS = (  # a new route can be saved at once, and then be changed
    Step("Start", "", (1,), "Start marker identified. Walk towards it.", CONFIRMED[0]),
    Step("Destination", "", (2,), "Destination marker identified. Walk towards it to finish.", ARRIVED),
)
NOTE = ("The wearer goes from top to bottom. Main steps are always used. After a junction, only the Left, the Centre or the Right "
        f"steps are used, as the wearer chose. A step can have up to {MAX_MARKERS} markers: type 20 + 30 + 40; they must be seen together. "
        "An empty cell is None: a step without a marker is spoken right after the step before it.")


MARKERS_TYPED = r"(\d{1,2}(\s*[+,]\s*|\s+)){0,%d}\d{0,2}\s*" % (MAX_MARKERS - 1)


def question(sides: tuple[str, ...]) -> str:
    """Return the ready-made message of a junction."""
    return f"Junction ahead. Choose {in_words(sides)}."


QUESTIONS = {question(sides) for sides in (("left", "centre", "right"), ("left", "right"), ("left", "centre"), ("centre", "right"))}


class RoutesPage(QWidget):
    back = Signal()
    close_app = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.route = ""  # the saved route being changed; empty = a new one
        self._steps: list[Step] = []
        self._saved: tuple = ("", [])
        top = QHBoxLayout()
        top.addWidget(button("Back", self._go_back, picture="back"))
        top.addWidget(label("Routes and markers", "title"))
        top.addStretch()
        top.addWidget(button("Close app", self.close_app.emit, tip="Ctrl+Q", picture="close"))
        self.message = label("", "good", wrap=True)  # Qt gives a label its padding only if it starts with a box
        self.message.setVisible(False)
        page = QVBoxLayout(self)
        page.setContentsMargins(20, 16, 20, 16)
        page.addLayout(top)
        page.addWidget(self.message)
        page.addWidget(self._build(), 1)

    def _build(self) -> QFrame:
        self.route_list = QComboBox()
        self.route_list.activated.connect(self._route_chosen)
        self.new_route = button("New route", self._new_route, picture="add")
        self.delete_route = button("Delete route", self._delete_route, picture="close")
        self.route_name = QLineEdit(placeholderText="type a name for the route, for example Library")
        self.route_name.setMaxLength(NAME_LENGTH)
        choose = QHBoxLayout()
        for widget, stretch in ((label("Route"), 0), (self.route_list, 1), (label("   Name"), 0), (self.route_name, 1),
                                (self.new_route, 0), (self.delete_route, 0)):
            choose.addWidget(widget, stretch)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setDefaultSectionSize(44)
        header = self.table.horizontalHeader()
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        for column, width in enumerate((105, 165, 120)):
            self.table.setColumnWidth(column, width)
        for column in (3, 4):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.itemSelectionChanged.connect(self._show_buttons)
        self.add_step = button("Add step", self._add_step, picture="add", tip="Below the selected step, or before the last one")
        self.add_junction = button("Add junction", self._add_junction, picture="add",
                                   tip="A place where the wearer chooses left, centre or right")
        self.move_up = button("Up", lambda: self._move(-1), picture="up")
        self.move_down = button("Down", lambda: self._move(1), picture="down")
        self.remove_step = button("Remove step", self._remove_step, picture="close")
        self.save_route = button("Save route", self._save_route, "main", picture="check")
        buttons = QHBoxLayout()
        for widget in (self.add_step, self.add_junction, self.move_up, self.move_down, self.remove_step):
            buttons.addWidget(widget)
        buttons.addStretch()
        buttons.addWidget(self.save_route)
        panel = QFrame(objectName="panel")
        box = QVBoxLayout(panel)
        box.setContentsMargins(16, 14, 16, 16)
        box.addLayout(choose)
        box.addWidget(label(NOTE, "small", wrap=True))
        box.addWidget(self.table, 1)
        box.addLayout(buttons)
        return panel

    # --- helpers ---
    def _say(self, text: str, good: bool = True) -> None:
        set_look(self.message, "good" if good else "error")  # before the text, so that the box gets the right height
        self.message.setText(text)
        self.message.setVisible(bool(text))

    def _try(self, action, *values):
        """Return (True, result); on a problem show it and return (False, None)."""
        try:
            return True, action(*values)
        except RouteError as exc:
            self._say(str(exc), good=False)
        except (sqlite3.Error, OSError) as exc:
            self._say(f"The database does not work: {exc}", good=False)
        return False, None

    def _ask(self, question: str) -> bool:
        return QMessageBox.question(self, "GuideSync", question) == QMessageBox.StandardButton.Yes

    def _content(self) -> tuple:
        return self.route_name.text(), list(self._steps)

    def may_leave(self) -> bool:
        """Ask before changes to the route are lost."""
        return self._content() == self._saved or self._ask("The changes to this route are not saved. Leave them?")

    def _go_back(self) -> None:
        if self.may_leave():
            self.back.emit()

    # --- choosing a route ---
    def load(self, route: str = "") -> None:
        """Read everything again and show one route, or a new one."""
        self._say("")
        store = RouteStore()
        ok, own = self._try(store.routes)
        own = own or []
        self.route_list.clear()
        for value, name in (("", "(new route)"), *BUILT_IN_NAMES.items(), *((name, name) for name in own)):
            self.route_list.addItem(name, value)
        self.route = route if ok and self.route_list.findData(route) >= 0 else ""
        self.route_list.setCurrentIndex(self.route_list.findData(self.route))
        built_in = self.route in BUILT_IN_NAMES
        self._steps = (self._try(store.steps, self.route)[1] or []) if self.route else list(FIRST_STEPS)
        free = next(name for i in range(1, 1000) if (name := f"My route {i}") not in own)
        self.route_name.setText(BUILT_IN_NAMES.get(self.route, self.route or free))
        self.route_name.setEnabled(not built_in)
        self.delete_route.setText("Restore original" if built_in else "Delete route")
        self.delete_route.setEnabled(bool(self._try(store.changed, self.route)[1]) if built_in else bool(self.route))
        self._saved = self._content()
        self._show_table()

    def _route_chosen(self, _index: int) -> None:
        chosen = self.route_list.currentData()
        if self.may_leave():
            self.load(chosen)
        else:
            self.route_list.setCurrentIndex(self.route_list.findData(self.route))

    def _new_route(self) -> None:
        if self.may_leave():
            self.load("")
            self._say("New route: type its name, change the steps, then press Save route.")
            self.route_name.setFocus()
            self.route_name.selectAll()

    def _save_route(self) -> None:
        name = self.route if self.route in BUILT_IN_NAMES else self.route_name.text()
        steps = [step._replace(seen=question(sides)) if step.seen in QUESTIONS and (sides := choices(self._steps, i)) else step
                 for i, step in enumerate(self._steps)]  # the ready-made question names the sides that are there now
        ok, name = self._try(RouteStore().save, name, steps, self.route)
        if ok:
            self.load(name)
            self._say(f"{BUILT_IN_NAMES.get(name, name)} saved.")

    def _delete_route(self) -> None:
        built_in = self.route in BUILT_IN_NAMES
        name = BUILT_IN_NAMES.get(self.route, self.route)
        question = (f"Bring back the original {name}? Your changes to it are lost." if built_in else
                    f'Delete the route "{name}"? The results of earlier walks stay.')
        if self._ask(question) and self._try(RouteStore().delete, self.route)[0]:
            self.load(self.route if built_in else "")
            self._say(f"{name} is the original again." if built_in else f"{name} deleted.")

    # --- the table ---
    def _show_table(self, select: int = -1) -> None:
        self.table.setRowCount(0)
        self.table.setRowCount(len(self._steps))
        for row, step in enumerate(self._steps):
            path = StillCombo()
            for text, value in PATHS:
                path.addItem(text, value)
            path.setCurrentIndex(path.findData(step.path))
            path.currentIndexChanged.connect(lambda _i, row=row, box=path: self._change(row, path=box.currentData()))
            name = self._line(step.name, lambda text, row=row: self._change(row, name=text), NAME_LENGTH)
            name.setPlaceholderText("")
            markers = self._line(" + ".join(map(str, step.markers)), lambda text, row=row: self._change(
                row, markers=tuple(map(int, re.findall(r"\d+", text)))), 20)
            markers.setValidator(QRegularExpressionValidator(QRegularExpression(MARKERS_TYPED), markers))
            markers.setToolTip(f"Up to {MAX_MARKERS} printed ArUco numbers from 0 to {MAX_MARKER_ID}, for example 20 or 20 + 30 + 40")
            seen = self._line(step.seen or "", lambda text, row=row: self._change(row, seen=text or None))
            confirmed = self._line(step.confirmed or "", lambda text, row=row: self._change(row, confirmed=text or None))
            for column, widget in enumerate((path, name, markers, seen, self._with_list(confirmed))):
                self.table.setCellWidget(row, column, widget)
        if 0 <= select < len(self._steps):
            self.table.selectRow(select)
        self._show_buttons()

    @staticmethod
    def _line(text: str, changed, length: int = MESSAGE_LENGTH) -> QLineEdit:
        line = QLineEdit(text, maxLength=length, placeholderText="None", toolTip=text)
        line.setCursorPosition(0)  # show the start of a long message
        line.textChanged.connect(changed)
        if length == MESSAGE_LENGTH:
            line.textChanged.connect(line.setToolTip)
        return line

    @staticmethod
    def _with_list(line: QLineEdit) -> StillCombo:
        """Add a list of ready-made messages to a text field."""
        text, box = line.text(), StillCombo(editable=True)
        box.addItems((*CONFIRMED, ARRIVED))
        box.setLineEdit(line)
        box.setCurrentIndex(-1)
        box.setCurrentText(text)
        line.setCursorPosition(0)
        return box

    def _change(self, row: int, **values) -> None:
        self._steps[row] = self._steps[row]._replace(**values)

    def _selected(self) -> int:
        rows = self.table.selectionModel().selectedRows()
        return rows[0].row() if rows else -1

    def _show_buttons(self) -> None:
        row = self._selected()
        self.move_up.setEnabled(row > 0)
        self.move_down.setEnabled(0 <= row < len(self._steps) - 1)
        self.remove_step.setEnabled(row >= 0)

    # --- changing the order ---
    def _order_changed(self, select: int) -> None:
        """Keep "the route is complete" at the end only, whatever moved."""
        last = len(self._steps) - 1
        for i, step in enumerate(self._steps):
            if i < last and not step.path and step.confirmed == ARRIVED:
                self._change(i, confirmed=CONFIRMED[0])
            elif i == last and not step.path and step.confirmed in CONFIRMED:
                self._change(i, confirmed=ARRIVED)
        self._show_table(select)

    def _place(self) -> int:
        """Return where a new step goes: below the selected one, or before the last one."""
        row = self._selected()
        return row + 1 if 0 <= row < len(self._steps) - 1 else max(0, len(self._steps) - 1)

    def _free_markers(self, count: int) -> tuple[int, ...]:
        used = {marker for step in self._steps for marker in step.markers}
        return tuple(i for i in range(1, MAX_MARKER_ID + 1) if i not in used)[:count]

    def _add_step(self) -> None:
        row = self._place()
        above = self._steps[row - 1] if row else None
        path = above.path if above and self._selected() >= 0 else ""  # below a left step comes another left step
        if above and not path and row < len(self._steps):
            path = self._steps[row].path  # a Main step here would take the place of the junction
        name = f"Step {row + 1}"
        self._steps.insert(row, Step(name, path, self._free_markers(1), f"{name} ahead. Walk towards it.", CONFIRMED[0]))
        self._order_changed(row)
        self._say(f"{name} added. Change its name, marker ID and messages.")

    def _add_junction(self) -> None:
        """Add a junction with one left, one centre and one right step, after the paths of an earlier junction."""
        row = self._place()
        while row < len(self._steps) and self._steps[row].path:
            row += 1
        self._steps[row:row] = [
            Step("Junction", "", self._free_markers(MAX_MARKERS), question(SIDES), None),
            Step("Left chosen", "left", (), None, "Left chosen. Follow the left path."),
            Step("Centre chosen", "centre", (), None, "Centre chosen. Continue straight ahead."),
            Step("Right chosen", "right", (), None, "Right chosen. Follow the right path."),
        ]
        self._order_changed(row)
        self._say("Junction added. For more steps on one side, select its Left, Centre or Right step and press Add step. "
                  "Remove a side that is not there.")

    def _move(self, step: int) -> None:
        row = self._selected()
        self._steps[row], self._steps[row + step] = self._steps[row + step], self._steps[row]
        self._order_changed(row + step)
        self._say("The order has changed. Check that the directions are still right.")

    def _remove_step(self) -> None:
        row = self._selected()
        del self._steps[row]
        self._order_changed(min(row, len(self._steps) - 1))
