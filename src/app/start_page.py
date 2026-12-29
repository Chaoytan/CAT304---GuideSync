"""First page: choose the route and the settings, then start."""
from __future__ import annotations

import sqlite3

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout,
                               QLineEdit, QScrollArea, QSpinBox, QVBoxLayout, QWidget)

from src.app.guidance import CENTRE_M, Options
from src.app.widgets import StillCombo, button, label
from src.route_store import RouteStore

ROUTES = (("lounge", "Lounge route (with a junction)"), ("basic", "Basic route"))
NO_ROUTE = ("none", "No route, objects only")


class StartPage(QWidget):
    """The form. `start` carries the choices."""

    start = Signal(object)
    show_sessions = Signal()
    edit_routes = Signal(str)
    close_app = Signal()

    def __init__(self, options: Options) -> None:
        super().__init__()
        self.error = label("", "error", wrap=True)
        self.error.setVisible(False)
        self.route = StillCombo()
        self.route.activated.connect(self._route_chosen)
        self.load_routes(options.route)
        self.tester = QLineEdit(placeholderText="for example P1, not a name")
        self.tester.setMaxLength(20)
        self.input = QComboBox()
        self.input.addItems(["Camera", "Video file or stream address"])
        self.camera = QSpinBox(minimum=0, maximum=9, value=options.camera)
        self.source = QLineEdit(placeholderText="file, or http://...:8080/video")
        self._browse = button("Browse...", self._choose_file, picture="folder")
        self.phone = QCheckBox("Phone remote")
        self.phone.setChecked(options.phone)
        self.distance = QCheckBox("Say distances")
        self.distance.setChecked(options.distance)
        self.voice = QCheckBox("Voice")
        self.voice.setChecked(options.voice)
        self.marker = QDoubleSpinBox(minimum=1, maximum=100, decimals=1, singleStep=0.5, value=options.marker_cm)
        self.marker.setToolTip("Measured side of the printed black square. A wrong size gives wrong distances.")
        self.rate = QSpinBox(minimum=100, maximum=350, singleStep=10, value=options.speech_rate)
        self.cooldown = QDoubleSpinBox(minimum=1, maximum=60, decimals=0, singleStep=1, value=options.cooldown_s)
        self.cooldown.setToolTip("Also for the same route message. "
                                 "An object that moves into the centre is still said at once.")
        self.centre = QDoubleSpinBox(minimum=CENTRE_M[0], maximum=CENTRE_M[1], decimals=1, singleStep=0.1,
                                     value=options.centre_m)
        self.centre.setToolTip("How wide the walking path is. An object inside it is \"centre of view\"; "
                               "beside it, \"left\" or \"right\".")
        self.auto = QCheckBox("Confirm checkpoints automatically")
        self.auto.setChecked(options.auto_confirm)
        self.confirm = QDoubleSpinBox(minimum=0.5, maximum=5, decimals=1, singleStep=0.1, value=options.confirm_m)
        self.confirm.setToolTip("A checkpoint is confirmed, and a branch chosen, only this close to the marker.")

        form = QFormLayout()
        form.setVerticalSpacing(8)
        form.setHorizontalSpacing(20)
        source_row = QHBoxLayout()
        source_row.addWidget(self.source, 1)
        source_row.addWidget(self._browse)
        form.addRow(label("ROUTE", "heading"))
        route_row = QHBoxLayout()
        route_row.setSpacing(10)
        route_row.addWidget(self.route, 1)
        route_row.addWidget(button("Edit routes", lambda: self.edit_routes.emit(self.route.currentData()), picture="edit",
                                   tip="Change the markers and messages, or make your own route"))
        form.addRow("Route", route_row)
        tester = QVBoxLayout()
        tester.setSpacing(2)
        tester.addWidget(self.tester)
        tester.addWidget(label("*optional", "small"))
        form.addRow("Tester code", tester)
        form.addRow(label("INPUT AND SPEECH", "heading"))
        form.addRow("Input", self.input)
        form.addRow("Camera number", self.camera)
        form.addRow("File or address", source_row)
        switches = QHBoxLayout()
        switches.setSpacing(24)
        for box in (self.voice, self.phone, self.distance):
            switches.addWidget(box)
        switches.addStretch()
        form.addRow("Use", switches)
        form.addRow("Speech speed", self._with_unit(self.rate, "words a minute"))
        cooldown = QVBoxLayout()
        cooldown.setSpacing(2)
        cooldown.addLayout(self._with_unit(self.cooldown, "seconds"))
        cooldown.addWidget(label("wait before the voice says the same object again", "small"))
        form.addRow("Voice cooldown", cooldown)
        form.addRow("Centre width", self._with_unit(self.centre, "m"))
        form.addRow(label("MARKERS", "heading"))
        form.addRow("Marker size", self._with_unit(self.marker, "cm"))
        self._confirm_row = self._with_unit(self.confirm, "m")
        form.addRow("Confirm within", self._confirm_row)
        form.addRow("", self.auto)
        self._form, self._source_row = form, source_row

        self.start_button = button("Start guidance", self._start, "main", picture="play")
        self.start_button.setDefault(True)
        buttons = QHBoxLayout()
        buttons.addWidget(button("Past sessions", self.show_sessions.emit, picture="clock"))
        buttons.addWidget(self.start_button, 1)
        buttons.addWidget(button("Close app", self.close_app.emit, tip="Ctrl+Q", picture="close"))

        panel = QFrame(objectName="panel")
        panel.setFixedWidth(720)
        inside = QVBoxLayout(panel)
        inside.setContentsMargins(36, 16, 36, 20)
        inside.setSpacing(10)
        inside.addWidget(label("GuideSync", "title"))
        inside.addWidget(self.error)
        inside.addLayout(form)
        inside.addSpacing(8)
        inside.addLayout(buttons)
        self.area = area = QScrollArea(widgetResizable=True)  # in a small window the form scrolls instead of being squeezed
        middle = QWidget()
        QVBoxLayout(middle).addWidget(panel, 0, Qt.AlignmentFlag.AlignCenter)
        area.setWidget(middle)
        outside = QVBoxLayout(self)
        outside.setContentsMargins(0, 0, 0, 0)
        outside.addWidget(area)

        self.input.currentIndexChanged.connect(self._show_fields)
        self.route.currentIndexChanged.connect(self._show_fields)
        self._show_fields()

    @staticmethod
    def _with_unit(box: QWidget, unit: str) -> QHBoxLayout:
        """Return a row with the number box and its fixed unit beside it."""
        text = label(unit, "muted")
        text.setFixedWidth(110)  # the same for every unit, so that the boxes line up
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(box, 1)
        row.addWidget(text)
        return row

    def load_routes(self, chosen: str) -> None:
        """List the built-in routes, the saved ones and "No route", and choose one; the first if it is gone."""
        self.route.clear()
        for value, text in ROUTES:
            self.route.addItem(text, value)
        try:
            for name in RouteStore().routes():
                self.route.addItem(name, name)
        except (sqlite3.Error, OSError) as exc:
            print(f"Saved routes not read: {exc}")  # the built-in routes still work
        self.route.addItem(NO_ROUTE[1], NO_ROUTE[0])
        self.route.insertSeparator(self.route.count())
        self.route.addItem("New route...", None)
        self.route.setCurrentIndex(max(0, self.route.findData(chosen)))
        self._last_route = self.route.currentIndex()

    def _route_chosen(self, index: int) -> None:
        """Open the routes page for "New route...", and keep the choice from before for the way back."""
        if self.route.itemData(index) is None:
            self.route.setCurrentIndex(self._last_route)
            self.edit_routes.emit("")
        else:
            self._last_route = index

    def _show_fields(self) -> None:
        """Show only the fields that matter for the current choices."""
        from_camera, with_route = self.input.currentIndex() == 0, self.route.currentData() != "none"
        self._form.setRowVisible(self.camera, from_camera)
        self._form.setRowVisible(self._source_row, not from_camera)
        for row in (self._confirm_row, self.auto):
            self._form.setRowVisible(row, with_route)

    def _choose_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose a video", "", "Videos (*.mp4 *.avi *.mov *.mkv);;All files (*)")
        if path:
            self.source.setText(path)

    def show_error(self, text: str) -> None:
        self.error.setText(text)
        self.error.setVisible(bool(text))
        if text:
            self.area.ensureVisible(0, 0)

    def options(self) -> Options:
        """Return the current choices."""
        return Options(
            route=self.route.currentData(), camera=self.camera.value(),
            source=self.source.text().strip() if self.input.currentIndex() else "",
            tester=self.tester.text().strip(), phone=self.phone.isChecked(), distance=self.distance.isChecked(),
            voice=self.voice.isChecked(), marker_cm=self.marker.value(), speech_rate=self.rate.value(),
            cooldown_s=self.cooldown.value(),
            centre_m=self.centre.value(), confirm_m=self.confirm.value(), auto_confirm=self.auto.isChecked(),
        )

    def _start(self) -> None:
        if self.input.currentIndex() and not self.source.text().strip():
            self.show_error("Choose a video file or type a stream address.")
            self.source.setFocus()
            return
        self.show_error("")
        self.start.emit(self.options())
