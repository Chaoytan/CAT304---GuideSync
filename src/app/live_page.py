"""Second page: the camera picture, the route, the buttons and the speech while guiding."""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
from PySide6.QtCore import QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QIcon, QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QMessageBox, QScrollArea, QSizePolicy,
                               QSplitter, QTabWidget, QVBoxLayout, QWidget)

from src import config, dashboard
from src.app.guidance import CENTRE_M, QtScreen, View
from src.app.widgets import ACCENT, ERROR, MUTED, TEXT, WARNING, ResultsView, button, label, set_colour, set_icon, set_look

REFRESH_MS = 50  # the picture is renewed at most 20 times a second; the guidance does not wait for it
LEFT_WIDTH, RIGHT_WIDTH = (330, 560), (280, 640)  # narrowest and widest, in pixels
SPEECH_HEIGHT = (96, 400)  # of the latest message, lowest and highest
SIZES_AT_FIRST = {"left": 330, "right": 380, "speech": 112}
STEP_SIGNS = {"done": ("✓", ACCENT), "current": ("●", ACCENT), "todo": ("○", MUTED)}


def to_pixmap(picture: np.ndarray, ratio: float = 1.0) -> QPixmap:
    """Turn an OpenCV picture into a Qt one."""
    h, w = picture.shape[:2]
    pixmap = QPixmap.fromImage(QImage(picture.data, w, h, picture.strides[0], QImage.Format.Format_BGR888))
    pixmap.setDevicePixelRatio(ratio)
    return pixmap


class PhoneDialog(QDialog):
    """The QR code for the phone. The guidance goes on while it is open."""

    def __init__(self, parent: QWidget, picture: np.ndarray, address: str) -> None:
        super().__init__(parent)
        self.setWindowTitle("Phone remote")
        box = QVBoxLayout(self)
        code = QLabel()
        code.setPixmap(to_pixmap(np.ascontiguousarray(np.repeat(picture[:, :, None], 3, 2) if picture.ndim == 2 else picture)))
        text = label(f"Scan with a phone on the same Wi-Fi, or open:\n{address}")
        text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        box.addWidget(code, 0, Qt.AlignmentFlag.AlignCenter)
        box.addWidget(text)
        box.addWidget(button("Close", self.accept, "main"))


class LivePage(QWidget):
    """Shows the newest view of the guidance; every button does the same as its key in main.py."""

    stop = Signal()
    full_screen = Signal()
    close_app = Signal()
    centre_changed = Signal(float)  # metres

    def __init__(self) -> None:
        super().__init__()
        self._screen: Optional[QtScreen] = None
        self._shown = 0
        self._stopping = False
        self._phone: Optional[tuple[np.ndarray, str]] = None
        self._phone_dialog: Optional[PhoneDialog] = None
        self._route_mode = "none"
        self._voice_on = True

        left, right = self._build_left(), self._build_right()
        self.picture = QLabel("", alignment=Qt.AlignmentFlag.AlignCenter)
        self.picture.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.speech_title, self.speech = label("LATEST MESSAGE", "heading"), label("", "speech", wrap=True)
        self.cooldowns = label("", "heading")
        speech = QFrame(objectName="panel")
        speech.setMinimumHeight(SPEECH_HEIGHT[0])
        speech.setMaximumHeight(SPEECH_HEIGHT[1])
        inside = QVBoxLayout(speech)
        top = QHBoxLayout()
        top.addWidget(self.speech_title)
        top.addStretch()
        top.addWidget(self.cooldowns)
        inside.addLayout(top)
        inside.addWidget(self.speech, 1)
        camera = QWidget()
        camera.setMinimumHeight(240)
        column = QVBoxLayout(camera)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self._build_centre())
        column.addWidget(self.picture, 1)
        middle = self.rows = QSplitter(Qt.Orientation.Vertical, childrenCollapsible=False, handleWidth=12)
        middle.setMinimumWidth(360)
        for i, widget in enumerate((camera, speech)):
            middle.addWidget(widget)
            middle.setStretchFactor(i, int(widget is camera))
        middle.handle(1).setToolTip("Drag to change the height of the message")
        self.panels = QSplitter(Qt.Orientation.Horizontal, childrenCollapsible=False, handleWidth=12)
        for i, widget in enumerate((left, middle, right)):
            self.panels.addWidget(widget)
            self.panels.setStretchFactor(i, int(widget is middle))  # a larger window gives a larger picture
        for i in (1, 2):
            self.panels.handle(i).setToolTip("Drag to change the width of the panel")
        self._sizes_set = False
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 12, 12, 12)
        row.addWidget(self.panels)

        self._shortcuts = []
        for letter, action in (
            ("C", self.confirm.click), ("L", self.choose_left.click), ("E", self.choose_centre.click),
            ("R", self.choose_right.click),
            ("X", self.reset.click), ("M", self.mute.click), ("V", self.repeat.click), ("S", self.summary.click),
            ("A", self.toggle_analysis), ("F", self.full_screen.emit), ("Q", self.stop_button.click),
        ):
            shortcut = QShortcut(QKeySequence(letter), self, activated=action)
            shortcut.setAutoRepeat(False)
            self._shortcuts.append(shortcut)
        self._timer = QTimer(self, interval=REFRESH_MS, timeout=self.refresh)

    # --- layout ---
    def _build_centre(self) -> QWidget:
        """The width of "centre", above the picture whose lines show it."""
        self.centre_box, self._centre_m = QWidget(), 0.0
        self.centre_width = label()
        self.centre_width.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.centre_width.setFixedWidth(60)
        tip = "How wide \"centre of view\" is. The lines on the picture show it."
        self.narrower = button("−", lambda: self._change_centre(-0.1), tip=tip)
        self.wider = button("+", lambda: self._change_centre(0.1), tip=tip)
        row = QHBoxLayout(self.centre_box)
        row.setContentsMargins(0, 0, 0, 0)
        row.addStretch()
        for widget in (label("Centre width", "muted"), self.narrower, self.centre_width, self.wider):
            row.addWidget(widget)
        row.addStretch()
        return self.centre_box

    def _show_centre(self, width: float) -> None:
        self._centre_m = width
        self.centre_width.setText(f"{width:.1f} m")
        self.narrower.setEnabled(width > CENTRE_M[0])
        self.wider.setEnabled(width < CENTRE_M[1])

    def _change_centre(self, step: float) -> None:
        """Change the width while guiding; the next frame uses it."""
        if self._screen is None:
            return
        self._show_centre(min(CENTRE_M[1], max(CENTRE_M[0], round(self._centre_m + step, 1))))
        self._screen.want_centre_m = self._centre_m
        self.centre_changed.emit(self._centre_m)

    def _build_left(self) -> QFrame:
        panel = QFrame(objectName="panel")
        panel.setMinimumWidth(LEFT_WIDTH[0])
        panel.setMaximumWidth(LEFT_WIDTH[1])
        box = QVBoxLayout(panel)
        box.setContentsMargins(20, 16, 20, 16)
        box.setSpacing(8)
        box.addWidget(label("GuideSync", "title"))
        self.camera_state, self.voice_state, self.saving_state = label(), label(), label("●  Session is not saved")
        set_colour(self.saving_state, ERROR)
        for widget in (self.camera_state, self.voice_state, self.saving_state):
            box.addWidget(widget)
        box.addSpacing(8)

        self.route_box = QWidget()
        route = QVBoxLayout(self.route_box)
        route.setContentsMargins(0, 0, 0, 0)
        self.route_title = label("ROUTE", "heading")
        route.addWidget(self.route_title)
        self.steps = [label() for _ in range(dashboard.MAX_ROUTE_ROWS)]
        for step in self.steps:
            route.addWidget(step)
        self.hint = label("", wrap=True)
        self.hint.setMinimumHeight(44)
        self.markers = label("", "muted")
        route.addWidget(self.hint)
        route.addWidget(self.markers)
        self.confirm = button("Confirm checkpoint  (C)", lambda: self._press("c"), "main", picture="check")
        self.choose_left = button("Left  (L)", lambda: self._press("l"), "main", picture="left")
        self.choose_centre = button("Centre  (E)", lambda: self._press("e"), "main", picture="up")
        self.choose_right = button("Right  (R)", lambda: self._press("r"), "main", picture="right")
        self.choose_right.setLayoutDirection(Qt.LayoutDirection.RightToLeft)  # the arrow after the text
        self.choose = {"left": self.choose_left, "centre": self.choose_centre, "right": self.choose_right}
        choice = QHBoxLayout()
        choice.setSpacing(6)
        for widget in self.choose.values():
            choice.addWidget(widget)
        route.addWidget(self.confirm)
        route.addLayout(choice)
        box.addWidget(self.route_box)
        box.addStretch()

        self.repeat = button("Repeat  (V)", lambda: self._press("v"), tip="Say the last message again", picture="repeat")
        self.summary = button("Summary  (S)", lambda: self._press("s"), tip="Say which objects are in view; again to stop",
                              picture="list")
        self.mute = button("Mute  (M)", lambda: self._press("m"), tip="Camera and failure warnings are still spoken",
                           picture="mute")
        self.phone = button("Phone QR", self.show_phone, picture="phone")
        self.reset = button("Reset route  (X)", self._ask_reset, picture="restart")
        self.stop_button = button("Stop  (Q)", self._ask_stop, "stop", picture="stop")
        grid = QGridLayout()
        for i, widget in enumerate((self.repeat, self.summary, self.mute, self.phone)):
            grid.addWidget(widget, i // 2, i % 2)
        grid.addWidget(self.reset, 2, 0, 1, 2)
        grid.addWidget(self.stop_button, 3, 0)
        grid.addWidget(button("Close app", self.close_app.emit, tip="Stop, save the results and close (Ctrl+Q)",
                              picture="close"), 3, 1)
        box.addLayout(grid)
        self.speed = label("", "muted")
        box.addWidget(self.speed)
        return panel

    def _build_right(self) -> QTabWidget:
        self.tabs = QTabWidget()
        self.tabs.setMinimumWidth(RIGHT_WIDTH[0])
        self.tabs.setMaximumWidth(RIGHT_WIDTH[1])
        speech = QWidget()
        box = QVBoxLayout(speech)
        self.summary_title, self.summary_text = label("SUMMARY", "heading"), label("", "speech", wrap=True)
        self.recent = label("", wrap=True)
        for widget in (self.summary_title, self.summary_text, label("SPOKEN RECENTLY", "heading"), self.recent):
            box.addWidget(widget)
        box.addStretch()
        self.results = ResultsView()
        for page, name in ((speech, "Speech"), (self.results, "Analysis")):
            area = QScrollArea(widgetResizable=True)
            area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            area.setWidget(page)
            self.tabs.addTab(area, name)
        self.tabs.currentChanged.connect(self._tab_changed)
        return self.tabs

    # --- the sizes of the panels ---
    @staticmethod
    def _layout_file() -> QSettings:
        return QSettings(os.path.join(config.LOG_DIR, "app_layout.ini"), QSettings.Format.IniFormat)

    def showEvent(self, event) -> None:
        """Set the sizes of last time, once the page has its real size."""
        super().showEvent(event)
        if self._sizes_set:
            return
        self._sizes_set = True
        file, sizes = self._layout_file(), []
        for name, first in SIZES_AT_FIRST.items():
            try:
                sizes.append(int(file.value(name, first)))
            except (TypeError, ValueError):  # a damaged file
                sizes.append(first)
        left, right, speech = sizes
        self.panels.setSizes([left, max(1, self.panels.width() - left - right), right])
        self.rows.setSizes([max(1, self.panels.height() - speech - self.rows.handleWidth()), speech])

    def save_sizes(self) -> None:
        """Remember the sizes for next time."""
        if self._sizes_set:
            file, (left, _, right) = self._layout_file(), self.panels.sizes()
            for name, size in (("left", left), ("right", right), ("speech", self.rows.sizes()[1])):
                file.setValue(name, size)

    # --- one session ---
    def begin(self, screen: QtScreen, route_mode: str, voice_on: bool, centre_m: float,
              sides: tuple[str, ...] = ()) -> None:
        """Show a new session that is starting."""
        self._screen, self._shown, self._stopping, self._phone = screen, 0, False, None
        self._route_mode, self._voice_on = route_mode, voice_on
        screen.phone_ready.connect(self._phone_ready)
        self.centre_box.setVisible(config.PATH_HALF_WIDTH_M is not None)  # None = fixed zones, chosen in config.py
        self._show_centre(centre_m)
        self.picture.clear()
        self.picture.setText("Starting the camera and the detector...")
        self.speech.setText("Nothing yet")
        self.speech_title.setText("LATEST MESSAGE")
        self.cooldowns.clear()
        self.recent.clear()
        self.speed.clear()
        self.results.show_note("Loading...")
        self.route_box.setVisible(route_mode != "none")
        self.reset.setVisible(route_mode != "none")
        for side, widget in self.choose.items():
            widget.setVisible(side in sides)
            if len(sides) < 3:
                widget.setStyleSheet("")
                set_icon(widget, "up" if side == "centre" else side)
            else:  # three buttons fit beside each other only without the arrows
                widget.setStyleSheet("padding: 9px 2px;")
                widget.setIcon(QIcon())
        for widget in (self.saving_state, self.summary_title, self.summary_text):
            widget.setVisible(False)
        for text in (self.camera_state, self.voice_state, self.hint, self.markers, *self.steps):
            text.clear()
        self._enable(False)
        self.phone.setEnabled(False)
        self._tab_changed()
        self._timer.start()

    def end(self) -> None:
        """Stop showing, after the guidance has ended."""
        self.save_sizes()
        self._timer.stop()
        self._screen = None
        if self._phone_dialog is not None:
            self._phone_dialog.close()

    def show_stopping(self) -> None:
        """Say that the results are being saved."""
        self._stopping = True
        self._enable(False)
        self.stop_button.setEnabled(False)
        self.picture.setText("Stopping and saving the results...")

    def _enable(self, on: bool) -> None:
        for widget in (self.repeat, self.summary, self.mute, self.reset):
            widget.setEnabled(on)
        self.stop_button.setEnabled(True)
        for widget in (self.confirm, *self.choose.values()):
            widget.setEnabled(False)

    # --- buttons ---
    def _press(self, letter: str) -> None:
        if self._screen is not None:
            self._screen.press(letter)

    def _ask(self, question: str) -> bool:
        answer = QMessageBox.question(self, "GuideSync", question)
        return answer == QMessageBox.StandardButton.Yes

    def _ask_reset(self) -> None:
        if self._ask("Start the route again from the entrance?"):
            self._press("x")

    def _ask_stop(self) -> None:
        if self._ask("Stop the guidance? The wearer will hear nothing more."):
            self.stop.emit()

    def toggle_analysis(self) -> None:
        self.tabs.setCurrentIndex(1 - self.tabs.currentIndex())

    def _tab_changed(self, _index: int = 0) -> None:
        if self._screen is not None:
            self._screen.want_analysis = self.tabs.currentIndex() == 1

    def _phone_ready(self, picture: np.ndarray, address: str) -> None:
        self._phone = picture, address
        self.phone.setEnabled(True)
        self.show_phone()

    def show_phone(self) -> None:
        if self._phone is not None:
            if self._phone_dialog is not None:
                self._phone_dialog.close()
            self._phone_dialog = PhoneDialog(self, *self._phone)
            self._phone_dialog.show()

    # --- the newest view ---
    def refresh(self) -> None:
        """Show the newest view, if there is a new one."""
        view = self._screen.latest if self._screen is not None else None
        if view is None or view.number == self._shown or self._stopping:
            return
        if not self._shown:
            self._enable(True)
        self._shown = view.number
        self._show_picture(view)
        self._show_state(view.state)
        self._show_speech(view)
        if self.tabs.currentIndex() == 1:
            if view.state["analysis"]:
                self.results.show_results(*view.state["analysis"])
            elif view.state["not_saved"]:
                self.results.show_note("The session database is not working.")

    def _show_picture(self, view: View) -> None:
        ratio = self.devicePixelRatioF()
        width, height = round(self.picture.width() * ratio), round(self.picture.height() * ratio)
        if min(width, height) >= 50:
            picture = dashboard.draw_picture(view.image, view.detections, width, height,
                                             camera_status=view.state["camera_status"], distance=view.state["distance"])
            self.picture.setPixmap(to_pixmap(picture, ratio))

    def _show_state(self, state: dict) -> None:
        muted, checkpoint = state["muted"], state["checkpoint"]
        camera_ok = state["camera_status"] == "ok"
        self.camera_state.setText("●  Camera OK" if camera_ok else f"●  Camera {state['camera_status']}")
        set_colour(self.camera_state, ACCENT if camera_ok else ERROR)
        voice, colour = (("Voice off, text only", WARNING) if not self._voice_on else
                         ("Voice not working", ERROR) if state["voice_failed"] else
                         ("Voice muted", WARNING) if muted else ("Voice on", ACCENT))
        self.voice_state.setText(f"●  {voice}")
        set_colour(self.voice_state, colour)
        mute = "Unmute  (M)" if muted else "Mute  (M)"
        if self.mute.text() != mute:
            self.mute.setText(mute)
            set_look(self.mute, "warning" if muted else "")  # orange, so that muted is not forgotten
            set_icon(self.mute, "unmute" if muted else "mute")
        self.saving_state.setVisible(state["not_saved"])
        speed = f"{state['fps']:.0f} FPS     {state['latency_ms']:.0f} ms"
        if checkpoint and checkpoint.get("distance_m"):
            speed += f"     Marker {checkpoint['distance_m']:.1f} m"
        self.speed.setText(speed)
        if self._route_mode == "none":
            return
        progress = state["progress"]
        self.route_title.setText(f"ROUTE   {sum(s == 'done' for _, s in progress)} of {len(progress)} done")
        shown = dashboard.visible_steps(progress)
        for i, step in enumerate(self.steps):
            step.setVisible(i < len(shown))
            if i < len(shown):
                name, stage = shown[i]
                sign, colour = STEP_SIGNS[stage]
                step.setText(f"{sign}  {name}")
                set_colour(step, TEXT if stage == "current" else colour)
        words, (blue, green, red) = dashboard.route_hint(checkpoint, muted)
        self.hint.setText(words)
        set_colour(self.hint, f"#{red:02X}{green:02X}{blue:02X}")
        self.markers.setText(dashboard.marker_ids(checkpoint))
        usable = dashboard.usable_status(checkpoint, muted) if camera_ok else ""
        self.confirm.setEnabled(usable == "expected_visible")
        for side, widget in self.choose.items():
            widget.setEnabled(usable == "choice_visible" and side in dashboard.choices(checkpoint))

    def _show_speech(self, view: View) -> None:
        state = view.state
        self.speech.setText(state["message"] or "Nothing yet")
        self.speech_title.setText("SPEAKING NOW" if state["speaking"] else "LATEST MESSAGE")
        set_colour(self.speech_title, ACCENT if state["speaking"] else MUTED)
        self.cooldowns.setText("     ".join(f"{name.capitalize()} {seconds} s" for name, seconds in state["cooldowns"]))
        set_colour(self.cooldowns, WARNING)
        summary = state["summary"]
        for widget in (self.summary_title, self.summary_text):
            widget.setVisible(summary is not None)
        if summary is not None:
            self.summary_text.setText(summary[0].replace(". ", ".\n"))
        self.recent.setText("\n\n".join(f"{at}   {text}" for at, text in view.recent) or "Nothing yet")
