"""Runs the guidance of main.py in its own thread, so it never waits for the window."""
from __future__ import annotations

import json
import os
import queue
import threading
import traceback
from dataclasses import asdict, dataclass, fields
from typing import Any, NamedTuple, Optional

from PySide6.QtCore import QObject, Signal

from src import config

NO_KEY = 255
CENTRE_M = (0.4, 1.6)  # smallest and largest width of "centre" that can be chosen


@dataclass
class Options:
    """What the operator chooses before the start."""

    route: str = "lounge"
    camera: int = config.DEFAULT_CAMERA_INDEX
    source: str = ""  # a video file or stream address; empty = the camera
    tester: str = ""
    phone: bool = True
    distance: bool = False
    voice: bool = True
    marker_cm: float = config.MARKER_SIZE_M * 100
    speech_rate: int = config.SPEECH_RATE
    cooldown_s: float = config.REPEAT_COOLDOWN_S  # the same message is not said again for this long
    centre_m: float = 2 * (config.PATH_HALF_WIDTH_M or 0.35)  # width of "centre", the walking path
    confirm_m: float = config.MARKER_CONFIRM_MAX_M
    auto_confirm: bool = config.AUTO_CONFIRM_S is not None

    def arguments(self) -> list[str]:
        """Return the same choices as command line options of main.py."""
        chosen = [f"--route={self.route}", f"--marker-cm={self.marker_cm}", f"--tester={self.tester}"]
        chosen += [f"--source={self.source}"] if self.source else []
        return chosen + [name for name, on in (("--phone", self.phone), ("--distance", self.distance),
                                               ("--no-voice", not self.voice)) if on]

    def apply(self) -> None:
        """Put the choices that main.py has no option for into the settings of this program run."""
        os.environ[config.CAMERA_INDEX_ENV] = str(self.camera)
        config.SPEECH_RATE = self.speech_rate
        config.REPEAT_COOLDOWN_S = self.cooldown_s
        config.MARKER_CONFIRM_MAX_M = self.confirm_m
        if config.PATH_HALF_WIDTH_M is not None:  # None = the fixed zones were chosen in config.py
            config.PATH_HALF_WIDTH_M = self.centre_m / 2
        config.AUTO_CONFIRM_S = _AUTO_CONFIRM_S if self.auto_confirm else None

    @staticmethod
    def path() -> str:
        return os.path.join(config.LOG_DIR, "app_settings.json")

    def save(self) -> None:
        """Remember the choices for next time, without the tester and the source (it can contain a password)."""
        try:
            os.makedirs(config.LOG_DIR, exist_ok=True)
            with open(self.path(), "w", encoding="utf-8") as file:
                json.dump({k: v for k, v in asdict(self).items() if k not in ("tester", "source")}, file, indent=2)
        except OSError as exc:
            print(f"Choices not saved: {exc}")

    @classmethod
    def load(cls) -> "Options":
        """Return the last choices; anything missing or damaged gets its default."""
        options = cls()
        try:
            with open(cls.path(), encoding="utf-8") as file:
                saved = json.load(file)
            for field in fields(cls):
                value, default = saved.get(field.name), getattr(options, field.name)
                if type(value) is type(default) or (type(value) is int and type(default) is float):
                    setattr(options, field.name, value)
        except (OSError, ValueError, AttributeError):
            pass
        return options


_AUTO_CONFIRM_S = config.AUTO_CONFIRM_S or 1.0


class View(NamedTuple):
    """The newest frame with everything the live page shows."""

    number: int
    image: Any
    detections: list
    state: dict
    recent: list[tuple[str, str]]


class QtScreen(QObject):
    """A screen for main.run(): keeps only the newest view, and hands over the button presses."""

    opened = Signal()
    phone_ready = Signal(object, str)  # QR picture, address

    def __init__(self) -> None:
        super().__init__()
        self.latest: Optional[View] = None
        self.want_analysis = False
        self.want_centre_m: Optional[float] = None  # a new width of "centre", until it is used
        self._keys: queue.SimpleQueue[str] = queue.SimpleQueue()
        self._number = 0

    def press(self, letter: str) -> None:
        """Queue a button press, as the key of main.py that does the same."""
        self._keys.put(letter)

    # --- called by main.run() in the guidance thread ---
    def open(self) -> None:
        self.opened.emit()

    def show_phone(self, phone) -> None:
        self.phone_ready.emit(phone.qr_picture(), phone.url)

    def show(self, frame, accepted, voice, session, state: dict) -> int:
        if session.analysis_open != self.want_analysis:
            session.toggle_analysis()
        width, self.want_centre_m = self.want_centre_m, None
        if width is not None:
            config.PATH_HALF_WIDTH_M = width / 2  # here, so that it never changes in the middle of a frame
            session.event(f"centre_width {width:.1f}")
        self._number += 1
        self.latest = View(self._number, frame.image, list(accepted), state, voice.manager.recent_speech())
        return self.poll()

    def poll(self) -> int:
        try:
            return ord(self._keys.get_nowait())
        except queue.Empty:
            return NO_KEY

    def close(self) -> None:
        self.latest = None


class GuidanceRun(QObject):
    """One guidance session in a background thread."""

    finished = Signal(int, str)  # session number (0 = none), error text (empty = fine)

    def __init__(self, options: Options) -> None:
        super().__init__()
        self.screen = QtScreen()
        self._options = options
        self._thread = threading.Thread(target=self._run, name="guidance", daemon=True)

    def start(self) -> None:
        self._options.apply()
        self._thread.start()

    def stop(self) -> None:
        """Ask the guidance to end; `finished` follows when everything is saved."""
        self.screen.press("q")

    def wait(self, seconds: float) -> bool:
        """Wait for the end; return False if it takes longer."""
        self._thread.join(seconds)
        return not self._thread.is_alive()

    def _run(self) -> None:
        session, error = 0, ""
        try:
            import main  # here, because loading the detector takes seconds and the window must not wait

            session = main.run(main.parse_args(self._options.arguments()), self.screen)
        except SystemExit:
            error = "These settings are not possible. See the console for the reason."
        except Exception as exc:  # noqa: BLE001 - whatever went wrong, the operator must see it
            traceback.print_exc()
            error = str(exc) or type(exc).__name__
        self.finished.emit(session, error)
