"""Camera capture for GuideSync (Object Detection module).

Opens the USB camera with the MSMF backend and MJPG, reads frames in a
background thread, and keeps only the most recent frame. A slow consumer
(for example the YOLO detector) therefore always gets the newest frame and
never builds up a backlog of old frames.

The camera status is "ok", "lost" or "stopped". The camera counts as lost
when reads fail or when no new frame has arrived for `loss_timeout_s`
seconds. While lost, the reader thread tries to reopen the camera.
"""

import os

# Must be set before cv2 is imported, otherwise opening MSMF is very slow.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import sys
import threading
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from . import config


@dataclass
class Frame:
    """One captured frame with its id and capture time."""

    frame_id: int
    timestamp: float  # time.monotonic() when the frame was read
    image: np.ndarray  # BGR image, as given by OpenCV


def camera_index_from_env(var_name: str = config.CAMERA_INDEX_ENV) -> int:
    """Read the camera index from an environment variable, or use the default.

    Raises a clear error if the variable is set but is not a whole number.
    """
    value = os.environ.get(var_name)
    if not value:
        return config.DEFAULT_CAMERA_INDEX
    try:
        return int(value)
    except ValueError as exc:
        raise RuntimeError(f"{var_name} must be a whole number, got {value!r}") from exc


class Camera:
    """Background camera reader that keeps only the latest frame."""

    def __init__(
        self,
        index: int,
        width: int = config.CAMERA_WIDTH,
        height: int = config.CAMERA_HEIGHT,
        fps: int = config.CAMERA_FPS,
        loss_timeout_s: float = config.CAMERA_LOSS_TIMEOUT_S,
        reopen_interval_s: float = config.CAMERA_REOPEN_INTERVAL_S,
    ) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.fps = fps
        self.loss_timeout_s = loss_timeout_s
        self.reopen_interval_s = reopen_interval_s

        self._cap: Optional[cv2.VideoCapture] = None
        self._size: Optional[tuple[int, int]] = None  # what the camera gave when first opened
        self._lock = threading.Lock()
        self._latest: Optional[Frame] = None
        self._next_id = 0
        self._last_frame_time = 0.0
        self._read_failed = False
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.last_open_error = ""  # why the last open attempt failed, for messages

    # ---------- opening ----------

    def _backend(self) -> int:
        """MSMF on Windows (DSHOW ignores MJPG), any backend elsewhere."""
        return cv2.CAP_MSMF if sys.platform.startswith("win") else cv2.CAP_ANY

    def _open(self) -> bool:
        """Open the camera and request MJPG, size and frame rate.

        The first time, any size is accepted: a camera without the requested
        size gives its nearest one (many built-in webcams give 1280x720).
        A reopened camera must give the same size as before, else this returns
        False. Windows renumbers cameras when one is unplugged, so the same
        index can point at another camera. The size check stops us from
        silently switching to it when the sizes differ.
        It is a practical safeguard, not a true device identity check.
        """
        cap = cv2.VideoCapture(self.index, self._backend())
        if not cap.isOpened():
            cap.release()
            return False
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # set first
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        got_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        got_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if self._size not in (None, (got_w, got_h)):
            self.last_open_error = (
                f"camera {self.index} gave {got_w}x{got_h}, "
                f"expected {self._size[0]}x{self._size[1]} (wrong camera?)"
            )
            cap.release()
            return False
        self._size = (got_w, got_h)
        self._cap = cap
        return True

    def accepted_settings(self) -> dict:
        """Return the width, height and FPS the camera actually accepted."""
        if self._cap is None:
            return {}
        return {
            "width": int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": self._cap.get(cv2.CAP_PROP_FPS),
        }

    # ---------- start / stop ----------

    def start(self) -> None:
        """Open the camera and start the reader thread.

        Raises RuntimeError if the camera cannot be opened at all.
        """
        if self._running:
            return
        self.last_open_error = "camera did not open"
        self._size = None
        if not self._open():
            raise RuntimeError(
                f"Could not open camera index {self.index}: {self.last_open_error}. "
                f"Find the index with scripts/camera/find_cam.py, then set it, for example:  "
                f"$env:{config.CAMERA_INDEX_ENV} = \"0\"  (PowerShell)"
            )
        self._last_frame_time = time.monotonic()
        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the reader thread and release the camera. Safe to call twice."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "Camera":
        self.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()

    # ---------- reading ----------

    def _reader_loop(self) -> None:
        """Read frames as fast as the camera gives them; keep only the newest."""
        while self._running:
            if self._cap is None:
                self._try_reopen()
                continue
            ok, image = self._cap.read()
            if not ok or image is None:
                self._read_failed = True
                self._cap.release()
                self._cap = None
                continue
            with self._lock:
                self._latest = Frame(self._next_id, time.monotonic(), image)
                self._next_id += 1
                self._last_frame_time = self._latest.timestamp
                self._read_failed = False

    def _try_reopen(self) -> None:
        """Wait a little, then try to open the camera again."""
        time.sleep(self.reopen_interval_s)
        if self._running:
            self._open()

    def get_latest(self) -> Optional[Frame]:
        """Return the newest frame, or None if no frame has arrived yet.

        The same frame may be returned twice if the caller is faster than the
        camera; compare `frame_id` to skip repeats.
        """
        with self._lock:
            return self._latest

    @property
    def status(self) -> str:
        """Return "ok", "lost" or "stopped"."""
        if not self._running:
            return "stopped"
        with self._lock:
            age = time.monotonic() - self._last_frame_time
            failed = self._read_failed
        if failed or age > self.loss_timeout_s:
            return "lost"
        return "ok"
