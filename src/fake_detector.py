"""Fake detector: plays a script of Detection records without a camera or YOLO.

Teammates can build and test the message manager, speech and health
monitor against this before the real camera pipeline is connected. It
needs only the Python standard library.

A scenario is a list of events. Each event says which class is "seen", in
which zone, from when to when (seconds after start), and how often it is
missed (to imitate flicker). An event with class_name "CAMERA_LOST" makes
the camera status "lost" for that time, with no detections.

The output is what the real pipeline gives *after* thresholds and the
persistence filter: one Tick per frame with frame id, timestamp, camera
status and the list of accepted detections.

Scenario JSON format (a list of objects):
    [
      {"class_name": "chair", "zone": "centre", "start_s": 0, "end_s": 5},
      {"class_name": "bottle", "zone": "right", "start_s": 2, "end_s": 8,
       "confidence": 0.55, "miss_rate": 0.3},
      {"class_name": "CAMERA_LOST", "start_s": 10, "end_s": 12}
    ]
"confidence" (default 0.8) and "miss_rate" (default 0, fraction of frames
where the object is not reported) are optional.
"""

import json
import random
import time
from dataclasses import dataclass, field
from typing import Iterator, List

from .detection_types import ZONES, Detection

CAMERA_LOST = "CAMERA_LOST"
FRAME_WIDTH = 640  # same as config.INPUT_WIDTH; boxes are in this frame
FRAME_HEIGHT = 360
VALID_CLASSES = ("person", "chair", "backpack", "bottle", "dining table")


@dataclass
class ScriptEvent:
    """One scripted object (or camera loss) between start_s and end_s."""

    class_name: str
    start_s: float
    end_s: float
    zone: str = "centre"
    confidence: float = 0.8
    miss_rate: float = 0.0

    def __post_init__(self) -> None:
        if self.class_name != CAMERA_LOST and self.class_name not in VALID_CLASSES:
            raise ValueError(f"Unknown class {self.class_name!r}")
        if self.zone not in ZONES:
            raise ValueError(f"Unknown zone {self.zone!r}")
        if not 0 <= self.start_s < self.end_s:
            raise ValueError(f"Need 0 <= start_s < end_s, got {self.start_s}, {self.end_s}")
        if not 0 <= self.miss_rate < 1:
            raise ValueError("miss_rate must be from 0 up to (not including) 1")

    def active_at(self, t: float) -> bool:
        """True if the event is running at t seconds after start."""
        return self.start_s <= t < self.end_s


@dataclass
class Tick:
    """What one processed frame gives the rest of the system."""

    frame_id: int
    timestamp: float  # time.monotonic() in real-time mode, seconds from 0 otherwise
    camera_status: str  # "ok" or "lost"
    detections: List[Detection] = field(default_factory=list)


# A built-in scenario that touches every case the message manager must handle.
DEMO_SCENARIO = [
    ScriptEvent("chair", 0.0, 6.0, zone="centre"),  # steady object
    ScriptEvent("person", 2.0, 9.0, zone="left", confidence=0.9),  # second object at once
    ScriptEvent("bottle", 4.0, 9.0, zone="right", confidence=0.5, miss_rate=0.3),  # flickers
    ScriptEvent("chair", 6.0, 9.0, zone="right"),  # same class moves zone
    ScriptEvent(CAMERA_LOST, 10.0, 12.0),  # camera unplugged for 2 s
    ScriptEvent("backpack", 13.0, 16.0, zone="left"),  # object after recovery
    # 16 s to 18 s: nothing in view (negative period)
]
DEMO_LENGTH_S = 18.0


def load_scenario(path: str) -> List[ScriptEvent]:
    """Read a scenario from a JSON file (format in the module docstring)."""
    with open(path, encoding="utf-8") as f:
        return [ScriptEvent(**item) for item in json.load(f)]


def box_for_zone(zone: str) -> tuple:
    """A fixed 100x150 box centred in the given zone of a 640x360 frame."""
    centre_x = {"left": 1, "centre": 3, "right": 5}[zone] * FRAME_WIDTH / 6
    return (centre_x - 50, 105.0, centre_x + 50, 255.0)


class FakeDetector:
    """Plays a scenario frame by frame, like the real capture + detector."""

    def __init__(
        self,
        scenario: List[ScriptEvent],
        length_s: float,
        fps: float = 30.0,
        seed: int = 0,
    ) -> None:
        self.scenario = scenario
        self.length_s = length_s
        self.fps = fps
        self._random = random.Random(seed)  # fixed seed: same flicker every run

    def tick_at(self, frame_id: int, t: float, timestamp: float) -> Tick:
        """Build the Tick for time t seconds after start."""
        active = [e for e in self.scenario if e.active_at(t)]
        if any(e.class_name == CAMERA_LOST for e in active):
            return Tick(frame_id, timestamp, "lost")
        detections = [
            Detection(frame_id, timestamp, e.class_name, e.confidence, box_for_zone(e.zone), e.zone)
            for e in active
            if self._random.random() >= e.miss_rate
        ]
        return Tick(frame_id, timestamp, "ok", detections)

    def run(self, realtime: bool = True) -> Iterator[Tick]:
        """Yield one Tick per frame.

        realtime=True waits between frames and uses time.monotonic()
        timestamps, like the real camera. realtime=False runs as fast as
        possible with timestamps counted from 0, for unit tests.
        """
        start = time.monotonic()
        for frame_id in range(int(self.length_s * self.fps)):
            t = frame_id / self.fps
            if realtime:
                delay = start + t - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                yield self.tick_at(frame_id, t, time.monotonic())
            else:
                yield self.tick_at(frame_id, t, t)
