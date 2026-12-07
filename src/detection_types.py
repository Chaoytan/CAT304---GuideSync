"""The Detection record shared between modules.

Kept in its own small file (no torch, no OpenCV) so that teammates can use
the record and the fake detector without installing the YOLO packages.
Change these fields only after agreeing with the team.
"""

from dataclasses import dataclass

ZONES = ("left", "centre", "right")


@dataclass
class Detection:
    """One detected object, in the format agreed for the message manager."""

    frame_id: int
    timestamp: float  # time.monotonic() when the frame was captured
    class_name: str  # one of the five classes
    confidence: float
    box_xyxy: tuple  # pixels, in the frame given to the detector
    zone: str  # "left", "centre" or "right"
