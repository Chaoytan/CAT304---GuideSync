"""Operator overlay for GuideSync (debug view for the team, not for the wearer).

Draws directly on the given frame: zone lines, detection boxes with
class, confidence and zone, and a status bar with FPS, camera status and
the last spoken message. The wearer never sees this; they only hear speech.

Turn the overlay off when measuring delay or FPS, because drawing takes time.
"""

from typing import List, Optional

import cv2
import numpy as np

from . import config
from .detection_types import Detection
from .zones import zone_lines

GREEN = (0, 255, 0)  # accepted by the persistence filter
GREY = (160, 160, 160)  # above threshold, but not yet persistent
CYAN = (255, 255, 0)  # zone lines
RED = (0, 0, 255)  # camera lost
WHITE = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_zone_lines(image: np.ndarray) -> None:
    """Draw where the centre zone starts and ends, for objects 1 m and 3 m away."""
    h, w = image.shape[:2]
    for fraction in (f for _, borders in zone_lines() for f in borders):
        x = int(w * fraction)
        cv2.line(image, (x, 0), (x, h), CYAN, 1)


def draw_boxes(
    image: np.ndarray,
    detections: List[Detection],
    accepted: Optional[List[Detection]] = None,
) -> None:
    """Draw zone lines and boxes. Boxes not in `accepted` are drawn grey.

    If `accepted` is None, every box is drawn green.
    """
    draw_zone_lines(image)
    for d in detections:
        colour = GREEN if accepted is None or d in accepted else GREY
        x1, y1, x2, y2 = (int(v) for v in d.box_xyxy)
        cv2.rectangle(image, (x1, y1), (x2, y2), colour, 2)
        label = f"{d.class_name} {d.confidence:.2f} {d.zone}"
        cv2.putText(image, label, (x1, max(15, y1 - 5)), FONT, 0.5, colour, 1)


def draw_status_bar(
    image: np.ndarray,
    fps: float,
    camera_status: str,
    last_message: str = "",
) -> None:
    """Draw a dark bar at the top with FPS, camera status and the last message."""
    w = image.shape[1]
    cv2.rectangle(image, (0, 0), (w, 22), (0, 0, 0), -1)
    status_colour = GREEN if camera_status == "ok" else RED
    cv2.putText(image, f"FPS {fps:4.1f}", (5, 16), FONT, 0.5, WHITE, 1)
    cv2.putText(image, f"camera {camera_status}", (90, 16), FONT, 0.5, status_colour, 1)
    message = last_message or "(no message yet)"
    cv2.putText(image, f"last: {message}"[:60], (230, 16), FONT, 0.5, WHITE, 1)


def draw_overlay(
    image: np.ndarray,
    detections: List[Detection],
    accepted: List[Detection],
    fps: float,
    camera_status: str,
    last_message: str = "",
) -> None:
    """Draw the full operator overlay: zones, boxes and the status bar."""
    draw_boxes(image, detections, accepted)
    draw_status_bar(image, fps, camera_status, last_message)
