"""Shared settings for GuideSync.

Every tunable value lives here so that each run can record exactly which
settings it used (see `snapshot()`). Change values here, not in the module
files. Ask the team before changing a default.

Values marked PROVISIONAL are starting points only. They must be tuned on
the development images, and fixed before the held-out test set is used.
"""

import os
from typing import Dict, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------- Camera (capture.py) ----------
CAMERA_INDEX_ENV = "CAM_INDEX"  # camera index is read from this environment variable
CAMERA_WIDTH = 1920
CAMERA_HEIGHT = 1080
CAMERA_FPS = 30
CAMERA_LOSS_TIMEOUT_S = 1.0  # no new frame for this long -> status "lost"
CAMERA_REOPEN_INTERVAL_S = 1.0  # wait between reconnect attempts

# ---------- Detection (detection.py) ----------
WEIGHTS_PATH = os.path.join(PROJECT_ROOT, "yolo11n.pt")  # pretrained, not fine-tuned
INPUT_WIDTH = 640  # camera frame is shrunk to this width before YOLO
DEVICE = "auto"  # "auto" = first NVIDIA GPU if available, else CPU; or "cpu" / "0"

TARGET_CLASSES: Tuple[str, ...] = ("person", "chair", "backpack", "bottle", "dining table")

# PROVISIONAL: minimum confidence for a detection to count, per class.
CLASS_CONFIDENCE: Dict[str, float] = {
    "person": 0.40,
    "chair": 0.40,
    "backpack": 0.40,
    "bottle": 0.40,
    "dining table": 0.40,
}

# ---------- Persistence filter (detection.py) ----------
# PROVISIONAL: a class is accepted only if it was detected in at least
# PERSIST_MIN_FRAMES of the last PERSIST_WINDOW_FRAMES processed frames.
PERSIST_MIN_FRAMES = 3
PERSIST_WINDOW_FRAMES = 5

# ---------- Zones (detection.py) ----------
# Fractions of the frame width where "left" ends and "right" begins.
# The box centre decides the zone. Default: equal thirds.
ZONE_LEFT_END = 1 / 3
ZONE_RIGHT_START = 2 / 3


def snapshot() -> Dict[str, object]:
    """Return all settings as a dictionary, to save with each run's results."""
    return {
        name: value
        for name, value in globals().items()
        if name.isupper() and name != "PROJECT_ROOT"
    }
