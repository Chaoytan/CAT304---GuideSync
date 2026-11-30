"""Shared settings for GuideSync.

Every tunable value lives here so that each run can record exactly which
settings it used (see `snapshot()`). Change values here, not in the module
files. Ask the team before changing a default.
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
WEIGHTS_PATH = os.path.join(PROJECT_ROOT, "yolo11n.pt")  # pretrained YOLO11n, not fine-tuned
INPUT_WIDTH = 640  # camera frame is shrunk to this width before YOLO
DEVICE = "auto"  # "auto" = first NVIDIA GPU if available, else CPU; or "cpu" / "0"

TARGET_CLASSES: Tuple[str, ...] = ("person", "chair", "backpack", "bottle", "dining table")

# Minimum confidence for a detection to count, per class. Chosen on the
# development set (227 images: 99 home room + 128 corridor) with
# scripts/tune_thresholds.py: each class lowered as far as precision stayed
# near 0.80. Backpack is the exception (dev precision 0.73): no threshold
# gives useful recall at 0.80. Fixed before the held-out test run.
CLASS_CONFIDENCE: Dict[str, float] = {
    "person": 0.25,  # dev precision 0.90 (69/77), recall 0.90 (69/77)
    "chair": 0.40,  # dev precision 0.83 (38/46), recall 0.37 (38/102)
    "backpack": 0.10,  # dev precision 0.73 (47/64), recall 0.28 (47/165)
    "bottle": 0.15,  # dev precision 0.93 (90/97), recall 0.59 (90/153)
    "dining table": 0.10,  # dev precision 0.93 (37/40), recall 0.38 (37/97)
}

# ---------- Persistence filter (detection.py) ----------
# A class is accepted only if it was detected in at least
# PERSIST_MIN_FRAMES of the last PERSIST_WINDOW_FRAMES processed frames.
PERSIST_MIN_FRAMES = 3
PERSIST_WINDOW_FRAMES = 5

# ---------- Zones (detection.py) ----------
# Fractions of the frame width where "left" ends and "right" begins.
# The box centre decides the zone. Default: equal thirds.
ZONE_LEFT_END = 1 / 3
ZONE_RIGHT_START = 2 / 3

# ---------- Rule-based class priority (obstacle_analyzer.py & TTS) ----------
CLASS_PRIORITY: Dict[str, str] = {
    "person": "high",
    "chair": "medium",
    "dining table": "medium",
    "backpack": "low",
    "bottle": "low",
}
TTS_LABEL_PRIORITIES: Dict[str, str] = {
    "person": "HIGH",
    "chair": "NORMAL",
    "dining table": "NORMAL",
    "backpack": "LOW",
    "bottle": "LOW",
}

# ---------- Voice, App & Logging ----------
SPEECH_RATE = int(os.environ.get("SPEECH_RATE", "160"))
SPEECH_VOICE = os.environ.get("SPEECH_VOICE", "zira")
MIN_GAP_BETWEEN_SPEECH_S = 1.0
TTS_OBJECT_TTL_S = 2.0
REPEAT_COOLDOWN_S = 5.0
LOG_DIR = "logs"

# Used by ui/dashboard.py zone guide lines
LEFT_BOUNDARY = ZONE_LEFT_END
RIGHT_BOUNDARY = ZONE_RIGHT_START


def snapshot() -> Dict[str, object]:
    """Return all settings as a dictionary, to save with each run's results."""
    return {
        name: value
        for name, value in globals().items()
        if name.isupper() and name != "PROJECT_ROOT"
    }
