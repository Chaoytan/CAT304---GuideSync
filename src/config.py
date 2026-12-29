"""Shared settings for GuideSync.

Every tunable value lives here so that each run can record exactly which
settings it used (see `snapshot()`). Change values here, not in the module
files. Ask the team before changing a default.
"""

import os
from typing import Dict, Optional, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------- Camera (capture.py) ----------
CAMERA_INDEX_ENV = "CAM_INDEX"  # environment variable that overrides the default camera index
DEFAULT_CAMERA_INDEX = 1  # the USB camera; 0 is usually the built-in webcam
CAMERA_WIDTH = 1920
CAMERA_HEIGHT = 1080
CAMERA_FPS = 30
CAMERA_LOSS_TIMEOUT_S = 1.0  # no new frame for this long -> status "lost"
CAMERA_REOPEN_INTERVAL_S = 1.0  # wait between reconnect attempts

# ---------- Detection (detection.py) ----------
# Pretrained YOLO11n (COCO). Kept for the baseline and as the starting point
# for fine-tuning (scripts/detection/train.py).
PRETRAINED_WEIGHTS_PATH = os.path.join(PROJECT_ROOT, "yolo11n.pt")
# Model used by the system: YOLO11n fine-tuned on our labelled corridor
# images (approved by the supervisor, 1 Dec 2026). Run runs/finetune_v1:
# 672 train / 128 val images, best epoch 4 of 24, trained 7 Dec 2026.
WEIGHTS_PATH = os.path.join(PROJECT_ROOT, "models", "yolo11n_guidesync_v1.pt")
INPUT_WIDTH = 640  # camera frame is shrunk to this width before YOLO
DEVICE = "auto"  # "auto" = first NVIDIA GPU if available, else CPU; or "cpu" / "0"

TARGET_CLASSES: Tuple[str, ...] = ("person", "chair", "backpack", "bottle", "dining table")

# Minimum confidence for a detection to count, per class, for the FINE-TUNED
# model. Chosen on the 128 validation images (corridor dev, 27 Nov; never
# trained on) with scripts/detection/tune_thresholds.py: highest recall with precision
# at least 0.80; among equal results, the higher threshold. Only 14 tables in
# validation, so the table value is rough. Fixed before the test run.
CLASS_CONFIDENCE: Dict[str, float] = {
    "person": 0.10,  # val precision 0.95 (36/38), recall 0.92 (36/39)
    "chair": 0.25,  # val precision 1.00 (22/22), recall 0.81 (22/27)
    "backpack": 0.20,  # val precision 0.90 (94/105), recall 0.90 (94/105)
    "bottle": 0.35,  # val precision 0.81 (55/68), recall 0.62 (55/89)
    "dining table": 0.40,  # val precision 0.82 (14/17), recall 1.00 (14/14)
}

# Thresholds of the PRETRAINED baseline (tested once on 1 Dec 2026: test
# precision 0.77, recall 0.51). Chosen on the development set (227 images)
# with scripts/detection/tune_thresholds.py: each class lowered as far as precision
# stayed near 0.80. Kept so the baseline can be reproduced.
PRETRAINED_CLASS_CONFIDENCE: Dict[str, float] = {
    "person": 0.25,  # dev precision 0.90 (69/77), recall 0.90 (69/77)
    "chair": 0.40,  # dev precision 0.83 (38/46), recall 0.37 (38/102)
    "backpack": 0.10,  # dev precision 0.73 (47/64), recall 0.28 (47/165)
    "bottle": 0.15,  # dev precision 0.93 (90/97), recall 0.59 (90/153)
    "dining table": 0.10,  # dev precision 0.93 (37/40), recall 0.38 (37/97)
}

# ---------- Near-objects analysis (evaluate.py --near) ----------
# Supplementary result approved by the supervisor (1 Dec 2026): objects
# "within about 3 m", decided by labelled box height. Each value is the
# smallest box height (pixels, in the 640-wide frame YOLO sees) of that
# class placed 3 m from the camera, from the 3 m reference photos
# (scripts/detection/measure_near.py). None = not measured yet. Fix before the test run.
# Measured 1 Dec 2026 in the corridor: 75 sharp reference photos (13 blurred
# removed), one object per photo, about 3 m from the camera. Fixed before the
# held-out test run.
NEAR_MIN_BOX_HEIGHT: Dict[str, Optional[float]] = {
    "person": 151.3,  # 17 boxes, 151.3 to 193.3 px
    "chair": 112.3,  # 15 boxes, 112.3 to 116.7 px
    "backpack": 26.0,  # 25 boxes, 26.0 to 56.7 px (lying flat vs upright)
    "bottle": 30.0,  # 11 boxes, 30.0 to 38.3 px
    "dining table": 88.7,  # 6 boxes, 88.7 to 92.0 px
}

# ---------- Persistence filter (detection.py) ----------
# A class is accepted only if it was detected in at least
# PERSIST_MIN_FRAMES of the last PERSIST_WINDOW_FRAMES processed frames.
PERSIST_MIN_FRAMES = 3
PERSIST_WINDOW_FRAMES = 5

# ---------- Zones (zones.py) ----------
# "centre" is this far to each side of straight ahead: the walking path. An object
# further to the side is "left" or "right". Chosen with a simulation of a corridor 1.4 to
# 2.1 m wide and a camera on glasses at 1.6 m; not checked on real photos yet.
# None = use only the fixed zones below, as before.
PATH_HALF_WIDTH_M: Optional[float] = 0.35
# Fixed zones, used when the distance of an object cannot be estimated:
# fractions of the frame width where "left" ends and "right" begins.
# The box centre decides the zone; a box that covers the whole centre zone is
# "centre", because it is in the way. The centre is 20% of the width: about
# 0.8 m wide at 2 m and 1.2 m at 3 m. With equal thirds it was 2.1 m wide at
# 3 m, the whole corridor: 77% of the 1875 objects detected in our
# development and training photos were "centre". Now it is 56%, with 22% on each side.
ZONE_LEFT_END = 0.4
ZONE_RIGHT_START = 0.6

# ---------- ArUco markers (navigation/direction_checkpoint.py) ----------
# A marker is ignored when the biggest one in view looks more than this many
# times bigger, because it is then much further away. All markers must be
# printed at the same size. Markers 20 and 30 at the lounge junction stay a
# pair as long as neither is more than 1.5 times as far away as the other.
MARKER_MAX_SIZE_RATIO = 1.5
# A checkpoint is confirmed, and a branch chosen, only this close to the marker.
# Otherwise "turn right here" could be said several metres before the junction.
# This is 2 m plus a margin: our 2 m tests are worked out as 1.98 to 2.04 m.
MARKER_CONFIRM_MAX_M = 2.1
# A checkpoint is confirmed by itself after its marker was in view this close for this
# long. None = only by hand (C on the keyboard, tap on the phone).
AUTO_CONFIRM_S: Optional[float] = 1.0
AUTO_CONFIRM_GAP_S = 0.5  # the marker may be missed this long, e.g. in a blurred frame
MARKER_SIZE_M = 0.15  # side of the printed black square; --marker-cm overrides it
# Focal length as a fraction of the picture width: 924 / 1920. Worked out from
# our 15 cm marker tests at 1080p: 139-141 px at 1 m, 68-70 px at 2 m, 45-47 px
# at 3 m, all with the marker in the centre. Not measured near the picture edge.
MARKER_FOCAL_RATIO = 924 / 1920
MAX_DISTANCE_M = 3.0  # furthest distance measured; beyond it no number is given
# Middle box size (pixels, 640-wide frame) that the fine-tuned model gives at
# 3 m, on the 75 reference photos of 1 Dec 2026 (7 to 22 boxes per class).
OBJECT_HEIGHT_AT_3_M: Dict[str, float] = {
    "person": 156.0,  # 148 to 195 px
    "chair": 115.0,  # 112 to 117 px
    "bottle": 31.6,  # 30 to 36 px
    "dining table": 91.2,  # 89 to 143 px
}
# A backpack is 28 to 31 px high lying down but 48 to 55 px upright; its box
# diagonal is about the same (20 of 22 boxes give 3 m, 0 of 22 by height).
OBJECT_DIAGONAL_AT_3_M: Dict[str, float] = {"backpack": 63.5}
# Used as well when the box is cut off by the picture edge.
OBJECT_WIDTH_AT_3_M: Dict[str, float] = {
    "person": 49.4,  # 30 to 74 px
    "chair": 73.6,  # 68 to 80 px
    "backpack": 41.5,  # 36 to 65 px
    "bottle": 14.1,  # 13 to 16 px
    "dining table": 78.4,  # 76 to 80 px
}

# ---------- Phone remote (phone_remote.py), used only with --phone ----------
PHONE_PORT = 8000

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
SPEECH_RATE = int(os.environ.get("SPEECH_RATE", "200"))
SPEECH_VOICE = os.environ.get("SPEECH_VOICE", "zira")
MIN_GAP_BETWEEN_SPEECH_S = 1.0
TTS_OBJECT_TTL_S = 2.0
REPEAT_COOLDOWN_S = 5.0
SUMMARY_POPUP_S = 8.0  # the summary pop-up stays this long after the summary was spoken
LOG_DIR = "logs"
SESSION_DB_NAME = "guidesync.db"  # SQLite results of every session, in LOG_DIR


def snapshot() -> Dict[str, object]:
    """Return all settings as a dictionary, to save with each run's results."""
    return {
        name: value
        for name, value in globals().items()
        if name.isupper() and name != "PROJECT_ROOT"
    }
