"""Object detection for GuideSync (Object Detection module).

Runs the pretrained Ultralytics YOLO11n model (no training or fine-tuning)
on a camera frame and returns `Detection` records for the five target
classes only. YOLO is the only machine-learning part of GuideSync; the zone
assignment below is simple rule-based geometry.

Steps for each frame:
1. Preprocess: shrink the 1920x1080 camera frame to INPUT_WIDTH pixels wide.
2. Run YOLO11n on the small frame, keeping only the five target classes.
3. Turn each box into a Detection with class name, confidence, box and zone.

The settings below are temporary defaults. They move to config.py in task 4
(zones and filtering), after the defaults are agreed.
"""

import os
import time
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np
from ultralytics import YOLO

from capture import Frame

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Temporary defaults (move to config.py in task 4).
WEIGHTS_PATH = os.path.join(PROJECT_ROOT, "yolo11n.pt")
TARGET_CLASSES = ("person", "chair", "backpack", "bottle", "dining table")
INPUT_WIDTH = 640  # width of the frame given to YOLO, in pixels
MIN_CONFIDENCE = 0.25  # Ultralytics default; per-class thresholds come in task 4
DEVICE = "cpu"  # "cpu" for now; "0" for the first NVIDIA GPU once CUDA torch is installed


@dataclass
class Detection:
    """One detected object, in the format agreed for the message manager."""

    frame_id: int
    timestamp: float  # time.monotonic() when the frame was captured
    class_name: str  # one of the five classes
    confidence: float
    box_xyxy: tuple  # pixels, in the frame given to the detector
    zone: str  # "left", "centre" or "right"


def resize_to_width(image: np.ndarray, width: int) -> np.ndarray:
    """Shrink an image to `width` pixels wide, keeping its aspect ratio."""
    h, w = image.shape[:2]
    if w == width:
        return image
    height = round(h * width / w)
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def zone_for_box(box_xyxy: tuple, frame_width: int) -> str:
    """Return "left", "centre" or "right" from the box centre (thirds of the width)."""
    x1, _, x2, _ = box_xyxy
    centre_x = (x1 + x2) / 2
    if centre_x < frame_width / 3:
        return "left"
    if centre_x < 2 * frame_width / 3:
        return "centre"
    return "right"


class Detector:
    """Pretrained YOLO11n detector limited to the five target classes."""

    def __init__(
        self,
        weights_path: str = WEIGHTS_PATH,
        input_width: int = INPUT_WIDTH,
        min_confidence: float = MIN_CONFIDENCE,
        device: str = DEVICE,
    ) -> None:
        self.model = YOLO(weights_path)
        self.input_width = input_width
        self.min_confidence = min_confidence
        self.device = device
        self.class_ids = self._target_class_ids()
        self.last_inference_s: Optional[float] = None  # time of the last YOLO call

    def _target_class_ids(self) -> List[int]:
        """Look up the model's ids for the five target class names.

        Raises an error if a name is missing, so a typo is caught at start-up.
        """
        name_to_id = {name: i for i, name in self.model.names.items()}
        missing = [n for n in TARGET_CLASSES if n not in name_to_id]
        if missing:
            raise ValueError(f"Model has no class named {missing}")
        return [name_to_id[n] for n in TARGET_CLASSES]

    def detect(self, frame: Frame) -> List[Detection]:
        """Run YOLO11n on one frame and return detections for the five classes."""
        small = resize_to_width(frame.image, self.input_width)
        start = time.perf_counter()
        result = self.model.predict(
            small,
            imgsz=self.input_width,
            conf=self.min_confidence,
            classes=self.class_ids,
            device=self.device,
            verbose=False,
        )[0]
        self.last_inference_s = time.perf_counter() - start
        return self._to_detections(result, frame, small.shape[1])

    def _to_detections(self, result, frame: Frame, frame_width: int) -> List[Detection]:
        """Convert an Ultralytics result into Detection records."""
        detections = []
        for box in result.boxes:
            class_name = self.model.names[int(box.cls)]
            if class_name not in TARGET_CLASSES:  # double check; YOLO already filters
                continue
            xyxy = tuple(round(float(v), 1) for v in box.xyxy[0])
            detections.append(
                Detection(
                    frame_id=frame.frame_id,
                    timestamp=frame.timestamp,
                    class_name=class_name,
                    confidence=round(float(box.conf), 3),
                    box_xyxy=xyxy,
                    zone=zone_for_box(xyxy, frame_width),
                )
            )
        return detections
