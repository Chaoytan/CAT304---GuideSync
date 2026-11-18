"""Object detection for GuideSync (Object Detection module).

Runs the pretrained Ultralytics YOLO11n model (no training or fine-tuning)
on a camera frame and returns `Detection` records for the five target
classes only. YOLO is the only machine-learning part of GuideSync; the
thresholds, zones and persistence filter below are simple rule-based logic.

Steps for each frame:
1. Preprocess: shrink the 1920x1080 camera frame to INPUT_WIDTH pixels wide.
2. Run YOLO11n on the small frame, keeping only the five target classes.
3. Drop boxes below their class's confidence threshold (CLASS_CONFIDENCE).
4. Give each box a zone (left / centre / right) from its centre.
5. Optional, separate step: PersistenceFilter keeps only classes seen in
   N of the last M frames, which removes one-frame flicker.

All settings come from config.py.
"""

import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Set

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import config
from capture import Frame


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


def zone_for_box(
    box_xyxy: tuple,
    frame_width: int,
    left_end: float = config.ZONE_LEFT_END,
    right_start: float = config.ZONE_RIGHT_START,
) -> str:
    """Return "left", "centre" or "right" from the horizontal box centre.

    `left_end` and `right_start` are fractions of the frame width.
    """
    x1, _, x2, _ = box_xyxy
    centre = (x1 + x2) / 2 / frame_width
    if centre < left_end:
        return "left"
    if centre < right_start:
        return "centre"
    return "right"


def resolve_device(device: str) -> str:
    """Turn "auto" into "0" (first NVIDIA GPU) if CUDA works, else "cpu"."""
    if device != "auto":
        return device
    return "0" if torch.cuda.is_available() else "cpu"


class Detector:
    """Pretrained YOLO11n detector limited to the five target classes."""

    def __init__(
        self,
        weights_path: str = config.WEIGHTS_PATH,
        input_width: int = config.INPUT_WIDTH,
        device: str = config.DEVICE,
    ) -> None:
        self.model = YOLO(weights_path)
        self.input_width = input_width
        self.device = resolve_device(device)
        self.thresholds = dict(config.CLASS_CONFIDENCE)
        self.class_ids = self._target_class_ids()
        self.last_inference_s: Optional[float] = None  # time of the last YOLO call

    def _target_class_ids(self) -> List[int]:
        """Look up the model's ids for the target class names.

        Raises an error if a name is missing from the model or from
        CLASS_CONFIDENCE, so a typo is caught at start-up.
        """
        name_to_id = {name: i for i, name in self.model.names.items()}
        missing = [n for n in config.TARGET_CLASSES if n not in name_to_id]
        if missing:
            raise ValueError(f"Model has no class named {missing}")
        no_threshold = [n for n in config.TARGET_CLASSES if n not in self.thresholds]
        if no_threshold:
            raise ValueError(f"CLASS_CONFIDENCE has no value for {no_threshold}")
        return [name_to_id[n] for n in config.TARGET_CLASSES]

    def detect(self, frame: Frame) -> List[Detection]:
        """Run YOLO11n on one frame and return detections above their class threshold."""
        small = resize_to_width(frame.image, self.input_width)
        start = time.perf_counter()
        result = self.model.predict(
            small,
            imgsz=self.input_width,
            conf=min(self.thresholds.values()),  # per-class check follows below
            classes=self.class_ids,
            device=self.device,
            verbose=False,
        )[0]
        self.last_inference_s = time.perf_counter() - start
        return self._to_detections(result, frame, small.shape[1])

    def _to_detections(self, result, frame: Frame, frame_width: int) -> List[Detection]:
        """Convert an Ultralytics result into Detection records, applying class thresholds."""
        detections = []
        for box in result.boxes:
            class_name = self.model.names[int(box.cls)]
            confidence = float(box.conf)
            if class_name not in self.thresholds or confidence < self.thresholds[class_name]:
                continue
            xyxy = tuple(round(float(v), 1) for v in box.xyxy[0])
            detections.append(
                Detection(
                    frame_id=frame.frame_id,
                    timestamp=frame.timestamp,
                    class_name=class_name,
                    confidence=round(confidence, 3),
                    box_xyxy=xyxy,
                    zone=zone_for_box(xyxy, frame_width),
                )
            )
        return detections


class PersistenceFilter:
    """Accept a class only if it was detected in N of the last M processed frames.

    Call `update()` once for every processed frame, also when it has no
    detections, so that the window moves on. It works per class, not per
    object: two chairs count as "chair seen in this frame" once.
    """

    def __init__(
        self,
        min_frames: int = config.PERSIST_MIN_FRAMES,
        window_frames: int = config.PERSIST_WINDOW_FRAMES,
    ) -> None:
        if not 1 <= min_frames <= window_frames:
            raise ValueError("Need 1 <= min_frames <= window_frames")
        self.min_frames = min_frames
        self.history: Deque[Set[str]] = deque(maxlen=window_frames)

    def update(self, detections: List[Detection]) -> List[Detection]:
        """Add this frame's detections and return those whose class is persistent."""
        self.history.append({d.class_name for d in detections})
        return [d for d in detections if self.count(d.class_name) >= self.min_frames]

    def count(self, class_name: str) -> int:
        """Number of frames in the window where `class_name` was detected."""
        return sum(class_name in frame_classes for frame_classes in self.history)
