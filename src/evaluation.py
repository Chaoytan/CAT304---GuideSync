"""Precision and recall of detections against labelled images.

Pure logic, no YOLO or camera, so it can be unit-tested. The script
scripts/detection/evaluate.py runs the detector and uses these functions.

Rules (from the proposal):
- A detection is a true positive (TP) if it has the same class as a
  labelled box and their IoU (overlap) is at least 0.50.
- Matching is one-to-one: each labelled box can be matched by at most one
  detection. Detections are matched from highest confidence down, each to
  the free same-class labelled box with the highest IoU.
- Unmatched detections are false positives (FP); unmatched labelled boxes
  are false negatives (FN, misses).
- Precision = TP / (TP + FP). Recall = TP / (TP + FN). Counts are always
  reported, so a value is never shown without its denominator.

Labels are in YOLO .txt format: one file per image, one line per box:
    <class index> <centre x> <centre y> <width> <height>
with all four numbers as fractions (0 to 1) of the image size. The class
index refers to the line number (from 0) in the set's classes.txt. Classes
other than the five targets are ignored.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .detection_types import Detection


@dataclass
class GroundTruth:
    """One labelled box, in pixels of the frame the detector sees."""

    class_name: str
    box_xyxy: tuple


@dataclass
class Match:
    """A detection paired with a labelled box."""

    detection: Detection
    truth: GroundTruth
    iou: float


@dataclass
class ImageResult:
    """Matching result for one image."""

    matches: List[Match] = field(default_factory=list)
    false_positives: List[Tuple[Detection, str]] = field(default_factory=list)  # with reason
    false_negatives: List[GroundTruth] = field(default_factory=list)


@dataclass
class ClassCounts:
    """TP, FP and FN for one class."""

    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> Optional[float]:
        """TP / (TP + FP), or None if there were no detections."""
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else None

    @property
    def recall(self) -> Optional[float]:
        """TP / (TP + FN), or None if there were no labelled boxes."""
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else None


SET_LAYOUT_HELP = """Expected layout for a set (e.g. data/dev):
    data/dev/images/       the .jpg/.png pictures
    data/dev/labels/       one YOLO .txt per picture (empty file = no objects)
    data/dev/classes.txt   class names, one per line, in label-index order"""


def missing_set_parts(set_dir: str) -> List[str]:
    """Return the required parts of a set folder that do not exist (empty if all OK)."""
    parts = [
        set_dir,
        os.path.join(set_dir, "images"),
        os.path.join(set_dir, "labels"),
        os.path.join(set_dir, "classes.txt"),
    ]
    return [p for p in parts if not os.path.exists(p)]


def load_class_names(path: str) -> List[str]:
    """Read classes.txt: one class name per line, line 0 = class index 0."""
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_yolo_labels(
    path: str,
    class_names: Sequence[str],
    width: int,
    height: int,
    keep: Sequence[str],
) -> List[GroundTruth]:
    """Read one YOLO label file and convert boxes to pixels (width x height).

    Boxes whose class is not in `keep` are skipped. An empty file means the
    image has none of the classes (a negative frame).
    """
    truths = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:
                raise ValueError(f"{path} line {line_no}: expected 5 numbers, got {line!r}")
            index = int(parts[0])
            if not 0 <= index < len(class_names):
                raise ValueError(f"{path} line {line_no}: class index {index} not in classes.txt")
            name = class_names[index]
            if name not in keep:
                continue
            cx, cy, w, h = (float(p) for p in parts[1:])
            box = ((cx - w / 2) * width, (cy - h / 2) * height,
                   (cx + w / 2) * width, (cy + h / 2) * height)
            truths.append(GroundTruth(name, box))
    return truths


def iou(a: tuple, b: tuple) -> float:
    """Intersection over union of two (x1, y1, x2, y2) boxes, from 0 to 1."""
    inter_w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    inter_h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = inter_w * inter_h
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_image(
    detections: List[Detection],
    truths: List[GroundTruth],
    iou_threshold: float = 0.5,
) -> ImageResult:
    """Match detections to labelled boxes one-to-one by class and IoU."""
    result = ImageResult()
    free = list(truths)
    for det in sorted(detections, key=lambda d: d.confidence, reverse=True):
        candidates = [(iou(det.box_xyxy, t.box_xyxy), t) for t in free if t.class_name == det.class_name]
        best_iou, best = max(candidates, key=lambda c: c[0], default=(0.0, None))
        if best is not None and best_iou >= iou_threshold:
            result.matches.append(Match(det, best, best_iou))
            free.remove(best)
        else:
            result.false_positives.append((det, fp_reason(det, truths, free, iou_threshold)))
    result.false_negatives = free
    return result


def fp_reason(
    det: Detection,
    truths: List[GroundTruth],
    free: List[GroundTruth],
    iou_threshold: float,
) -> str:
    """Explain a false positive, to help find patterns in the failures."""
    same = [(iou(det.box_xyxy, t.box_xyxy), t) for t in truths if t.class_name == det.class_name]
    other = [(iou(det.box_xyxy, t.box_xyxy), t) for t in truths if t.class_name != det.class_name]
    best_same, best_same_truth = max(same, key=lambda c: c[0], default=(0.0, None))
    best_other, best_other_truth = max(other, key=lambda c: c[0], default=(0.0, None))
    if best_same >= iou_threshold and best_same_truth not in free:
        return "duplicate (object already matched)"
    if best_other >= iou_threshold:
        return f"wrong class (labelled {best_other_truth.class_name})"
    if best_same > 0.1:
        return f"poor box (IoU {best_same:.2f})"
    return "nothing labelled there"


def add_counts(counts: Dict[str, ClassCounts], result: ImageResult) -> None:
    """Add one image's TP, FP and FN to the per-class totals."""
    for m in result.matches:
        counts[m.truth.class_name].tp += 1
    for det, _ in result.false_positives:
        counts[det.class_name].fp += 1
    for t in result.false_negatives:
        counts[t.class_name].fn += 1


def box_height(box_xyxy: tuple) -> float:
    """Height of a box in pixels."""
    return box_xyxy[3] - box_xyxy[1]


def is_near(truth: GroundTruth, min_heights: Dict[str, float]) -> bool:
    """A labelled object is 'near' if its box is at least its class's minimum height."""
    return box_height(truth.box_xyxy) >= min_heights[truth.class_name]


def add_near_far_counts(
    near: Dict[str, ClassCounts],
    far: Dict[str, ClassCounts],
    result: ImageResult,
    min_heights: Dict[str, float],
) -> None:
    """Split one image's result into near and far objects (supplementary analysis).

    Matching is done once on all objects (as for the official result); this
    only sorts the outcome:
    - a match counts as TP for near or far, by the labelled box's height;
    - a missed object counts as FN for near or far, the same way;
    - every false positive counts against the NEAR result. This is the
      conservative choice: a false alarm is a false alarm wherever it is.
    Precision is therefore only meaningful for near objects.
    """
    for m in result.matches:
        target = near if is_near(m.truth, min_heights) else far
        target[m.truth.class_name].tp += 1
    for t in result.false_negatives:
        target = near if is_near(t, min_heights) else far
        target[t.class_name].fn += 1
    for det, _ in result.false_positives:
        near[det.class_name].fp += 1


def overall(counts: Dict[str, ClassCounts]) -> ClassCounts:
    """Sum of all classes (micro-average)."""
    total = ClassCounts()
    for c in counts.values():
        total.tp += c.tp
        total.fp += c.fp
        total.fn += c.fn
    return total


def format_ratio(numerator: int, denominator: int) -> str:
    """'0.85 (17/20)', or 'n/a (0/0)' when there is nothing to divide by."""
    if denominator == 0:
        return "n/a (0/0)"
    return f"{numerator / denominator:.2f} ({numerator}/{denominator})"
