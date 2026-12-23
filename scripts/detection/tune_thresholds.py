"""Compare confidence thresholds per class on the DEVELOPMENT set only.

Runs YOLO11n once per dev image at a very low threshold, then, for each
class and each candidate threshold, counts TP / FP / FN with the same rules
as evaluate.py (same class, IoU >= 0.50, one-to-one). Use the table to choose
CLASS_CONFIDENCE in config.py. This script never touches the test set.

For each class, "candidate" marks the highest-recall threshold whose
precision is still at least 0.80 (the proposal's target). It is only a
suggestion; the team chooses the final values.

Run from the project folder:
    python scripts/detection/tune_thresholds.py
    python scripts/detection/tune_thresholds.py --only WIN_20261127      # corridor photos only
    python scripts/detection/tune_thresholds.py --input-width 960         # try a larger YOLO input
"""

import argparse
import os
import sys
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src import config  # noqa: E402
from src.capture import Frame  # noqa: E402
from src.detection import Detector, resize_to_width  # noqa: E402
from src.detection_types import Detection  # noqa: E402
from src.evaluation import (  # noqa: E402
    GroundTruth, format_ratio, load_class_names, load_yolo_labels, match_image, missing_set_parts,
)

import cv2  # noqa: E402

THRESHOLDS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60)
LOWEST = 0.05  # YOLO is run once at this threshold; higher ones are filtered from it
TARGET_PRECISION = 0.80
IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp")


def collect(set_dir: str, detector: Detector, only: str) -> List[Tuple[List[Detection], List[GroundTruth]]]:
    """Run the detector on every labelled dev image; return (detections, truths) pairs."""
    names = load_class_names(os.path.join(set_dir, "classes.txt"))
    results = []
    images = sorted(f for f in os.listdir(os.path.join(set_dir, "images"))
                    if f.lower().endswith(IMAGE_TYPES) and f.startswith(only))
    for frame_id, name in enumerate(images):
        label = os.path.join(set_dir, "labels", os.path.splitext(name)[0] + ".txt")
        if not os.path.exists(label):
            continue
        image = cv2.imread(os.path.join(set_dir, "images", name))
        h, w = resize_to_width(image, detector.input_width).shape[:2]
        truths = load_yolo_labels(label, names, w, h, config.TARGET_CLASSES)
        results.append((detector.detect(Frame(frame_id, 0.0, image)), truths))
    return results


def counts_at(results, class_name: str, threshold: float) -> Tuple[int, int, int]:
    """TP, FP, FN for one class when only boxes at or above `threshold` are kept."""
    tp = fp = fn = 0
    for detections, truths in results:
        dets = [d for d in detections if d.class_name == class_name and d.confidence >= threshold]
        gts = [t for t in truths if t.class_name == class_name]
        r = match_image(dets, gts)
        tp, fp, fn = tp + len(r.matches), fp + len(r.false_positives), fn + len(r.false_negatives)
    return tp, fp, fn


def main() -> None:
    """Print a precision/recall table per class over candidate thresholds."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="", help="use only images whose name starts with this")
    parser.add_argument("--input-width", type=int, default=config.INPUT_WIDTH)
    parser.add_argument("--device", default=config.DEVICE)
    parser.add_argument("--weights", default=config.WEIGHTS_PATH,
                        help="model weights, e.g. runs/finetune_v1/weights/best.pt")
    args = parser.parse_args()

    set_dir = os.path.join(config.PROJECT_ROOT, "data", "dev")  # dev only, never test
    if missing_set_parts(set_dir):
        sys.exit(f"Dev set not found or incomplete: {missing_set_parts(set_dir)}")
    detector = Detector(weights_path=args.weights, input_width=args.input_width, device=args.device)
    detector.thresholds = {c: LOWEST for c in config.TARGET_CLASSES}
    results = collect(set_dir, detector, args.only)
    negatives = sum(1 for _, truths in results if not truths)
    print(f"Dev images: {len(results)} ({negatives} negative), filter '{args.only or 'none'}', "
          f"input width {detector.input_width}, device {detector.device}\nWeights: {args.weights}")

    for class_name in config.TARGET_CLASSES:
        rows: Dict[float, Tuple[int, int, int]] = {t: counts_at(results, class_name, t) for t in THRESHOLDS}
        good = [t for t, (tp, fp, _) in rows.items() if tp + fp and tp / (tp + fp) >= TARGET_PRECISION]
        candidate = max(good, key=lambda t: (rows[t][0], -t)) if good else None
        print(f"\n{class_name} ({sum(rows[THRESHOLDS[0]][i] for i in (0, 2))} labelled)")
        print(f"  {'thr':>5}  {'precision':18} recall")
        for t, (tp, fp, fn) in rows.items():
            mark = "  <- candidate" if t == candidate else ""
            print(f"  {t:>5.2f}  {format_ratio(tp, tp + fp):18} {format_ratio(tp, tp + fn)}{mark}")
        if candidate is None:
            print(f"  no threshold reaches precision {TARGET_PRECISION:.2f}")


if __name__ == "__main__":
    main()
