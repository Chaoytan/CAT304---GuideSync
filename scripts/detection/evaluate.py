"""Evaluate YOLO11n on a labelled image set: precision and recall per class.

Expected folders (data/ is not in Git; share it through Google Drive):
    data/dev/images/*.jpg     development images (choose thresholds with these)
    data/dev/labels/*.txt     YOLO labels, same file name as the image
    data/dev/classes.txt      class names, one per line, in label-index order
    data/test/...             the same for the held-out test set

An empty label file means "none of the five classes in this image" (a
negative frame). An image with no label file at all is reported as
unlabelled and skipped, because "not labelled yet" is not the same as
"nothing there".

The detector uses the thresholds in config.py. The persistence filter is
not used, because each image is a single frame.

The held-out test set only runs with --final, and every test run is added
to logs/test_runs.txt with its thresholds, so any re-tuning after a test
run can be seen and disclosed.

Results go to logs/eval_<set>_<date>_<time>/ (not in Git): report.txt,
failures.csv and pictures of each image with a failure
(green = correct, red = false positive, yellow = missed object).

Run from the project folder:
    python scripts/detection/evaluate.py --set dev
    python scripts/detection/evaluate.py --set test --final
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src import config  # noqa: E402
from src.capture import Frame  # noqa: E402
from src.detection import Detector, resize_to_width  # noqa: E402
from src.evaluation import (  # noqa: E402
    SET_LAYOUT_HELP, ClassCounts, ImageResult, add_counts, add_near_far_counts, format_ratio,
    load_class_names,
    load_yolo_labels, match_image, missing_set_parts, overall,
)

import cv2  # noqa: E402

IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp")
GREEN, RED, YELLOW = (0, 200, 0), (0, 0, 255), (0, 220, 255)
MIN_TEST_INSTANCES = 20  # data plan: at least 20 labelled instances per class
MIN_TEST_NEGATIVES = 20  # and 20 frames with none of the five classes


def list_images(folder: str) -> List[str]:
    """Image file names in the folder, sorted."""
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_TYPES))


def draw_failures(image, result: ImageResult) -> None:
    """Draw matches green, false positives red and missed objects yellow."""
    def box(b, colour, text):
        x1, y1, x2, y2 = (int(v) for v in b)
        cv2.rectangle(image, (x1, y1), (x2, y2), colour, 2)
        cv2.putText(image, text, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1)
    for m in result.matches:
        box(m.detection.box_xyxy, GREEN, f"{m.detection.class_name} {m.detection.confidence:.2f}")
    for det, _ in result.false_positives:
        box(det.box_xyxy, RED, f"FP {det.class_name} {det.confidence:.2f}")
    for t in result.false_negatives:
        box(t.box_xyxy, YELLOW, f"MISSED {t.class_name}")


def report_lines(
    set_name: str,
    counts: Dict[str, ClassCounts],
    instances: Dict[str, int],
    images: int,
    negatives: int,
    negative_fp_images: int,
    unlabelled: List[str],
    device: str,
) -> List[str]:
    """Build the text report."""
    lines = [
        f"Set: {set_name}, {images} images evaluated ({negatives} negative frames), "
        f"{len(unlabelled)} skipped (no label file)",
        f"Model: {config.WEIGHTS_PATH} "
        f"({'pretrained' if config.WEIGHTS_PATH == config.PRETRAINED_WEIGHTS_PATH else 'fine-tuned'} "
        f"YOLO11n), device {device}, "
        f"input width {config.INPUT_WIDTH}",
        f"Thresholds: {config.CLASS_CONFIDENCE}; IoU >= 0.50, one-to-one, class-correct; "
        f"no persistence filter (single images)",
        "",
        f"{'class':14} {'labelled':>8} {'TP':>4} {'FP':>4} {'FN':>4}   precision          recall",
    ]
    for name in config.TARGET_CLASSES:
        c = counts[name]
        lines.append(
            f"{name:14} {instances[name]:>8} {c.tp:>4} {c.fp:>4} {c.fn:>4}   "
            f"{format_ratio(c.tp, c.tp + c.fp):18} {format_ratio(c.tp, c.tp + c.fn)}"
        )
    t = overall(counts)
    lines.append(
        f"{'overall':14} {sum(instances.values()):>8} {t.tp:>4} {t.fp:>4} {t.fn:>4}   "
        f"{format_ratio(t.tp, t.tp + t.fp):18} {format_ratio(t.tp, t.tp + t.fn)}"
    )
    lines.append(f"Negative frames with at least one false positive: "
                 f"{format_ratio(negative_fp_images, negatives)}")
    if set_name == "test":
        short = [n for n in config.TARGET_CLASSES if instances[n] < MIN_TEST_INSTANCES]
        if short:
            lines.append(f"WARNING: fewer than {MIN_TEST_INSTANCES} labelled instances for {short}")
        if negatives < MIN_TEST_NEGATIVES:
            lines.append(f"WARNING: only {negatives} negative frames (data plan: {MIN_TEST_NEGATIVES})")
    if unlabelled:
        lines.append(f"Skipped (no label file): {', '.join(unlabelled[:10])}"
                     + (" ..." if len(unlabelled) > 10 else ""))
    return lines


def near_far_lines(near: Dict[str, ClassCounts], far: Dict[str, ClassCounts]) -> List[str]:
    """Supplementary table: near objects (precision and recall) and far objects (recall)."""
    lines = [
        "",
        "SUPPLEMENTARY: near objects (labelled box at least as tall as that class at 3 m,",
        f"NEAR_MIN_BOX_HEIGHT {config.NEAR_MIN_BOX_HEIGHT} px). All false positives count against near.",
        f"{'class':14} {'near':>5} {'TP':>4} {'FP':>4} {'FN':>4}   near precision     near recall        "
        f"far recall",
    ]
    for name in list(config.TARGET_CLASSES) + ["overall"]:
        n = overall(near) if name == "overall" else near[name]
        f = overall(far) if name == "overall" else far[name]
        lines.append(
            f"{name:14} {n.tp + n.fn:>5} {n.tp:>4} {n.fp:>4} {n.fn:>4}   "
            f"{format_ratio(n.tp, n.tp + n.fp):18} {format_ratio(n.tp, n.tp + n.fn):18} "
            f"{format_ratio(f.tp, f.tp + f.fn)}"
        )
    return lines


def main() -> None:
    """Evaluate one image set and write the report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=("dev", "test"), required=True)
    parser.add_argument("--data-dir", default=os.path.join(config.PROJECT_ROOT, "data"))
    parser.add_argument("--final", action="store_true", help="required for the held-out test set")
    parser.add_argument("--device", default=config.DEVICE)
    parser.add_argument("--near", action="store_true",
                        help="also report near/far objects (NEAR_MIN_BOX_HEIGHT in config.py)")
    args = parser.parse_args()

    if args.set == "test" and not args.final:
        sys.exit("The held-out test set is only for the final evaluation, after thresholds are\n"
                 "fixed on the dev set. If that is the case, run again with --final.")
    if args.near:
        unmeasured = [c for c, v in config.NEAR_MIN_BOX_HEIGHT.items() if v is None]
        if unmeasured:
            sys.exit(f"--near needs NEAR_MIN_BOX_HEIGHT in config.py; not measured yet for {unmeasured}.\n"
                     "Measure with the 3 m reference photos: python scripts/detection/measure_near.py")

    set_dir = os.path.join(args.data_dir, args.set)
    missing = missing_set_parts(set_dir)
    if missing:
        sys.exit("Cannot evaluate: not found:\n    " + "\n    ".join(missing) + "\n" + SET_LAYOUT_HELP)
    class_names = load_class_names(os.path.join(set_dir, "classes.txt"))
    detector = Detector(device=args.device)
    out_dir = os.path.join(config.PROJECT_ROOT, "logs", f"eval_{args.set}_{datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(os.path.join(out_dir, "failures"), exist_ok=True)

    counts: Dict[str, ClassCounts] = defaultdict(ClassCounts)
    near_counts: Dict[str, ClassCounts] = defaultdict(ClassCounts)
    far_counts: Dict[str, ClassCounts] = defaultdict(ClassCounts)
    instances: Dict[str, int] = defaultdict(int)
    failure_rows: List[Tuple] = []
    unlabelled: List[str] = []
    images = negatives = negative_fp_images = 0

    for frame_id, name in enumerate(list_images(os.path.join(set_dir, "images"))):
        label_path = os.path.join(set_dir, "labels", os.path.splitext(name)[0] + ".txt")
        if not os.path.exists(label_path):
            unlabelled.append(name)
            continue
        image = cv2.imread(os.path.join(set_dir, "images", name))
        if image is None:
            unlabelled.append(f"{name} (unreadable)")
            continue
        small = resize_to_width(image, detector.input_width)
        h, w = small.shape[:2]
        truths = load_yolo_labels(label_path, class_names, w, h, config.TARGET_CLASSES)
        detections = detector.detect(Frame(frame_id, 0.0, image))
        result = match_image(detections, truths)

        images += 1
        add_counts(counts, result)
        if args.near:
            add_near_far_counts(near_counts, far_counts, result, config.NEAR_MIN_BOX_HEIGHT)
        for t in truths:
            instances[t.class_name] += 1
        if not truths:
            negatives += 1
            negative_fp_images += bool(result.false_positives)
        for det, reason in result.false_positives:
            failure_rows.append((name, "FP", det.class_name, f"{det.confidence:.2f}", reason, det.box_xyxy))
        for t in result.false_negatives:
            failure_rows.append((name, "FN", t.class_name, "", "missed", tuple(round(v, 1) for v in t.box_xyxy)))
        if result.false_positives or result.false_negatives:
            draw_failures(small, result)
            cv2.imwrite(os.path.join(out_dir, "failures", name), small)

    lines = report_lines(args.set, counts, instances, images, negatives,
                         negative_fp_images, unlabelled, detector.device)
    if args.near:
        lines += near_far_lines(near_counts, far_counts)
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(out_dir, "report.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    with open(os.path.join(out_dir, "failures.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "type", "class", "confidence", "reason", "box_xyxy"])
        writer.writerows(failure_rows)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(dict(config.snapshot(), DEVICE_USED=detector.device), f, indent=2, default=str)
    if args.set == "test":
        total = overall(counts)
        with open(os.path.join(config.PROJECT_ROOT, "logs", "test_runs.txt"), "a", encoding="utf-8") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S}  weights {os.path.basename(config.WEIGHTS_PATH)}  "
                    f"thresholds {config.CLASS_CONFIDENCE}  "
                    f"near heights {config.NEAR_MIN_BOX_HEIGHT if args.near else 'not used'}  "
                    f"precision {format_ratio(total.tp, total.tp + total.fp)}  "
                    f"recall {format_ratio(total.tp, total.tp + total.fn)}  -> {out_dir}\n")
    print(f"{len(failure_rows)} failures listed. Saved to {out_dir}")


if __name__ == "__main__":
    main()
