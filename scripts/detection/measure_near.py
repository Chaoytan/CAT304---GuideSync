"""Measure the near-objects cut-off from the 3 m reference photos.

The reference photos show each object alone, 3 m from the camera, in the
centre of the view (data/ref3m, imported with import_roboflow.py --set ref3m).
For each class this prints the labelled box heights in pixels of the
640-wide frame YOLO sees, and suggests the SMALLEST height as that class's
NEAR_MIN_BOX_HEIGHT (generous: a near object is not wrongly called far).

It only prints; copy the values into config.py yourself after checking them.

Run from the project folder:
    python scripts/detection/measure_near.py
"""

import os
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src import config  # noqa: E402
from src.evaluation import box_height, load_class_names, load_yolo_labels, missing_set_parts  # noqa: E402

import cv2  # noqa: E402

IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp")


def main() -> None:
    """Print box heights per class and the suggested cut-offs."""
    set_dir = os.path.join(config.PROJECT_ROOT, "data", "ref3m")
    if missing_set_parts(set_dir):
        sys.exit(f"Reference set not found or incomplete: {missing_set_parts(set_dir)}\n"
                 "Import it first: python scripts/detection/import_roboflow.py <export folder> --set ref3m")
    names = load_class_names(os.path.join(set_dir, "classes.txt"))
    heights = defaultdict(list)
    for name in sorted(os.listdir(os.path.join(set_dir, "images"))):
        if not name.lower().endswith(IMAGE_TYPES):
            continue
        label = os.path.join(set_dir, "labels", os.path.splitext(name)[0] + ".txt")
        image = cv2.imread(os.path.join(set_dir, "images", name))
        if image is None or not os.path.exists(label):
            print(f"  skipped {name} (unreadable or no label file)")
            continue
        h, w = image.shape[:2]
        small_h = h * config.INPUT_WIDTH / w  # height of the frame YOLO sees
        for truth in load_yolo_labels(label, names, config.INPUT_WIDTH, small_h, config.TARGET_CLASSES):
            heights[truth.class_name].append(box_height(truth.box_xyxy))

    print(f"Box heights at 3 m, in pixels of the {config.INPUT_WIDTH}-wide detector frame:")
    print(f"{'class':14} {'boxes':>5} {'min':>6} {'median':>7} {'max':>6}")
    for c in config.TARGET_CLASSES:
        v = heights[c]
        if v:
            print(f"{c:14} {len(v):>5} {min(v):>6.1f} {statistics.median(v):>7.1f} {max(v):>6.1f}")
        else:
            print(f"{c:14} {0:>5}   (no reference photo)")
    print("\nSuggested for config.py (smallest height per class):")
    print("NEAR_MIN_BOX_HEIGHT = {")
    for c in config.TARGET_CLASSES:
        value = f"{min(heights[c]):.1f}" if heights[c] else "None"
        print(f'    "{c}": {value},')
    print("}")


if __name__ == "__main__":
    main()
