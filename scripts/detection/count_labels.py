"""Count labelled instances per class in an image set (no YOLO is run).

Safe to use on the held-out test set at any time, because it only reads
the label files. Use it to check the data plan before a capture session
ends:
- dev set: at least 60 images
- test set: at least 120 images, at least 20 labelled instances of each
  class, and at least 20 negative frames (empty label file)

An instance is one labelled box: an image with two chairs adds 2 to chair.

Run from the project folder:
    python scripts/detection/count_labels.py --set dev
    python scripts/detection/count_labels.py --set test
"""

import argparse
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src import config  # noqa: E402
from src.evaluation import (  # noqa: E402
    SET_LAYOUT_HELP, load_class_names, load_yolo_labels, missing_set_parts,
)

IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp")
MIN_IMAGES = {"train": 400, "dev": 60, "test": 120}  # train: our fine-tuning plan, not the proposal
MIN_TEST_INSTANCES = 20
MIN_TEST_NEGATIVES = 20


def main() -> None:
    """Print per-class counts and check them against the data plan."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=("train", "dev", "test"), required=True)
    parser.add_argument("--data-dir", default=os.path.join(config.PROJECT_ROOT, "data"))
    args = parser.parse_args()

    set_dir = os.path.join(args.data_dir, args.set)
    missing = missing_set_parts(set_dir)
    if missing:
        sys.exit("Cannot count: not found:\n    " + "\n    ".join(missing) + "\n" + SET_LAYOUT_HELP)
    names = load_class_names(os.path.join(set_dir, "classes.txt"))
    missing = [c for c in config.TARGET_CLASSES if c not in names]
    if missing:
        print(f"WARNING: classes.txt has no line for {missing} (check the spelling)")

    images = sorted(f for f in os.listdir(os.path.join(set_dir, "images"))
                    if f.lower().endswith(IMAGE_TYPES))
    instances, images_with, others = Counter(), Counter(), Counter()
    negatives, unlabelled = 0, []
    for name in images:
        label_path = os.path.join(set_dir, "labels", os.path.splitext(name)[0] + ".txt")
        if not os.path.exists(label_path):
            unlabelled.append(name)
            continue
        boxes = load_yolo_labels(label_path, names, 1, 1, keep=names)  # all classes
        targets = [b.class_name for b in boxes if b.class_name in config.TARGET_CLASSES]
        others.update(b.class_name for b in boxes if b.class_name not in config.TARGET_CLASSES)
        instances.update(targets)
        images_with.update(set(targets))
        negatives += not targets

    is_test = args.set == "test"
    print(f"Set: {args.set}, {len(images)} images, {len(images) - len(unlabelled)} with a label file")
    print(f"{'class':14} {'instances':>9} {'images containing it':>22}")
    for c in config.TARGET_CLASSES:
        flag = f"   <- below {MIN_TEST_INSTANCES}" if is_test and instances[c] < MIN_TEST_INSTANCES else ""
        print(f"{c:14} {instances[c]:>9} {images_with[c]:>22}{flag}")
    flag = f"   <- below {MIN_TEST_NEGATIVES}" if is_test and negatives < MIN_TEST_NEGATIVES else ""
    print(f"Negative frames (none of the five classes): {negatives}{flag}")
    if others:
        print(f"Other labelled classes (ignored by evaluation): {dict(others)}")
    print(f"Images without a label file: {len(unlabelled)}"
          + (f" ({', '.join(unlabelled[:5])}{' ...' if len(unlabelled) > 5 else ''})" if unlabelled else ""))
    if len(images) < MIN_IMAGES[args.set]:
        print(f"Images: {len(images)} of the {MIN_IMAGES[args.set]} in the data plan")


if __name__ == "__main__":
    main()
