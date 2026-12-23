"""Build the fine-tuning dataset in the folder layout Ultralytics expects.

    train = data/train (573 corridor photos, 4 Dec) + home-room dev photos (19 Nov)
    val   = corridor dev photos (27 Nov), never trained on; used to stop
            training and to choose the new thresholds
    test  = NOT included. The held-out test set (24 Nov) is checked against
            every image here and the build stops if any test photo appears.

Labels are rewritten with the model's original COCO class numbers
(person 0, backpack 24, bottle 39, chair 56, dining table 60) and data.yaml
lists all 80 COCO names. This keeps YOLO11n's final layer as it is, so
fine-tuning adjusts what the model already knows instead of relearning the
five classes from our few hundred photos.

Output (generated, not in Git): data/yolo_finetune/
    images/train  labels/train  images/val  labels/val  data.yaml  build_record.json

Run from the project folder:
    python scripts/detection/build_train_dataset.py
"""

import json
import os
import shutil
import sys
from collections import Counter
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src import config  # noqa: E402
from src.evaluation import load_class_names  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from ultralytics import YOLO  # noqa: E402

DATA = os.path.join(config.PROJECT_ROOT, "data")
OUT = os.path.join(DATA, "yolo_finetune")
IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp")
TEST_DAY_PREFIX = "WIN_20261124"  # held-out test session
NEAR_IDENTICAL = 3.0  # mean grey-level difference of 64x36 thumbnails

# (set folder, file-name prefix or "" for all) for each split.
SOURCES = {
    "train": [("train", ""), ("dev", "WIN_20261119")],
    "val": [("dev", "WIN_20261127")],
}


def list_pairs(set_name: str, prefix: str) -> List[Tuple[str, str]]:
    """(image path, label path) for the images of a set whose name starts with prefix."""
    set_dir = os.path.join(DATA, set_name)
    pairs = []
    for name in sorted(os.listdir(os.path.join(set_dir, "images"))):
        if name.lower().endswith(IMAGE_TYPES) and name.startswith(prefix):
            label = os.path.join(set_dir, "labels", os.path.splitext(name)[0] + ".txt")
            if not os.path.exists(label):
                sys.exit(f"No label file for {set_name}/{name}; label it or remove it first.")
            pairs.append((os.path.join(set_dir, "images", name), label))
    return pairs


def thumbnail(path: str) -> np.ndarray:
    """A tiny grey copy of an image, for spotting the same photo under another name."""
    grey = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return cv2.resize(grey, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)


def check_no_test_photos(pairs: List[Tuple[str, str]]) -> None:
    """Stop if any image is from the test day or looks the same as a test photo."""
    by_name = [p for p, _ in pairs if os.path.basename(p).startswith(TEST_DAY_PREFIX)]
    if by_name:
        sys.exit(f"Test-day photos found, nothing built: {by_name[:3]}")
    test_dir = os.path.join(DATA, "test", "images")
    test = np.stack([thumbnail(os.path.join(test_dir, f)) for f in sorted(os.listdir(test_dir))
                     if f.lower().endswith(IMAGE_TYPES)])
    for image, _ in pairs:
        if np.abs(test - thumbnail(image)).mean(axis=(1, 2)).min() < NEAR_IDENTICAL:
            sys.exit(f"{os.path.basename(image)} looks the same as a test photo; nothing built.")


def remap_label(label_path: str, names: List[str], coco_id: Dict[str, int]) -> Tuple[List[str], Counter]:
    """Rewrite a YOLO label file's class numbers to COCO numbers; count boxes per class."""
    lines, counts = [], Counter()
    with open(label_path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            name = names[int(parts[0])]
            if name not in config.TARGET_CLASSES:
                continue
            lines.append(" ".join([str(coco_id[name])] + parts[1:]))
            counts[name] += 1
    return lines, counts


def main() -> None:
    """Check sources, then write images, remapped labels and data.yaml."""
    model_names = YOLO(config.PRETRAINED_WEIGHTS_PATH).names  # {0: 'person', ...}, 80 COCO classes
    coco_id = {name: i for i, name in model_names.items()}

    splits = {s: [(p, src) for src, prefix in parts for p in list_pairs(src, prefix)]
              for s, parts in SOURCES.items()}
    all_pairs = [p for items in splits.values() for p, _ in items]
    check_no_test_photos(all_pairs)
    train_names = {os.path.basename(p[0]) for p, _ in splits["train"]}
    if train_names & {os.path.basename(p[0]) for p, _ in splits["val"]}:
        sys.exit("Some photos are in both train and val; nothing built.")

    if os.path.exists(OUT):
        shutil.rmtree(OUT)  # generated folder: always rebuilt from data/
    record = {"sources": {s: [f"{a}/{b or '*'}" for a, b in v] for s, v in SOURCES.items()}}
    for split, items in splits.items():
        os.makedirs(os.path.join(OUT, "images", split))
        os.makedirs(os.path.join(OUT, "labels", split))
        boxes, empty = Counter(), 0
        for (image, label), src in items:
            names = load_class_names(os.path.join(DATA, src, "classes.txt"))
            lines, counts = remap_label(label, names, coco_id)
            boxes.update(counts)
            empty += not lines
            base = os.path.splitext(os.path.basename(image))[0]
            shutil.copy2(image, os.path.join(OUT, "images", split, os.path.basename(image)))
            with open(os.path.join(OUT, "labels", split, base + ".txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))
        record[split] = {"images": len(items), "empty_images": empty,
                         "boxes": {c: boxes[c] for c in config.TARGET_CLASSES}}
        print(f"{split}: {len(items)} images ({empty} empty), boxes {record[split]['boxes']}")

    with open(os.path.join(OUT, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(f"path: {OUT.replace(os.sep, '/')}\ntrain: images/train\nval: images/val\n")
        f.write(f"nc: {len(model_names)}\nnames:\n")
        for i in range(len(model_names)):
            f.write(f"  {i}: {model_names[i]}\n")
    with open(os.path.join(OUT, "build_record.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    print(f"No test photos found. Dataset written to {OUT}")


if __name__ == "__main__":
    main()
