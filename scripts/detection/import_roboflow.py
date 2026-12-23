"""Copy a Roboflow YOLO export into data/dev or data/test.

Roboflow exports train/, valid/ and test/ folders and a data.yaml with the
class list. That split means nothing for GuideSync (we do not train), so
this script merges all of them into one set:
    data/<set>/images/   data/<set>/labels/   data/<set>/classes.txt

It also:
- writes classes.txt from data.yaml in Roboflow's order (the class
  numbers in the label files depend on that order);
- renames classes if asked, e.g. --rename bag=backpack people=person, so
  they match the model's names (only the names change, not the boxes);
- checks every image is 1920x1080 and every label line has 5 numbers;
- refuses to overwrite a file that is already in the set.

Run from the project folder:
    python scripts/detection/import_roboflow.py "C:/Users/me/Downloads/export" --set dev
    python scripts/detection/import_roboflow.py "C:/.../export" --set dev --rename bag=backpack people=person
"""

import argparse
import ast
import os
import shutil
import sys
from typing import Dict, List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src import config  # noqa: E402

import cv2  # noqa: E402

IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp")
EXPECTED_SIZE = (config.CAMERA_HEIGHT, config.CAMERA_WIDTH)


def read_names(yaml_path: str) -> List[str]:
    """Read the `names:` list from Roboflow's data.yaml (one-line list form)."""
    with open(yaml_path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("names:"):
                return list(ast.literal_eval(line.split(":", 1)[1].strip()))
    raise ValueError(f"No 'names:' line in {yaml_path}")


def parse_renames(pairs: List[str]) -> Dict[str, str]:
    """Turn ['bag=backpack', ...] into {'bag': 'backpack', ...}."""
    renames = {}
    for pair in pairs:
        old, sep, new = pair.partition("=")
        if not sep or not old or not new:
            raise ValueError(f"Use old=new, got {pair!r}")
        renames[old] = new
    return renames


def find_pairs(export_dir: str) -> List[tuple]:
    """List (image path, label path) for every image in train/valid/test."""
    pairs = []
    for split in ("train", "valid", "test"):
        image_dir = os.path.join(export_dir, split, "images")
        if not os.path.isdir(image_dir):
            continue
        for name in sorted(os.listdir(image_dir)):
            if name.lower().endswith(IMAGE_TYPES):
                label = os.path.join(export_dir, split, "labels", os.path.splitext(name)[0] + ".txt")
                pairs.append((os.path.join(image_dir, name), label))
    return pairs


def check_pair(image_path: str, label_path: str, n_classes: int) -> List[str]:
    """Return problems with one image/label pair (empty list if fine)."""
    problems = []
    image = cv2.imread(image_path)
    if image is None:
        problems.append("image cannot be read")
    elif image.shape[:2] != EXPECTED_SIZE:
        problems.append(f"image is {image.shape[1]}x{image.shape[0]}, expected 1920x1080")
    if not os.path.exists(label_path):
        problems.append("no label file")
        return problems
    with open(label_path, encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            parts = line.split()
            if parts and (len(parts) != 5 or not 0 <= int(parts[0]) < n_classes):
                problems.append(f"label line {n} is not '<class 0-{n_classes - 1}> x y w h'")
    return problems


def main() -> None:
    """Check the export, then copy it into data/<set>."""
    parser = argparse.ArgumentParser()
    parser.add_argument("export_dir", help="the unzipped Roboflow export folder")
    parser.add_argument("--set", choices=("train", "dev", "test", "ref3m"), required=True,
                        help="train = fine-tuning photos; ref3m = the 3 m reference photos")
    parser.add_argument("--rename", nargs="*", default=[], help="old=new class names")
    args = parser.parse_args()

    names = read_names(os.path.join(args.export_dir, "data.yaml"))
    renames = parse_renames(args.rename)
    unknown = [old for old in renames if old not in names]
    if unknown:
        sys.exit(f"--rename names not in data.yaml: {unknown}. data.yaml has {names}")
    names = [renames.get(n, n) for n in names]
    not_target = [n for n in names if n not in config.TARGET_CLASSES]
    missing = [c for c in config.TARGET_CLASSES if c not in names]
    print(f"Classes after renaming: {names}")
    if not_target or missing:
        sys.exit(f"Class names do not match the model. Not one of the five: {not_target}; "
                 f"missing: {missing}. Use --rename old=new if they mean the same object.")

    pairs = find_pairs(args.export_dir)
    problems = {img: p for img, lab in pairs if (p := check_pair(img, lab, len(names)))}
    if problems:
        for img, p in problems.items():
            print(f"  {os.path.basename(img)}: {'; '.join(p)}")
        sys.exit(f"{len(problems)} of {len(pairs)} images have problems; nothing was copied.")

    set_dir = os.path.join(config.PROJECT_ROOT, "data", args.set)
    image_out, label_out = os.path.join(set_dir, "images"), os.path.join(set_dir, "labels")
    os.makedirs(image_out, exist_ok=True)
    os.makedirs(label_out, exist_ok=True)
    clashes = [os.path.basename(img) for img, _ in pairs
               if os.path.exists(os.path.join(image_out, os.path.basename(img)))]
    if clashes:
        sys.exit(f"{len(clashes)} images are already in {image_out} (e.g. {clashes[0]}); nothing was copied.")
    classes_path = os.path.join(set_dir, "classes.txt")
    existing = open(classes_path, encoding="utf-8").read().split("\n") if os.listdir(label_out) else None
    if existing is not None and [e for e in existing if e] != names:
        sys.exit(f"{set_dir} already has labels with a different class order; nothing was copied.")

    with open(classes_path, "w", encoding="utf-8") as f:
        f.write("\n".join(names) + "\n")
    for img, lab in pairs:
        shutil.copy2(img, image_out)
        shutil.copy2(lab, label_out)
    print(f"Copied {len(pairs)} images and labels into {set_dir}; classes.txt written.")


if __name__ == "__main__":
    main()
