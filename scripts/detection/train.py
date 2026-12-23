"""Fine-tune YOLO11n on our labelled images (approved by the supervisor, 1 Dec 2026).

Starts from the pretrained yolo11n.pt, which is left unchanged, and trains on
data/yolo_finetune (built by scripts/detection/build_train_dataset.py: train = our
training + home dev photos, val = corridor dev photos). The held-out test
set is not used here at all.

Training settings are fixed below and saved with the result, so the run can
be repeated and reported. Ultralytics applies its own augmentation (flips,
colour, scale, mosaic) during training; the exported images were not
augmented.

Output (not in Git): runs/<name>/ with weights/best.pt (the epoch with the best
validation score), results.csv (per-epoch scores), plots, and
train_record.json (our summary).

Run from the project folder:
    python scripts/detection/train.py                      # full run
    python scripts/detection/train.py --epochs 2 --name trial   # quick check that it works
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src import config  # noqa: E402

import torch  # noqa: E402
import ultralytics  # noqa: E402
from ultralytics import YOLO  # noqa: E402

DATA_YAML = os.path.join(config.PROJECT_ROOT, "data", "yolo_finetune", "data.yaml")
RUNS = os.path.join(config.PROJECT_ROOT, "runs")

SETTINGS = {
    "imgsz": 640,  # same input size the detector uses
    "batch": 16,
    "patience": 20,  # stop if validation has not improved for 20 epochs
    "seed": 0,
    "deterministic": True,
    "workers": 2,  # Windows: keep data-loading processes few
    "plots": True,
}


def best_epoch(results_csv: str) -> dict:
    """Return the row of results.csv with the highest validation mAP50-95."""
    with open(results_csv, encoding="utf-8") as f:
        rows = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(f)]
    key = "metrics/mAP50-95(B)"
    return max(rows, key=lambda r: float(r[key])) if rows else {}


def main() -> None:
    """Run fine-tuning and write a training record."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--name", default=f"finetune_{datetime.now():%Y%m%d_%H%M}")
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not os.path.exists(DATA_YAML):
        sys.exit("Dataset not built. Run: python scripts/detection/build_train_dataset.py")

    model = YOLO(config.PRETRAINED_WEIGHTS_PATH)  # pretrained YOLO11n (COCO), not modified on disk
    start = time.time()
    model.train(data=DATA_YAML, epochs=args.epochs, device=args.device, project=RUNS,
                name=args.name, exist_ok=False, **SETTINGS)
    minutes = (time.time() - start) / 60

    run_dir = os.path.join(RUNS, args.name)
    with open(os.path.join(config.PROJECT_ROOT, "data", "yolo_finetune", "build_record.json"),
              encoding="utf-8") as f:
        dataset = json.load(f)
    record = {
        "date": f"{datetime.now():%Y-%m-%d %H:%M}",
        "start_weights": config.PRETRAINED_WEIGHTS_PATH,
        "best_weights": os.path.join(run_dir, "weights", "best.pt"),
        "epochs_requested": args.epochs,
        "settings": SETTINGS,
        "device": torch.cuda.get_device_name(0) if args.device != "cpu" else "cpu",
        "versions": {"torch": torch.__version__, "ultralytics": ultralytics.__version__},
        "training_minutes": round(minutes, 1),
        "dataset": dataset,
        "best_epoch_validation": best_epoch(os.path.join(run_dir, "results.csv")),
    }
    with open(os.path.join(run_dir, "train_record.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    print(f"Done in {minutes:.1f} min. Best weights: {record['best_weights']}")
    print(f"Best epoch (validation): {record['best_epoch_validation']}")


if __name__ == "__main__":
    main()
