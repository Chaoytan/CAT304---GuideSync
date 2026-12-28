"""YOLO11n baseline on a live scene (task 3).

Runs the camera and detector together for a fixed time with no window,
then prints, for each of the five classes, in how many processed frames it
was detected, its confidence range and its zones, plus detector FPS and
YOLO call time. It also prints the software and hardware versions.

This is a quick look at what the configured model finds on this camera.
It is NOT a precision/recall measurement (that needs labelled images and
evaluate.py, task 7).

Results go to logs/baseline_<date>_<time>/ (not in Git): summary.txt and
three annotated frames (start, middle, end) to check what was in view.

Run from the project folder:
    $env:CAM_INDEX = "0"   # only if the camera is not index 1
    python scripts/detection/baseline.py --seconds 20 --note "desk, daylight"
    python scripts/detection/baseline.py --seconds 20 --device 0   # on the NVIDIA GPU
"""

import argparse
import os
import platform
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from typing import List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src import config  # noqa: E402
from src.capture import Camera, camera_index_from_env  # noqa: E402
from src.config import DEVICE, PROJECT_ROOT, TARGET_CLASSES  # noqa: E402
from src.detection import Detector, resize_to_width  # noqa: E402
from src.overlay import draw_boxes as draw  # noqa: E402

import cv2  # noqa: E402
import torch  # noqa: E402
import ultralytics  # noqa: E402


def environment_lines(detector: Detector, camera: Camera) -> List[str]:
    """Describe software, hardware and settings for the record."""
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    return [
        f"Date: {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"Python {platform.python_version()}, torch {torch.__version__}, "
        f"ultralytics {ultralytics.__version__}, opencv {cv2.__version__}",
        f"CPU: {platform.processor()}, CUDA GPU available: {gpu}",
        f"Device used: {detector.device}, input width: {detector.input_width}",
        f"Class thresholds: {detector.thresholds} (no persistence filter in this script)",
        f"Camera index {camera.index}, accepted {camera.accepted_settings()}",
        f"config.py: {config.snapshot()}",
    ]


def percentile(values: List[float], p: float) -> float:
    """Return the p-th percentile (0 to 100) of a non-empty list."""
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * p / 100))]


def main() -> None:
    """Run the baseline and write the summary."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--note", default="", help="scene description, e.g. 'desk, daylight'")
    parser.add_argument("--device", default=DEVICE, help="'auto', 'cpu' or '0' for the first NVIDIA GPU")
    args = parser.parse_args()

    out_dir = os.path.join(PROJECT_ROOT, "logs", f"baseline_{datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(out_dir, exist_ok=True)

    detector = Detector(device=args.device)
    camera = Camera(camera_index_from_env())
    camera.start()
    time.sleep(1.0)
    detector.detect(camera.get_latest())  # warm-up: the first YOLO call is slow

    frames_with = Counter()  # class -> number of frames where it was found
    confidences = defaultdict(list)
    zones = defaultdict(Counter)
    call_times: List[float] = []
    snapshot_times = {0.0: "start", args.seconds / 2: "middle", args.seconds - 0.5: "end"}
    last_id, processed = -1, 0

    start = time.monotonic()
    while (elapsed := time.monotonic() - start) < args.seconds:
        frame = camera.get_latest()
        if frame is None or frame.frame_id == last_id:
            time.sleep(0.002)
            continue
        last_id = frame.frame_id
        detections = detector.detect(frame)
        processed += 1
        call_times.append(detector.last_inference_s)
        for name in {d.class_name for d in detections}:
            frames_with[name] += 1
        for d in detections:
            confidences[d.class_name].append(d.confidence)
            zones[d.class_name][d.zone] += 1
        for t, label in list(snapshot_times.items()):
            if elapsed >= t:
                small = resize_to_width(frame.image, detector.input_width)
                draw(small, detections)
                cv2.imwrite(os.path.join(out_dir, f"frame_{label}.jpg"), small)
                del snapshot_times[t]
    duration = time.monotonic() - start

    lines = environment_lines(detector, camera)
    camera.stop()
    lines += [
        f"Note: {args.note}",
        f"Processed {processed} frames in {duration:.1f} s = {processed / duration:.1f} detector FPS",
        f"YOLO call time: median {percentile(call_times, 50) * 1000:.0f} ms, "
        f"95th percentile {percentile(call_times, 95) * 1000:.0f} ms, max {max(call_times) * 1000:.0f} ms",
        "Per class (frames where found / frames processed):",
    ]
    for name in TARGET_CLASSES:
        if frames_with[name] == 0:
            lines.append(f"  {name}: 0/{processed}")
            continue
        c = confidences[name]
        lines.append(
            f"  {name}: {frames_with[name]}/{processed}, confidence min {min(c):.2f} "
            f"median {percentile(c, 50):.2f} max {max(c):.2f}, zones {dict(zones[name])}"
        )
    summary = "\n".join(lines)
    print(summary)
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
