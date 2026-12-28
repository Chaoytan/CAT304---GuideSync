"""Run the object-detection pipeline with an operator window or headless.

Window mode: shows the camera view. Keys: d = overlay on/off, q = quit.
Headless mode (--headless): no window at all, for the 15-minute stability
run. Stop it early with Ctrl+C.

Both modes write to logs/run_<date>_<time>/ (not in Git):
- config.json      all settings from config.py, plus the device used
- stability.csv    one row every --log-every seconds: frames processed,
                   detector FPS, frame age (capture to result) median and
                   max, camera status, camera-loss count, memory use
- summary.txt      totals at the end

Frame age is how old a frame is when its detections are ready. If it keeps
growing, a backlog is building up. Memory that keeps growing means a leak.

This script covers my module only. The full controls (pause, repeat,
summary) and speech belong to the Integration module's main.py.

Run from the project folder:
    $env:CAM_INDEX = "0"   # only if the camera is not index 1
    python scripts/detection/run_detector.py                         # window, until q
    python scripts/detection/run_detector.py --headless --minutes 15 # stability run
"""

import argparse
import csv
import json
import os
import statistics
import sys
import time
from datetime import datetime
from typing import List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src import config  # noqa: E402
from src.capture import Camera, camera_index_from_env  # noqa: E402
from src.detection import Detector, PersistenceFilter, resize_to_width  # noqa: E402
from src.overlay import draw_overlay, draw_status_bar  # noqa: E402

import cv2  # noqa: E402
import psutil  # noqa: E402

WINDOW = "GuideSync operator view"
CSV_FIELDS = [
    "elapsed_s", "frames", "detector_fps", "frame_age_median_ms", "frame_age_max_ms",
    "camera_status", "camera_loss_count", "memory_mb",
]


class StabilityLog:
    """Collects per-interval numbers and writes them as CSV rows."""

    def __init__(self, path: str, every_s: float) -> None:
        self.file = open(path, "w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=CSV_FIELDS)
        self.writer.writeheader()
        self.every_s = every_s
        self.start = time.monotonic()
        self.interval_start = self.start
        self.ages: List[float] = []
        self.total_frames = 0
        self.loss_count = 0
        self.max_age_s = 0.0

    def add_frame(self, age_s: float) -> None:
        """Record one processed frame and its age in seconds."""
        self.ages.append(age_s)
        self.total_frames += 1
        self.max_age_s = max(self.max_age_s, age_s)

    def maybe_write(self, camera_status: str) -> str:
        """Write a row if the interval is over; return the printed line or ''."""
        now = time.monotonic()
        if now - self.interval_start < self.every_s:
            return ""
        n = len(self.ages)
        row = {
            "elapsed_s": round(now - self.start, 1),
            "frames": n,
            "detector_fps": round(n / (now - self.interval_start), 1),
            "frame_age_median_ms": round(statistics.median(self.ages) * 1000) if n else "",
            "frame_age_max_ms": round(max(self.ages) * 1000) if n else "",
            "camera_status": camera_status,
            "camera_loss_count": self.loss_count,
            "memory_mb": round(psutil.Process().memory_info().rss / 1e6),
        }
        self.writer.writerow(row)
        self.file.flush()  # keep the data even if the program crashes
        self.ages = []
        self.interval_start = now
        return ", ".join(f"{k}={v}" for k, v in row.items())

    def close(self) -> None:
        self.file.close()


def make_run_dir(detector: Detector) -> str:
    """Create logs/run_<date>_<time>/ and save the settings used."""
    out_dir = os.path.join(config.PROJECT_ROOT, "logs", f"run_{datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(out_dir, exist_ok=True)
    settings = dict(config.snapshot(), DEVICE_USED=detector.device)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2, default=str)
    return out_dir


def warm_up(camera: Camera, detector: Detector, timeout_s: float = 10.0) -> float:
    """Wait for the first frame and run YOLO once; return the seconds taken.

    The first YOLO call is slow (about 2 s on the GPU while CUDA loads), so
    it is done before the stability log starts and reported separately.
    """
    start = time.monotonic()
    while camera.get_latest() is None:
        if time.monotonic() - start > timeout_s:
            raise RuntimeError("No frame from the camera during warm-up")
        time.sleep(0.01)
    detector.detect(camera.get_latest())
    return time.monotonic() - start


def main() -> None:
    """Run capture, detection and filtering until q, Ctrl+C or the time limit."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", help="no window (stability run)")
    parser.add_argument("--minutes", type=float, default=0, help="stop after this long (0 = no limit)")
    parser.add_argument("--log-every", type=float, default=10.0, help="seconds between CSV rows")
    parser.add_argument("--device", default=config.DEVICE, help="'auto', 'cpu' or '0'")
    args = parser.parse_args()

    detector = Detector(device=args.device)
    persistence = PersistenceFilter()
    out_dir = make_run_dir(detector)
    camera = Camera(camera_index_from_env())
    camera.start()
    warmup_s = warm_up(camera, detector)
    log = StabilityLog(os.path.join(out_dir, "stability.csv"), args.log_every)
    print(f"Device {detector.device}, camera {camera.accepted_settings()}, "
          f"warm-up {warmup_s:.1f} s, logging to {out_dir}")

    show_overlay = True
    last_id, last_status = -1, "ok"
    fps, fps_frames, fps_start = 0.0, 0, time.monotonic()
    end_time = time.monotonic() + args.minutes * 60 if args.minutes > 0 else None
    stop_reason = "time limit"
    try:
        while end_time is None or time.monotonic() < end_time:
            status = camera.status
            if status == "lost" and last_status == "ok":
                log.loss_count += 1
                print(f"Camera lost (loss {log.loss_count})")
            elif status == "ok" and last_status == "lost":
                print("Camera back")
            last_status = status

            frame = camera.get_latest()
            if frame is not None and frame.frame_id != last_id and status == "ok":
                last_id = frame.frame_id
                detections = detector.detect(frame)
                accepted = persistence.update(detections)
                log.add_frame(time.monotonic() - frame.timestamp)
                fps_frames += 1
                if not args.headless:
                    small = resize_to_width(frame.image, detector.input_width)
                    if show_overlay:
                        draw_overlay(small, detections, accepted, fps, status)
                    cv2.imshow(WINDOW, small)
            elif not args.headless and status == "lost" and frame is not None:
                small = resize_to_width(frame.image, detector.input_width)
                draw_status_bar(small, 0.0, status)  # always show loss, even with overlay off
                cv2.imshow(WINDOW, small)
            else:
                time.sleep(0.002)  # nothing new yet; do not spin the CPU

            if time.monotonic() - fps_start >= 1.0:
                fps = fps_frames / (time.monotonic() - fps_start)
                fps_frames, fps_start = 0, time.monotonic()

            line = log.maybe_write(status)
            if line:
                print(line)

            if not args.headless:
                key = cv2.waitKey(1) & 0xFF
                if key == ord("d"):
                    show_overlay = not show_overlay
                    print(f"Overlay {'on' if show_overlay else 'off'}")
                elif key == ord("q"):
                    stop_reason = "q pressed"
                    break
    except KeyboardInterrupt:
        stop_reason = "Ctrl+C"
    finally:
        camera.stop()
        log.close()
        cv2.destroyAllWindows()
        elapsed = time.monotonic() - log.start
        summary = (
            f"Warm-up (camera open to first YOLO result, not logged): {warmup_s:.1f} s\n"
            f"Stopped by {stop_reason} after {elapsed:.1f} s\n"
            f"Frames processed: {log.total_frames} ({log.total_frames / elapsed:.1f} per second)\n"
            f"Largest frame age: {log.max_age_s * 1000:.0f} ms\n"
            f"Camera losses: {log.loss_count}\n"
            f"Mode: {'headless' if args.headless else 'window'}, device {detector.device}\n"
        )
        with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as f:
            f.write(summary)
        print(summary + f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
