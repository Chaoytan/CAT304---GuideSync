"""Live demo of src/detection.py.

Captures from the USB camera, runs YOLO11n on the newest frame, draws the
boxes, and every 5 seconds prints the detector FPS and what it found.
Press q to quit.

Run from the project folder:
    $env:CAM_INDEX = "0"   # only if the camera is not index 1
    python scripts/detection/detection_demo.py
"""

import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.capture import Camera, camera_index_from_env  # noqa: E402
from src.detection import Detector, PersistenceFilter, resize_to_width  # noqa: E402
from src.overlay import draw_boxes as draw  # noqa: E402

import cv2  # noqa: E402

REPORT_EVERY_S = 5.0


def main() -> None:
    """Run the camera and detector together and report FPS and detections."""
    detector = Detector()
    persistence = PersistenceFilter()
    camera = Camera(camera_index_from_env())
    camera.start()
    print("Camera accepted:", camera.accepted_settings(), "device:", detector.device)

    last_id = -1
    processed = 0
    seen = Counter()
    window_start = time.monotonic()
    try:
        while True:
            frame = camera.get_latest()
            if frame is not None and frame.frame_id != last_id:
                last_id = frame.frame_id
                detections = detector.detect(frame)
                accepted = persistence.update(detections)
                processed += 1
                seen.update(d.class_name for d in accepted)
                small = resize_to_width(frame.image, detector.input_width)
                draw(small, detections, accepted)
                cv2.imshow("detection_demo", small)

            elapsed = time.monotonic() - window_start
            if elapsed >= REPORT_EVERY_S:
                print(f"Detector FPS: {processed / elapsed:.1f} ({processed} frames in {elapsed:.1f} s), "
                      f"camera {camera.status}, accepted detections: {dict(seen)}")
                processed, seen, window_start = 0, Counter(), time.monotonic()

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.stop()
        cv2.destroyAllWindows()
        print("Stopped cleanly.")


if __name__ == "__main__":
    main()
